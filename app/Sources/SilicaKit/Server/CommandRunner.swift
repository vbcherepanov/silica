import Foundation

public struct CommandResult: Sendable, Equatable {
    public var status: Int32
    public var stdout: String
    public var stderr: String

    public init(status: Int32, stdout: String = "", stderr: String = "") {
        self.status = status
        self.stdout = stdout
        self.stderr = stderr
    }

    public var succeeded: Bool { status == 0 }

    /// The text to show when a command failed: its own error output, else its output.
    public var failureText: String {
        let text = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty { return text }
        let out = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        return out.isEmpty ? Loc.format("The command failed with code %lld.", Int(status)) : out
    }
}

/// Runs a short-lived command of the gateway binary (`silica tls init`, `silica token create`, ...).
public protocol CommandRunner: Sendable {
    func run(executable: String, arguments: [String]) async throws -> CommandResult
}

public enum CommandError: Error, Equatable, Sendable, LocalizedError {
    case launchFailed(String)
    case timedOut

    public var errorDescription: String? {
        switch self {
        case .launchFailed(let detail): Loc.format("The command could not be started: %@", detail)
        case .timedOut: Loc.tr("The command did not finish in time.")
        }
    }
}

public struct ProcessCommandRunner: CommandRunner {
    public static let timeoutSeconds = 60.0
    private let timeout: Double

    public init(timeout: Double = ProcessCommandRunner.timeoutSeconds) {
        self.timeout = timeout
    }

    /// After the timeout the command gets SIGTERM; one that ignores it is killed this many seconds later.
    static let killDelaySeconds = 2.0

    /// After the command exits, its output is read for at most this long. A grandchild that inherited the pipes
    /// (a daemon the command started) would otherwise keep them open and hold the caller back forever.
    static let drainGraceSeconds = 1.0

    public func run(executable: String, arguments: [String]) async throws -> CommandResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.standardInput = FileHandle.nullDevice
        let out = Pipe()
        let err = Pipe()
        process.standardOutput = out
        process.standardError = err
        let exit = ExitSignal()
        process.terminationHandler = { _ in exit.fire() }
        let outCollector = PipeCollector(out.fileHandleForReading)
        let errCollector = PipeCollector(err.fileHandleForReading)
        do {
            try process.run()
        } catch {
            outCollector.stop()
            errCollector.stop()
            throw CommandError.launchFailed(SystemFailure.describe(error).text)
        }
        // The parent's copies of the write ends must be closed, or the read ends never see end of file.
        try? out.fileHandleForWriting.close()
        try? err.fileHandleForWriting.close()
        let timedOut = ExitSignal()
        let watchdog = Task { [timeout] in
            do { try await Task.sleep(for: .seconds(timeout)) } catch { return }
            timedOut.fire()
            process.terminate()
            do { try await Task.sleep(for: .seconds(Self.killDelaySeconds)) } catch { return }
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        }
        await exit.wait()
        watchdog.cancel()
        let drain = Task { [grace = Self.drainGraceSeconds] in
            do { try await Task.sleep(for: .seconds(grace)) } catch { return }
            outCollector.stop()
            errCollector.stop()
        }
        await outCollector.finished.wait()
        await errCollector.finished.wait()
        drain.cancel()
        let stdout = outCollector.text
        let stderr = errCollector.text
        if timedOut.hasFired { throw CommandError.timedOut }
        return CommandResult(status: process.terminationStatus, stdout: stdout, stderr: stderr)
    }
}

/// Collects everything written to a pipe without parking a thread on a blocking read.
final class PipeCollector: @unchecked Sendable {
    let finished = ExitSignal()
    private let lock = NSLock()
    private var data = Data()
    private let handle: FileHandle

    init(_ handle: FileHandle) {
        self.handle = handle
        handle.readabilityHandler = { [weak self] source in
            // One plain read(2) of what is there: `availableData` raises an Objective-C exception when the
            // descriptor was closed meanwhile (the caller stopped waiting), and `read(upToCount:)` waits for the
            // whole count. A failed read is treated as the end of the stream.
            var buffer = [UInt8](repeating: 0, count: 65_536)
            let count = read(source.fileDescriptor, &buffer, buffer.count)
            if count < 0, errno == EINTR || errno == EAGAIN { return }
            guard count > 0 else {
                self?.stop()
                return
            }
            self?.lock.withLock { self?.data.append(contentsOf: buffer[..<count]) }
        }
    }

    var text: String { String(decoding: lock.withLock { data }, as: UTF8.self) }

    /// Ends collection (at end of file, or when the caller stops waiting). Safe to call more than once.
    func stop() {
        handle.readabilityHandler = nil
        finished.fire()
    }
}

/// A one-shot event that can be waited for and fired from any thread, in either order.
final class ExitSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var fired = false
    private var waiter: CheckedContinuation<Void, Never>?

    var hasFired: Bool { lock.withLock { fired } }

    func fire() {
        let pending = lock.withLock { () -> CheckedContinuation<Void, Never>? in
            fired = true
            defer { waiter = nil }
            return waiter
        }
        pending?.resume()
    }

    func wait() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let done = lock.withLock { () -> Bool in
                if fired { return true }
                waiter = continuation
                return false
            }
            if done { continuation.resume() }
        }
    }
}

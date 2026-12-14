import Darwin
import Foundation
import os

public enum ChildStream: String, Sendable { case stdout, stderr }

public struct ChildOutput: Sendable, Equatable {
    public var stream: ChildStream
    public var line: String

    public init(stream: ChildStream, line: String) {
        self.stream = stream
        self.line = line
    }
}

public enum ChildExit: Sendable, Equatable {
    case code(Int32)
    case signal(Int32)

    public var description: String {
        switch self {
        case .code(let code): Loc.format("exited with code %1$lld", Int(code))
        case .signal(let signal): Loc.format("was killed by signal %1$lld", Int(signal))
        }
    }
}

public protocol RunningChild: Sendable {
    var processID: Int32 { get }
    /// Complete lines of stdout and stderr; finishes when the process closed both.
    var output: AsyncStream<ChildOutput> { get }
    var isRunning: Bool { get }
    /// SIGTERM.
    func terminate()
    /// SIGKILL.
    func kill()
    func waitUntilExit() async -> ChildExit
}

public protocol ProcessLauncher: Sendable {
    /// `environment` is added to the variables of the app's own process.
    func launch(executable: String, arguments: [String], environment: [String: String]) throws -> any RunningChild
}

extension ProcessLauncher {
    public func launch(executable: String, arguments: [String]) throws -> any RunningChild {
        try launch(executable: executable, arguments: arguments, environment: [:])
    }
}

public enum LaunchError: Error, Equatable, Sendable, LocalizedError {
    case failed(String)

    public var errorDescription: String? {
        switch self {
        case .failed(let reason): Loc.format("Could not start the server process: %1$@", reason)
        }
    }
}

/// Splits a byte stream into lines; keeps a partial line (and partial UTF-8) until its newline arrives.
struct LineSplitter {
    private var pending = Data()

    mutating func feed(_ data: Data) -> [String] {
        pending.append(data)
        var lines: [String] = []
        while let newline = pending.firstIndex(of: 0x0A) {
            var line = pending[pending.startIndex..<newline]
            if line.last == 0x0D { line = line.dropLast() }
            lines.append(String(decoding: line, as: UTF8.self))
            pending = Data(pending[pending.index(after: newline)...])
        }
        return lines
    }

    mutating func flush() -> String? {
        defer { pending = Data() }
        return pending.isEmpty ? nil : String(decoding: pending, as: UTF8.self)
    }
}

public struct FoundationProcessLauncher: ProcessLauncher {
    private let standardInput: FileHandle?

    public init(standardInput: FileHandle? = nil) {
        self.standardInput = standardInput
    }

    public func launch(executable: String, arguments: [String], environment: [String: String]) throws
        -> any RunningChild
    {
        try FoundationChild(
            executable: executable, arguments: arguments, environment: environment, standardInput: standardInput)
    }
}

final class FoundationChild: RunningChild, @unchecked Sendable {
    private struct State {
        var exit: ChildExit?
        var waiters: [CheckedContinuation<ChildExit, Never>] = []
        var openPipes = 2
    }

    private let process = Process()
    private let state = OSAllocatedUnfairLock(initialState: State())
    let output: AsyncStream<ChildOutput>
    private let continuation: AsyncStream<ChildOutput>.Continuation

    var processID: Int32 { process.processIdentifier }
    var isRunning: Bool { state.withLock { $0.exit == nil } }

    init(executable: String, arguments: [String], environment: [String: String] = [:], standardInput: FileHandle? = nil)
        throws
    {
        let (stream, continuation) = AsyncStream<ChildOutput>.makeStream(bufferingPolicy: .unbounded)
        output = stream
        self.continuation = continuation
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        if !environment.isEmpty {
            process.environment = ProcessInfo.processInfo.environment.merging(environment) { _, added in added }
        }
        process.standardInput = standardInput ?? FileHandle.nullDevice
        let out = Pipe()
        let err = Pipe()
        process.standardOutput = out
        process.standardError = err
        attach(out.fileHandleForReading, as: .stdout)
        attach(err.fileHandleForReading, as: .stderr)
        process.terminationHandler = { [weak self] finished in
            self?.finish(finished)
        }
        do {
            try process.run()
        } catch {
            try? out.fileHandleForReading.close()
            try? err.fileHandleForReading.close()
            continuation.finish()
            throw LaunchError.failed(SystemFailure.describe(error).text)
        }
    }

    /// Blocking reads on a dedicated thread: no readability callbacks that can race with closing the pipe.
    private func attach(_ handle: FileHandle, as stream: ChildStream) {
        let descriptor = handle.fileDescriptor
        let keepAlive = handle
        Thread.detachNewThread { [weak self] in
            var splitter = LineSplitter()
            var buffer = [UInt8](repeating: 0, count: 16 * 1024)
            while true {
                let count = read(descriptor, &buffer, buffer.count)
                if count < 0 && errno == EINTR { continue }
                if count <= 0 { break }
                for line in splitter.feed(Data(buffer[0..<count])) {
                    self?.continuation.yield(ChildOutput(stream: stream, line: line))
                }
            }
            if let rest = splitter.flush() { self?.continuation.yield(ChildOutput(stream: stream, line: rest)) }
            try? keepAlive.close()
            self?.pipeClosed()
        }
    }

    private func pipeClosed() {
        let done = state.withLock { state -> Bool in
            state.openPipes -= 1
            return state.openPipes == 0
        }
        if done { continuation.finish() }
    }

    private func finish(_ finished: Process) {
        let result: ChildExit =
            finished.terminationReason == .uncaughtSignal
            ? .signal(finished.terminationStatus) : .code(finished.terminationStatus)
        let waiters = state.withLock { state -> [CheckedContinuation<ChildExit, Never>] in
            state.exit = result
            defer { state.waiters = [] }
            return state.waiters
        }
        for waiter in waiters { waiter.resume(returning: result) }
    }

    func terminate() {
        guard isRunning else { return }
        process.terminate()
    }

    func kill() {
        guard isRunning else { return }
        Darwin.kill(process.processIdentifier, SIGKILL)
    }

    func waitUntilExit() async -> ChildExit {
        await withCheckedContinuation { (continuation: CheckedContinuation<ChildExit, Never>) in
            let immediate = state.withLock { state -> ChildExit? in
                if let exit = state.exit { return exit }
                state.waiters.append(continuation)
                return nil
            }
            if let immediate { continuation.resume(returning: immediate) }
        }
    }
}

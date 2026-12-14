import Darwin
import Foundation

/// Starts the gateway through a small `/bin/sh` supervisor that outlives a crashed app: when the app process
/// disappears (crash, SIGKILL, power-button logout) the supervisor sends the gateway SIGTERM and, after the
/// grace period, SIGKILL. The gateway does not exit on its own when stdin closes, so this is done on the app side.
public struct SupervisedProcessLauncher: ProcessLauncher {
    /// The ticks are tenths of a second; a tick count keeps the script free of floating-point arithmetic.
    ///
    /// stdin is the lifeline pipe: `cat` on it ends when the app (the only holder of the write end) is gone, however
    /// it died. A PID check would be fooled by PID reuse after a crash.
    ///
    /// The gateway does not write to the app's pipes directly: a Go program that gets EPIPE on stdout or stderr
    /// dies with SIGPIPE even when the signal was inherited as ignored, which would cut its graceful drain short
    /// the first time it logs after an app crash. Its output goes through two FIFOs read by forwarders of this
    /// script; after the app is gone they keep reading and drop the lines.
    static let script = """
        ticks=$1; shift
        trap '' PIPE
        dir=$(mktemp -d "${TMPDIR:-/tmp}/silica-supervisor.XXXXXX") || exit 70
        mkfifo "$dir/out" "$dir/err" || exit 70
        forward() { while IFS= read -r line || [ -n "$line" ]; do printf '%s\n' "$line" 2>/dev/null; done; }
        forward <"$dir/out" >&1 &
        out_reader=$!
        forward <"$dir/err" >&2 &
        err_reader=$!
        exec 3<&0
        cat <&3 >/dev/null &
        reader=$!
        "$@" </dev/null 3<&- >"$dir/out" 2>"$dir/err" &
        child=$!
        waited=
        finish() {
            kill "$reader" 2>/dev/null
            # The forwarders end by themselves once the gateway and its engines closed the FIFOs; do not wait for
            # a grandchild that outlives the gateway.
            n=0
            while [ "$n" -lt 10 ] && { kill -0 "$out_reader" 2>/dev/null || kill -0 "$err_reader" 2>/dev/null; }; do
                sleep 0.1
                n=$((n+1))
            done
            kill "$out_reader" "$err_reader" 2>/dev/null
            rm -rf "$dir"
        }
        # Handlers only note the request; the loop below does the waiting so that a later signal is never blocked.
        stop() {
            if [ -z "$waited" ]; then
                kill -TERM "$child" 2>/dev/null
                waited=0
            fi
        }
        trap stop TERM INT HUP
        trap 'kill -KILL "$child" 2>/dev/null; wait "$child" 2>/dev/null; finish; exit 137' USR1
        while kill -0 "$child" 2>/dev/null; do
            if [ -z "$waited" ]; then
                kill -0 "$reader" 2>/dev/null || stop
                nap=0.2
            else
                waited=$((waited+1))
                [ "$waited" -gt "$ticks" ] && kill -KILL "$child" 2>/dev/null
                nap=0.1
            fi
            sleep "$nap" &
            wait $!
        done
        wait "$child"
        status=$?
        finish
        exit $status
        """

    public static let shell = "/bin/sh"
    /// How long the wrapper itself gets to react to the forced stop before it is killed too.
    static let wrapperKillDelay = 2.0

    private let base: any ProcessLauncher
    private let graceSeconds: Double

    public init(
        lifeline: Lifeline = .process, graceSeconds: Double = ServerController.terminationGraceSeconds
    ) {
        self.base = FoundationProcessLauncher(standardInput: lifeline.readEnd)
        self.graceSeconds = graceSeconds
    }

    public func launch(executable: String, arguments: [String], environment: [String: String]) throws
        -> any RunningChild
    {
        let ticks = max(Int((graceSeconds * 10).rounded(.up)), 1)
        let wrapped = try base.launch(
            executable: Self.shell,
            arguments: ["-c", Self.script, "silica-supervisor", String(ticks), executable] + arguments,
            environment: environment)
        return SupervisedChild(wrapper: wrapped)
    }
}

/// A pipe whose write end only the app holds. Supervisors read its other end; when the app process disappears
/// (crash, SIGKILL, logout) the kernel closes the write end and every supervisor sees end-of-file.
public final class Lifeline: @unchecked Sendable {
    public static let process = Lifeline()

    let readEnd: FileHandle
    private let lock = NSLock()
    private var writeEnd: FileHandle?

    public init() {
        let pipe = Pipe()
        readEnd = pipe.fileHandleForReading
        writeEnd = pipe.fileHandleForWriting
        // Never inherited by a child the app spawns.
        _ = fcntl(pipe.fileHandleForWriting.fileDescriptor, F_SETFD, FD_CLOEXEC)
    }

    /// Ends the lifeline the way the app's death would (tests).
    public func close() {
        lock.withLock {
            try? writeEnd?.close()
            writeEnd = nil
        }
    }
}

/// The wrapper seen as the server process: SIGTERM is forwarded by the script, "kill" asks the script to kill the
/// gateway at once and only then, if the script itself hangs, kills the script.
final class SupervisedChild: RunningChild, @unchecked Sendable {
    private let wrapper: any RunningChild

    init(wrapper: any RunningChild) {
        self.wrapper = wrapper
    }

    var processID: Int32 { wrapper.processID }
    var output: AsyncStream<ChildOutput> { wrapper.output }
    var isRunning: Bool { wrapper.isRunning }

    func terminate() { wrapper.terminate() }

    func kill() {
        guard wrapper.isRunning else { return }
        Darwin.kill(wrapper.processID, SIGUSR1)
        let wrapper = wrapper
        Task {
            try? await Task.sleep(for: .seconds(SupervisedProcessLauncher.wrapperKillDelay))
            wrapper.kill()
        }
    }

    func waitUntilExit() async -> ChildExit { await wrapper.waitUntilExit() }
}

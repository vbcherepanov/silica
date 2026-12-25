import Foundation
import Observation

public enum ServerState: Equatable, Sendable {
    case stopped
    case starting
    /// A server this app started.
    case running(pid: Int32)
    /// A server that was already running; this app never stops it.
    case attached
    case stopping
    case failed(String)

    public var isBusy: Bool { self == .starting || self == .stopping }
    public var canStart: Bool {
        switch self {
        case .stopped, .failed: true
        default: false
        }
    }
    public var ownsProcess: Bool {
        if case .running = self { return true }
        return false
    }
}

/// Starts, watches and stops the `silica serve` child process. Attaches instead of starting when a
/// server already answers on the admin socket, and never leaves its own child running after `stop`.
@MainActor
@Observable
public final class ServerController {
    /// SIGTERM, then SIGKILL after this many seconds (the gateway drains for up to 30 s, engines 25 s).
    nonisolated public static let terminationGraceSeconds = 60.0
    public static let startTimeoutSeconds = 30.0
    public static let readinessPollSeconds = 0.25
    static let drainSeconds = 1.0

    public private(set) var state: ServerState = .stopped
    /// Why the last start was refused or ended, when the app knows the cause and can offer a fix.
    public private(set) var problem: StartProblem?
    /// The original words behind `state` when it is `.failed` and the app translated them.
    public private(set) var failureDetail: String?
    public let log: ServerLog

    private let launcher: any ProcessLauncher
    private let locator: BinaryLocator
    private let readiness: @MainActor () -> NetworkReadiness
    private let settings: @MainActor () -> ServeSettings
    private let adminSocket: @MainActor () -> String
    private let probe: @Sendable () async -> Bool
    private let preflight: any StartPreflight
    private let modelsConfigFile: (@MainActor () -> URL)?
    private let sleep: EventStreamRunner.Sleep
    private let grace: Double
    private let startTimeout: Double
    private let now: @Sendable () -> Double
    /// Bumped by every start and stop; an older `start()` that wakes up after a stop sees the change and gives up.
    private var generation = 0

    private var child: (any RunningChild)?
    /// The port of the last launch, to name it when the gateway reports that it is taken.
    private var launchedPort: Int?
    private var pumpTask: Task<Void, Never>?

    public init(
        launcher: any ProcessLauncher, locator: BinaryLocator, log: ServerLog = ServerLog(),
        readiness: @escaping @MainActor () -> NetworkReadiness = { NetworkReadiness() },
        settings: @escaping @MainActor () -> ServeSettings, adminSocket: @escaping @MainActor () -> String,
        probe: @escaping @Sendable () async -> Bool, preflight: any StartPreflight = SkippedPreflight(),
        modelsConfigFile: (@MainActor () -> URL)? = nil,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) },
        grace: Double = ServerController.terminationGraceSeconds,
        startTimeout: Double = ServerController.startTimeoutSeconds,
        now: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.launcher = launcher
        self.locator = locator
        self.readiness = readiness
        self.log = log
        self.settings = settings
        self.adminSocket = adminSocket
        self.probe = probe
        self.preflight = preflight
        self.modelsConfigFile = modelsConfigFile
        self.sleep = sleep
        self.grace = grace
        self.startTimeout = startTimeout
        self.now = now
    }

    /// Starts the server, or attaches to one that already runs. True when a server is reachable afterwards.
    @discardableResult
    public func start() async -> Bool {
        guard state.canStart else { return false }
        state = .starting
        generation += 1
        let mine = generation
        let reachable = await probe()
        guard mine == generation, state == .starting else { return false }
        if reachable {
            state = .attached
            Log.connection.info("attached to a running server")
            return true
        }
        problem = nil
        failureDetail = nil
        var config = settings()
        var childEnvironment: [String: String] = [:]
        let plan: ServeLaunchPlan
        let executable: String
        do {
            executable = try locator.locate(custom: config.binaryPath)
            // Validates the settings first: a bad value is reported before the interpreter or the port are checked.
            _ = try ServeArguments.plan(settings: config, adminSocket: adminSocket(), readiness: readiness())
        } catch {
            state = .failed(ModelsViewModel.message(of: error))
            Log.connection.error("server start failed")
            return false
        }
        switch await preflight.check(config) {
        case .ready(let resolved, let extra):
            config = resolved
            childEnvironment = extra
        case .blocked(let blocked):
            guard mine == generation, state == .starting else { return false }
            problem = blocked
            failureDetail = blocked.detail
            state = .failed(blocked.message)
            Log.connection.error("server start blocked by the pre-flight check")
            return false
        }
        guard mine == generation, state == .starting else { return false }
        do {
            let modelsConfig = try modelsConfigFile.flatMap { try ModelsConfigFile.sync(settings: config, at: $0()) }
            plan = try ServeArguments.plan(
                settings: config, adminSocket: adminSocket(), readiness: readiness(), modelsConfig: modelsConfig)
            let started = try launcher.launch(
                executable: executable, arguments: plan.arguments, environment: childEnvironment)
            launchedPort = plan.port
            child = started
            beginWatching(started)
        } catch {
            state = .failed(ModelsViewModel.message(of: error))
            Log.connection.error("server start failed")
            return false
        }
        return await waitUntilReady(generation: mine)
    }

    private func beginWatching(_ started: any RunningChild) {
        let log = log
        pumpTask = Task {
            for await output in started.output { log.append(output) }
        }
        Task { [weak self] in
            let exit = await started.waitUntilExit()
            self?.childExited(started, exit)
        }
    }

    private func childExited(_ exited: any RunningChild, _ exit: ChildExit) {
        guard child?.processID == exited.processID else { return }
        child = nil
        if state == .stopping {
            state = .stopped
        } else {
            let failure = Self.failure(exit.description, lastLines: log.lastProblemLines, port: launchedPort)
            if let port = launchedPort, log.recentlyMentioned(ServerReason.addressInUseMarker) {
                problem = .portInUse(port)
            }
            failureDetail = failure.detail
            state = .failed(failure.text)
            Log.connection.error("server process ended unexpectedly")
        }
    }

    /// The exit status and, when the gateway said why it refused to start, that reason in the app's language;
    /// its own words go to `detail`.
    static func failure(_ exit: String, lastLines: [String], port: Int? = nil) -> (text: String, detail: String?) {
        guard !lastLines.isEmpty else {
            return (Loc.format("The server %@. See the log for details.", exit), nil)
        }
        let reason = ServerReason.describe(lastLines.joined(separator: " "), port: port)
        if reason.isRecognised { return (Loc.format("The server %@: %@", exit, reason.summary), reason.detail) }
        return (Loc.format("The server %@. Its own words are shown below.", exit), reason.detail)
    }

    /// Forgets a problem the user has dealt with (a new interpreter, another port).
    public func clearProblem() {
        problem = nil
        failureDetail = nil
        if case .failed = state { state = .stopped }
    }

    private func waitUntilReady(generation mine: Int) async -> Bool {
        let deadline = now() + startTimeout
        while now() < deadline {
            guard let started = child, state == .starting, mine == generation else { return false }
            guard started.isRunning else {
                // The process has ended but its exit was not delivered yet: report it before returning, so the
                // caller never sees `.starting` after a failed start.
                childExited(started, await started.waitUntilExit())
                return false
            }
            let answered = await probe()
            guard mine == generation, state == .starting else { return false }
            if answered {
                state = .running(pid: started.processID)
                Log.connection.info("server is running")
                return true
            }
            do { try await sleep(Self.readinessPollSeconds) } catch { return false }
        }
        if state == .starting, mine == generation {
            state = .stopping
            await terminateChild()
            // A silent server is usually stuck on the disk or on a permission prompt, not slow.
            let text =
                log.lines.isEmpty
                ? Loc.format(
                    "The server did not answer on its admin socket within %lld s, and its log is empty. It may be waiting for access to a disk or folder: check System Settings › Privacy & Security › Files and Folders and that the model folders are available.",
                    Int(startTimeout))
                : Loc.format("The server did not answer on its admin socket within %lld s.", Int(startTimeout))
            state = .failed(text)
        }
        return false
    }

    /// Marks a server that is already answering as attached, without ever starting one.
    public func attachIfRunning() async {
        guard state.canStart else { return }
        generation += 1
        let mine = generation
        let reachable = await probe()
        guard reachable, mine == generation, state.canStart else { return }
        state = .attached
    }

    /// Stops a server this app started. An attached server is left alone.
    public func stop() async {
        generation += 1
        switch state {
        case .running, .starting:
            state = .stopping
            await terminateChild()
            if state == .stopping { state = .stopped }
        case .attached:
            state = .stopped
        case .stopped, .stopping, .failed:
            break
        }
    }

    public func restart() async {
        await stop()
        await start()
    }

    /// Called when the app quits: the child must be gone when this returns.
    public func shutdownForQuit() async {
        generation += 1
        if child != nil {
            state = .stopping
            await terminateChild()
        }
        state = .stopped
    }

    private func terminateChild() async {
        guard let target = child else { return }
        target.terminate()
        let escalation = Task { [grace, sleep] in
            do { try await sleep(grace) } catch { return }
            target.kill()
        }
        _ = await target.waitUntilExit()
        escalation.cancel()
        if child?.processID == target.processID {
            child = nil
        }
        // A grandchild (the engine) may keep the pipe open after the gateway died: drain briefly, then stop reading.
        if let pump = pumpTask {
            let drain = Task { [sleep] in
                do { try await sleep(Self.drainSeconds) } catch { return }
                pump.cancel()
            }
            await pump.value
            drain.cancel()
        }
        pumpTask = nil
    }
}

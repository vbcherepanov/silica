import Darwin
import Foundation
import Testing

@testable import SilicaKit

/// Answers `verify` from a script so the pre-flight can be tested without a Python.
private struct ScriptedVerifier: EngineVerifier {
    var problem: EngineProblem?
    let seen = LockedBox<[String]>([])

    func verify(interpreter: String) async -> EngineProblem? {
        seen.value.append(interpreter)
        return problem
    }
}

private struct FixedPort: PortChecker {
    var free: Bool
    func isFree(host: String, port: Int) async -> Bool { free }
}

private struct ThrowingRunner: CommandRunner {
    var error: any Error
    func run(executable: String, arguments: [String]) async throws -> CommandResult { throw error }
}

@Suite(.english) struct EngineInterpreterTests {
    @Test func settingWinsThenEnvironment() {
        let env = [EngineInterpreter.environmentVariable: "/env/python"]
        #expect(
            EngineInterpreter.resolve(setting: "/set/python", environment: env)
                == EngineInterpreter(path: "/set/python", source: .setting))
        #expect(
            EngineInterpreter.resolve(setting: "  ", environment: env)
                == EngineInterpreter(path: "/env/python", source: .environment))
        #expect(EngineInterpreter.resolve(setting: "", environment: [:]) == nil)
        #expect(
            EngineInterpreter.resolve(setting: "", environment: [EngineInterpreter.environmentVariable: " "]) == nil)
    }

    @Test func homeIsExpanded() throws {
        let found = try #require(EngineInterpreter.resolve(setting: "~/venv/bin/python", environment: [:]))
        #expect(found.path == NSHomeDirectory() + "/venv/bin/python")
    }
}

@Suite(.english, .serialized) struct EngineVerifierTests {
    let directory: String

    init() throws {
        directory = NSTemporaryDirectory() + "silica-py-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
    }

    func script(_ name: String, _ body: String, mode: mode_t = 0o755) throws -> String {
        let path = directory + "/" + name
        try "#!/bin/sh\n\(body)\n".write(toFile: path, atomically: true, encoding: .utf8)
        chmod(path, mode)
        // A file written a moment ago can still be open in another test's fork; exec would fail with ETXTBSY.
        Thread.sleep(forTimeInterval: 0.1)
        return path
    }

    func cleanup() { try? FileManager.default.removeItem(atPath: directory) }

    @Test func missingFile() async {
        defer { cleanup() }
        let problem = await ProcessEngineVerifier().verify(interpreter: directory + "/nope")
        #expect(problem == .missing(directory + "/nope"))
    }

    @Test func fileThatCannotBeRun() async throws {
        defer { cleanup() }
        let path = try script("plain", "exit 0", mode: 0o644)
        #expect(await ProcessEngineVerifier().verify(interpreter: path) == .notExecutable(path))
    }

    @Test func aFolderIsNotAnInterpreter() async {
        defer { cleanup() }
        #expect(await ProcessEngineVerifier().verify(interpreter: directory) == .notExecutable(directory))
    }

    @Test func importIsAskedFor() async throws {
        defer { cleanup() }
        let path = try script("py", "exit 0")
        let runner = FakeCommandRunner()
        #expect(await ProcessEngineVerifier(runner: runner).verify(interpreter: path) == nil)
        #expect(runner.invocations == [["-B", "-c", "import silica_engine"]])
    }

    @Test func missingPackageShowsTheLastLineOfTheTraceback() async throws {
        defer { cleanup() }
        let path = try script("py", "exit 0")
        let trace =
            "Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nModuleNotFoundError: No module named 'silica_engine'\n"
        let runner = FakeCommandRunner(results: [CommandResult(status: 1, stderr: trace)])
        let problem = await ProcessEngineVerifier(runner: runner).verify(interpreter: path)
        #expect(problem == .cannotImport(path: path, detail: "ModuleNotFoundError: No module named 'silica_engine'"))
    }

    @Test func realProcessThatFailsAndOneThatPasses() async throws {
        defer { cleanup() }
        let bad = try script("bad", "echo 'No module named silica_engine' >&2\nexit 1")
        let good = try script("good", "exit 0")
        #expect(
            await ProcessEngineVerifier().verify(interpreter: bad)
                == .cannotImport(path: bad, detail: "No module named silica_engine"))
        #expect(await ProcessEngineVerifier().verify(interpreter: good) == nil)
    }

    @Test func slowInterpreterIsGivenUpOn() async throws {
        defer { cleanup() }
        let slow = try script("slow", "exec sleep 20")
        let verifier = ProcessEngineVerifier(runner: ProcessCommandRunner(timeout: 0.3))
        let began = Date()
        #expect(await verifier.verify(interpreter: slow) == .timedOut(path: slow))
        #expect(Date().timeIntervalSince(began) < 5)
    }

    @Test func aCommandThatIgnoresTermIsKilled() async throws {
        defer { cleanup() }
        let stubborn = try script("stubborn", "trap '' TERM\nwhile :; do :; done")
        let began = Date()
        await #expect(throws: CommandError.timedOut) {
            _ = try await ProcessCommandRunner(timeout: 0.2).run(executable: stubborn, arguments: [])
        }
        #expect(Date().timeIntervalSince(began) < 8)
    }

    @Test func outputAndStatusAreReturned() async throws {
        defer { cleanup() }
        let path = try script("talk", "echo out\necho err >&2\nexit 3")
        let result = try await ProcessCommandRunner().run(executable: path, arguments: [])
        #expect(result == CommandResult(status: 3, stdout: "out\n", stderr: "err\n"))
    }

    @Test func aGrandchildHoldingTheOutputOpenDoesNotHoldTheCallerBack() async throws {
        defer { cleanup() }
        let path = try script("daemon", "echo started\nsleep 30 &\nexit 0")
        let began = Date()
        let result = try await ProcessCommandRunner().run(executable: path, arguments: [])
        #expect(result == CommandResult(status: 0, stdout: "started\n", stderr: ""))
        #expect(Date().timeIntervalSince(began) < 10)
    }

    @Test func aCommandThatExitsAtOnceIsReturnedEveryTime() async throws {
        defer { cleanup() }
        let path = try script("instant", "exit 0")
        for _ in 0..<50 {
            let result = try await ProcessCommandRunner().run(executable: path, arguments: [])
            #expect(result == CommandResult(status: 0))
        }
    }

    @Test func launchFailureIsReported() async throws {
        defer { cleanup() }
        let path = try script("py", "exit 0")
        let verifier = ProcessEngineVerifier(runner: ThrowingRunner(error: CommandError.launchFailed("denied")))
        guard case .cannotImport(let reported, let detail)? = await verifier.verify(interpreter: path) else {
            Issue.record("expected cannotImport")
            return
        }
        #expect(reported == path && detail.contains("denied"))
    }

    @Test func problemsReadAsSentences() {
        #expect(EngineProblem.notConfigured.message.hasPrefix("No Python interpreter is set for the engine"))
        #expect(EngineProblem.missing("/p").message == "The Python interpreter /p does not exist.")
        #expect(EngineProblem.notExecutable("/p").message == "/p is not an executable file.")
        #expect(EngineProblem.cannotImport(path: "/p", detail: "x").message.contains("cannot import the silica engine"))
        #expect(EngineProblem.timedOut(path: "/p").message.contains("10 s"))
        #expect(StartProblem.engine(.cannotImport(path: "/p", detail: "boom")).detail == "boom")
        #expect(StartProblem.engine(.missing("/p")).detail == nil)
    }
}

@Suite(.english, .serialized) struct PortCheckerTests {
    /// A listening socket on a free loopback port.
    private func listener(on host: String = "127.0.0.1") throws -> (descriptor: Int32, port: Int) {
        let descriptor = socket(AF_INET, SOCK_STREAM, 0)
        try #require(descriptor >= 0)
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr(host)
        address.sin_port = 0
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        try #require(bound == 0)
        try #require(listen(descriptor, 1) == 0)
        var actual = sockaddr_in()
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &actual) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(descriptor, $0, &length) }
        }
        return (descriptor, Int(UInt16(bigEndian: actual.sin_port)))
    }

    @Test func aTakenPortIsReportedAndAFreedOneIsNot() async throws {
        let (descriptor, port) = try listener()
        #expect(await BindPortChecker().isFree(host: "127.0.0.1", port: port) == false)
        close(descriptor)
        #expect(await BindPortChecker().isFree(host: "127.0.0.1", port: port))
    }

    @Test func namedAndWildcardHostsAreChecked() async throws {
        let (descriptor, port) = try listener()
        defer { close(descriptor) }
        #expect(await BindPortChecker().isFree(host: "localhost", port: port) == false)
        let (wildcard, wildPort) = try listener(on: "0.0.0.0")
        defer { close(wildcard) }
        #expect(await BindPortChecker().isFree(host: "0.0.0.0", port: wildPort) == false)
    }

    @Test func anUnresolvableHostIsLeftToTheGateway() async {
        #expect(await BindPortChecker().isFree(host: "no-such-host.invalid", port: 8000))
    }
}

/// Answers from a table and remembers what it was asked, so folder checks need no real disk.
private final class ScriptedFolders: FolderAccess, @unchecked Sendable {
    private let answers: [String: FolderAccessResult]
    private let asked = LockedBox<[String]>([])

    init(_ answers: [String: FolderAccessResult] = [:]) { self.answers = answers }

    var probed: [String] { asked.value }

    func probe(_ path: String) async -> FolderAccessResult {
        asked.mutate { $0.append(path) }
        return answers[path] ?? .readable
    }
}

@Suite(.english) struct SystemPreflightTests {
    private func check(
        _ settings: ServeSettings = ServeSettings(), environment: [String: String] = [:],
        problem: EngineProblem? = nil, portFree: Bool = true, runtime: any BundledRuntimeLocating = NoBundledRuntime(),
        folders: any FolderAccess = ScriptedFolders()
    ) async -> (PreflightOutcome, ScriptedVerifier) {
        let verifier = ScriptedVerifier(problem: problem)
        let preflight = SystemPreflight(
            environment: { environment }, verifier: verifier, ports: FixedPort(free: portFree),
            runtime: runtime, folders: folders)
        return (await preflight.check(settings), verifier)
    }

    private func settings(models: [String] = [], cache: String = "") -> ServeSettings {
        var value = ServeSettings()
        value.enginePython = "/py"
        value.modelDirs = models
        value.cacheDir = cache
        return value
    }

    @Test func aDeniedModelFolderBlocksBeforeAnythingElseIsChecked() async {
        let folders = ScriptedFolders(["/Volumes/Disk/models": .denied])
        let (outcome, verifier) = await check(
            settings(models: ["/ok", "/Volumes/Disk/models"]), folders: folders)
        #expect(outcome == .blocked(.folderDenied("/Volumes/Disk/models")))
        #expect(folders.probed == ["/ok", "/Volumes/Disk/models"] && verifier.seen.value.isEmpty)
    }

    @Test func aMissingModelFolderIsNamed() async {
        let (outcome, _) = await check(
            settings(models: ["/gone"]), folders: ScriptedFolders(["/gone": .missing]))
        #expect(outcome == .blocked(.folderMissing("/gone")))
    }

    @Test func tildeAndBlankFolderEntriesAreHandled() async {
        let folders = ScriptedFolders()
        let (outcome, _) = await check(settings(models: ["  ", "~/models"]), folders: folders)
        guard case .ready = outcome else { Issue.record("\(outcome)"); return }
        #expect(folders.probed == [NSHomeDirectory() + "/models"])
    }

    @Test func aCacheFolderThatDoesNotExistYetPassesWhenItsParentIsReadable() async {
        let folders = ScriptedFolders(["/Volumes/Disk/a/b": .missing, "/Volumes/Disk/a": .missing])
        let (outcome, _) = await check(settings(cache: "/Volumes/Disk/a/b"), folders: folders)
        guard case .ready = outcome else { Issue.record("\(outcome)"); return }
        #expect(folders.probed == ["/Volumes/Disk/a/b", "/Volumes/Disk/a", "/Volumes/Disk"])
    }

    @Test func aCacheOnAnUnmountedDiskNamesTheDisk() async {
        let folders = ScriptedFolders(["/Volumes/Disk/c": .missing, "/Volumes/Disk": .missing])
        let (outcome, _) = await check(settings(cache: "/Volumes/Disk/c"), folders: folders)
        #expect(outcome == .blocked(.folderMissing("/Volumes/Disk")))
    }

    @Test func aDeniedCacheParentBlocks() async {
        let folders = ScriptedFolders(["/Volumes/Disk/c": .missing, "/Volumes/Disk": .denied])
        let (outcome, _) = await check(settings(cache: "/Volumes/Disk/c"), folders: folders)
        #expect(outcome == .blocked(.folderDenied("/Volumes/Disk")))
    }

    @Test func folderProblemsReadAsSentencesWithThePath() {
        #expect(StartProblem.folderDenied("/p").message.contains("/p"))
        #expect(StartProblem.folderDenied("/p").message.contains("Files and Folders"))
        #expect(StartProblem.folderMissing("/p").message.hasPrefix("The folder /p was not found"))
    }

    @Test func systemAccessClassifiesRealFolders() async throws {
        let root = NSTemporaryDirectory() + "silica-folders-\(UUID().uuidString.prefix(6))"
        try FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        defer {
            chmod(root + "/closed", 0o755)
            try? FileManager.default.removeItem(atPath: root)
        }
        try FileManager.default.createDirectory(atPath: root + "/closed", withIntermediateDirectories: true)
        chmod(root + "/closed", 0o000)
        let access = SystemFolderAccess()
        #expect(await access.probe(root) == .readable)
        #expect(await access.probe(root + "/nothing") == .missing)
        #expect(await access.probe(root + "/closed") == .denied)
        #expect(SystemFolderAccess.classify(errno: EPERM) == .denied)
        #expect(SystemFolderAccess.classify(errno: ENOTDIR) == .missing)
    }

    @Test func noInterpreterBlocksWithoutRunningAnything() async {
        let (outcome, verifier) = await check()
        #expect(outcome == .blocked(.engine(.notConfigured)) && verifier.seen.value.isEmpty)
    }

    @Test func environmentInterpreterIsResolvedAndPassedOn() async {
        let (outcome, verifier) = await check(environment: [EngineInterpreter.environmentVariable: "/env/py"])
        guard case .ready(let settings, _) = outcome else { Issue.record("\(outcome)"); return }
        #expect(settings.enginePython == "/env/py" && verifier.seen.value == ["/env/py"])
    }

    @Test func settingBeatsEnvironment() async {
        var settings = ServeSettings()
        settings.enginePython = "/set/py"
        let (outcome, verifier) = await check(settings, environment: [EngineInterpreter.environmentVariable: "/env/py"])
        guard case .ready(let resolved, _) = outcome else { Issue.record("\(outcome)"); return }
        #expect(resolved.enginePython == "/set/py" && verifier.seen.value == ["/set/py"])
    }

    @Test func brokenInterpreterBlocks() async {
        var settings = ServeSettings()
        settings.enginePython = "/py"
        let (outcome, _) = await check(settings, problem: .missing("/py"))
        #expect(outcome == .blocked(.engine(.missing("/py"))))
    }

    @Test func takenPortBlocksWithItsNumber() async {
        var settings = ServeSettings()
        settings.enginePython = "/py"
        settings.port = 9123
        let (outcome, _) = await check(settings, portFree: false)
        #expect(outcome == .blocked(.portInUse(9123)))
        #expect(StartProblem.portInUse(9123).message.contains("Port 9123 is already used"))
    }

    @Test func interpreterIsCheckedBeforeThePort() async {
        var settings = ServeSettings()
        settings.enginePython = "/py"
        let (outcome, _) = await check(settings, problem: .notExecutable("/py"), portFree: false)
        #expect(outcome == .blocked(.engine(.notExecutable("/py"))))
    }
}

@MainActor
@Suite(.english, .serialized) struct ServerStartPreflightTests {
    let directory: String
    let socket: String

    init() throws {
        directory = NSTemporaryDirectory() + "silica-pre-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        socket = directory + "/admin.sock"
    }

    func cleanup() { try? FileManager.default.removeItem(atPath: directory) }

    func script(_ body: String) throws -> String {
        let path = directory + "/silica"
        try "#!/bin/sh\n\(body)\n".write(toFile: path, atomically: true, encoding: .utf8)
        chmod(path, 0o755)
        Thread.sleep(forTimeInterval: 0.1)
        return path
    }

    func controller(
        script path: String, preflight: any StartPreflight, launcher: any ProcessLauncher = FoundationProcessLauncher()
    ) -> ServerController {
        var settings = ServeSettings()
        settings.binaryPath = path
        let socket = socket
        return ServerController(
            launcher: launcher, locator: BinaryLocator(), settings: { settings }, adminSocket: { socket },
            probe: { FileManager.default.fileExists(atPath: socket) }, preflight: preflight, grace: 0.3,
            startTimeout: 3)
    }

    struct Fixed: StartPreflight {
        var outcome: PreflightOutcome
        func check(_ settings: ServeSettings) async -> PreflightOutcome { outcome }
    }

    @Test func blockedStartLaunchesNothingAndSaysWhy() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let server = controller(
            script: try script(ServerControllerFixtures.serving),
            preflight: Fixed(outcome: .blocked(.engine(.notConfigured))), launcher: spy)
        #expect(await server.start() == false)
        #expect(spy.launches == 0)
        #expect(server.problem == .engine(.notConfigured))
        #expect(server.state == .failed(EngineProblem.notConfigured.message))
        #expect(server.state.canStart)
    }

    @Test func clearingTheProblemReturnsToStopped() async throws {
        defer { cleanup() }
        let server = controller(
            script: try script(ServerControllerFixtures.serving),
            preflight: Fixed(outcome: .blocked(.portInUse(8000))))
        _ = await server.start()
        #expect(server.problem == .portInUse(8000))
        server.clearProblem()
        #expect(server.problem == nil && server.state == .stopped && server.failureDetail == nil)
    }

    @Test func resolvedInterpreterReachesTheCommandLine() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        var resolved = ServeSettings()
        resolved.enginePython = "/resolved/python"
        let server = controller(
            script: try script(ServerControllerFixtures.serving), preflight: Fixed(outcome: .ready(resolved)),
            launcher: spy)
        #expect(await server.start())
        let args = try #require(spy.lastArguments)
        let index = try #require(args.firstIndex(of: "-engine-python"))
        #expect(args[index + 1] == "/resolved/python")
        #expect(server.problem == nil)
        await server.stop()
    }

    @Test func attachedServerSkipsThePreflight() async throws {
        defer { cleanup() }
        FileManager.default.createFile(atPath: socket, contents: nil)
        let spy = SpyLauncher()
        let server = controller(
            script: try script(ServerControllerFixtures.serving),
            preflight: Fixed(outcome: .blocked(.engine(.notConfigured))), launcher: spy)
        #expect(await server.start())
        #expect(server.state == .attached && server.problem == nil)
    }

    @Test func settingsErrorsComeBeforeThePreflight() async throws {
        defer { cleanup() }
        var settings = ServeSettings()
        settings.port = 0
        settings.binaryPath = try script(ServerControllerFixtures.serving)
        let socket = socket
        let server = ServerController(
            launcher: ForbiddenLauncher(), locator: BinaryLocator(), settings: { settings },
            adminSocket: { socket }, probe: { false },
            preflight: Fixed(outcome: .blocked(.engine(.notConfigured))))
        #expect(await server.start() == false)
        #expect(server.state == .failed(ServeSettingsError.invalidPort.errorDescription ?? "") && server.problem == nil)
    }

    @Test func gatewayThatCannotBindIsRecognisedFromItsOutput() async throws {
        defer { cleanup() }
        let line = "listen on 127.0.0.1:8000: listen tcp 127.0.0.1:8000: bind: address already in use"
        let server = controller(
            script: try script("echo '\(line)' >&2\nexit 1"), preflight: SkippedPreflight())
        #expect(await server.start() == false)
        guard case .failed(let message) = server.state else { Issue.record("\(server.state)"); return }
        #expect(message.contains("Port 8000 is already used by another program"))
        #expect(server.problem == .portInUse(8000))
        #expect(server.failureDetail == line)
    }

    @Test func unknownRefusalKeepsItsWordsAsDetail() async throws {
        defer { cleanup() }
        let server = controller(script: try script("echo 'odd refusal' >&2\nexit 2"), preflight: SkippedPreflight())
        #expect(await server.start() == false)
        #expect(server.problem == nil && server.failureDetail == "odd refusal")
    }

    @Test func chosenInterpreterIsSavedAndTheProblemCleared() async throws {
        defer { cleanup() }
        var settings = ServeSettings()
        settings.binaryPath = try script(ServerControllerFixtures.serving)
        let store = InMemoryServeStore(settings)
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: StubClient()),
            dependencies: testDependencies(store: store, preflight: Fixed(outcome: .blocked(.engine(.notConfigured)))),
            socketOverride: socket)
        await app.startServer()
        #expect(app.server.problem == .engine(.notConfigured))
        #expect(app.chooseEnginePython("/chosen/python"))
        #expect(store.load().enginePython == "/chosen/python")
        #expect(app.server.problem == nil)
        #expect(app.serverSettings.draft.enginePython == "/chosen/python")
        app.disconnect()
    }

    @Test func aRejectedSettingsSetKeepsTheProblemAndReportsFalse() {
        var settings = ServeSettings()
        settings.port = 0
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: StubClient()),
            dependencies: testDependencies(store: InMemoryServeStore(settings)),
            socketOverride: socket)
        #expect(app.chooseEnginePython("/p") == false)
        #expect(app.serverSettings.error != nil)
    }
}

enum ServerControllerFixtures {
    /// A gateway stand-in that creates the admin socket marker as soon as it runs.
    static let serving = """
        sock=""; prev=""
        for a in "$@"; do if [ "$prev" = "-admin-socket" ]; then sock="$a"; fi; prev="$a"; done
        touch "$sock"
        while :; do sleep 0.05; done
        """
}

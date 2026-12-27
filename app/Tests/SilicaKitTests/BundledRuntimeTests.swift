import Foundation
import Testing

@testable import SilicaKit

private struct FakeChecker: ExecutableChecker {
    var executable: Set<String>
    func isExecutableFile(_ path: String) -> Bool { executable.contains(path) }
}

private func manifest(
    python: String = "3.13.5", engine: String = "0.1.0", interpreter: String = "bin/python3.13"
) -> Data {
    Data(#"{"python":"\#(python)","engine":"\#(engine)","interpreter":"\#(interpreter)","extras":["audio"]}"#.utf8)
}

private let resources = "/Applications/Silica.app/Contents/Resources"
private let python = "\(resources)/engine/python/bin/python3.13"
private let manifestPath = "\(resources)/engine/python/runtime.json"

private func locator(
    files: [String: Data] = [manifestPath: manifest()], executable: Set<String> = [python],
    resourceDirectory: String? = resources
) -> BundleRuntimeLocator {
    BundleRuntimeLocator(
        resourceDirectory: resourceDirectory, checker: FakeChecker(executable: executable), readFile: { files[$0] })
}

@Suite(.english) struct BundledRuntimeLocatorTests {
    @Test func findsTheRuntimeAndReadsItsVersions() {
        let found = locator().locate()
        #expect(found == BundledRuntime(python: python, pythonVersion: "3.13.5", engineVersion: "0.1.0"))
        #expect(found?.summary == "Python 3.13.5, engine 0.1.0")
    }

    @Test func aBuildWithoutTheRuntimeHasNone() {
        #expect(locator(files: [:]).locate() == nil)
        #expect(locator(resourceDirectory: nil).locate() == nil)
    }

    @Test func aDamagedRuntimeIsTreatedAsAbsent() {
        #expect(locator(files: [manifestPath: Data("not json".utf8)]).locate() == nil)
        #expect(locator(files: [manifestPath: Data(#"{"python":"3.13.5"}"#.utf8)]).locate() == nil)
        #expect(locator(executable: []).locate() == nil)
    }

    @Test func aManifestCannotPointOutsideTheRuntime() {
        for escape in ["/usr/bin/python3", "../../../MacOS/SilicaApp", "bin/../../x"] {
            #expect(locator(files: [manifestPath: manifest(interpreter: escape)]).locate() == nil, "\(escape)")
        }
    }

    @Test func theRealFileSystemAnswersNilForAFolderWithoutARuntime() {
        let empty = NSTemporaryDirectory() + "silica-rt-\(UUID().uuidString.prefix(8))"
        #expect(BundleRuntimeLocator(resourceDirectory: empty).locate() == nil)
        #expect(BundleRuntimeLocator.readFromDisk(empty + "/runtime.json") == nil)
    }

    @Test func theChildEnvironmentKeepsTheSealedBundleUntouched() {
        #expect(BundledRuntime.launchEnvironment["PYTHONDONTWRITEBYTECODE"] == "1")
        #expect(BundledRuntime.launchEnvironment["PYTHONNOUSERSITE"] == "1")
    }
}

@Suite(.english) struct InterpreterOrderTests {
    let bundled = BundledRuntime(python: "/app/py", pythonVersion: "3.13.5", engineVersion: "0.1.0")
    let environment = [EngineInterpreter.environmentVariable: "/env/py"]

    @Test func settingBeatsTheBuiltInRuntimeAndTheEnvironment() {
        #expect(
            EngineInterpreter.resolve(setting: "/set/py", environment: environment, bundled: bundled)
                == EngineInterpreter(path: "/set/py", source: .setting))
    }

    @Test func builtInRuntimeBeatsTheEnvironment() {
        #expect(
            EngineInterpreter.resolve(setting: "", environment: environment, bundled: bundled)
                == EngineInterpreter(path: "/app/py", source: .bundled))
        #expect(
            EngineInterpreter.resolve(setting: "  \n", environment: [:], bundled: bundled)?.source == .bundled)
    }

    @Test func todaysBehaviourWithoutARuntime() {
        #expect(
            EngineInterpreter.resolve(setting: "", environment: environment, bundled: nil)
                == EngineInterpreter(path: "/env/py", source: .environment))
        #expect(EngineInterpreter.resolve(setting: "", environment: [:], bundled: nil) == nil)
    }
}

@Suite(.english) struct BundledPreflightTests {
    private struct Verifier: EngineVerifier {
        var problem: EngineProblem?
        func verify(interpreter: String) async -> EngineProblem? { problem }
    }

    private struct Ports: PortChecker {
        func isFree(host: String, port: Int) async -> Bool { true }
    }

    private struct Fixed: BundledRuntimeLocating {
        var runtime: BundledRuntime?
        func locate() -> BundledRuntime? { runtime }
    }

    private let bundled = BundledRuntime(python: "/app/py", pythonVersion: "3.13.5", engineVersion: "0.1.0")

    private func check(
        _ settings: ServeSettings = ServeSettings(), problem: EngineProblem? = nil, runtime: BundledRuntime?
    ) async -> PreflightOutcome {
        await SystemPreflight(
            environment: { [:] }, verifier: Verifier(problem: problem), ports: Ports(), runtime: Fixed(runtime: runtime)
        ).check(settings)
    }

    @Test func builtInRuntimeIsPassedToTheGatewayWithTheSealedBundleEnvironment() async {
        let outcome = await check(runtime: bundled)
        guard case .ready(let settings, let environment) = outcome else { Issue.record("\(outcome)"); return }
        #expect(settings.enginePython == "/app/py")
        #expect(environment == BundledRuntime.launchEnvironment)
    }

    @Test func aChosenPythonKeepsTheChildEnvironmentUntouched() async {
        var chosen = ServeSettings()
        chosen.enginePython = "/own/py"
        let outcome = await check(chosen, runtime: bundled)
        guard case .ready(let settings, let environment) = outcome else { Issue.record("\(outcome)"); return }
        #expect(settings.enginePython == "/own/py" && environment.isEmpty)
    }

    @Test func aBrokenBuiltInRuntimeIsNotBlamedOnTheUsersPath() async {
        let cannot = await check(
            problem: .cannotImport(path: "/app/py", detail: "ImportError: dlopen"), runtime: bundled)
        #expect(cannot == .blocked(.engine(.builtInUnusable(detail: "ImportError: dlopen"))))
        let timeout = await check(problem: .timedOut(path: "/app/py"), runtime: bundled)
        #expect(timeout == .blocked(.engine(.builtInUnusable(detail: ""))))
        #expect(
            EngineProblem.builtInUnusable(detail: "").message
                == "The Python built into the app does not start. Reinstall the app, or choose another Python in the server settings."
        )
        #expect(StartProblem.engine(.builtInUnusable(detail: "x")).detail == "x")
        #expect(StartProblem.engine(.builtInUnusable(detail: "")).detail == nil)
    }

    @Test func aBrokenChosenPythonKeepsItsOwnProblem() async {
        var chosen = ServeSettings()
        chosen.enginePython = "/own/py"
        let outcome = await check(chosen, problem: .missing("/own/py"), runtime: bundled)
        #expect(outcome == .blocked(.engine(.missing("/own/py"))))
    }

    @Test func noRuntimeAndNoSettingStillAsksForAPython() async {
        #expect(await check(runtime: nil) == .blocked(.engine(.notConfigured)))
    }
}

@Suite(.english) struct LaunchEnvironmentTests {
    @Test func theChildSeesTheAddedVariablesAndKeepsTheInherited() async throws {
        let child = try FoundationProcessLauncher().launch(
            executable: "/bin/sh", arguments: ["-c", "echo $SILICA_TEST_ADDED:$HOME"],
            environment: ["SILICA_TEST_ADDED": "yes"])
        var lines: [String] = []
        for await output in child.output { lines.append(output.line) }
        _ = await child.waitUntilExit()
        #expect(lines == ["yes:" + (ProcessInfo.processInfo.environment["HOME"] ?? "")])
    }

    @Test func withoutAdditionsTheChildInheritsTheAppEnvironment() async throws {
        let child = try FoundationProcessLauncher().launch(
            executable: "/bin/sh", arguments: ["-c", "echo [$PYTHONDONTWRITEBYTECODE]"])
        var lines: [String] = []
        for await output in child.output { lines.append(output.line) }
        _ = await child.waitUntilExit()
        #expect(lines == ["[" + (ProcessInfo.processInfo.environment["PYTHONDONTWRITEBYTECODE"] ?? "") + "]"])
    }
}

@MainActor
@Suite(.english) struct RuntimeSettingsTests {
    private struct Fixed: BundledRuntimeLocating {
        var runtime: BundledRuntime?
        func locate() -> BundledRuntime? { runtime }
    }

    private let bundled = BundledRuntime(python: "/app/py", pythonVersion: "3.13.5", engineVersion: "0.1.0")

    private func make(
        enginePython: String = "", runtime: BundledRuntime?, environment: [String: String] = [:]
    ) -> (ServerSettingsViewModel, InMemoryServeStore) {
        var settings = ServeSettings()
        settings.enginePython = enginePython
        let store = InMemoryServeStore(settings)
        return (
            ServerSettingsViewModel(
                store: store, runtime: Fixed(runtime: runtime), environment: { environment }), store
        )
    }

    @Test func builtInIsShownWithItsVersions() {
        let (model, _) = make(runtime: bundled)
        let summary = model.runtimeSummary
        #expect(summary.kind == .builtIn && summary.title == "Built-in")
        #expect(summary.detail == "Python 3.13.5, engine 0.1.0")
        #expect(!summary.canSwitchToBuiltIn && model.hasBuiltInRuntime)
    }

    @Test func aChosenPythonIsShownWithItsPathAndCanGoBack() {
        let (model, _) = make(enginePython: "/own/py", runtime: bundled)
        let summary = model.runtimeSummary
        #expect(summary.kind == .custom && summary.title == "Your own Python" && summary.detail == "/own/py")
        #expect(summary.canSwitchToBuiltIn)
    }

    @Test func switchingBackClearsTheSettingAndSaves() {
        let (model, store) = make(enginePython: "/own/py", runtime: bundled)
        var saved = 0
        model.onSaved = { saved += 1 }
        model.useBuiltInRuntime()
        #expect(store.load().enginePython.isEmpty && model.draft.enginePython.isEmpty && saved == 1)
        #expect(model.runtimeSummary.kind == .builtIn)
    }

    @Test func withoutARuntimeThereIsNothingToSwitchTo() {
        let (model, store) = make(enginePython: "/own/py", runtime: nil)
        #expect(!model.hasBuiltInRuntime && !model.runtimeSummary.canSwitchToBuiltIn)
        model.useBuiltInRuntime()
        #expect(store.load().enginePython == "/own/py")
    }

    @Test func environmentAndMissingStatesAreNamed() {
        let (fromEnvironment, _) = make(
            runtime: nil, environment: [EngineInterpreter.environmentVariable: "/env/py"])
        #expect(fromEnvironment.runtimeSummary.kind == .environment)
        #expect(fromEnvironment.runtimeSummary.title == "From SILICA_ENGINE_PYTHON")
        let (none, _) = make(runtime: nil)
        #expect(none.runtimeSummary.kind == .missing && none.runtimeSummary.title == "No Python is set")
    }

    @Test func theSummaryFollowsTheDraftBeforeItIsSaved() {
        let (model, _) = make(runtime: bundled)
        model.draft.enginePython = "~/venv/bin/python"
        #expect(model.runtimeSummary.kind == .custom)
        #expect(model.runtimeSummary.detail == (("~/venv/bin/python" as NSString).expandingTildeInPath))
    }
}

@MainActor
@Suite(.english, .serialized) struct BundledStartTests {
    @Test func theServerIsLaunchedWithTheBundledInterpreterAndTheSealedBundleEnvironment() async throws {
        let directory = NSTemporaryDirectory() + "silica-rt-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: directory) }
        let socket = directory + "/admin.sock"
        let gateway = directory + "/silica"
        try "#!/bin/sh\n\(ServerControllerFixtures.serving)\n".write(toFile: gateway, atomically: true, encoding: .utf8)
        chmod(gateway, 0o755)
        try await Task.sleep(for: .milliseconds(100))
        var settings = ServeSettings()
        settings.binaryPath = gateway
        let bundled = BundledRuntime(python: "/app/py", pythonVersion: "3.13.5", engineVersion: "0.1.0")
        var resolved = settings
        resolved.enginePython = bundled.python
        struct Ready: StartPreflight {
            var settings: ServeSettings
            func check(_ settings: ServeSettings) async -> PreflightOutcome {
                .ready(self.settings, environment: BundledRuntime.launchEnvironment)
            }
        }
        let spy = SpyLauncher()
        let server = ServerController(
            launcher: spy, locator: BinaryLocator(), settings: { settings }, adminSocket: { socket },
            probe: { FileManager.default.fileExists(atPath: socket) }, preflight: Ready(settings: resolved), grace: 0.3,
            startTimeout: 3)
        #expect(await server.start())
        #expect(spy.lastEnvironment == BundledRuntime.launchEnvironment)
        let args = try #require(spy.lastArguments)
        let index = try #require(args.firstIndex(of: "-engine-python"))
        #expect(args[index + 1] == "/app/py")
        await server.stop()
    }
}

/// Against a real build: `SILICA_TEST_BUNDLE_RESOURCES=<Silica.app>/Contents/Resources swift test`.
@Suite(
    .english,
    .enabled(if: ProcessInfo.processInfo.environment["SILICA_TEST_BUNDLE_RESOURCES"] != nil, "needs a built app bundle")
)
struct BuiltBundleTests {
    private let resources = ProcessInfo.processInfo.environment["SILICA_TEST_BUNDLE_RESOURCES"]

    @Test func theBuiltRuntimeIsFoundAndStartsThroughTheRealPreflight() async throws {
        let found = try #require(BundleRuntimeLocator(resourceDirectory: resources).locate())
        #expect(found.python.hasPrefix(try #require(resources)) && !found.pythonVersion.isEmpty)
        #expect(await ProcessEngineVerifier().verify(interpreter: found.python) == nil)
        let resolved = EngineInterpreter.resolve(setting: "", environment: [:], bundled: found)
        #expect(resolved == EngineInterpreter(path: found.python, source: .bundled))
    }
}

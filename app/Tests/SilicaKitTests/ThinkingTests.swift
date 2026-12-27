import Foundation
import Testing

@testable import SilicaKit

@Suite(.english) struct ThinkingChoiceTests {
    @Test(arguments: [
        (ThinkingChoice.off, ["enable_thinking": JSONValue.bool(false)]),
        (.low, ["reasoning_effort": .string("low")]),
        (.high, ["reasoning_effort": .string("high")]),
        (.maximum, ["reasoning_effort": .string("xhigh")]),
        (.modelDefault, [:]),
    ])
    func eachChoiceProducesItsKeys(choice: ThinkingChoice, expected: [String: JSONValue]) {
        #expect(choice.applying(to: [:]) == expected)
        #expect(ThinkingChoice.choice(in: expected) == choice)
    }

    @Test func foreignKeysSurviveEveryChange() {
        let foreign: [String: JSONValue] = ["preserve_thinking": .bool(true), "tone": .string("dry")]
        for choice in ThinkingChoice.allCases {
            let result = choice.applying(to: foreign)
            #expect(result["preserve_thinking"] == .bool(true) && result["tone"] == .string("dry"))
            #expect(result.count == foreign.count + choice.keys.count)
        }
    }

    @Test func changingTheChoiceReplacesTheOldThinkingKeys() {
        let off = ThinkingChoice.off.applying(to: ["x": .number(1)])
        let high = ThinkingChoice.high.applying(to: off)
        #expect(high == ["x": .number(1), "reasoning_effort": .string("high")])
        #expect(ThinkingChoice.modelDefault.applying(to: high) == ["x": .number(1)])
    }

    @Test func offWinsOverAnEffortKey() {
        #expect(
            ThinkingChoice.choice(in: ["enable_thinking": .bool(false), "reasoning_effort": .string("high")]) == .off)
        #expect(ThinkingChoice.choice(in: ["reasoning_effort": .string("medium")]) == .modelDefault)
    }

    @Test func settingsKeepAnEntryOnlyWhileItHasKeys() {
        var settings = ServeSettings()
        settings.setThinking(.high, for: "qwen", path: "/m/qwen")
        #expect(settings.thinking(for: "qwen") == .high)
        #expect(settings.modelOverrides["qwen"]?.path == "/m/qwen")
        settings.modelOverrides["qwen"]?.chatTemplateKwargs["tone"] = .string("dry")
        settings.setThinking(.modelDefault, for: "qwen", path: "/m/qwen")
        #expect(settings.modelOverrides["qwen"]?.chatTemplateKwargs == ["tone": .string("dry")])
        settings.modelOverrides["qwen"]?.chatTemplateKwargs = [:]
        settings.setThinking(.off, for: "qwen", path: "/m/qwen")
        settings.setThinking(.modelDefault, for: "qwen", path: "/m/qwen")
        #expect(settings.modelOverrides.isEmpty && settings.thinking(for: "other") == .modelDefault)
    }
}

@Suite(.english) struct ModelsConfigFileTests {
    private func decoded(_ data: Data?) throws -> [[String: Any]] {
        let object = try JSONSerialization.jsonObject(with: try #require(data)) as? [String: Any]
        return try #require(object?["models"] as? [[String: Any]])
    }

    @Test(arguments: [
        (ThinkingChoice.off, "{\"enable_thinking\":false}"),
        (.low, "{\"reasoning_effort\":\"low\"}"),
        (.high, "{\"reasoning_effort\":\"high\"}"),
        (.maximum, "{\"reasoning_effort\":\"xhigh\"}"),
    ])
    func configCarriesTheKwargsOfTheChoice(choice: ThinkingChoice, json: String) throws {
        var settings = ServeSettings()
        settings.setThinking(choice, for: "qwen", path: "/m/qwen")
        let entries = try decoded(try ModelsConfigFile.content(for: settings, folderExists: { _ in true }))
        #expect(
            entries.count == 1 && entries[0]["id"] as? String == "qwen" && entries[0]["path"] as? String == "/m/qwen")
        let kwargs = try #require(entries[0]["chat_template_kwargs"] as? [String: Any])
        let expected = try #require(
            try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        #expect(NSDictionary(dictionary: kwargs) == NSDictionary(dictionary: expected))
    }

    @Test func modelDefaultWritesNoFile() throws {
        var settings = ServeSettings()
        settings.setThinking(.low, for: "qwen", path: "/m/qwen")
        settings.setThinking(.modelDefault, for: "qwen", path: "/m/qwen")
        #expect(try ModelsConfigFile.content(for: settings, folderExists: { _ in true }) == nil)
    }

    @Test func foreignKeysReachTheConfig() throws {
        var settings = ServeSettings()
        settings.modelOverrides["qwen"] = ModelOverride(
            path: "/m/qwen", chatTemplateKwargs: ["preserve_thinking": .bool(true)])
        settings.setThinking(.maximum, for: "qwen", path: "/m/qwen")
        let entries = try decoded(try ModelsConfigFile.content(for: settings, folderExists: { _ in true }))
        let kwargs = try #require(entries.first?["chat_template_kwargs"] as? [String: Any])
        #expect(kwargs["preserve_thinking"] as? Bool == true && kwargs["reasoning_effort"] as? String == "xhigh")
    }

    @Test func aModelWhoseFolderIsGoneIsLeftOut() throws {
        var settings = ServeSettings()
        settings.setThinking(.off, for: "gone", path: "/m/gone")
        settings.setThinking(.off, for: "here", path: "/m/here")
        let entries = try decoded(try ModelsConfigFile.content(for: settings, folderExists: { $0 == "/m/here" }))
        #expect(entries.map { $0["id"] as? String } == ["here"])
    }

    @Test func syncWritesThenRemovesTheFile() throws {
        let directory = NSTemporaryDirectory() + "silica-models-\(UUID().uuidString.prefix(8))"
        defer { try? FileManager.default.removeItem(atPath: directory) }
        let folder = directory + "/qwen"
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        let url = URL(fileURLWithPath: directory).appendingPathComponent("state/models.json")
        var settings = ServeSettings()
        settings.setThinking(.low, for: "qwen", path: folder)
        #expect(try ModelsConfigFile.sync(settings: settings, at: url) == url.path)
        #expect(FileManager.default.fileExists(atPath: url.path))
        settings.setThinking(.modelDefault, for: "qwen", path: folder)
        #expect(try ModelsConfigFile.sync(settings: settings, at: url) == nil)
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func planPassesTheConfigFileOnlyWhenThereIsOne() throws {
        let none = try ServeArguments.plan(settings: ServeSettings(), adminSocket: "", readiness: NetworkReadiness())
        #expect(!none.arguments.contains("-config"))
        let some = try ServeArguments.plan(
            settings: ServeSettings(), adminSocket: "", readiness: NetworkReadiness(), modelsConfig: "/s/models.json")
        let index = try #require(some.arguments.firstIndex(of: "-config"))
        #expect(some.arguments[index + 1] == "/s/models.json")
    }
}

@Suite(.english) struct ThinkingPersistenceTests {
    @Test func settingsSurviveTheDefaultsRoundTrip() {
        withTemporaryDefaults { defaults in
            let store = UserDefaultsServeSettingsStore(defaults: defaults)
            var settings = ServeSettings()
            settings.port = 9001
            settings.setThinking(.maximum, for: "qwen", path: "/m/qwen")
            store.save(settings)
            let loaded = UserDefaultsServeSettingsStore(defaults: defaults).load()
            #expect(loaded == settings && loaded.thinking(for: "qwen") == .maximum)
        }
    }

    @Test func settingsSavedByAnOlderVersionStillLoad() throws {
        let old = #"{"host":"127.0.0.1","port":8123,"modelDirs":["/m"],"startServerOnLaunch":true}"#
        let loaded = try JSONDecoder().decode(ServeSettings.self, from: Data(old.utf8))
        #expect(loaded.port == 8123 && loaded.modelDirs == ["/m"] && loaded.startServerOnLaunch)
        #expect(loaded.modelOverrides.isEmpty && loaded.maxNumSeqs == ServeSettings().maxNumSeqs)
    }

    @MainActor @Test func theModelCardSavesAndReadsTheChoice() {
        let store = InMemoryServeStore()
        let models = ModelsViewModel(client: StubClient(), serveStore: store)
        let model = makeModel("qwen")
        #expect(models.offersThinking(model) && models.thinking(for: model) == .modelDefault)
        models.setThinking(.high, for: model)
        #expect(models.thinking(for: model) == .high && store.load().thinking(for: "qwen") == .high)
        #expect(ModelsViewModel(client: StubClient(), serveStore: store).thinking(for: model) == .high)
        models.setThinking(.modelDefault, for: model)
        #expect(store.load().modelOverrides.isEmpty)
    }

    @MainActor @Test func savingServerSettingsKeepsTheModelChoices() {
        let store = InMemoryServeStore()
        let screen = ServerSettingsViewModel(store: store)
        let models = ModelsViewModel(client: StubClient(), serveStore: store)
        models.setThinking(.low, for: makeModel("qwen"))
        screen.draft.port = 9100
        screen.save()
        #expect(store.load().port == 9100 && store.load().thinking(for: "qwen") == .low)
    }

    @MainActor @Test func nonTextModelsGetNoControl() {
        let models = ModelsViewModel(client: StubClient(), serveStore: InMemoryServeStore())
        var embedding = makeModel("embed")
        embedding.kind = .embedding
        #expect(!models.offersThinking(embedding))
        #expect(!models.offersThinking(makeModel("gone", state: .unavailable)))
    }
}

@MainActor
@Suite(.serialized, .english) struct ThinkingServerStartTests {
    @Test func theStartedServerGetsTheConfigFileWithTheKwargs() async throws {
        let directory = NSTemporaryDirectory() + "silica-think-\(UUID().uuidString.prefix(8))"
        let folder = directory + "/qwen"
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: directory) }
        let binary = directory + "/silica"
        try "#!/bin/sh\n\(ServerControllerTests.serving)\n".write(toFile: binary, atomically: true, encoding: .utf8)
        chmod(binary, 0o755)
        try await Task.sleep(for: .milliseconds(100))

        var settings = ServeSettings()
        settings.binaryPath = binary
        settings.setThinking(.maximum, for: "qwen", path: folder)
        let socket = directory + "/admin.sock"
        let configURL = URL(fileURLWithPath: directory).appendingPathComponent("models.json")
        let launcher = SpyLauncher()
        let server = ServerController(
            launcher: launcher, locator: BinaryLocator(), settings: { settings }, adminSocket: { socket },
            probe: { FileManager.default.fileExists(atPath: socket) }, modelsConfigFile: { configURL },
            grace: 0.4, startTimeout: 5)
        #expect(await server.start())

        let arguments = try #require(launcher.lastArguments)
        let index = try #require(arguments.firstIndex(of: "-config"))
        #expect(arguments[index + 1] == configURL.path)
        let text = try String(contentsOf: configURL, encoding: .utf8)
        #expect(text.contains("\"reasoning_effort\"") && text.contains("\"xhigh\"") && text.contains("\"qwen\""))
        await server.stop()
    }
}

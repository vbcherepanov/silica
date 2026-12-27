import Foundation
import Testing

@testable import SilicaKit

@MainActor
@Suite(.english, .serialized) struct QuitPromptTests {
    private func attachedApp(
        models: [Model],
        unload: @escaping @Sendable (String, Bool) async throws -> ModelState = {
            _, _ in .unloaded
        }
    ) async throws -> (AppModel, StubClient) {
        let client = StubClient()
        client.onOverview = { try makeOverview() }
        client.onModels = { models }
        client.onEvents = { AsyncThrowingStream { $0.yield(.opened) } }
        client.onTokens = { TokenList(tokens: []) }
        client.onUnload = unload
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-quit-\(UUID().uuidString.prefix(6)).sock")
        await app.connect()
        _ = await waitUntil { app.server.state == .attached && app.models.loaded }
        return (app, client)
    }

    @Test func attachedServerWithLoadedModelsAsksBeforeQuitting() async throws {
        let (app, _) = try await attachedApp(models: [
            makeModel("b", state: .ready), makeModel("a", state: .loading), makeModel("c"),
            makeModel("d", state: .failed),
        ])
        #expect(app.server.state == .attached)
        #expect(app.quitPrompt == QuitPrompt(loadedModels: ["a", "b"]))
        app.disconnect()
    }

    @Test func nothingLoadedMeansNothingToAsk() async throws {
        let (app, _) = try await attachedApp(models: [makeModel("a"), makeModel("b", state: .failed)])
        #expect(app.quitPrompt == nil)
        app.disconnect()
    }

    @Test func aServerTheAppDoesNotWatchIsNotAsked() {
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: StubClient()), dependencies: testDependencies())
        #expect(app.server.state == .stopped && app.quitPrompt == nil)
    }

    @Test func unloadingAsksForEveryLoadedModelWithoutForce() async throws {
        let asked = LockedBox<[String]>([])
        let (app, _) = try await attachedApp(
            models: [makeModel("a", state: .ready), makeModel("b", state: .ready), makeModel("c")],
            unload: { id, force in
                #expect(!force)
                asked.mutate { $0.append(id) }
                return .unloaded
            })
        let failed = await app.unloadModelsForQuit()
        #expect(failed.isEmpty && asked.value.sorted() == ["a", "b"])
        app.disconnect()
    }

    @Test func modelsThatRefuseAreReportedByName() async throws {
        let (app, _) = try await attachedApp(
            models: [makeModel("a", state: .ready), makeModel("b", state: .ready), makeModel("c", state: .ready)],
            unload: { id, _ in
                if id != "a" { throw AdminError.conflict(message: "operation conflicts with the model state") }
                return .unloaded
            })
        #expect(await app.unloadModelsForQuit() == ["b", "c"])
        app.disconnect()
    }

    @Test func nothingIsUnloadedWhenThereIsNoPrompt() async throws {
        let asked = LockedBox<[String]>([])
        let (app, _) = try await attachedApp(
            models: [makeModel("a")],
            unload: { id, _ in
                asked.mutate { $0.append(id) }
                return .unloaded
            })
        #expect(await app.unloadModelsForQuit().isEmpty && asked.value.isEmpty)
        app.disconnect()
    }

    @Test func shutdownAloneNeverTouchesAnAttachedServersModels() async throws {
        let asked = LockedBox<[String]>([])
        let (app, _) = try await attachedApp(
            models: [makeModel("a", state: .ready)],
            unload: { id, _ in
                asked.mutate { $0.append(id) }
                return .unloaded
            })
        await app.shutdown()
        #expect(asked.value.isEmpty)
    }
}

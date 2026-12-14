import Foundation
import Testing

@testable import SilicaKit

@MainActor
@Suite(.english, .serialized) struct ServerDownTests {
    private func app() -> AppModel {
        AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: StubClient()), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-down-\(UUID().uuidString.prefix(6)).sock")
    }

    @Test func aServerThatFailedToStartIsDownNotLoading() async {
        let model = app()
        await model.startServer()
        guard case .failed = model.server.state else { Issue.record("\(model.server.state)"); return }
        #expect(model.live.overview == nil && model.live.loadError == nil)
        #expect(model.serverDown)
    }

    @Test func aStoppedServerThatWasNeverReachedIsDown() {
        #expect(app().serverDown)
    }

    @Test func anAttachedServerWithoutDataYetIsStillLoading() async throws {
        let client = StubClient()
        client.onOverview = { try makeOverview() }
        client.onModels = { [] }
        client.onEvents = { AsyncThrowingStream { $0.yield(.opened) } }
        client.onTokens = { TokenList(tokens: []) }
        let model = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-down-\(UUID().uuidString.prefix(6)).sock")
        await model.connect()
        _ = await waitUntil { model.server.state == .attached }
        #expect(!model.serverDown)
        model.disconnect()
    }
}

@Suite(.english) struct RunningRequestsWordingTests {
    @Test func oneRequestIsSingular() {
        #expect(
            Loc.format("%lld requests are running. Stop the server and cancel them?", 1)
                == "1 request is running. Stop the server and cancel it?")
        #expect(
            Loc.format("%lld requests are running. Restart the server and cancel them?", 1)
                == "1 request is running. Restart the server and cancel it?")
        #expect(
            Loc.format("%lld requests are running. Quit and cancel them?", 1)
                == "1 request is running. Quit and cancel it?")
    }

    @Test func severalRequestsArePlural() {
        #expect(
            Loc.format("%lld requests are running. Stop the server and cancel them?", 3)
                == "3 requests are running. Stop the server and cancel them?")
    }
}

@Suite(.russian) struct RunningRequestsRussianTests {
    @Test func followsRussianPluralRules() {
        func stop(_ n: Int) -> String { Loc.format("%lld requests are running. Stop the server and cancel them?", n) }
        #expect(stop(1) == "Выполняется 1 запрос. Остановить сервер и отменить его?")
        #expect(stop(2) == "Выполняется 2 запроса. Остановить сервер и отменить их?")
        #expect(stop(5) == "Выполняется 5 запросов. Остановить сервер и отменить их?")
        #expect(stop(21) == "Выполняется 21 запрос. Остановить сервер и отменить его?")
    }
}

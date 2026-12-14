import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

struct RecordingFactory: AdminClientFactory {
    let client: StubClient
    let seen = Collector<ValidatedConnection>()

    func makeClient(for connection: ValidatedConnection) throws -> any AdminClient {
        Task { await seen.add(connection) }
        return client
    }
}

@Suite(.english) struct ConnectionSettingsTests {
    @Test func defaultsAreLocalSocketUnderApplicationSupport() throws {
        let connection = try ConnectionSettings().validated()
        guard case .local(let path) = connection else {
            Issue.record("expected local")
            return
        }
        #expect(path.hasSuffix("/Library/Application Support/silica/admin.sock"))
    }

    @Test func tildeIsExpanded() throws {
        let connection = try ConnectionSettings(socketPath: "~/x/admin.sock").validated()
        #expect(connection == .local(socketPath: NSHomeDirectory() + "/x/admin.sock"))
    }

    @Test func relativeOrOverlongSocketPathIsRejected() {
        #expect(throws: SettingsError.invalidSocketPath) {
            try ConnectionSettings(socketPath: "relative.sock").validated()
        }
        #expect(throws: SettingsError.invalidSocketPath) {
            try ConnectionSettings(socketPath: "/" + String(repeating: "a", count: 110)).validated()
        }
    }

    @Test func stateDirectoryIsTheFolderOfTheSocket() {
        #expect(ConnectionSettings(socketPath: "/var/s/admin.sock").stateDirectory == "/var/s")
        #expect(ConnectionSettings().stateDirectory.hasSuffix("/Library/Application Support/silica"))
    }

    @Test func savedSettingsHaveNoRemoteFields() throws {
        let data = try JSONEncoder().encode(ConnectionSettings(socketPath: "/a.sock"))
        let text = String(decoding: data, as: UTF8.self)
        #expect(text == #"{"socketPath":"\/a.sock"}"# || text == #"{"socketPath":"/a.sock"}"#)
    }
}

@MainActor
@Suite(.english) struct SettingsViewModelTests {
    func make(settings: ConnectionSettings = ConnectionSettings()) -> (
        SettingsViewModel, InMemorySettingsStore, RecordingFactory
    ) {
        let store = InMemorySettingsStore(settings)
        let factory = RecordingFactory(client: StubClient())
        return (SettingsViewModel(settingsStore: store, factory: factory), store, factory)
    }

    @Test func saveStoresAndReconnects() async {
        let (vm, store, _) = make()
        var applied = 0
        vm.onApply = { applied += 1 }
        vm.draft.socketPath = "/tmp/a.sock"
        await vm.save()
        #expect(store.load().socketPath == "/tmp/a.sock" && applied == 1 && vm.validationError == nil)
    }

    @Test func invalidPathIsNotSaved() async {
        let (vm, store, _) = make()
        var applied = 0
        vm.onApply = { applied += 1 }
        vm.draft.socketPath = "relative"
        await vm.save()
        #expect(vm.validationError == SettingsError.invalidSocketPath.errorDescription)
        #expect(store.load().socketPath.isEmpty && applied == 0)
    }

    @Test func testConnectionReportsTheVersion() async throws {
        let (vm, _, factory) = make(settings: ConnectionSettings(socketPath: "/tmp/a.sock"))
        let overview = try makeOverview()
        factory.client.onOverview = { overview }
        await vm.testConnection()
        #expect(vm.testResult == .success(Strings.settingsTestOK(version: overview.version)))
        #expect(!vm.testing)
    }

    @Test func testConnectionFailureIsShown() async {
        let (vm, _, factory) = make()
        factory.client.onOverview = { throw AdminError.transport(.connectFailed("no socket")) }
        await vm.testConnection()
        guard case .failure(let text)? = vm.testResult else { Issue.record("no failure"); return }
        #expect(text.contains("no socket"))
    }

    @Test func testConnectionWithInvalidDraft() async {
        let (vm, _, _) = make(settings: ConnectionSettings(socketPath: "nope"))
        await vm.testConnection()
        #expect(vm.testResult == .failure(SettingsError.invalidSocketPath.errorDescription ?? ""))
    }
}

@MainActor
@Suite(.english) struct AppModelTests {
    @Test func connectBuildsClientFromSavedSettingsAndLoads() async throws {
        let client = StubClient()
        let overview = try makeOverview()
        client.onOverview = { overview }
        client.onModels = { [makeModel("a")] }
        client.onEvents = { AsyncThrowingStream { $0.yield(.opened) } }
        client.onTokens = { TokenList(tokens: [TokenInfo(id: "t1", label: "laptop")]) }
        let factory = RecordingFactory(client: client)
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(), factory: factory,
            dependencies: testDependencies())
        await app.connect()
        #expect(app.live.overview == overview)
        #expect(app.models.models.map(\.id) == ["a"])
        #expect(await waitUntil { app.live.connection == .live })
        #expect(app.menuSummary.loadedModels.isEmpty)
        #expect(app.menuSummary.isConnected)
        #expect(app.tokens.labels == ["laptop"])
        app.disconnect()
    }

    @Test func invalidSettingsSurfaceAsLoadError() async {
        let store = InMemorySettingsStore(ConnectionSettings(socketPath: "relative"))
        let app = AppModel(
            settingsStore: store, secrets: InMemorySecretStore(), factory: RecordingFactory(client: StubClient()),
            dependencies: testDependencies())
        await app.connect()
        #expect(app.live.loadError == SettingsError.invalidSocketPath.errorDescription)
        #expect(app.live.overview == nil)
    }

    @Test func socketOverrideWinsOverSavedPath() async {
        let factory = RecordingFactory(client: StubClient())
        let store = InMemorySettingsStore(ConnectionSettings(socketPath: "/tmp/saved.sock"))
        let app = AppModel(
            settingsStore: store, secrets: InMemorySecretStore(), factory: factory, dependencies: testDependencies(),
            socketOverride: "/tmp/x.sock")
        await app.connect()
        try? await Task.sleep(for: .milliseconds(20))
        #expect(await factory.seen.values == [.local(socketPath: "/tmp/x.sock")])
        app.disconnect()
    }

    @Test func menuSummaryTitleShowsRateOnlyWhenBusy() throws {
        var summary = MenuSummary(
            overview: try makeOverview(tokensPerSecond: 64.6), models: [makeModel("a", state: .ready)], status: .live)
        #expect(summary.title == "64.6 tok/s")
        #expect(summary.loadedModels == ["a"])
        summary = MenuSummary(overview: try makeOverview(tokensPerSecond: 0), models: [], status: .live)
        #expect(summary.title.isEmpty)
        summary = MenuSummary(overview: nil, models: [], status: .connecting)
        #expect(!summary.isConnected && summary.title.isEmpty)
    }
}

@Suite(.english) struct FormatTests {
    @Test func bytes() {
        #expect(Fmt.bytes(nil) == "–")
        #expect(Fmt.bytes(512) == "512 B")
        #expect(Fmt.bytes(1536) == "1.50 KiB")
        #expect(Fmt.bytes(1_073_741_824) == "1.00 GiB")
        #expect(Fmt.bytes(8_068_792_320) == "7.51 GiB")
        #expect(Fmt.bytes(48_103_633_715) == "44.8 GiB")
        #expect(Fmt.bytes(-1) == "–")
    }

    @Test func durations() {
        #expect(Fmt.ms(3.14) == "3.1 ms")
        #expect(Fmt.ms(44) == "44 ms")
        #expect(Fmt.ms(1980) == "1.98 s")
        #expect(Fmt.duration(123_456) == "2 min 3 s")
        #expect(Fmt.duration(3_600_000) == "1 h")
        #expect(Fmt.duration(90_000_000) == "1 d 1 h")
        #expect(Fmt.duration(nil) == "–")
    }

    @Test func ratesPercentsAndRatios() {
        #expect(Fmt.rate(1180.4, unit: "tok/s") == "1,180 tok/s")
        #expect(Fmt.rate(3.2, unit: "req/s") == "3.20 req/s")
        #expect(Fmt.percent(0.5) == "50%")
        #expect(Fmt.percent(0.054) == "5.4%")
        #expect(Fmt.ratio(5, 10) == 0.5)
        #expect(Fmt.ratio(5, 0) == nil)
        #expect(Fmt.ratio(20, 10) == 1)
        #expect(Fmt.int(9812) == "9,812")
    }

    @Test func relativeTime() {
        let now = Date(timeIntervalSince1970: 10_000)
        #expect(Fmt.relative(now.addingTimeInterval(-2), now: now) == "just now")
        #expect(Fmt.relative(now.addingTimeInterval(-30), now: now) == "30 s ago")
        #expect(Fmt.relative(now.addingTimeInterval(-300), now: now) == "5 min ago")
        #expect(Fmt.relative(now.addingTimeInterval(-7300), now: now) == "2 h ago")
        #expect(Fmt.relative(now.addingTimeInterval(-200_000), now: now) == "2 d ago")
        #expect(Fmt.relative(nil, now: now) == "–")
    }

    @Test func pressureThresholds() {
        #expect(Pressure.tone(used: 79, limit: 100) == .ok)
        #expect(Pressure.tone(used: 80, limit: 100) == .warn)
        #expect(Pressure.tone(used: 100, limit: 100) == .danger)
        #expect(Pressure.tone(used: 5, limit: 0) == .neutral)
    }
}

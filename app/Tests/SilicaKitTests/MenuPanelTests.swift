import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

@MainActor
final class PanelWorld {
    var server: ServerState = .running(pid: 42)
    var overview: Overview?
    var history: [HistoryPoint] = []
    var models: [Model] = []
    var local: [String] = []
    var routing = false
    var tokens: Int?
    var records: [RequestRecord] = []
    var fetches = 0
    var actions: [String] = []
    var startModel: String?
    var fetchFails = false
    let now = Date(timeIntervalSince1970: 1_800_000_000)

    func environment() -> MenuPanelEnvironment {
        MenuPanelEnvironment(
            serverState: { self.server }, connection: { .live }, overview: { self.overview },
            history: { self.history }, models: { self.models }, localModelIDs: { self.local },
            prepareLocalModels: { self.actions.append("scan") },
            routingEnabled: { self.routing }, modelFailure: { _ in nil }, lastError: { nil },
            managesServer: { true }, networkTokens: { self.tokens },
            fetchRequests: {
                self.fetches += 1
                if self.fetchFails { throw AdminError.transport(.timeout) }
                return self.records
            },
            startServer: { id in self.actions.append("start \(id ?? "-")") },
            stopServer: { self.actions.append("stop") }, restartServer: { self.actions.append("restart") },
            activate: { self.actions.append("activate \($0)") }, setRouting: { self.actions.append("routing \($0)") },
            openMain: { self.actions.append("main") }, openServerLog: { self.actions.append("log") },
            quit: { self.actions.append("quit") }, startModel: { self.startModel },
            setStartModel: { self.startModel = $0 })
    }

    func panel(sleeper: InstantSleeper = InstantSleeper()) -> MenuPanelViewModel {
        MenuPanelViewModel(environment: environment(), sleep: sleeper.sleep, now: { self.now })
    }

    func record(_ json: String) throws -> RequestRecord { try decode(RequestRecord.self, json) }
}

@MainActor
@Suite(.english) struct MenuPanelStateTests {
    @Test func everyServerStateMapsToHeaderAndIcon() throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        let p = w.panel()
        let table: [(ServerState, PanelState, StatusIcon, String)] = [
            (.stopped, .stopped, .stopped, "Stopped"),
            (.starting, .starting, .stopped, "Starting"),
            (.running(pid: 1), .running, .idle, "Server running"),
            (.attached, .running, .idle, "Server running"),
            (.stopping, .stopping, .stopped, "Stopping"),
            (.failed("boom"), .error, .error, "Error"),
        ]
        for (server, state, icon, title) in table {
            w.server = server
            #expect(p.state == state && p.icon == icon && p.state.title == title)
        }
    }

    @Test func loadingModelAndGeneratingChangeHeaderAndIcon() throws {
        let w = PanelWorld()
        w.overview = try makeOverview(running: 2, tokensPerSecond: 40)
        w.models = [makeModel("a", state: .loading)]
        let p = w.panel()
        #expect(p.state == .loadingModel && p.state.title == "Loading a model")
        w.models = [makeModel("a", state: .ready)]
        #expect(p.state == .running && p.icon == .generating)
    }

    @Test func iconShapesAreDistinct() {
        let names = [StatusIcon.stopped, .idle, .generating, .error].map(\.symbolName)
        #expect(Set(names).count == 4)
    }

    @Test func startControlWhileStoppedUsesTheChosenModel() async {
        let w = PanelWorld()
        w.server = .stopped
        w.local = ["b", "a"]
        let p = w.panel()
        #expect(p.canStart && p.modelChoices.map(\.id) == ["a", "b"] && p.selectedModelID == "a")
        p.choose("b")
        #expect(w.startModel == "b" && p.pending == nil)
        await p.start()
        #expect(w.actions == ["start b"])
    }

    @Test func aDeletedStartModelIsNotKeptSelected() {
        let w = PanelWorld()
        w.server = .stopped
        w.local = ["a", "b"]
        w.startModel = "gone"
        #expect(w.panel().selectedModelID == "a")
    }

    @Test func rateTextFollowsTheServer() throws {
        let w = PanelWorld()
        w.overview = try makeOverview(running: 1, tokensPerSecond: 42.4)
        let p = w.panel()
        #expect(p.iconRateText == Fmt.compactRate(42.4))
        w.overview = try makeOverview(running: 0, tokensPerSecond: 0.1)
        #expect(p.iconRateText == nil)
        w.server = .stopped
        w.overview = try makeOverview(tokensPerSecond: 40)
        #expect(p.iconRateText == nil)
    }
}

@MainActor
@Suite(.english) struct MenuPanelFlowTests {
    @Test func stopWithRunningRequestsAsksFirst() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview(running: 3)
        let p = w.panel()
        p.requestStop()
        #expect(p.pending == .stop(running: 3) && w.actions.isEmpty)
        p.cancelPending()
        #expect(p.pending == nil && w.actions.isEmpty)
        p.requestStop()
        await p.confirmPending()
        #expect(w.actions == ["stop"])
    }

    @Test func stopWhenIdleDoesNotAsk() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview(running: 0)
        let p = w.panel()
        p.requestStop()
        #expect(p.pending == nil)
        #expect(await waitUntil { w.actions == ["stop"] })
    }

    @Test func quitAsksOnlyWhenRequestsRunAndWeOwnTheServer() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview(running: 1)
        let p = w.panel()
        p.requestQuit()
        #expect(p.pending == .quit(running: 1) && w.actions.isEmpty)
        await p.confirmPending()
        #expect(w.actions == ["quit"])
        w.actions = []
        w.server = .attached
        p.requestQuit()
        #expect(p.pending == nil && w.actions == ["quit"])
    }

    @Test func switchingModelNeedsConfirmation() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        w.models = [makeModel("a", state: .ready), makeModel("b", state: .unloaded)]
        let p = w.panel()
        p.choose("a")
        #expect(p.pending == nil)
        p.choose("b")
        #expect(p.pending == .activate(modelID: "b") && w.actions.isEmpty)
        await p.confirmPending()
        #expect(w.actions == ["activate b"] && p.pending == nil)
    }

    @Test func closingThePanelDropsAPendingQuestion() throws {
        let w = PanelWorld()
        w.overview = try makeOverview(running: 1)
        let p = w.panel()
        p.requestStop()
        p.open()
        p.close()
        #expect(p.pending == nil)
    }

    @Test func routingToggleIsForwarded() async {
        let w = PanelWorld()
        let p = w.panel()
        await p.setRouting(true)
        #expect(w.actions == ["routing true"])
    }
}

@MainActor
@Suite(.english) struct MenuPanelPollingTests {
    @Test func pollsOnlyWhileOpen() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        let gate = PollGate()
        let p = MenuPanelViewModel(
            environment: w.environment(), sleep: { _ in try await gate.wait() }, now: { w.now })
        #expect(!p.isPolling && w.fetches == 0)
        p.open()
        #expect(await waitUntil { w.fetches == 1 })
        gate.release()
        #expect(await waitUntil { w.fetches == 2 })
        p.close()
        #expect(!p.isPolling)
        let before = w.fetches
        gate.release()
        try await Task.sleep(for: .milliseconds(50))
        #expect(w.fetches == before)
    }

    @Test func openingTwiceKeepsOnePoller() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        let gate = PollGate()
        let p = MenuPanelViewModel(environment: w.environment(), sleep: { _ in try await gate.wait() })
        p.open()
        p.open()
        #expect(await waitUntil { w.fetches == 1 })
        try await Task.sleep(for: .milliseconds(30))
        #expect(w.fetches == 1)
        p.close()
    }

    @Test func noRequestsAreFetchedWhileTheServerIsDown() async {
        let w = PanelWorld()
        w.server = .stopped
        let p = w.panel()
        await p.poll()
        #expect(w.fetches == 0 && p.recent.isEmpty && w.actions == ["scan"])
    }

    @Test func aFailedPollKeepsTheLastNumbers() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        w.records = [try w.record(Self.request(ttft: 100, ageSeconds: 5, rule: "fast", now: w.now))]
        let p = w.panel()
        await p.poll()
        w.fetchFails = true
        await p.poll()
        #expect(p.recent.count == 1 && p.lastRuleName == "fast")
    }

    @Test func medianTTFTUsesTheLastMinuteOnly() async throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        w.records = [
            try w.record(Self.request(id: "1", ttft: 100, ageSeconds: 5, now: w.now)),
            try w.record(Self.request(id: "2", ttft: 300, ageSeconds: 20, now: w.now)),
            try w.record(Self.request(id: "3", ttft: 200, ageSeconds: 40, now: w.now)),
            try w.record(Self.request(id: "4", ttft: 9000, ageSeconds: 300, now: w.now)),
        ]
        let p = w.panel()
        await p.poll()
        #expect(p.medianTTFT == 200)
        w.records.removeAll { $0.id == "3" }
        await p.poll()
        #expect(p.medianTTFT == 200)
        w.records = []
        await p.poll()
        #expect(p.medianTTFT == nil && p.ttftText == Fmt.ms(nil))
    }

    static func request(id: String = "1", ttft: Double, ageSeconds: Double, rule: String? = nil, now: Date) -> String {
        let start = ISO8601DateFormatter().string(from: now.addingTimeInterval(-ageSeconds))
        let rule = rule.map { #","rule":"\#($0)""# } ?? ""
        return
            #"{"id":"\#(id)","model":"m","route":"/v1/chat/completions","stream":true,"state":"done","started_at":"\#(start)","ttft_ms":\#(ttft)\#(rule)}"#
    }
}

actor GateState {
    var waiters: [CheckedContinuation<Void, any Error>] = []
    func wait() async throws {
        try await withCheckedThrowingContinuation { waiters.append($0) }
    }
    func release() {
        let current = waiters
        waiters = []
        current.forEach { $0.resume() }
    }
}

final class PollGate: @unchecked Sendable {
    private let state = GateState()
    func wait() async throws { try await state.wait() }
    func release() { Task { await state.release() } }
}

@MainActor
@Suite(.english) struct MenuPanelNumbersTests {
    @Test func memoryGaugeToneOnlyNearTheLimit() throws {
        let w = PanelWorld()
        var overview = try makeOverview()
        overview.memory.limitBytes = 10 * Usage.bytesPerGiB
        overview.memory.engineFootprintBytes = 5 * Usage.bytesPerGiB
        w.overview = overview
        let p = w.panel()
        #expect(p.memoryGauge?.tone == .ok && p.memoryGauge?.text.hasSuffix("(50%)") == true)
        overview.memory.engineFootprintBytes = 9 * Usage.bytesPerGiB
        w.overview = overview
        #expect(p.memoryGauge?.tone == .warn)
        overview.memory.engineFootprintBytes = 11 * Usage.bytesPerGiB
        w.overview = overview
        #expect(p.memoryGauge?.tone == .danger)
    }

    @Test func swapGaugeWithAndWithoutLimit() throws {
        let w = PanelWorld()
        var overview = try makeOverview()
        overview.memory.engineSwappedBytes = 100 * 1024 * 1024
        overview.memory.swapLimitBytes = Usage.bytesPerGiB
        w.overview = overview
        let p = w.panel()
        #expect(p.swapGauge?.text.contains("of limit") == true)
        overview.memory.swapLimitBytes = 0
        w.overview = overview
        #expect(p.swapGauge?.text.contains("no limit") == true && p.swapGauge?.tone == .neutral)
        overview.memory.engineSwappedBytes = nil
        w.overview = overview
        #expect(p.swapGauge == nil)
    }

    @Test func networkModeText() {
        let w = PanelWorld()
        let p = w.panel()
        #expect(p.networkText == "This Mac only")
        w.tokens = 3
        #expect(p.networkText == "On the network · tokens: 3")
    }

    @Test func sparklineKeepsTwoMinutes() {
        let w = PanelWorld()
        w.history = [
            HistoryPoint(
                time: w.now.addingTimeInterval(-300), running: 0, waiting: 0, tokensPerSecond: 1, requestsPerSecond: 0),
            HistoryPoint(
                time: w.now.addingTimeInterval(-60), running: 0, waiting: 0, tokensPerSecond: 2, requestsPerSecond: 0),
            HistoryPoint(time: w.now, running: 0, waiting: 0, tokensPerSecond: 3, requestsPerSecond: 0),
        ]
        #expect(w.panel().sparkline == [2, 3])
    }

    @Test func bigRateReadout() {
        #expect(Fmt.compactRate(0) == "0" && Fmt.compactRate(nil) == Strings.none)
        #expect(Fmt.compactRate(4.26) == "4.3" && Fmt.compactRate(135.3) == "135")
    }

    @Test func totalsLine() throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        let text = try #require(w.panel().totalsText)
        #expect(text.contains(Fmt.int(9812)) && text.contains(Fmt.int(412004)))
    }
}

@MainActor
@Suite(.russian) struct MenuPanelRussianTests {
    @Test func headerAndNumbersAreRussian() throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        let p = w.panel()
        #expect(p.state.title == "Работает")
        #expect(StatusIcon.error.accessibilityLabel == "silica: ошибка")
        #expect(p.networkText == "Только этот Mac")
        w.tokens = 2
        #expect(p.networkText == "По сети · токенов: 2")
        #expect(PanelState.loadingModel.title == "Загружается модель")
        #expect(Fmt.compactRate(4.26) == "4,3" && Fmt.compactRate(0) == "0")
        #expect(p.totalsText?.hasPrefix("С запуска") == true)
    }
}

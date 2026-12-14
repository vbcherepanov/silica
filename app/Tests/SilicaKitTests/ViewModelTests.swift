import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

@MainActor
@Suite(.english) struct ModelsViewModelTests {
    func make(_ configure: (StubClient) -> Void = { _ in }) -> (ModelsViewModel, StubClient) {
        let client = StubClient()
        configure(client)
        return (ModelsViewModel(client: client), client)
    }

    @Test func snapshotMarksLoadedAndModelReplacesInPlace() {
        let (vm, _) = make()
        #expect(!vm.loaded)
        vm.applySnapshot([makeModel("a"), makeModel("b")])
        #expect(vm.loaded && vm.models.count == 2)
        vm.applyModel(makeModel("a", state: .ready))
        #expect(vm.models.map(\.state) == [.ready, .unloaded])
        vm.applyModel(makeModel("c"))
        #expect(vm.models.map(\.id) == ["a", "b", "c"])
    }

    @Test func onlyOneModelIsDefault() {
        let (vm, _) = make()
        vm.applySnapshot([makeModel("a", isDefault: true), makeModel("b")])
        vm.applyModel(makeModel("b", isDefault: true))
        #expect(vm.models.filter(\.isDefault).map(\.id) == ["b"])
    }

    @Test func loadPatchesStateFromTheResponse() async {
        let (vm, client) = make { $0.onLoad = { _ in .loading } }
        vm.applySnapshot([makeModel("a")])
        await vm.load("a")
        #expect(vm.models[0].state == .loading)
        #expect(vm.pending["a"] == nil)
        #expect(vm.failures["a"] == nil)
        #expect(vm.announcement == "Load requested for a.")
        #expect(client.calls == ["load a"])
    }

    @Test func loadingClearsOldErrorText() async {
        let (vm, _) = make { $0.onLoad = { _ in .loading } }
        var failed = makeModel("a", state: .failed)
        failed.error = "killed"
        vm.applySnapshot([failed])
        await vm.load("a")
        #expect(vm.models[0].error == nil)
    }

    @Test func failedActionRecordsFailureWithCodeAndAnnounces() async {
        let (vm, _) = make { $0.onLoad = { _ in throw AdminError.insufficientMemory(message: "needs 9 GB") } }
        vm.applySnapshot([makeModel("a")])
        await vm.load("a")
        let shown = ServerReason.describe("needs 9 GB").text
        #expect(shown.hasSuffix("\nneeds 9 GB"))
        #expect(vm.failures["a"] == ActionFailure(action: .load, message: shown, code: "insufficient_memory"))
        #expect(vm.announcement == "Load failed for a: \(shown)")
        #expect(vm.pending["a"] == nil)
        #expect(vm.models[0].state == .unloaded)
        vm.dismissFailure("a")
        #expect(vm.failures["a"] == nil)
    }

    @Test func transportFailureIsReportedWithNetworkCode() async {
        let (vm, _) = make { $0.onLoad = { _ in throw AdminError.transport(.timeout) } }
        vm.applySnapshot([makeModel("a")])
        await vm.load("a")
        #expect(vm.failures["a"]?.code == "timeout")
        #expect(vm.failures["a"]?.message == "The gateway did not answer in time")
    }

    @Test func secondActionOnTheSameModelWhilePendingIsIgnored() async {
        let gate = Gate()
        let (vm, client) = make {
            $0.onLoad = { _ in
                await gate.wait(); return .loading
            }
        }
        vm.applySnapshot([makeModel("a")])
        let first = Task { await vm.load("a") }
        #expect(await waitUntil { vm.pending["a"] == .load })
        await vm.load("a")
        gate.open()
        await first.value
        #expect(client.calls == ["load a"])
    }

    @Test func unloadNeverRunsWithoutConfirmation() async {
        let (vm, client) = make { $0.onUnload = { _, _ in .draining } }
        vm.applySnapshot([makeModel("a", state: .ready, inflight: 4)])
        vm.requestUnload("a")
        #expect(vm.confirmation == .unload(modelID: "a", inflight: 4))
        #expect(client.calls.isEmpty)
        vm.cancelConfirmation()
        await vm.confirmPending()
        #expect(client.calls.isEmpty && vm.confirmation == nil)
    }

    @Test func confirmedUnloadPassesForceAndPatchesState() async {
        let (vm, client) = make { $0.onUnload = { _, _ in .draining } }
        vm.applySnapshot([makeModel("a", state: .ready)])
        vm.requestUnload("a")
        await vm.confirmPending(force: true)
        #expect(client.calls == ["unload a force=true"])
        #expect(vm.models[0].state == .draining)
        #expect(vm.confirmation == nil)
    }

    @Test func unloadAnsweredWithUnloadedKeepsStateFromTheStream() async {
        let (vm, _) = make { $0.onUnload = { _, _ in .unloaded } }
        vm.applySnapshot([makeModel("a", state: .ready)])
        vm.requestUnload("a")
        await vm.confirmPending()
        #expect(vm.models[0].state == .ready)
    }

    @Test func activateNeedsConfirmationToo() async {
        let (vm, client) = make { $0.onActivate = { _ in .loading } }
        vm.applySnapshot([makeModel("a"), makeModel("b", state: .ready, isDefault: true)])
        vm.requestActivate("a")
        #expect(client.calls.isEmpty)
        await vm.confirmPending()
        #expect(client.calls == ["activate a"])
        #expect(vm.models[0].state == .loading)
    }

    @Test func pinTogglesAndAppliesReturnedModel() async {
        let (vm, client) = make { $0.onPin = { id, pinned in makeModel(id, pinned: pinned) } }
        vm.applySnapshot([makeModel("a")])
        await vm.togglePin(vm.models[0])
        #expect(vm.models[0].pinned)
        await vm.togglePin(vm.models[0])
        #expect(!vm.models[0].pinned)
        #expect(client.calls == ["pin a true", "pin a false"])
    }

    @Test func makeDefaultMovesTheDefaultFlag() async {
        let (vm, _) = make { $0.onDefault = { id in makeModel(id, isDefault: true) } }
        vm.applySnapshot([makeModel("a", isDefault: true), makeModel("b")])
        await vm.makeDefault("b")
        #expect(vm.models.map(\.isDefault) == [false, true])
    }

    @Test func rescanSuccessAndFailure() async {
        let (vm, client) = make { $0.onRescan = { RescanResult(added: ["x"], removed: []) } }
        await vm.rescanFolder()
        #expect(vm.rescan.result == RescanResult(added: ["x"], removed: []))
        #expect(vm.rescan.error == nil && !vm.rescan.pending)
        #expect(vm.announcement == "Rescan finished: added 1, removed 0.")
        client.onRescan = { throw AdminError.transport(.connectionClosed) }
        await vm.rescanFolder()
        #expect(vm.rescan.result == nil)
        #expect(vm.rescan.error == "The connection was closed before the response was complete")
        vm.dismissRescan()
        #expect(vm.rescan == RescanState())
    }

    @Test func filtersAndSorting() {
        let (vm, _) = make()
        var a = makeModel("alpha", state: .unloaded)
        a.aliases = ["gpt-mini"]
        var b = makeModel("beta", state: .failed)
        b.lastUsedAt = Date(timeIntervalSince1970: 100)
        var c = makeModel("gamma", state: .ready)
        c.lastUsedAt = Date(timeIntervalSince1970: 200)
        vm.applySnapshot([a, b, c])
        #expect(vm.visible.map(\.id) == ["beta", "gamma", "alpha"])
        vm.sort = .name
        #expect(vm.visible.map(\.id) == ["alpha", "beta", "gamma"])
        vm.sort = .lastUsed
        #expect(vm.visible.map(\.id) == ["gamma", "beta", "alpha"])
        vm.searchText = "GPT"
        #expect(vm.visible.map(\.id) == ["alpha"])
        vm.searchText = "/models/gam"
        #expect(vm.visible.map(\.id) == ["gamma"])
        vm.searchText = ""
        vm.stateFilter = .failed
        #expect(vm.visible.map(\.id) == ["beta"])
        vm.clearFilters()
        #expect(vm.visible.count == 3)
    }

    @Test func availabilityRulesFollowThePanel() {
        let ready = makeModel("a", state: .ready, isDefault: true)
        let other = makeModel("b", state: .ready)
        let all = [ready, other]
        let rules = ModelRules.availableActions(for: ready, among: all)
        #expect(!rules.load && rules.unload && rules.pin && !rules.makeDefault && rules.activate)
        #expect(!ModelRules.availableActions(for: ready, among: [ready]).activate)
        #expect(ModelRules.availableActions(for: makeModel("c", state: .failed), among: all).load)
        #expect(!ModelRules.availableActions(for: makeModel("d", state: .draining), among: all).activate)
    }

    @Test func resetForgetsEverything() {
        let (vm, _) = make()
        vm.applySnapshot([makeModel("a")])
        vm.requestUnload("a")
        vm.reset()
        #expect(vm.models.isEmpty && !vm.loaded && vm.confirmation == nil)
    }
}

/// One-shot latch for tests that need to hold a call open.
final class Gate: @unchecked Sendable {
    private let lock = NSLock()
    private var isOpen = false

    func open() { lock.withLock { isOpen = true } }

    func wait() async {
        while !lock.withLock({ isOpen }) { try? await Task.sleep(for: .milliseconds(2)) }
    }
}

@MainActor
@Suite(.english) struct LiveViewModelTests {
    func make(_ configure: (StubClient) -> Void) -> (LiveViewModel, ModelsViewModel, StubClient) {
        let client = StubClient()
        configure(client)
        let models = ModelsViewModel(client: client)
        let live = LiveViewModel(client: client, models: models, sleep: InstantSleeper().sleep)
        return (live, models, client)
    }

    @Test func startLoadsOverviewAndModelsThenConnectsTheStream() async throws {
        let overview = try makeOverview(running: 3, tokensPerSecond: 50)
        let (live, models, client) = make {
            $0.onOverview = { overview }
            $0.onModels = { [makeModel("a")] }
            $0.onEvents = { AsyncThrowingStream { $0.yield(.opened) } }
        }
        await live.start()
        #expect(live.overview == overview)
        #expect(models.loaded && models.models.count == 1)
        #expect(live.loadError == nil && !live.unauthorized)
        #expect(await waitUntil { live.connection == .live })
        #expect(client.calls.contains("events"))
        live.stop()
        #expect(live.connection == .idle)
    }

    @Test func streamSnapshotsUpdateOverviewModelsAndHistory() async throws {
        let first = try makeOverview(running: 1, tokensPerSecond: 10)
        let second = try makeOverview(running: 2, tokensPerSecond: 20)
        let (live, models, _) = make {
            $0.onOverview = { first }
            $0.onModels = { [makeModel("a")] }
            $0.onEvents = {
                AsyncThrowingStream {
                    $0.yield(.opened)
                    $0.yield(
                        .snapshot(Snapshot(overview: second, models: [makeModel("a", state: .ready), makeModel("b")])))
                    $0.yield(.model(makeModel("b", state: .loading)))
                }
            }
        }
        await live.start()
        #expect(await waitUntil { models.models.count == 2 && models.models[1].state == .loading })
        #expect(live.overview == second)
        #expect(live.history.map(\.tokensPerSecond).suffix(2) == [10, 20])
        live.stop()
    }

    @Test func historyKeepsTwoMinutes() throws {
        let client = StubClient()
        let clock = ClockBox(Date(timeIntervalSince1970: 1000))
        let live = LiveViewModel(client: client, models: ModelsViewModel(client: client), now: { clock.now })
        for _ in 0..<5 {
            live.applyOverview(try makeOverview())
            clock.advance(40)
        }
        // Points at t=1000...1160; cut-off for the last one (t=1160) is 1040.
        #expect(live.history.count == 4)
        #expect(live.history.first?.time == Date(timeIntervalSince1970: 1040))
    }

    @Test func initialLoadFailureIsShownAndNoStreamStarts() async {
        let (live, _, client) = make { $0.onOverview = { throw AdminError.transport(.connectFailed("No such file")) } }
        client.onModels = { [] }
        await live.start()
        #expect(live.loadError == "Could not connect: No such file")
        #expect(live.overview == nil)
        #expect(!client.calls.contains("events"))
        #expect(!live.unauthorized)
    }

    @Test func rejectedKeyFlagsUnauthorizedAndSkipsTheStream() async {
        let (live, _, client) = make {
            $0.onOverview = { throw AdminError.unauthorized(message: "invalid admin key") }
            $0.onModels = { throw AdminError.unauthorized(message: "invalid admin key") }
        }
        await live.start()
        #expect(live.unauthorized)
        #expect(live.loadError == nil)
        #expect(live.lastError == "invalid admin key")
        #expect(!client.calls.contains("events"))
    }

    @Test func retryAfterFailureWorks() async throws {
        let overview = try makeOverview()
        let state = Collector<Int>()
        let (live, _, client) = make { _ in }
        client.onOverview = {
            await state.add(1)
            if await state.values.count == 1 { throw AdminError.transport(.timeout) }
            return overview
        }
        client.onModels = { [] }
        client.onEvents = { AsyncThrowingStream { $0.yield(.opened) } }
        await live.start()
        #expect(live.loadError != nil)
        await live.restart()
        #expect(live.loadError == nil && live.overview == overview)
        live.stop()
    }
}

final class ClockBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Date

    init(_ value: Date) { self.value = value }

    var now: Date { lock.withLock { value } }
    func advance(_ seconds: TimeInterval) { lock.withLock { value = value.addingTimeInterval(seconds) } }
}

@MainActor
@Suite(.english) struct RequestsViewModelTests {
    let records = try! decode(RequestsResponse.self, Fixtures.requests).requests

    @Test func inFlightFirstThenFilters() async {
        let client = StubClient()
        let records = records
        client.onRequests = { [records[2], records[1], records[0]] }
        let vm = RequestsViewModel(client: client)
        await vm.refresh()
        #expect(vm.loaded && vm.error == nil && vm.updatedAt != nil)
        #expect(vm.filtered.map(\.id) == ["chatcmpl-1", "chatcmpl-3", "cmpl-2"])
        #expect(vm.modelNames == ["llama-8b", "qwen3-1.7b"])
        vm.modelFilter = "qwen3-1.7b"
        #expect(vm.filtered.map(\.id) == ["chatcmpl-1", "cmpl-2"])
        vm.stateFilter = .error
        #expect(vm.filtered.map(\.id) == ["cmpl-2"])
    }

    @Test func failedRefreshKeepsLastData() async {
        let client = StubClient()
        let records = records
        client.onRequests = { records }
        let vm = RequestsViewModel(client: client)
        await vm.refresh()
        client.onRequests = { throw AdminError.transport(.timeout) }
        await vm.refresh()
        #expect(vm.items.count == 3)
        #expect(vm.error == "The gateway did not answer in time")
        client.onRequests = { records }
        await vm.refresh()
        #expect(vm.error == nil)
    }

    @Test func firstFailureLeavesNotLoaded() async {
        let client = StubClient()
        client.onRequests = { throw AdminError.transport(.timeout) }
        let vm = RequestsViewModel(client: client)
        await vm.refresh()
        #expect(!vm.loaded && vm.error != nil)
    }

    @Test func pausingStopsThePollingLoop() async {
        let client = StubClient()
        client.onRequests = { [] }
        let sleeper = InstantSleeper()
        let vm = RequestsViewModel(client: client, sleep: sleeper.sleep)
        vm.start()
        #expect(await waitUntil { client.calls.count >= 3 })
        vm.setPaused(true)
        try? await Task.sleep(for: .milliseconds(30))
        let frozen = client.calls.count
        try? await Task.sleep(for: .milliseconds(30))
        #expect(client.calls.count == frozen)
        #expect(vm.paused)
        vm.start()
        #expect(client.calls.count == frozen)
        vm.setPaused(false)
        #expect(await waitUntil { client.calls.count > frozen })
        vm.stop()
    }
}

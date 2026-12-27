import Foundation
import Testing

@testable import SilicaKit

/// Hub whose every call is a closure the test sets; unstubbed calls fail loudly.
final class FakeHub: HubClient, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []
    private var queries: [HubSearchQuery] = []
    private var requests: [DownloadRequest] = []
    private var tokens: [String] = []

    var onStatus: @Sendable () async throws -> HubStatus = { throw HubError.badRequest(message: "status unstubbed") }
    var onSearch: @Sendable (HubSearchQuery) async throws -> HubSearchPage = { _ in
        throw HubError.badRequest(message: "search unstubbed")
    }
    var onDetail: @Sendable (String) async throws -> HubModelDetail = { _ in
        throw HubError.badRequest(message: "detail unstubbed")
    }
    var onFeatured: @Sendable () async throws -> HubFeatured = {
        throw HubError.badRequest(message: "featured unstubbed")
    }
    var onDownloads: @Sendable () async throws -> [Download] = {
        throw HubError.badRequest(message: "downloads unstubbed")
    }
    var onStart: @Sendable (DownloadRequest) async throws -> Download = { _ in
        throw HubError.badRequest(message: "start unstubbed")
    }
    var onAction: @Sendable (String, String) async throws -> Download = { _, _ in
        throw HubError.badRequest(message: "action unstubbed")
    }
    var onRemove: @Sendable (String) async throws -> Void = { _ in
        throw HubError.badRequest(message: "remove unstubbed")
    }
    var onClear: @Sendable () async throws -> Int = { throw HubError.badRequest(message: "clear unstubbed") }
    var onTokenStatus: @Sendable () async throws -> HubTokenStatus = {
        throw HubError.badRequest(message: "token unstubbed")
    }
    var onSetToken: @Sendable (Secret) async throws -> HubTokenStatus = { _ in
        throw HubError.badRequest(message: "setToken unstubbed")
    }
    var onDeleteToken: @Sendable () async throws -> HubTokenStatus = {
        throw HubError.badRequest(message: "deleteToken unstubbed")
    }

    var calls: [String] { lock.withLock { log } }
    var searched: [HubSearchQuery] { lock.withLock { queries } }
    var started: [DownloadRequest] { lock.withLock { requests } }
    var sentTokens: [String] { lock.withLock { tokens } }
    private func record(_ call: String) { lock.withLock { log.append(call) } }

    func status() async throws -> HubStatus {
        record("status")
        return try await onStatus()
    }

    func search(_ query: HubSearchQuery) async throws -> HubSearchPage {
        record("search")
        lock.withLock { queries.append(query) }
        return try await onSearch(query)
    }

    func detail(repo: String, revision: String?) async throws -> HubModelDetail {
        record("detail \(repo)")
        return try await onDetail(repo)
    }

    func featured() async throws -> HubFeatured {
        record("featured")
        return try await onFeatured()
    }

    func downloads() async throws -> [Download] {
        record("downloads")
        return try await onDownloads()
    }

    func download(id: String) async throws -> Download { try await onAction(id, "get") }

    func startDownload(_ request: DownloadRequest) async throws -> Download {
        record("start \(request.repo)")
        lock.withLock { requests.append(request) }
        return try await onStart(request)
    }

    func pause(id: String) async throws -> Download { try await action(id, "pause") }
    func resume(id: String) async throws -> Download { try await action(id, "resume") }
    func cancel(id: String) async throws -> Download { try await action(id, "cancel") }

    private func action(_ id: String, _ name: String) async throws -> Download {
        record("\(name) \(id)")
        return try await onAction(id, name)
    }

    func remove(id: String) async throws {
        record("remove \(id)")
        try await onRemove(id)
    }

    func clearFinished() async throws -> Int {
        record("clear")
        return try await onClear()
    }

    func tokenStatus() async throws -> HubTokenStatus {
        record("tokenStatus")
        return try await onTokenStatus()
    }

    func setToken(_ token: Secret) async throws -> HubTokenStatus {
        record("setToken")
        lock.withLock { tokens.append(token.reveal()) }
        return try await onSetToken(token)
    }

    func deleteToken() async throws -> HubTokenStatus {
        record("deleteToken")
        return try await onDeleteToken()
    }
}

struct FixedDisk: DiskSpace {
    var free: Int?
    func freeBytes(at path: String) -> Int? { free }
}

/// Lets a test hold one call until it decides to release it.
actor Latch {
    private var released = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        if released { return }
        await withCheckedContinuation { waiters.append($0) }
    }

    func release() {
        released = true
        waiters.forEach { $0.resume() }
        waiters = []
    }
}

let hubMemory = MemoryInfo(limitBytes: 25_769_803_776, reservedBytes: 0, engineActiveBytes: 0)

@MainActor
func makeCatalog(
    _ hub: FakeHub, memory: MemoryInfo? = hubMemory, disk: Int? = 500 << 30, sleeper: InstantSleeper = InstantSleeper(),
    reserved: Int = 0
) -> CatalogViewModel {
    CatalogViewModel(
        hub: { hub }, memory: { memory }, reservedBytes: { reserved }, disk: FixedDisk(free: disk),
        sleep: sleeper.sleep)
}

func readyHub(
    results: [HubModel] = [hubModel("a/one"), hubModel("a/two")], status: String = HubFixtures.status
) throws -> FakeHub {
    let hub = FakeHub()
    let parsed = try decode(HubStatus.self, status)
    hub.onStatus = { parsed }
    hub.onSearch = { _ in HubSearchPage(results: results) }
    hub.onFeatured = { HubFeatured(models: []) }
    return hub
}

@MainActor @Suite(.english) struct CatalogLoadingTests {
    @Test func loadReadsStatusShelfAndFirstPage() async throws {
        let hub = try readyHub()
        hub.onFeatured = { try decode(HubFeatured.self, HubFixtures.featured) }
        let catalog = makeCatalog(hub)
        await catalog.load()
        #expect(catalog.availability == .ready && catalog.downloadsEnabled && !catalog.tokenConfigured)
        #expect(catalog.results.map(\.id) == ["a/one", "a/two"] && catalog.searchPhase == .loaded)
        #expect(catalog.featured?.models.count == 2 && catalog.featured?.offline == true)
        #expect(catalog.isBrowsing)
        #expect(Set(hub.calls) == ["status", "featured", "search"])
    }

    @Test func oldServerIsAStateNotACrash() async {
        let hub = FakeHub()
        hub.onStatus = { throw HubError.unsupported }
        let catalog = makeCatalog(hub)
        await catalog.load()
        #expect(catalog.availability == .unsupported)
        #expect(!hub.calls.contains("search"))
    }

    @Test func serverNotRunningIsReportedWithItsReason() async {
        let hub = FakeHub()
        hub.onStatus = { throw HubError.admin(.transport(.connectFailed("No such file"))) }
        let catalog = makeCatalog(hub)
        await catalog.load()
        #expect(catalog.availability == .unreachable("Could not connect: No such file"))
    }

    @Test func otherFailuresCanBeRetriedByReloading() async throws {
        let broken = FakeHub()
        broken.onStatus = { throw HubError.admin(.server(status: 500, code: "http", message: "boom")) }
        let catalog = makeCatalog(broken)
        await catalog.load()
        guard case .failed = catalog.availability else {
            Issue.record("expected failed, got \(catalog.availability)")
            return
        }
        let healthy = try readyHub()
        broken.onStatus = { try await healthy.status() }
        broken.onSearch = { try await healthy.search($0) }
        broken.onFeatured = { try await healthy.featured() }
        await catalog.reload()
        #expect(catalog.availability == .ready && catalog.results.count == 2)
    }

    @Test func singleModelServerHasNoDownloads() async throws {
        let hub = try readyHub(status: HubFixtures.statusNoDir)
        let catalog = makeCatalog(hub)
        await catalog.load()
        #expect(catalog.availability == .ready && !catalog.downloadsEnabled && catalog.tokenConfigured)
        #expect(!catalog.results.isEmpty)
    }

    @Test func offlineHubShowsAProblemWithTheRetry() async throws {
        let hub = try readyHub()
        hub.onSearch = { _ in throw HubError.hubUnavailable }
        hub.onFeatured = { throw HubError.rateLimited(retryAfter: 30) }
        let catalog = makeCatalog(hub)
        await catalog.load()
        guard case .failed(let problem) = catalog.searchPhase else {
            Issue.record("expected a failed search, got \(catalog.searchPhase)")
            return
        }
        #expect(problem.offline && problem.title == "Hugging Face is not reachable")
        #expect(problem.detail.contains("network"))
        #expect(catalog.featuredProblem?.title == "Too many requests")
        #expect(catalog.featuredProblem?.detail.contains("30 s") == true)
        hub.onSearch = { _ in HubSearchPage(results: [hubModel("a/back")]) }
        await catalog.runSearch()
        #expect(catalog.results.map(\.id) == ["a/back"] && catalog.searchPhase == .loaded)
    }

    @Test func resetForgetsEverythingAndLoadsAgain() async throws {
        let hub = try readyHub()
        let catalog = makeCatalog(hub)
        await catalog.load()
        catalog.reset()
        #expect(catalog.availability == .unknown && catalog.results.isEmpty && catalog.status == nil)
        await catalog.reload()
        #expect(catalog.availability == .ready && catalog.results.count == 2)
    }
}

@MainActor @Suite(.english) struct CatalogSearchTests {
    private func loaded(_ hub: FakeHub, sleeper: InstantSleeper = InstantSleeper()) async -> CatalogViewModel {
        let catalog = makeCatalog(hub, sleeper: sleeper)
        await catalog.load()
        return catalog
    }

    @Test func typingIsDebouncedIntoOneSearch() async throws {
        let hub = try readyHub()
        let sleeper = InstantSleeper()
        let catalog = await loaded(hub, sleeper: sleeper)
        let before = hub.searched.count
        for text in ["q", "qw", "qwe", "qwen"] { catalog.text = text }
        #expect(await waitUntil { hub.searched.count == before + 1 })
        try await Task.sleep(for: .milliseconds(50))
        #expect(hub.searched.count == before + 1)
        #expect(hub.searched.last?.text == "qwen")
        #expect(sleeper.delays.contains(CatalogViewModel.debounceSeconds))
        #expect(!catalog.isBrowsing)
    }

    @Test func filtersAndSortSearchAtOnce() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        let before = hub.searched.count
        catalog.kind = .vision
        #expect(await waitUntil { hub.searched.count == before + 1 })
        catalog.format = .gguf
        #expect(await waitUntil { hub.searched.count == before + 2 })
        catalog.sort = .likes
        #expect(await waitUntil { hub.searched.count == before + 3 })
        let last = try #require(hub.searched.last)
        #expect(last.kind == .vision && last.format == .gguf && last.sort == .likes && last.cursor == nil)
        #expect(!catalog.isBrowsing)
    }

    @Test func clearingFiltersSearchesOnceWithEmptyQuery() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        catalog.text = "x"
        catalog.kind = .chat
        #expect(await waitUntil { catalog.searchPhase == .loaded && hub.searched.last?.kind == .chat })
        let before = hub.searched.count
        catalog.clearFilters()
        #expect(await waitUntil { hub.searched.count == before + 1 })
        try await Task.sleep(for: .milliseconds(50))
        #expect(hub.searched.count == before + 1)
        #expect(hub.searched.last == HubSearchQuery() && catalog.isBrowsing && catalog.text.isEmpty)
    }

    @Test func anOlderAnswerNeverReplacesANewerOne() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        let slow = Latch()
        hub.onSearch = { query in
            if query.text == "slow" {
                await slow.wait()
                return HubSearchPage(results: [hubModel("old/answer")])
            }
            return HubSearchPage(results: [hubModel("new/answer")])
        }
        let first = Task {
            catalog.text = "slow"; await catalog.runSearch()
        }
        #expect(await waitUntil { hub.searched.contains { $0.text == "slow" } })
        catalog.text = "fast"
        await catalog.runSearch()
        await slow.release()
        await first.value
        #expect(catalog.results.map(\.id) == ["new/answer"])
    }

    @Test func pagingAppendsAndSkipsDuplicates() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        hub.onSearch = { query in
            query.cursor == nil
                ? HubSearchPage(results: [hubModel("a/1"), hubModel("a/2")], nextCursor: "c1")
                : HubSearchPage(results: [hubModel("a/2"), hubModel("a/3")], nextCursor: nil, sizesComplete: false)
        }
        await catalog.runSearch()
        #expect(catalog.hasMore && catalog.sizesComplete)
        await catalog.loadMore()
        #expect(catalog.results.map(\.id) == ["a/1", "a/2", "a/3"])
        #expect(!catalog.hasMore && !catalog.sizesComplete)
        #expect(hub.searched.last?.cursor == "c1")
        let count = hub.searched.count
        await catalog.loadMore()
        #expect(hub.searched.count == count)
    }

    @Test func rowsThatContradictTheFiltersAreHidden() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        hub.onSearch = { _ in
            HubSearchPage(
                results: [
                    hubModel("a/mlx", format: .mlx), hubModel("a/gguf", format: .gguf),
                    hubModel("a/embed", kind: .embedding, format: .mlx), hubModel("a/other", format: .unknown),
                ])
        }
        catalog.kind = .chat
        catalog.format = .mlx
        #expect(await waitUntil { catalog.results.map(\.id) == ["a/mlx", "a/other"] })
    }

    @Test func anEmptyPageWithACursorIsFollowedBriefly() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        let calls = LockedBox(0)
        hub.onSearch = { query in
            calls.value += 1
            switch query.cursor {
            case nil: return HubSearchPage(results: [], nextCursor: "c1")
            case "c1": return HubSearchPage(results: [], nextCursor: "c2")
            default: return HubSearchPage(results: [hubModel("a/late")], nextCursor: nil)
            }
        }
        await catalog.runSearch()
        #expect(catalog.results.map(\.id) == ["a/late"] && calls.value == 3 && !catalog.hasMore)
        hub.onSearch = { _ in
            calls.value += 1
            return HubSearchPage(results: [], nextCursor: "again")
        }
        calls.value = 0
        await catalog.runSearch()
        #expect(calls.value == CatalogViewModel.maxEmptyPages + 1)
        #expect(catalog.results.isEmpty && catalog.hasMore && catalog.searchPhase == .loaded)
    }

    @Test func aFailedPageKeepsTheResultsAndOffersARetry() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        hub.onSearch = { query in
            if query.cursor == nil { return HubSearchPage(results: [hubModel("a/1")], nextCursor: "c1") }
            throw HubError.rateLimited(retryAfter: 120)
        }
        await catalog.runSearch()
        await catalog.loadMore()
        #expect(catalog.results.map(\.id) == ["a/1"] && catalog.hasMore && !catalog.loadingMore)
        #expect(catalog.moreProblem?.detail.contains("2 min") == true)
        hub.onSearch = { _ in HubSearchPage(results: [hubModel("a/2")]) }
        await catalog.loadMore()
        #expect(catalog.results.map(\.id) == ["a/1", "a/2"] && catalog.moreProblem == nil)
    }

    @Test func installedFlagFollowsTheServerAndFinishedDownloads() async throws {
        let hub = try readyHub(results: [hubModel("a/one", installed: true), hubModel("a/two")])
        let catalog = await loaded(hub)
        let (one, two) = (catalog.results[0], catalog.results[1])
        #expect(catalog.isInstalled(one) && !catalog.isInstalled(two))
        catalog.markInstalled(repo: "a/two", as: "two")
        #expect(catalog.isInstalled(two) && catalog.installedName(two) == "two")
    }

    @Test func pageLinkUsesTheHubAddressOfTheServer() async throws {
        let hub = try readyHub()
        let catalog = await loaded(hub)
        #expect(
            catalog.pageURL(for: hubModel("Qwen/Qwen3-8B"))?.absoluteString == "https://huggingface.co/Qwen/Qwen3-8B")
        #expect(catalog.pageURL(for: hubModel("broken")) == nil)
    }
}

@MainActor @Suite(.english) struct CatalogDetailTests {
    private func opened(
        _ hub: FakeHub, model: HubModel = hubModel("Qwen/Qwen3-8B-GGUF", format: .gguf, size: nil, variants: 2),
        entry: HubFeaturedEntry? = nil, disk: Int? = 500 << 30, reserved: Int = 0
    ) async throws -> CatalogViewModel {
        let catalog = makeCatalog(hub, disk: disk, reserved: reserved)
        await catalog.load()
        let detail = try decode(HubModelDetail.self, HubFixtures.detail)
        hub.onDetail = { _ in detail }
        await catalog.open(model, featured: entry)
        return catalog
    }

    @Test func variantsArePickedForTheMemory() async throws {
        let catalog = try await opened(try readyHub())
        let detail = try #require(catalog.detail)
        #expect(detail.loadedDetail?.variants.count == 2)
        // Q8_0 exceeds the limit, so the one that fits is preselected.
        #expect(detail.variantID == "Q4_K_M")
        catalog.selectVariant("Q8_0")
        #expect(catalog.detail?.variant?.id == "Q8_0")
    }

    @Test func aFeaturedEntryChoosesItsOwnVariant() async throws {
        let entry = HubFeaturedEntry(model: hubModel("Qwen/Qwen3-8B-GGUF"), variant: "Q8_0", files: ["*.json"])
        let hub = try readyHub()
        let catalog = try await opened(hub, entry: entry)
        #expect(catalog.detail?.variantID == "Q8_0")
        hub.onStart = { _ in hubDownload("dl_f", repo: "Qwen/Qwen3-8B-GGUF") }
        catalog.setAcknowledgedMemory(true)
        #expect(await catalog.startDownload())
        #expect(
            hub.started == [DownloadRequest(repo: "Qwen/Qwen3-8B-GGUF", variant: "Q8_0", files: ["*.json"])])
    }

    @Test func detailFailureIsShownAndTheSheetCanClose() async throws {
        let hub = try readyHub()
        let catalog = makeCatalog(hub)
        await catalog.load()
        hub.onDetail = { _ in throw HubError.notFound(message: "gone") }
        await catalog.open(hubModel("a/gone"))
        guard case .failed(let problem) = catalog.detail?.phase else {
            Issue.record("expected failure")
            return
        }
        #expect(problem.detail == "Hugging Face does not have this model or revision.")
        #expect(catalog.gate?.block == .detailFailed)
        #expect(await catalog.startDownload() == false)
        catalog.closeDetail()
        #expect(catalog.detail == nil && catalog.gate == nil)
    }

    @Test func startSendsRepoVariantAndFeaturedFiles() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub)
        let accepted = hubDownload("dl_new", repo: "Qwen/Qwen3-8B-GGUF")
        hub.onStart = { _ in accepted }
        var handed: Download?
        catalog.onStarted = { handed = $0 }
        #expect(await catalog.startDownload())
        #expect(hub.started == [DownloadRequest(repo: "Qwen/Qwen3-8B-GGUF", variant: "Q4_K_M")])
        #expect(handed == accepted && catalog.detail == nil)
    }

    @Test func aRefusalStaysInTheSheetInWords() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub)
        hub.onStart = { _ in throw HubError.insufficientDisk(needBytes: 6 << 30, freeBytes: 2 << 30) }
        #expect(await catalog.startDownload() == false)
        #expect(catalog.detail?.startError == "Not enough free disk space: 6.00 GiB needed, 2.00 GiB free.")
        #expect(catalog.detail?.starting == false)
        hub.onStart = { _ in throw HubError.alreadyInstalled }
        #expect(await catalog.startDownload() == false)
        #expect(catalog.detail?.startError?.contains("another folder name") == true)
    }

    @Test func aTakenFolderNameCanBeChangedAndIsSentOnlyWhenChanged() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub)
        #expect(catalog.detail?.folderName == "Qwen3-8B-GGUF")
        hub.onStart = { request in
            if request.name == nil { throw HubError.alreadyInstalled }
            return hubDownload("dl_n", repo: request.repo)
        }
        #expect(await catalog.startDownload() == false)
        catalog.setFolderName("  qwen-second ")
        #expect(catalog.detail?.folderName == "qwen-second" && catalog.detail?.startError == nil)
        #expect(await catalog.startDownload())
        #expect(hub.started.last?.name == "qwen-second" && hub.started.first?.name == nil)
    }

    @Test func aFolderNameThatCannotBeOneBlocksTheButton() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub)
        for bad in ["", ".hidden", "a/b", "a b", "naïve", String(repeating: "x", count: 300)] {
            catalog.setFolderName(bad)
            #expect(catalog.gate?.block == .invalidName, "\(bad)")
        }
        catalog.setFolderName("ok-name_1.2")
        #expect(catalog.gate?.block == nil)
    }

    @Test func diskIsAHardStop() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub, disk: 3 << 30)
        let gate = try #require(catalog.gate)
        #expect(gate.block == .insufficientDisk(need: 5_027_784_722, free: 3 << 30))
        #expect(!gate.canStart(acknowledgedMemory: true))
        #expect(gate.reason(acknowledgedMemory: true)?.contains("Not enough free disk space") == true)
        #expect(await catalog.startDownload() == false)
        #expect(!hub.calls.contains { $0.hasPrefix("start") })
    }

    @Test func runningDownloadsAreNotFree() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub, disk: 6 << 30, reserved: 2 << 30)
        guard case .insufficientDisk = catalog.gate?.block else {
            Issue.record("the reserved bytes must count")
            return
        }
    }

    @Test func exceedingMemoryIsAWarningTheUserMayOverride() async throws {
        let hub = try readyHub()
        let catalog = try await opened(hub)
        catalog.selectVariant("Q8_0")
        let gate = try #require(catalog.gate)
        #expect(gate.block == nil && gate.exceedsMemory)
        #expect(!gate.canStart(acknowledgedMemory: false))
        #expect(gate.reason(acknowledgedMemory: false)?.contains("exceeds the memory limit") == true)
        #expect(await catalog.startDownload() == false)
        catalog.setAcknowledgedMemory(true)
        #expect(catalog.gate?.canStart(acknowledgedMemory: true) == true)
        hub.onStart = { _ in hubDownload("dl_big", repo: "Qwen/Qwen3-8B-GGUF") }
        #expect(await catalog.startDownload())
        #expect(hub.started.first?.variant == "Q8_0")
    }

    @Test func gatedModelNeedsAToken() async throws {
        let hub = try readyHub()
        let catalog = makeCatalog(hub)
        await catalog.load()
        let model = hubModel("meta/llama", gated: true)
        hub.onDetail = { _ in HubModelDetail(model: model) }
        await catalog.open(model)
        #expect(catalog.gate?.block == .needsToken)
        #expect(catalog.gate?.reason(acknowledgedMemory: false)?.contains("gated") == true)
    }

    @Test func noModelsFolderBlocksDownloadsWithItsReason() async throws {
        let hub = try readyHub(status: HubFixtures.statusNoDir)
        let catalog = makeCatalog(hub)
        await catalog.load()
        let model = hubModel("a/one")
        hub.onDetail = { _ in HubModelDetail(model: model) }
        await catalog.open(model)
        #expect(catalog.gate?.block == .downloadsOff)
        #expect(catalog.gate?.reason(acknowledgedMemory: false)?.contains("models folder") == true)
    }

    @Test func variantsMustBeChosenBeforeTheFilesAreKnown() async throws {
        let hub = try readyHub()
        let catalog = makeCatalog(hub)
        await catalog.load()
        let latch = Latch()
        let detail = try decode(HubModelDetail.self, HubFixtures.detail)
        hub.onDetail = { _ in
            await latch.wait()
            return detail
        }
        let model = hubModel("Qwen/Qwen3-8B-GGUF", format: .gguf, size: nil, variants: 2)
        let task = Task { await catalog.open(model) }
        #expect(await waitUntil { catalog.detail != nil })
        #expect(catalog.gate?.block == .loading)
        await latch.release()
        await task.value
        #expect(catalog.gate?.block == nil)
    }

    @Test func serverDiskRuleWinsOverTheFileSystem() async throws {
        func gate(free: Int, reserved: Int, minFree: Int) -> DownloadGate {
            let status = HubStatus(
                baseURL: "https://huggingface.co", downloadsEnabled: true, modelsDir: "/m",
                token: HubTokenStatus(configured: true, source: .file), freeBytes: free, minFreeBytes: minFree,
                reservedBytes: reserved)
            return DownloadGating.evaluate(
                model: hubModel(size: 2 << 30), detail: nil, variant: nil, status: status, freeDisk: 900 << 30,
                reserved: 0, memory: hubMemory)
        }
        #expect(gate(free: 4 << 30, reserved: 0, minFree: 1 << 30).block == nil)
        #expect(gate(free: 3 << 30, reserved: 0, minFree: 1 << 30).block == nil)
        #expect(
            gate(free: 3 << 30, reserved: 1, minFree: 1 << 30).block
                == .insufficientDisk(need: 2 << 30, free: (2 << 30) - 1))
        #expect(
            gate(free: 3 << 30, reserved: 1 << 30, minFree: 1 << 30).block
                == .insufficientDisk(need: 2 << 30, free: 1 << 30))
    }

    @Test func filesOfAVariantAreItsOwnPlusTheRepositoryFiles() throws {
        let detail = try decode(HubModelDetail.self, HubFixtures.detail)
        let q4 = try #require(detail.variants.first)
        #expect(
            DownloadGating.filesToFetch(detail: detail, variant: q4).map(\.path) == [
                "Qwen3-8B-Q4_K_M.gguf", "README.md",
            ])
        #expect(DownloadGating.filesToFetch(detail: detail, variant: nil).count == 3)
    }
}

@Suite(.english) struct FitMappingTests {
    @Test func theLocalRuleIsAppliedToTheHubFigures() {
        func fit(_ footprint: Int, verdict: HubFitVerdict = .fits, reserved: Int = 0) -> ModelFit {
            let memory = MemoryInfo(limitBytes: 10 << 30, reservedBytes: reserved, engineActiveBytes: 0)
            return HubFit(verdict: verdict, footprintBytes: footprint, limitBytes: 10 << 30).modelFit(memory: memory)
        }
        #expect(fit(4 << 30) == .fitsNow)
        #expect(fit(4 << 30, reserved: 8 << 30) == .needsUnloading(shortBy: 2 << 30))
        #expect(fit(12 << 30, verdict: .exceedsLimit) == .tooLarge(overBy: 2 << 30))
        #expect(fit(1 << 30, verdict: .unknown) == .unknown)
    }

    @Test func withoutLiveMemoryTheVerdictStands() {
        #expect(HubFit(verdict: .fits).modelFit(memory: nil) == .fitsNow)
        #expect(
            HubFit(verdict: .exceedsLimit, footprintBytes: 12, limitBytes: 10).modelFit(memory: nil)
                == .tooLarge(overBy: 2))
        #expect(HubFit(verdict: .fitsAfterUnloading).modelFit(memory: nil) == .unknown)
    }

    @Test func theGatewaysOwnFreeFigureDecidesWhenTheOverviewIsAbsent() throws {
        let fit = HubFit(
            verdict: .fitsAfterUnloading, footprintBytes: 8 << 30, limitBytes: 10 << 30, freeBytes: 3 << 30)
        #expect(fit.modelFit(memory: nil) == .needsUnloading(shortBy: 5 << 30))
        #expect(
            HubFit(verdict: .fits, footprintBytes: 2 << 30, limitBytes: 10 << 30, freeBytes: 9 << 30).modelFit(
                memory: nil) == .fitsNow)
        #expect(
            try decode(
                HubFit.self, #"{"verdict":"fits_after_unloading","footprint_bytes":5,"limit_bytes":9,"free_bytes":3}"#
            ).freeBytes == 3)
    }

    @Test func rowTextNamesTheModelAndItsFacts() {
        var model = hubModel("mlx-community/Big", installed: true)
        model.downloads = 1_500_000
        model.likes = 42
        model.quantization = "4-bit"
        model.gated = true
        let text = HubText.summary(of: model, memory: nil)
        #expect(text.hasPrefix("Big, by mlx-community, Chat, MLX, 4-bit"))
        #expect(text.contains("Gated") && text.contains("Installed") && text.contains("Downloads: 1.5M"))
        #expect(HubText.count(nil) == "–" && HubText.count(950) == "950")
    }

    @Test func shelfGroupsFollowTheKindOrder() throws {
        let featured = try decode(HubFeatured.self, HubFixtures.featured)
        let groups = HubText.groupedByKind(featured.models.reversed())
        #expect(groups.map(\.kind) == [.chat, .embedding])
    }
}

@MainActor @Suite(.english) struct UnsupportedModelTests {
    @Test func supportedIsAKnownFormatAndKind() {
        #expect(hubModel("a/ok").isSupported)
        #expect(hubModel("a/gguf", format: .gguf).isSupported)
        #expect(!hubModel("a/other", format: .other).isSupported)
        #expect(!hubModel("a/unknown", kind: .unknown).isSupported)
    }

    @Test func theDefaultSearchHidesThemAndTheToggleAsksForThem() async throws {
        let hub = try readyHub()
        let catalog = makeCatalog(hub)
        await catalog.load()
        #expect(hub.searched.last?.includeUnsupported == false)
        catalog.showUnsupported = true
        #expect(await waitUntil { hub.searched.last?.includeUnsupported == true })
    }

    @Test func downloadNeedsExplicitConfirmation() {
        let model = hubModel("a/other", format: .other)
        let gate = DownloadGating.evaluate(
            model: model, detail: nil, variant: nil, status: nil, freeDisk: 500 << 30, reserved: 0, memory: hubMemory)
        #expect(gate.unsupported && gate.block == nil)
        #expect(!gate.canStart(acknowledgedMemory: false))
        #expect(gate.reason(acknowledgedMemory: false) != nil)
        #expect(gate.canStart(acknowledgedMemory: false, acknowledgedUnsupported: true))
        #expect(gate.reason(acknowledgedMemory: false, acknowledgedUnsupported: true) == nil)
    }

    @Test func aSupportedModelNeedsNoConfirmation() {
        let gate = DownloadGating.evaluate(
            model: hubModel("a/ok"), detail: nil, variant: nil, status: nil, freeDisk: 500 << 30, reserved: 0,
            memory: hubMemory)
        #expect(!gate.unsupported && gate.canStart(acknowledgedMemory: false))
    }
}

@MainActor @Suite(.english) struct UnsupportedDownloadTests {
    @Test func theServersFlagAndReasonDecode() throws {
        let model = try decode(
            HubModel.self,
            #"{"id":"a/t5","kind":"chat","format":"mlx","supported":false,"unsupported_reason":"not an MLX or GGUF model"}"#
        )
        #expect(!model.isSupported && model.unsupportedReason == "not an MLX or GGUF model")
        let ok = try decode(HubModel.self, #"{"id":"a/ok","format":"other","kind":"asr","supported":true}"#)
        #expect(ok.isSupported)
    }

    @Test func allowUnsupportedIsSentOnlyAfterConfirmation() throws {
        let plain = try JSONEncoder().encode(DownloadRequest(repo: "a/b"))
        #expect(!String(decoding: plain, as: UTF8.self).contains("allow_unsupported"))
        let allowed = try JSONEncoder().encode(DownloadRequest(repo: "a/b", allowUnsupported: true))
        #expect(String(decoding: allowed, as: UTF8.self).contains(#""allow_unsupported":true"#))
    }

    @Test func confirmedDownloadCarriesTheFlag() async throws {
        let hub = try readyHub()
        let catalog = makeCatalog(hub)
        await catalog.load()
        var detail = try decode(HubModelDetail.self, HubFixtures.detail)
        detail.model.supportedFlag = false
        detail.model.unsupportedReason = "not an MLX or GGUF model"
        detail.variants = []
        detail.model.variantCount = 0
        detail.model.sizeBytes = 1_000_000
        let served = detail
        hub.onDetail = { _ in served }
        await catalog.open(served.model)
        hub.onStart = { _ in hubDownload("dl_u", repo: "a/t5") }
        #expect(await catalog.startDownload() == false)
        catalog.setAcknowledgedUnsupported(true)
        #expect(catalog.gate?.block == nil)
        #expect(await catalog.startDownload())
        #expect(hub.started.count == 1 && hub.started[0].allowUnsupported)
    }

    @Test func unsupportedModelErrorIsMapped() {
        let error = HubError.unsupportedModel(reason: "not an MLX or GGUF model")
        #expect(error.code == "unsupported_model")
        #expect(error.errorDescription?.contains("not an MLX or GGUF model") == true)
    }
}

@Suite(.english) struct InstanceSocketTests {
    @Test func aNamedInstanceGetsItsOwnStateFolder() {
        let normal = ConnectionSettings.defaultSocketPath
        let named = ConnectionSettings.defaultSocketPath(instance: "test")
        #expect(normal.hasSuffix("/silica/admin.sock"))
        #expect(named.hasSuffix("/silica.test/admin.sock"))
        #expect(ConnectionSettings(socketPath: named).stateDirectory.hasSuffix("/silica.test"))
    }
}

@Suite(.english) struct ReserveBreakdownTests {
    private let gib = 1 << 30

    @Test func hubFitDecodesTheParts() throws {
        let fit = try decode(
            HubFit.self,
            #"{"verdict":"fits","footprint_bytes":10556,"weights_bytes":335,"kv_budget_bytes":8192,"overhead_bytes":2029,"kv_sequences":32}"#
        )
        let parts = try #require(ReserveBreakdown(fit))
        #expect(parts.sequences == 32 && parts.contextBytes == 8192 && parts.totalBytes == 10556)
    }

    @Test func anOlderServerGivesNoBreakdown() throws {
        let fit = try decode(HubFit.self, #"{"verdict":"fits","footprint_bytes":10556}"#)
        #expect(ReserveBreakdown(fit) == nil && ReserveBreakdown(nil as HubFit?) == nil)
        #expect(ReserveBreakdown(Model(id: "m", weightsBytes: 5, footprintBytes: 10, kvBudgetBytes: 3)) == nil)
    }

    @Test func nullPartsWhenTheFootprintIsUnknown() throws {
        let fit = try decode(
            HubFit.self,
            #"{"verdict":"unknown","footprint_bytes":null,"weights_bytes":null,"kv_budget_bytes":null,"overhead_bytes":null,"kv_sequences":null}"#
        )
        #expect(ReserveBreakdown(fit) == nil)
    }

    @Test func modelDecodesTheParts() throws {
        var model = Model(id: "m", weightsBytes: 5 * gib, footprintBytes: 10 * gib, kvBudgetBytes: 4 * gib)
        model.overheadBytes = gib
        model.kvSequences = 32
        let parts = try #require(ReserveBreakdown(model))
        #expect(parts.overheadBytes == gib && parts.sequences == 32)
    }

    @Test func sentenceSaysReservesAndNamesTheConversations() {
        let parts = ReserveBreakdown(
            totalBytes: 10 * gib, weightsBytes: gib / 3, contextBytes: 8 * gib, overheadBytes: gib * 3 / 2,
            sequences: 32)
        #expect(parts.sentence.hasPrefix("Reserves "))
        #expect(parts.sentence.contains("for 32 parallel conversations"))
        #expect(parts.sentence.contains("weights") && parts.sentence.hasSuffix("overhead"))
        #expect(parts.contextIsLowerable)
        #expect(!parts.sentence.contains("needs"))
        let one = ReserveBreakdown(totalBytes: gib, weightsBytes: 1, contextBytes: 1, overheadBytes: 1, sequences: 1)
        #expect(one.sentence.contains("for 1 parallel conversation") && !one.contextIsLowerable)
        #expect(
            ReserveBreakdown(totalBytes: gib, weightsBytes: 1, contextBytes: 1, overheadBytes: 1, sequences: nil)
                .sentence.contains("context"))
    }

    @Test func fitSentenceUsesReserves() {
        #expect(ModelFit.fitsNow.sentence(need: gib, free: gib, limit: gib).contains("reserves"))
    }
}

@Suite(.russian) struct ReserveBreakdownRussianTests {
    @Test func russianSentenceHasNoEnglish() {
        let parts = ReserveBreakdown(
            totalBytes: 10 << 30, weightsBytes: 1 << 30, contextBytes: 8 << 30, overheadBytes: 1 << 30, sequences: 32)
        #expect(parts.sentence.hasPrefix("Резерв ") && parts.sentence.contains("32"))
        #expect(!parts.sentence.contains("weights"))
        #expect(ReserveBreakdown.limitsHint == "Резерв под контекст можно уменьшить в разделе «Лимиты».")
    }
}

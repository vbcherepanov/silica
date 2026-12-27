import Foundation
import Observation

/// What the catalog tells the user when a call fails.
public struct CatalogProblem: Equatable, Sendable {
    public var title: String
    public var detail: String
    /// Hugging Face (not the gateway) cannot be reached.
    public var offline: Bool

    static func of(_ error: any Error) -> CatalogProblem {
        let detail = HubMessage.of(error)
        switch error as? HubError {
        case .hubUnavailable?, .hubBadResponse?:
            return CatalogProblem(title: Loc.tr("Hugging Face is not reachable"), detail: detail, offline: true)
        case .rateLimited?:
            return CatalogProblem(title: Loc.tr("Too many requests"), detail: detail, offline: false)
        case .gated?, .authRequired?:
            return CatalogProblem(title: Loc.tr("A Hugging Face token is needed"), detail: detail, offline: false)
        default:
            return CatalogProblem(title: Loc.tr("Could not load the catalog"), detail: detail, offline: false)
        }
    }
}

/// The catalog as a whole: can the gateway do it at all.
public enum CatalogAvailability: Equatable, Sendable {
    case unknown, loading, ready
    /// The gateway is older than the hub routes.
    case unsupported
    /// The gateway cannot be reached (not running, or settings wrong).
    case unreachable(String)
    case failed(String)
}

public enum SearchPhase: Equatable, Sendable {
    case idle, loading, loaded
    case failed(CatalogProblem)
}

/// The sheet of one repository.
public struct CatalogDetail: Equatable, Sendable {
    public enum Phase: Equatable, Sendable {
        case loading
        case loaded(HubModelDetail)
        case failed(CatalogProblem)
    }

    public var model: HubModel
    /// Selection a "verified" entry carries; a download of it must use exactly this.
    public var featured: HubFeaturedEntry?
    public var phase: Phase = .loading
    public var variantID: String?
    /// The user confirmed downloading a model that exceeds the memory limit.
    public var acknowledgedMemory = false
    /// The user confirmed downloading a model silica cannot run.
    public var acknowledgedUnsupported = false
    /// Name of the folder the model is installed in; the repository's own name unless the user changed it.
    public var folderName: String
    public var starting = false
    public var startError: String?

    init(model: HubModel, featured: HubFeaturedEntry?) {
        self.model = model
        self.featured = featured
        folderName = model.name
    }

    var isFailed: Bool {
        if case .failed = phase { return true }
        return false
    }

    public var loadedDetail: HubModelDetail? {
        if case .loaded(let detail) = phase { return detail }
        return nil
    }

    public var variant: HubVariant? {
        guard let variantID else { return nil }
        return loadedDetail?.variants.first { $0.id == variantID }
    }
}

@MainActor
@Observable
public final class CatalogViewModel {
    public static let debounceSeconds = 0.4
    /// Pages followed in a row when filtering leaves them empty.
    static let maxEmptyPages = 5

    public private(set) var availability: CatalogAvailability = .unknown
    public private(set) var status: HubStatus?
    public private(set) var featured: HubFeatured?
    public private(set) var featuredProblem: CatalogProblem?
    public private(set) var results: [HubModel] = []
    public private(set) var searchPhase: SearchPhase = .idle
    public private(set) var loadingMore = false
    public private(set) var moreProblem: CatalogProblem?
    public private(set) var sizesComplete = true
    public private(set) var hasMore = false
    public private(set) var detail: CatalogDetail?
    /// Repositories that finished downloading while the app watched, by the model id the server gave them.
    public private(set) var installedNow: [String: String] = [:]

    public var text = "" {
        didSet { if text != oldValue, !resetting { scheduleSearch() } }
    }
    public var kind: ModelKind? {
        didSet { if kind != oldValue, !resetting { searchNow() } }
    }
    public var format: HubFormat? {
        didSet { if format != oldValue, !resetting { searchNow() } }
    }
    /// Lists models silica cannot run as well; off by default.
    public var showUnsupported = false {
        didSet { if showUnsupported != oldValue, !resetting { searchNow() } }
    }
    public var sort: HubSort = .downloads {
        didSet { if sort != oldValue, !resetting { searchNow() } }
    }

    private let hub: @MainActor () -> any HubClient
    private let memory: @MainActor () -> MemoryInfo?
    private let reservedBytes: @MainActor () -> Int
    private let disk: any DiskSpace
    private let sleep: EventStreamRunner.Sleep
    private let debounce: Double
    private var nextCursor: String?
    private var generation = 0
    private var searchTask: Task<Void, Never>?
    private var detailGeneration = 0
    private var resetting = false

    /// Called with the download the gateway accepted.
    public var onStarted: (@MainActor (Download) -> Void)?

    public init(
        hub: @escaping @MainActor () -> any HubClient, memory: @escaping @MainActor () -> MemoryInfo?,
        reservedBytes: @escaping @MainActor () -> Int = { 0 }, disk: any DiskSpace = FileSystemDiskSpace(),
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) },
        debounce: Double = CatalogViewModel.debounceSeconds
    ) {
        self.hub = hub
        self.memory = memory
        self.reservedBytes = reservedBytes
        self.disk = disk
        self.sleep = sleep
        self.debounce = debounce
    }

    // MARK: - Derived

    /// The shelf shows while nobody searched or filtered.
    public var isBrowsing: Bool {
        text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && kind == nil && format == nil
    }

    public var downloadsEnabled: Bool { status?.downloadsEnabled ?? false }
    public var tokenConfigured: Bool { status?.token.configured ?? false }

    public func isInstalled(_ model: HubModel) -> Bool { model.installed || installedNow[model.id] != nil }

    public func installedName(_ model: HubModel) -> String? { model.installedAs ?? installedNow[model.id] }

    public var query: HubSearchQuery {
        HubSearchQuery(text: text, kind: kind, format: format, sort: sort, includeUnsupported: showUnsupported)
    }

    /// The repository's page on the hub the gateway talks to; nil when the address is not a web address.
    public func pageURL(for model: HubModel) -> URL? {
        guard let base = status.flatMap({ URL(string: $0.baseURL) }), let scheme = base.scheme?.lowercased(),
            scheme == "https" || scheme == "http", base.host != nil
        else { return nil }
        return model.pageURL(base: base)
    }

    public func fit(of model: HubModel) -> ModelFit { model.fit?.modelFit(memory: memory()) ?? .unknown }

    public var gate: DownloadGate? {
        guard let detail else { return nil }
        let free = status?.modelsDir.flatMap { disk.freeBytes(at: $0) }
        return DownloadGating.evaluate(
            model: detail.model, detail: detail.loadedDetail, variant: detail.variant, status: status, freeDisk: free,
            reserved: reservedBytes(), memory: memory(), detailFailed: detail.isFailed,
            nameValid: DownloadGating.isValidFolderName(detail.folderName))
    }

    // MARK: - Loading

    /// First look: what the gateway can do, the verified shelf and the first page of the hub.
    public func load() async {
        guard availability != .loading else { return }
        availability = .loading
        do {
            status = try await hub().status()
        } catch is CancellationError {
            availability = .unknown
            return
        } catch {
            fail(error)
            return
        }
        availability = .ready
        async let shelf: Void = loadFeatured()
        await runSearch()
        await shelf
    }

    /// Starts over, as after Retry or a reconnect.
    public func reload() async {
        reset()
        await load()
    }

    public func reset() {
        searchTask?.cancel()
        generation += 1
        detailGeneration += 1
        availability = .unknown
        status = nil
        featured = nil
        featuredProblem = nil
        results = []
        searchPhase = .idle
        loadingMore = false
        moreProblem = nil
        hasMore = false
        nextCursor = nil
        detail = nil
    }

    private func fail(_ error: any Error) {
        switch error as? HubError {
        case .unsupported?: availability = .unsupported
        case let hubError? where hubError.isServerUnreachable: availability = .unreachable(HubMessage.of(error))
        default: availability = .failed(HubMessage.of(error))
        }
        Log.models.error("catalog load failed: \(HubMessage.code(of: error), privacy: .public)")
    }

    public func loadFeatured() async {
        do {
            featured = try await hub().featured()
            featuredProblem = nil
        } catch is CancellationError {
            return
        } catch {
            featuredProblem = CatalogProblem.of(error)
            Log.models.error("featured failed: \(HubMessage.code(of: error), privacy: .public)")
        }
    }

    // MARK: - Search

    private func scheduleSearch() {
        searchTask?.cancel()
        guard availability == .ready else { return }
        let sleep = sleep
        let delay = debounce
        searchTask = Task { [weak self] in
            do { try await sleep(delay) } catch { return }
            await self?.runSearch()
        }
    }

    private func searchNow() {
        searchTask?.cancel()
        guard availability == .ready else { return }
        searchTask = Task { [weak self] in await self?.runSearch() }
    }

    /// Runs the current query from the first page. An answer to an older query is dropped.
    public func runSearch() async {
        generation += 1
        let mine = generation
        searchPhase = .loading
        moreProblem = nil
        loadingMore = false
        let query = query
        do {
            guard let page = try await fetch(query, from: nil, generation: mine) else { return }
            results = Self.unique(page.models)
            nextCursor = page.next
            hasMore = page.next != nil
            sizesComplete = page.complete
            searchPhase = .loaded
        } catch is CancellationError {
            return
        } catch {
            guard mine == generation else { return }
            results = []
            hasMore = false
            nextCursor = nil
            searchPhase = .failed(CatalogProblem.of(error))
            Log.models.error("search failed: \(HubMessage.code(of: error), privacy: .public)")
        }
    }

    /// One page that holds something to show. The hub's kind filters can leave a page empty while a cursor remains
    /// (the gateway documents it), so the cursor is followed a few times before the page is called empty.
    private func fetch(_ base: HubSearchQuery, from cursor: String?, generation mine: Int) async throws -> (
        models: [HubModel], next: String?, complete: Bool
    )? {
        var cursor = cursor
        var found: [HubModel] = []
        var complete = true
        for _ in 0...Self.maxEmptyPages {
            var request = base
            request.cursor = cursor
            let page = try await hub().search(request)
            guard mine == generation else { return nil }
            found += page.results.filter { matches($0, base) }
            complete = complete && page.sizesComplete
            cursor = page.nextCursor
            if !found.isEmpty || cursor == nil { break }
        }
        return (found, cursor, complete)
    }

    public func loadMore() async {
        guard let cursor = nextCursor, !loadingMore, searchPhase == .loaded else { return }
        loadingMore = true
        moreProblem = nil
        let mine = generation
        do {
            guard let page = try await fetch(query, from: cursor, generation: mine) else { return }
            results = Self.unique(results + page.models)
            nextCursor = page.next
            hasMore = page.next != nil
            sizesComplete = sizesComplete && page.complete
        } catch is CancellationError {
        } catch {
            guard mine == generation else { return }
            moreProblem = CatalogProblem.of(error)
            Log.models.error("more results failed: \(HubMessage.code(of: error), privacy: .public)")
        }
        if mine == generation { loadingMore = false }
    }

    /// The hub's kind and format filters are best-effort (they follow its own tags); a row that says otherwise is hidden.
    private func matches(_ model: HubModel, _ query: HubSearchQuery) -> Bool {
        if let kind = query.kind, model.kind != .unknown, model.kind != kind { return false }
        if let format = query.format, model.format != .unknown, model.format != format { return false }
        return true
    }

    private static func unique(_ models: [HubModel]) -> [HubModel] {
        var seen: Set<String> = []
        return models.filter { seen.insert($0.id).inserted }
    }

    /// Empties the search field and the filters and searches once.
    public func clearFilters() {
        guard !isBrowsing else { return }
        resetting = true
        text = ""
        kind = nil
        format = nil
        resetting = false
        searchNow()
    }

    // MARK: - Detail

    public func open(_ model: HubModel, featured entry: HubFeaturedEntry? = nil) async {
        detailGeneration += 1
        let mine = detailGeneration
        detail = CatalogDetail(model: model, featured: entry)
        do {
            let loaded = try await hub().detail(repo: model.id, revision: nil)
            guard mine == detailGeneration, detail != nil else { return }
            detail?.phase = .loaded(loaded)
            detail?.model = loaded.model
            let wanted = entry?.variant.flatMap { id in loaded.variants.first { $0.id == id } }
            detail?.variantID = (wanted ?? DownloadGating.preferredVariant(loaded.variants, memory: memory()))?.id
        } catch is CancellationError {
            return
        } catch {
            guard mine == detailGeneration, detail != nil else { return }
            detail?.phase = .failed(CatalogProblem.of(error))
            Log.models.error("detail failed: \(HubMessage.code(of: error), privacy: .public)")
        }
    }

    public func closeDetail() {
        detailGeneration += 1
        detail = nil
    }

    public func selectVariant(_ id: String) {
        detail?.variantID = id
        detail?.startError = nil
    }

    public func setFolderName(_ name: String) {
        detail?.folderName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        detail?.startError = nil
    }

    public func setAcknowledgedMemory(_ value: Bool) { detail?.acknowledgedMemory = value }

    public func setAcknowledgedUnsupported(_ value: Bool) { detail?.acknowledgedUnsupported = value }

    /// Asks the gateway to start the download of the open sheet. Returns true when it accepted.
    @discardableResult
    public func startDownload() async -> Bool {
        guard let current = detail, !current.starting, let gate,
            gate.canStart(
                acknowledgedMemory: current.acknowledgedMemory, acknowledgedUnsupported: current.acknowledgedUnsupported
            )
        else { return false }
        detail?.starting = true
        detail?.startError = nil
        let request = DownloadRequest(
            repo: current.model.id, variant: current.variant?.id ?? current.featured?.variant,
            files: current.featured?.files ?? [],
            name: current.folderName == current.model.name ? nil : current.folderName,
            allowUnsupported: current.acknowledgedUnsupported && !current.model.isSupported)
        do {
            let download = try await hub().startDownload(request)
            detail = nil
            onStarted?(download)
            return true
        } catch is CancellationError {
            detail?.starting = false
            return false
        } catch {
            detail?.starting = false
            detail?.startError = HubMessage.of(error)
            Log.models.error("download start failed: \(HubMessage.code(of: error), privacy: .public)")
            return false
        }
    }

    // MARK: - Downloads that finished

    /// A download of `repo` completed: the row shows "Installed" without asking the hub again.
    public func markInstalled(repo: String, as name: String) {
        installedNow[repo] = name
    }

    /// Reads the token state again (after it was set or removed in Settings).
    public func refreshStatus() async {
        guard availability == .ready else { return }
        do {
            status = try await hub().status()
        } catch is CancellationError {
            return
        } catch {
            Log.models.error("hub status failed: \(HubMessage.code(of: error), privacy: .public)")
        }
    }
}

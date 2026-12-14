import Foundation
import Observation

public struct HistoryPoint: Sendable, Equatable {
    public var time: Date
    public var running: Int
    public var waiting: Int
    public var tokensPerSecond: Double
    public var requestsPerSecond: Double
}

/// Overview data and the live connection (event stream with polling fallback).
@MainActor
@Observable
public final class LiveViewModel {
    public static let historyWindow: TimeInterval = 120

    public private(set) var overview: Overview?
    public private(set) var history: [HistoryPoint] = []
    public private(set) var loadError: String?
    public private(set) var lastError: String?
    public private(set) var initialising = false
    public private(set) var connection: StreamStatus = .idle
    /// The gateway refused the key (or none was sent). Retrying cannot help until Settings change.
    public private(set) var unauthorized = false

    private let client: any AdminClient
    private let models: ModelsViewModel
    private let policy: EventStreamPolicy
    private let sleep: EventStreamRunner.Sleep
    private let now: @Sendable () -> Date
    private var streamTask: Task<Void, Never>?
    /// The hub's download list, whenever the event stream carries it.
    public var onDownloads: (@MainActor ([Download]) -> Void)?
    /// Connection changes, so the download list can poll while the stream is not live.
    public var onConnection: (@MainActor (StreamStatus) -> Void)?

    public init(
        client: any AdminClient, models: ModelsViewModel, policy: EventStreamPolicy = EventStreamPolicy(),
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) },
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.client = client
        self.models = models
        self.policy = policy
        self.sleep = sleep
        self.now = now
    }

    public var pollIntervalSeconds: Int { Int(policy.pollInterval.rounded()) }

    /// Loads the first data set, then keeps the event stream running until `stop()`.
    public func start() async {
        guard !initialising, streamTask == nil else { return }
        initialising = true
        loadError = nil
        unauthorized = false
        do {
            try await refresh()
            Log.connection.info("overview loaded")
        } catch {
            handleFailure(error)
        }
        initialising = false
        guard !unauthorized else { return }
        launchStream()
    }

    private func launchStream() {
        let runner = EventStreamRunner(client: client, policy: policy, sleep: sleep)
        let sink: @Sendable (StreamUpdate) async -> Void = { [weak self] update in
            await self?.apply(update)
        }
        streamTask = Task { await runner.run(sink) }
    }

    public func stop() {
        streamTask?.cancel()
        streamTask = nil
        connection = .idle
        onConnection?(.idle)
    }

    /// Stops, forgets the data and starts again (after Settings changed or on Retry).
    public func restart() async {
        stop()
        await start()
    }

    public func refresh() async throws {
        async let overview = client.overview()
        async let models = client.models()
        let (nextOverview, nextModels) = try await (overview, models)
        applyOverview(nextOverview)
        self.models.applySnapshot(nextModels)
    }

    private func apply(_ update: StreamUpdate) {
        switch update {
        case .status(let status):
            connection = status
            onConnection?(status)
            if status == .live { Log.connection.info("event stream connected") }
        case .snapshot(let snapshot):
            applyOverview(snapshot.overview)
            models.applySnapshot(snapshot.models)
        case .model(let model):
            models.applyModel(model)
        case .downloads(let downloads):
            onDownloads?(downloads)
        case .failure(let error):
            lastError = ModelsViewModel.message(of: error)
            if error.isUnauthorized { unauthorized = true }
            Log.connection.error("stream failure: \(error.code, privacy: .public)")
        }
    }

    func applyOverview(_ value: Overview) {
        overview = value
        loadError = nil
        let at = now()
        let cutoff = at.addingTimeInterval(-Self.historyWindow)
        history =
            history.filter { $0.time >= cutoff } + [
                HistoryPoint(
                    time: at, running: value.totals.running, waiting: value.totals.waiting,
                    tokensPerSecond: value.totals.tokensPerSecond, requestsPerSecond: value.totals.requestsPerSecond)
            ]
    }

    private func handleFailure(_ error: any Error) {
        if let admin = error as? AdminError, admin.isUnauthorized {
            unauthorized = true
            lastError = ModelsViewModel.message(of: error)
            Log.connection.error("gateway rejected the admin key")
            return
        }
        loadError = ModelsViewModel.message(of: error)
        Log.connection.error("initial load failed: \((error as? AdminError)?.code ?? "unknown", privacy: .public)")
    }
}

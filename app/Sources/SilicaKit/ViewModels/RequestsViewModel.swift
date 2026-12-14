import Foundation
import Observation

@MainActor
@Observable
public final class RequestsViewModel {
    public static let limit = 100
    public static let refreshSeconds = 2.0

    public private(set) var items: [RequestRecord] = []
    public private(set) var loaded = false
    public private(set) var error: String?
    public private(set) var paused = false
    public private(set) var updatedAt: Date?
    public var modelFilter: String?
    public var stateFilter: RequestState?
    public var kindFilter: ModelKind?

    private let client: any AdminClient
    private let sleep: EventStreamRunner.Sleep
    private let now: @Sendable () -> Date
    private var loop: Task<Void, Never>?

    public init(
        client: any AdminClient,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) },
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.client = client
        self.sleep = sleep
        self.now = now
    }

    public var modelNames: [String] {
        Array(Set(items.map(\.model))).sorted()
    }

    /// Kinds that appear in the journal, in display order; the filter offers only these.
    public var kinds: [ModelKind] {
        Array(Set(items.map(\.kind))).sorted { $0.sortRank < $1.sortRank }
    }

    /// In-flight requests first, then the rest in gateway order.
    public var filtered: [RequestRecord] {
        let matching = items.filter {
            (modelFilter == nil || $0.model == modelFilter) && (stateFilter == nil || $0.state == stateFilter)
                && (kindFilter == nil || $0.kind == kindFilter)
        }
        return matching.filter(Self.isInFlight) + matching.filter { !Self.isInFlight($0) }
    }

    private static func isInFlight(_ item: RequestRecord) -> Bool {
        item.state == .queued || item.state == .running
    }

    public func refresh() async {
        do {
            items = try await client.requests(limit: Self.limit)
            loaded = true
            error = nil
            updatedAt = now()
        } catch is CancellationError {
            return
        } catch {
            self.error = ModelsViewModel.message(of: error)
            Log.requests.error("refresh failed: \((error as? AdminError)?.code ?? "unknown", privacy: .public)")
        }
    }

    /// Starts the refresh loop (no-op while paused or already running).
    public func start() {
        guard loop == nil, !paused else { return }
        loop = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refresh()
                let sleep = self.sleep
                do { try await sleep(Self.refreshSeconds) } catch { return }
            }
        }
    }

    public func stop() {
        loop?.cancel()
        loop = nil
    }

    public func setPaused(_ value: Bool) {
        paused = value
        if value { stop() } else { start() }
    }
}

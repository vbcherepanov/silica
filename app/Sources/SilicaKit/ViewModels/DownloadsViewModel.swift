import Foundation
import Observation

/// Why a hub call failed, in the app's words.
enum HubMessage {
    static func of(_ error: any Error) -> String {
        (error as? any LocalizedError)?.errorDescription ?? SystemFailure.describe(error).text
    }

    static func code(of error: any Error) -> String {
        (error as? HubError)?.code ?? (error as? AdminError)?.code ?? "unknown"
    }
}

/// Totals of the running downloads, for the menu-bar panel.
public struct DownloadSummary: Equatable, Sendable {
    public var count: Int
    public var doneBytes: Int
    public var totalBytes: Int
    public var speedBps: Double
    public var names: [String]

    public var ratio: Double? { Fmt.ratio(doneBytes, totalBytes) }

    public var title: String {
        count == 1 ? Loc.format("Downloading %1$@", names.first ?? "") : Loc.format("%lld models downloading", count)
    }

    public var detail: String {
        var parts: [String] = []
        if totalBytes > 0 { parts.append(Loc.format("%1$@ of %2$@", Fmt.bytes(doneBytes), Fmt.bytes(totalBytes))) }
        if speedBps >= 1 { parts.append(Loc.format("%1$@/s", Fmt.bytes(Int(speedBps)))) }
        return parts.joined(separator: " · ")
    }
}

/// The hub's download jobs. The server owns them: this model reads the list at start, follows the `downloads` event
/// and polls while the event stream is not live.
@MainActor
@Observable
public final class DownloadsViewModel {
    public enum Availability: Equatable, Sendable {
        case unknown, ready
        /// The gateway has no hub routes.
        case unsupported
        /// The gateway cannot be reached.
        case unreachable(String)
        case failed(String)
    }

    public static let pollSeconds = 1.0

    public private(set) var downloads: [Download] = []
    public private(set) var loaded = false
    public private(set) var availability: Availability = .unknown
    public private(set) var pending: Set<String> = []
    /// Why the last action on a download failed, by download id.
    public private(set) var failures: [String: String] = [:]
    public private(set) var announcement = ""
    /// The download whose cancel waits for the user's confirmation (it deletes the files received so far).
    public var cancelRequest: Download?
    /// Called once when a download turns `completed` while the app watches.
    public var onCompleted: (@MainActor (Download) -> Void)?

    private let hub: @MainActor () -> any HubClient
    private let sleep: EventStreamRunner.Sleep
    private let pollInterval: Double
    private var streamLive = false
    private var poller: Task<Void, Never>?
    private var known: [String: DownloadState] = [:]
    /// Counts the lists applied, so an answer that was overtaken by an event or an action is not applied late.
    private var revision = 0

    public init(
        hub: @escaping @MainActor () -> any HubClient,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) },
        pollInterval: Double = DownloadsViewModel.pollSeconds
    ) {
        self.hub = hub
        self.sleep = sleep
        self.pollInterval = pollInterval
    }

    // MARK: - Reading

    public var ordered: [Download] { DownloadText.ordered(downloads) }
    public var active: [Download] { downloads.filter { $0.state.isActive } }
    public var hasActive: Bool { downloads.contains { $0.state.isActive } }
    public var hasFinished: Bool { downloads.contains { $0.state.isFinished } }
    public var isPolling: Bool { poller != nil }

    /// The downloads that count as activity: running or queued. Nil when there are none.
    public var summary: DownloadSummary? {
        let moving = active
        guard !moving.isEmpty else { return nil }
        return DownloadSummary(
            count: moving.count, doneBytes: moving.reduce(0) { $0 + $1.doneBytes },
            totalBytes: moving.reduce(0) { $0 + $1.totalBytes },
            speedBps: moving.reduce(0) { $0 + ($1.speedBps ?? 0) }, names: moving.map(\.name))
    }

    /// Bytes the active downloads still have to write; they are not free for a new download.
    public var remainingBytes: Int {
        active.reduce(0) { $0 + max($1.totalBytes - $1.doneBytes, 0) }
    }

    public func download(forRepo repo: String) -> Download? {
        ordered.first { $0.repo == repo && ($0.state.isActive || $0.state == .paused || $0.state == .failed) }
    }

    // MARK: - Data in

    /// Reads the whole list; also what the first look after a launch or a reconnect does.
    public func refresh() async {
        let started = revision
        do {
            let list = try await hub().downloads()
            if started == revision { apply(list) }
            availability = .ready
        } catch is CancellationError {
            return
        } catch HubError.unsupported {
            availability = .unsupported
            downloads = []
            loaded = true
        } catch let error as HubError where error.isServerUnreachable {
            availability = .unreachable(HubMessage.of(error))
        } catch {
            availability = .failed(HubMessage.of(error))
            Log.models.error("downloads refresh failed: \(HubMessage.code(of: error), privacy: .public)")
        }
        updatePolling()
    }

    /// The list from an event or a poll. A download that completes after being seen in another state is announced.
    public func apply(_ list: [Download]) {
        revision += 1
        let completed = list.filter { download in
            guard download.state == .completed, let before = known[download.id] else { return false }
            return before != .completed
        }
        downloads = list
        known = Dictionary(list.map { ($0.id, $0.state) }, uniquingKeysWith: { _, last in last })
        loaded = true
        availability = .ready
        for download in completed {
            announcement = Loc.format("%1$@ is installed.", download.name)
            onCompleted?(download)
        }
        updatePolling()
    }

    /// A single download as an action or a start answered it.
    public func merge(_ download: Download) {
        var next = downloads
        if let index = next.firstIndex(where: { $0.id == download.id }) {
            next[index] = download
        } else {
            next.append(download)
        }
        apply(next)
    }

    public func setStreamLive(_ live: Bool) {
        let changed = live != streamLive
        streamLive = live
        if live && changed {
            Task { await refresh() }
        }
        updatePolling()
    }

    /// Forgets everything; the next `refresh` reads the server again (after the connection was rebuilt).
    public func reset() {
        poller?.cancel()
        poller = nil
        downloads = []
        loaded = false
        revision += 1
        availability = .unknown
        pending = []
        failures = [:]
        known = [:]
        cancelRequest = nil
        streamLive = false
    }

    // MARK: - Polling

    private func updatePolling() {
        let wanted = !streamLive && hasActive && availability == .ready
        if wanted, poller == nil {
            poller = Task { [weak self] in
                while !Task.isCancelled {
                    guard let self else { return }
                    let sleep = self.sleep
                    let interval = self.pollInterval
                    do { try await sleep(interval) } catch { return }
                    await self.pollOnce()
                }
            }
        } else if !wanted, let task = poller {
            task.cancel()
            poller = nil
        }
    }

    private func pollOnce() async {
        let started = revision
        do {
            let list = try await hub().downloads()
            if started == revision { apply(list) }
        } catch is CancellationError {
            return
        } catch {
            availability = .failed(HubMessage.of(error))
            updatePolling()
        }
    }

    // MARK: - Actions

    public func pause(_ id: String) async { await act(id) { try await $0.pause(id: id) } }
    public func resume(_ id: String) async { await act(id) { try await $0.resume(id: id) } }

    /// Resume also retries a failed download.
    public func retry(_ id: String) async { await resume(id) }

    public func requestCancel(_ download: Download) { cancelRequest = download }
    public func dismissCancel() { cancelRequest = nil }

    public func confirmCancel() async {
        guard let staged = cancelRequest else { return }
        cancelRequest = nil
        await act(staged.id) { try await $0.cancel(id: staged.id) }
    }

    /// Forgets a finished download.
    public func remove(_ id: String) async {
        guard !pending.contains(id) else { return }
        pending.insert(id)
        failures[id] = nil
        defer { pending.remove(id) }
        do {
            try await hub().remove(id: id)
            apply(downloads.filter { $0.id != id })
        } catch {
            fail(id, error)
        }
    }

    public func clearFinished() async {
        do {
            _ = try await hub().clearFinished()
            apply(downloads.filter { !$0.state.isFinished })
        } catch {
            announcement = HubMessage.of(error)
            Log.models.error("clearing downloads failed: \(HubMessage.code(of: error), privacy: .public)")
        }
    }

    public func dismissFailure(_ id: String) { failures[id] = nil }

    private func act(_ id: String, _ call: (any HubClient) async throws -> Download) async {
        guard !pending.contains(id) else { return }
        pending.insert(id)
        failures[id] = nil
        defer { pending.remove(id) }
        do {
            merge(try await call(hub()))
        } catch is CancellationError {
            return
        } catch {
            fail(id, error)
            if case HubError.downloadNotFound = error { await refresh() }
        }
    }

    private func fail(_ id: String, _ error: any Error) {
        let message = HubMessage.of(error)
        failures[id] = message
        announcement = message
        Log.models.error("download action failed: \(HubMessage.code(of: error), privacy: .public)")
    }
}

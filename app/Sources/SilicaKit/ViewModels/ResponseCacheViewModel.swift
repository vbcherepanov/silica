import Foundation
import Observation

/// Editable copy of the response cache settings. Sizes are GiB and MiB, the TTL is hours, as the user types them.
public struct ResponseCacheDraft: Equatable, Sendable {
    public var enabled: Bool
    public var scope: ResponseCacheScope
    public var allowSampled: Bool
    public var ttlHours: Double
    public var sizeIsAutomatic: Bool
    public var sizeGiB: Double
    /// 0 means only the size limit of the whole cache applies.
    public var maxEntryMiB: Double
    public var kinds: [String: Bool]

    nonisolated static let defaultTTLHours = 168.0
    nonisolated static let defaultSizeGiB = 10.0
    nonisolated static let bytesPerMiB = 1024 * 1024

    public init(_ settings: ResponseCacheSettings) {
        enabled = settings.enabled
        scope = settings.scope == .unknown ? .shared : settings.scope
        allowSampled = settings.allowSampled
        ttlHours = settings.ttlSeconds.map { $0 / 3600 } ?? Self.defaultTTLHours
        switch settings.maxBytes {
        case .auto:
            sizeIsAutomatic = true
            sizeGiB = Self.defaultSizeGiB
        case .bytes(let bytes):
            sizeIsAutomatic = false
            sizeGiB = Usage.gib(bytes)
        }
        maxEntryMiB = Double(settings.maxEntryBytes) / Double(Self.bytesPerMiB)
        kinds = settings.kinds
    }
}

/// What a clear removes.
public enum ResponseCacheClearScope: Equatable, Sendable {
    case all
    case kind(String)
}

@MainActor
@Observable
public final class ResponseCacheViewModel {
    nonisolated public static let refreshSeconds = 5.0

    public private(set) var stats: ResponseCacheStats?
    public private(set) var loaded = false
    public private(set) var error: String?
    public private(set) var busy = false
    /// The result of the last save or clear, in plain words.
    public private(set) var message: String?
    public var draft: ResponseCacheDraft?
    /// Set while the user is asked to confirm a clear.
    public var pendingClear: ResponseCacheClearScope?

    private let client: @MainActor () -> any AdminClient
    private let sleep: EventStreamRunner.Sleep
    private var loop: Task<Void, Never>?

    public init(
        client: @escaping @MainActor () -> any AdminClient,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) }
    ) {
        self.client = client
        self.sleep = sleep
    }

    // MARK: - Loading

    public func refresh() async {
        do {
            let next = try await client().responseCache()
            // A draft the user has not touched follows the server; one being edited is never overwritten.
            if draft == nil || !isDirty { draft = ResponseCacheDraft(next.settings) }
            stats = next
            loaded = true
            error = nil
        } catch is CancellationError {
            return
        } catch {
            self.error = ModelsViewModel.message(of: error)
            loaded = true
        }
    }

    public func start() {
        guard loop == nil else { return }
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

    // MARK: - Settings

    /// Problems found before anything is sent (the server checks again). Keys: `ttl`, `size`, `entry`.
    public func problems() -> [String: String] {
        guard let draft else { return [:] }
        var problems: [String: String] = [:]
        if !(draft.ttlHours >= 1.0 / 3600) {
            problems["ttl"] = Loc.tr("Answers must be kept for more than zero hours.")
        }
        if !draft.sizeIsAutomatic && !(draft.sizeGiB > 0) {
            problems["size"] = Loc.tr("The size limit must be above zero, or choose automatic.")
        }
        if !(draft.maxEntryMiB >= 0) {
            problems["entry"] = Loc.tr("The largest answer cannot be negative.")
        }
        return problems
    }

    public var isDirty: Bool {
        guard let draft, let settings = stats?.settings else { return false }
        return !Self.patch(draft, settings).isEmpty
    }

    nonisolated static func patch(_ draft: ResponseCacheDraft, _ settings: ResponseCacheSettings)
        -> ResponseCachePatch
    {
        var patch = ResponseCachePatch()
        if draft.enabled != settings.enabled { patch.enabled = draft.enabled }
        if draft.scope != settings.scope { patch.scope = draft.scope }
        if draft.allowSampled != settings.allowSampled { patch.allowSampled = draft.allowSampled }
        let ttl = (draft.ttlHours * 3600).rounded()
        if ttl.isFinite, abs(ttl - (settings.ttlSeconds ?? -1)) >= 1 { patch.ttl = "\(Int(ttl))s" }
        if draft.sizeIsAutomatic {
            if settings.maxBytes != .auto { patch.maxBytes = .auto }
        } else {
            let bytes = Usage.bytes(gib: draft.sizeGiB)
            if case .bytes(let current) = settings.maxBytes, abs(current - bytes) <= 1024 {
            } else {
                patch.maxBytes = .bytes(bytes)
            }
        }
        let entry = draft.maxEntryMiB * Double(ResponseCacheDraft.bytesPerMiB)
        if entry.isFinite {
            let entryBytes = Int(min(max(entry.rounded(), -1), Double(Usage.maxBytes)))
            if abs(entryBytes - settings.maxEntryBytes) > 1024 { patch.maxEntryBytes = entryBytes }
        }
        var kinds: [String: Bool] = [:]
        for (kind, on) in draft.kinds where settings.kinds[kind] != on { kinds[kind] = on }
        patch.kinds = kinds.isEmpty ? nil : kinds
        return patch
    }

    public func save() async {
        guard let draft, let settings = stats?.settings else { return }
        guard problems().isEmpty else { return }
        let patch = Self.patch(draft, settings)
        guard !patch.isEmpty else {
            message = Loc.tr("Nothing changed.")
            return
        }
        busy = true
        defer { busy = false }
        do {
            let saved = try await client().setResponseCacheSettings(patch)
            self.draft = ResponseCacheDraft(saved)
            if var current = stats {
                current.settings = saved
                current.enabled = saved.enabled
                stats = current
            }
            error = nil
            message = Loc.tr("Response cache settings saved.")
            await refresh()
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    public func revert() {
        guard let settings = stats?.settings else { return }
        draft = ResponseCacheDraft(settings)
    }

    public func dismissMessage() { message = nil }

    // MARK: - Clear

    public func requestClear(_ scope: ResponseCacheClearScope) { pendingClear = scope }

    public func cancelClear() { pendingClear = nil }

    public func confirmClear() async {
        guard let scope = pendingClear else { return }
        pendingClear = nil
        busy = true
        defer { busy = false }
        do {
            let kind: String? =
                if case .kind(let name) = scope { name } else { nil }
            let removed = try await client().clearResponseCache(kind: kind, model: nil)
            error = nil
            message = Loc.format(
                "Removed answers: %1$@ (%2$@).", Fmt.int(removed.removedEntries), Fmt.bytes(removed.removedBytes))
            await refresh()
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    // MARK: - Words

    nonisolated public static func kindTitle(_ kind: String) -> String {
        switch kind {
        case "chat": Loc.tr("Chat")
        case "completions": Loc.tr("Text completions")
        case "embeddings": Loc.tr("Embeddings")
        case "rerank": Loc.tr("Reranking")
        case "transcriptions": Loc.tr("Transcriptions")
        case "speech": Loc.tr("Speech")
        case "images": Loc.tr("Images")
        case "separations": Loc.tr("Voice separations")
        default: kind
        }
    }

    nonisolated public static func scopeTitle(_ scope: ResponseCacheScope) -> String {
        switch scope {
        case .shared, .unknown: Loc.tr("Shared by all tokens")
        case .token: Loc.tr("Separate for each token")
        }
    }
}

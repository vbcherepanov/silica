import Foundation

// Rules and wording of the catalog that need no UI: fit of a hub model, the download gate, the text of a download.

extension ModelFit {
    public var symbolName: String {
        switch self {
        case .loaded, .fitsNow: "checkmark.circle"
        case .needsUnloading: "exclamationmark.triangle"
        case .tooLarge: "xmark.octagon"
        case .unknown: "questionmark.circle"
        }
    }

    public var tone: Tone {
        switch self {
        case .loaded, .fitsNow: .ok
        case .needsUnloading: .warn
        case .tooLarge: .danger
        case .unknown: .neutral
        }
    }
}

extension ModelFit {
    /// The sentence the library and the catalog show under a model: what it needs against what is free.
    public func sentence(need: Int, free: Int, limit: Int) -> String {
        let figures = Loc.format(
            "reserves %1$@, %2$@ available of %3$@", Fmt.bytes(need), Fmt.bytes(free), Fmt.bytes(limit))
        switch self {
        case .loaded: return Loc.format("Loaded: %1$@.", figures)
        case .fitsNow: return Loc.format("Fits now: %1$@.", figures)
        case .needsUnloading(let short):
            return Loc.format("Short by %1$@: %2$@. Unload another model first.", Fmt.bytes(short), figures)
        case .tooLarge(let over):
            return Loc.format("Will be refused, %1$@ over the memory limit: %2$@.", Fmt.bytes(over), figures)
        case .unknown: return figures
        }
    }
}

extension HubFit {
    /// The same three answers local models get. The live memory of the app's own overview decides when it is there
    /// (the rule `LibraryJoin` applies to local models); otherwise the figures the gateway sent decide.
    public func modelFit(memory: MemoryInfo?) -> ModelFit {
        guard verdict != .unknown else { return .unknown }
        guard let footprint = footprintBytes else { return Self.byVerdict(verdict) }
        var figures: (limit: Int, free: Int)?
        if let memory, memory.limitBytes > 0 {
            figures = (memory.limitBytes, max(memory.limitBytes - memory.reservedBytes, 0))
        } else if let limitBytes, limitBytes > 0 {
            figures = (limitBytes, max(min(freeBytes ?? limitBytes, limitBytes), 0))
        }
        guard let (limit, free) = figures else { return Self.byVerdict(verdict) }
        if footprint <= free { return .fitsNow }
        if footprint <= limit { return .needsUnloading(shortBy: footprint - free) }
        return .tooLarge(overBy: footprint - limit)
    }

    /// What the verdict alone says, when no figures came with it.
    private static func byVerdict(_ verdict: HubFitVerdict) -> ModelFit {
        switch verdict {
        case .fits: .fitsNow
        case .exceedsLimit: .tooLarge(overBy: 0)
        case .fitsAfterUnloading, .unknown: .unknown
        }
    }
}

/// Counts and sizes of a catalog row.
public enum HubText {
    /// 1 234 567 as "1.2M" in the app language.
    public static func count(_ value: Int?) -> String {
        guard let value else { return Strings.none }
        return value.formatted(.number.notation(.compactName).precision(.significantDigits(1...3)).locale(Loc.locale))
    }

    /// "mlx-community" when the repository id says so and the entry has no separate author.
    public static func author(of model: HubModel) -> String {
        model.author ?? model.id.split(separator: "/").first.map(String.init) ?? Strings.none
    }

    /// One line a screen reader can read for a row.
    public static func summary(of model: HubModel, memory: MemoryInfo?) -> String {
        var parts = [model.name, Loc.format("by %1$@", author(of: model)), model.kind.title, model.format.title]
        if let quantization = model.quantization { parts.append(quantization) }
        if let size = model.sizeBytes { parts.append(Fmt.bytes(size)) }
        if let downloads = model.downloads { parts.append(Loc.format("Downloads: %1$@", count(downloads))) }
        if let likes = model.likes { parts.append(Loc.format("Likes: %1$@", count(likes))) }
        if model.gated { parts.append(Loc.tr("Gated")) }
        if model.installed { parts.append(Loc.tr("Installed")) }
        return parts.joined(separator: ", ")
    }

    /// Kinds in display order, for the shelf and the filter.
    public static func groupedByKind(_ entries: [HubFeaturedEntry]) -> [(kind: ModelKind, entries: [HubFeaturedEntry])]
    {
        let groups = Dictionary(grouping: entries, by: { $0.model.kind })
        return groups.keys.sorted { $0.sortRank < $1.sortRank }.map { ($0, groups[$0] ?? []) }
    }
}

/// Free space of the volume that holds a path.
public protocol DiskSpace: Sendable {
    func freeBytes(at path: String) -> Int?
}

public struct FileSystemDiskSpace: DiskSpace {
    public init() {}

    public func freeBytes(at path: String) -> Int? {
        let url = URL(fileURLWithPath: path)
        let values = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage.map { Int($0) }
    }
}

/// Whether a download of the chosen selection may start, and why not. Disk is a hard stop (the gateway refuses the
/// same way); exceeding the memory limit is a warning the user may override.
public struct DownloadGate: Equatable, Sendable {
    public enum Block: Equatable, Sendable {
        /// The gateway has no models folder.
        case downloadsOff
        /// A gated repository and no hub token on the server.
        case needsToken
        case loading
        /// The file list could not be read; retrying comes first.
        case detailFailed
        case chooseVariant
        /// The folder name the user typed cannot be a model folder.
        case invalidName
        case insufficientDisk(need: Int, free: Int)
    }

    public var block: Block?
    public var exceedsMemory: Bool
    /// silica cannot run this model (format or kind); downloading needs an explicit confirmation.
    public var unsupported = false
    /// The gateway's own words for why; nil when it gave none.
    public var unsupportedReason: String?
    /// What the download would take; nil when the hub did not say.
    public var needBytes: Int?
    /// Free space left for it; nil when unknown.
    public var freeBytes: Int?
    public var fit: ModelFit

    public func canStart(acknowledgedMemory: Bool, acknowledgedUnsupported: Bool = false) -> Bool {
        block == nil && (!exceedsMemory || acknowledgedMemory) && (!unsupported || acknowledgedUnsupported)
    }

    /// Why the button is disabled, in words; nil when it is enabled.
    public func reason(acknowledgedMemory: Bool, acknowledgedUnsupported: Bool = false) -> String? {
        switch block {
        case .downloadsOff:
            return Loc.tr("The server has no models folder. Choose one in Settings, Server.")
        case .needsToken:
            return Loc.tr(
                "This model is gated. Add a Hugging Face token in Settings, Server and accept its licence on huggingface.co."
            )
        case .loading: return Loc.tr("Reading the file list…")
        case .detailFailed: return Loc.tr("The file list could not be read. Retry before downloading.")
        case .chooseVariant: return Loc.tr("Choose a quantization first.")
        case .insufficientDisk(let need, let free):
            return Loc.format(
                "Not enough free disk space: %1$@ needed, %2$@ free.", Fmt.bytes(need), Fmt.bytes(free))
        case .invalidName:
            return Loc.tr(
                "The folder name may use letters, digits, dots, dashes and underscores, and must not start with a dot.")
        case nil:
            if unsupported, !acknowledgedUnsupported {
                if let why = unsupportedReason, !why.isEmpty {
                    return Loc.format("silica cannot run this model: %1$@. Confirm below to download it anyway.", why)
                }
                return Loc.tr("silica cannot run this format. Confirm below to download it anyway.")
            }
            guard exceedsMemory, !acknowledgedMemory, case .tooLarge(let over) = fit else { return nil }
            return Loc.format(
                "It exceeds the memory limit by %1$@ and the server will refuse to load it. Confirm below to download it anyway.",
                Fmt.bytes(over))
        }
    }
}

public enum DownloadGating {
    /// `freeDisk` and `reserved` are the app's own reading of the volume and of the running downloads; they are used
    /// only when the gateway's status carries no disk figures.
    public static func evaluate(
        model: HubModel, detail: HubModelDetail?, variant: HubVariant?, status: HubStatus?, freeDisk: Int?,
        reserved: Int, memory: MemoryInfo?, detailFailed: Bool = false, nameValid: Bool = true
    ) -> DownloadGate {
        let hasVariants = (detail?.variants.isEmpty == false) || model.variantCount > 1
        let need =
            variant?.sizeBytes ?? (hasVariants && variant == nil ? nil : (detail?.model.sizeBytes ?? model.sizeBytes))
        let fit = (variant?.fit ?? detail?.model.fit ?? model.fit)?.modelFit(memory: memory) ?? .unknown
        var exceeds = false
        if case .tooLarge = fit { exceeds = true }
        // The gateway's own figures when it sends them; the file system only as a fallback.
        var free: Int?
        if let reported = status?.freeBytes {
            free = max(reported - (status?.reservedBytes ?? 0) - (status?.minFreeBytes ?? 0), 0)
        } else if let disk = freeDisk {
            free = max(disk - reserved - (status?.minFreeBytes ?? 0), 0)
        }
        var block: DownloadGate.Block?
        if let status, !status.downloadsEnabled {
            block = .downloadsOff
        } else if model.gated, let status, !status.token.configured {
            block = .needsToken
        } else if detailFailed {
            block = .detailFailed
        } else if detail == nil && hasVariants {
            block = .loading
        } else if hasVariants && variant == nil {
            block = .chooseVariant
        } else if !nameValid {
            block = .invalidName
        } else if let need, let free, need > free {
            block = .insufficientDisk(need: need, free: free)
        }
        return DownloadGate(
            block: block, exceedsMemory: exceeds, unsupported: !model.isSupported,
            unsupportedReason: model.unsupportedReason, needBytes: need, freeBytes: free, fit: fit)
    }

    /// A model folder is one path component of letters, digits, `.`, `_` and `-` that does not start with a dot.
    public static func isValidFolderName(_ name: String) -> Bool {
        guard let first = name.first, first != ".", name.count <= 255 else { return false }
        return name.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "." || $0 == "_" || $0 == "-") }
    }

    /// The variant to preselect: the largest one that fits the memory now, else the smallest.
    public static func preferredVariant(_ variants: [HubVariant], memory: MemoryInfo?) -> HubVariant? {
        let sized = variants.sorted { ($0.sizeBytes ?? Int.max) < ($1.sizeBytes ?? Int.max) }
        let fitting = sized.filter { $0.fit?.modelFit(memory: memory) == .fitsNow }
        return fitting.last ?? sized.first
    }

    /// Files a download of the selection fetches: everything, or one variant plus the repository's non-GGUF files.
    public static func filesToFetch(detail: HubModelDetail, variant: HubVariant?) -> [HubFile] {
        guard let variant else { return detail.files }
        let chosen = Set(variant.files)
        return detail.files.filter { chosen.contains($0.path) || !$0.path.lowercased().hasSuffix(".gguf") }
    }
}

/// How a download reads on screen.
public enum DownloadText {
    public static func state(_ download: Download) -> String {
        switch download.state {
        case .queued: return Loc.tr("Waiting in the queue")
        case .running:
            switch download.phase {
            case .preparing: return Loc.tr("Preparing")
            case .verifying: return Loc.tr("Checking files")
            case .installing: return Loc.tr("Installing")
            case .waiting:
                return download.attempt > 0
                    ? Loc.format("Waiting to retry (attempt %1$lld)", download.attempt) : Loc.tr("Waiting to retry")
            case .downloading, .unknown, nil: return Loc.tr("Downloading")
            }
        case .paused:
            return download.interrupted ? Loc.tr("Paused when the server stopped") : Loc.tr("Paused")
        case .completed: return Loc.tr("Installed")
        case .failed: return Loc.tr("Failed")
        case .cancelled: return Loc.tr("Cancelled")
        case .unknown: return Loc.tr("Unknown")
        }
    }

    public static func tone(_ download: Download) -> Tone {
        switch download.state {
        case .running: .info
        case .queued, .paused: .warn
        case .completed: .ok
        case .failed: .danger
        case .cancelled, .unknown: .neutral
        }
    }

    public static func progress(_ download: Download) -> Double? {
        Fmt.ratio(download.doneBytes, download.totalBytes)
    }

    /// "1.2 GiB of 4.0 GiB"; just the size when the total is not known yet.
    public static func bytes(_ download: Download) -> String {
        guard download.totalBytes > 0 else { return Fmt.bytes(download.doneBytes) }
        return Loc.format("%1$@ of %2$@", Fmt.bytes(download.doneBytes), Fmt.bytes(download.totalBytes))
    }

    public static func speed(_ download: Download) -> String? {
        guard download.state == .running, download.phase == .downloading || download.phase == nil,
            let speed = download.speedBps, speed >= 1
        else { return nil }
        return Loc.format("%1$@/s", Fmt.bytes(Int(speed)))
    }

    public static func eta(_ download: Download) -> String? {
        guard download.state == .running, let eta = download.etaMs, eta > 0, download.speedBps ?? 0 >= 1 else {
            return nil
        }
        return Loc.format("%1$@ left", Fmt.duration(eta))
    }

    /// The reason of a failed download in the app's language.
    public static func failure(_ error: DownloadError?) -> String {
        guard let error else { return Loc.tr("The download failed.") }
        switch error.code {
        case "insufficient_disk": return Loc.tr("Not enough free disk space.")
        case "checksum_mismatch":
            return Loc.tr("A downloaded file did not match its checksum. Retrying fetches it again.")
        case "gated_repo": return HubError.gated.errorDescription ?? error.message
        case "hub_auth_required": return HubError.authRequired.errorDescription ?? error.message
        case "not_found": return HubError.notFound(message: error.message).errorDescription ?? error.message
        case "not_found_or_private": return HubError.notFoundOrPrivate.errorDescription ?? error.message
        case "hub_rate_limited": return HubError.rateLimited(retryAfter: nil).errorDescription ?? error.message
        case "hub_unavailable": return HubError.hubUnavailable.errorDescription ?? error.message
        case "hub_bad_response": return HubError.hubBadResponse.errorDescription ?? error.message
        case "target_exists": return HubError.alreadyInstalled.errorDescription ?? error.message
        case "io_error": return Loc.tr("The server could not write the files to the models folder.")
        default:
            let reason = ServerReason.describe(error.message)
            return reason.text
        }
    }

    /// A whole download as one phrase for VoiceOver.
    public static func spoken(_ download: Download) -> String {
        var parts = [download.name, state(download)]
        if let ratio = progress(download), download.state == .running || download.state == .paused {
            parts.append(Fmt.percent(ratio))
        }
        if let speed = speed(download) { parts.append(speed) }
        if let eta = eta(download) { parts.append(eta) }
        if download.state == .failed { parts.append(failure(download.error)) }
        return parts.joined(separator: ", ")
    }

    /// Display order: moving first, then paused, failed, finished; oldest first inside a group.
    public static func ordered(_ downloads: [Download]) -> [Download] {
        func rank(_ state: DownloadState) -> Int {
            switch state {
            case .running: 0
            case .queued: 1
            case .paused: 2
            case .failed: 3
            case .completed: 4
            case .cancelled: 5
            case .unknown: 6
            }
        }
        return downloads.enumerated().sorted { lhs, rhs in
            let (a, b) = (rank(lhs.element.state), rank(rhs.element.state))
            return a != b ? a < b : lhs.offset < rhs.offset
        }.map(\.element)
    }
}

/// What a model's memory reservation is made of, as the gateway reports it.
public struct ReserveBreakdown: Equatable, Sendable {
    public var totalBytes: Int
    public var weightsBytes: Int
    public var contextBytes: Int
    public var overheadBytes: Int
    /// Parallel conversations the context reserve is sized for.
    public var sequences: Int?

    public init(totalBytes: Int, weightsBytes: Int, contextBytes: Int, overheadBytes: Int, sequences: Int?) {
        self.totalBytes = totalBytes
        self.weightsBytes = weightsBytes
        self.contextBytes = contextBytes
        self.overheadBytes = overheadBytes
        self.sequences = sequences
    }

    /// nil when the gateway did not send all the parts (older server, or the footprint is unknown).
    public init?(
        total: Int?, weights: Int?, context: Int?, overhead: Int?, sequences: Int?
    ) {
        guard let total, total > 0, let weights, let context, let overhead else { return nil }
        self.init(
            totalBytes: total, weightsBytes: weights, contextBytes: context, overheadBytes: overhead,
            sequences: sequences)
    }

    public init?(_ model: Model) {
        self.init(
            total: model.footprintBytes, weights: model.weightsBytes, context: model.kvBudgetBytes,
            overhead: model.overheadBytes, sequences: model.kvSequences)
    }

    public init?(_ fit: HubFit?) {
        guard let fit else { return nil }
        self.init(
            total: fit.footprintBytes, weights: fit.weightsBytes, context: fit.kvBudgetBytes,
            overhead: fit.overheadBytes, sequences: fit.kvSequences)
    }

    /// The whole sentence: "Reserves 9.83 GiB: 0.32 GiB weights + 8 GiB context for 32 parallel conversations + 1.5 GiB overhead".
    public var sentence: String {
        let context: String
        if let sequences, sequences > 0 {
            context = Loc.format(
                "%1$@ context for %2$lld parallel %3$@", Fmt.bytes(contextBytes), sequences,
                Loc.noun("%lld conversations", sequences))
        } else {
            context = Loc.format("%1$@ context", Fmt.bytes(contextBytes))
        }
        return Loc.format(
            "Reserves %1$@: %2$@ weights + %3$@ + %4$@ overhead", Fmt.bytes(totalBytes), Fmt.bytes(weightsBytes),
            context, Fmt.bytes(overheadBytes))
    }

    /// One short line for lists.
    public var compact: String {
        Loc.format(
            "Reserves %1$@: %2$@ weights + %3$@ context + %4$@ overhead", Fmt.bytes(totalBytes),
            Fmt.bytes(weightsBytes), Fmt.bytes(contextBytes), Fmt.bytes(overheadBytes))
    }

    /// The context reserve is the part a user can lower; worth pointing at when it is a real share.
    public var contextIsLowerable: Bool { (sequences ?? 0) > 1 && contextBytes > 0 }

    public static var limitsHint: String { Loc.tr("The context reserve can be lowered in Limits.") }
}

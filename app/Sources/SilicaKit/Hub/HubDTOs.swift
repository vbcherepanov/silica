import Foundation

// Wire types of the model hub (docs/gateway-spec.md, "Model hub"). Every enum decodes values it does not know to
// `.unknown`, and every field the gateway may leave out is optional, so a newer or older gateway never breaks a screen.

/// Weight format of a hub repository.
public enum HubFormat: String, Sendable, Codable, CaseIterable, Hashable {
    case mlx, gguf, other, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = HubFormat(rawValue: raw) ?? .unknown
    }

    public var title: String {
        switch self {
        case .mlx: "MLX"
        case .gguf: "GGUF"
        case .other: Loc.tr("Other format")
        case .unknown: Loc.tr("Unknown format")
        }
    }
}

/// Order of search results (`sort` of the search route).
public enum HubSort: String, Sendable, CaseIterable, Identifiable {
    case downloads, likes, updated, created, trending

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .downloads: Loc.tr("Most downloaded")
        case .likes: Loc.tr("Most liked")
        case .updated: Loc.tr("Recently updated")
        case .created: Loc.tr("Newest")
        case .trending: Loc.tr("Trending")
        }
    }
}

/// The gateway's verdict of a model against the memory limit. The same three answers it gives for local models:
/// fits now, fits after other models are unloaded, exceeds the limit.
public enum HubFitVerdict: Sendable, Equatable, Hashable {
    case fits, fitsAfterUnloading, exceedsLimit, unknown

    init(wire raw: String) {
        switch raw {
        case "fits", "fits_now": self = .fits
        case "fits_after_unloading", "fits_after_unload", "needs_unloading": self = .fitsAfterUnloading
        case "exceeds_limit", "too_large": self = .exceedsLimit
        default: self = .unknown
        }
    }
}

extension HubFitVerdict: Codable {
    public init(from decoder: any Decoder) throws {
        self.init(wire: try decoder.singleValueContainer().decode(String.self))
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .fits: try container.encode("fits")
        case .fitsAfterUnloading: try container.encode("fits_after_unloading")
        case .exceedsLimit: try container.encode("exceeds_limit")
        case .unknown: try container.encode("unknown")
        }
    }
}

public struct HubFit: Sendable, Codable, Equatable {
    public var verdict: HubFitVerdict
    public var footprintBytes: Int?
    public var limitBytes: Int?
    /// Memory that could be reserved when the gateway built the answer.
    public var freeBytes: Int?
    /// Parts of the footprint; nil when the gateway does not send them or the footprint is unknown.
    public var weightsBytes: Int?
    public var kvBudgetBytes: Int?
    public var overheadBytes: Int?
    public var kvSequences: Int?

    enum CodingKeys: String, CodingKey {
        case weightsBytes = "weights_bytes"
        case kvBudgetBytes = "kv_budget_bytes"
        case overheadBytes = "overhead_bytes"
        case kvSequences = "kv_sequences"
        case verdict
        case footprintBytes = "footprint_bytes"
        case limitBytes = "limit_bytes"
        case freeBytes = "free_bytes"
    }

    public init(
        verdict: HubFitVerdict, footprintBytes: Int? = nil, limitBytes: Int? = nil, freeBytes: Int? = nil,
        weightsBytes: Int? = nil, kvBudgetBytes: Int? = nil, overheadBytes: Int? = nil, kvSequences: Int? = nil
    ) {
        self.weightsBytes = weightsBytes
        self.kvBudgetBytes = kvBudgetBytes
        self.overheadBytes = overheadBytes
        self.kvSequences = kvSequences
        self.verdict = verdict
        self.footprintBytes = footprintBytes
        self.limitBytes = limitBytes
        self.freeBytes = freeBytes
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        verdict = try c.decodeIfPresent(HubFitVerdict.self, forKey: .verdict) ?? .unknown
        footprintBytes = try c.decodeIfPresent(Int.self, forKey: .footprintBytes)
        limitBytes = try c.decodeIfPresent(Int.self, forKey: .limitBytes)
        freeBytes = try c.decodeIfPresent(Int.self, forKey: .freeBytes)
        weightsBytes = try c.decodeIfPresent(Int.self, forKey: .weightsBytes)
        kvBudgetBytes = try c.decodeIfPresent(Int.self, forKey: .kvBudgetBytes)
        overheadBytes = try c.decodeIfPresent(Int.self, forKey: .overheadBytes)
        kvSequences = try c.decodeIfPresent(Int.self, forKey: .kvSequences)
    }
}

/// A repository of the hub as the search, detail and featured routes describe it.
public struct HubModel: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var author: String?
    public var name: String
    public var kind: ModelKind
    public var format: HubFormat
    public var quantization: String?
    public var pipelineTag: String?
    public var downloads: Int?
    public var likes: Int?
    public var lastModified: Date?
    public var license: String?
    public var gated: Bool
    public var sizeBytes: Int?
    public var weightsBytes: Int?
    /// Number of GGUF variants; 0 when the repository has none (then `sizeBytes` is what a download fetches).
    public var variantCount: Int
    public var fit: HubFit?
    public var installed: Bool
    public var installedAs: String?
    /// The gateway's verdict on whether the engine can run it; nil when an older gateway does not say.
    public var supportedFlag: Bool?
    /// Why the gateway calls it unsupported, in its own words.
    public var unsupportedReason: String?

    enum CodingKeys: String, CodingKey {
        case id, author, name, kind, format, quantization, downloads, likes, license, gated, fit, installed
        case supportedFlag = "supported"
        case unsupportedReason = "unsupported_reason"
        case pipelineTag = "pipeline_tag"
        case lastModified = "last_modified"
        case sizeBytes = "size_bytes"
        case weightsBytes = "weights_bytes"
        case variantCount = "variant_count"
        case installedAs = "installed_as"
    }

    public init(
        id: String, author: String? = nil, name: String? = nil, kind: ModelKind = .chat, format: HubFormat = .mlx,
        quantization: String? = nil, pipelineTag: String? = nil, downloads: Int? = nil, likes: Int? = nil,
        lastModified: Date? = nil, license: String? = nil, gated: Bool = false, sizeBytes: Int? = nil,
        weightsBytes: Int? = nil, variantCount: Int = 0, fit: HubFit? = nil, installed: Bool = false,
        installedAs: String? = nil
    ) {
        self.id = id
        self.author = author
        self.name = name ?? id.split(separator: "/").last.map(String.init) ?? id
        self.kind = kind
        self.format = format
        self.quantization = quantization
        self.pipelineTag = pipelineTag
        self.downloads = downloads
        self.likes = likes
        self.lastModified = lastModified
        self.license = license
        self.gated = gated
        self.sizeBytes = sizeBytes
        self.weightsBytes = weightsBytes
        self.variantCount = variantCount
        self.fit = fit
        self.installed = installed
        self.installedAs = installedAs
    }

    /// True when silica can run it: an MLX or GGUF repository of a kind it knows.
    public var isSupported: Bool { supportedFlag ?? ((format == .mlx || format == .gguf) && kind != .unknown) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        author = try c.decodeIfPresent(String.self, forKey: .author)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? id.split(separator: "/").last.map(String.init) ?? id
        kind = try c.decodeIfPresent(ModelKind.self, forKey: .kind) ?? .unknown
        format = try c.decodeIfPresent(HubFormat.self, forKey: .format) ?? .unknown
        quantization = try c.decodeIfPresent(String.self, forKey: .quantization)
        pipelineTag = try c.decodeIfPresent(String.self, forKey: .pipelineTag)
        downloads = try c.decodeIfPresent(Int.self, forKey: .downloads)
        likes = try c.decodeIfPresent(Int.self, forKey: .likes)
        lastModified = try c.decodeIfPresent(Date.self, forKey: .lastModified)
        license = try c.decodeIfPresent(String.self, forKey: .license)
        // The gateway sends a boolean; a hub-style "auto" / "manual" string would mean gated as well.
        if let flag = try? c.decodeIfPresent(Bool.self, forKey: .gated) {
            gated = flag
        } else if let text = try? c.decodeIfPresent(String.self, forKey: .gated) {
            gated = !text.isEmpty && text != "false"
        } else {
            gated = false
        }
        sizeBytes = try c.decodeIfPresent(Int.self, forKey: .sizeBytes)
        weightsBytes = try c.decodeIfPresent(Int.self, forKey: .weightsBytes)
        variantCount = try c.decodeIfPresent(Int.self, forKey: .variantCount) ?? 0
        fit = try c.decodeIfPresent(HubFit.self, forKey: .fit)
        installed = try c.decodeIfPresent(Bool.self, forKey: .installed) ?? false
        installedAs = try c.decodeIfPresent(String.self, forKey: .installedAs)
        supportedFlag = try c.decodeIfPresent(Bool.self, forKey: .supportedFlag)
        unsupportedReason = try c.decodeIfPresent(String.self, forKey: .unsupportedReason)
    }

    /// Address of the repository page in a browser; nil when the id is not `owner/name`.
    public func pageURL(base: URL) -> URL? {
        let parts = id.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        return base.appending(path: id)
    }
}

public struct HubSearchPage: Sendable, Codable, Equatable {
    public var results: [HubModel]
    public var nextCursor: String?
    /// False when some size lookups failed; the page is complete otherwise.
    public var sizesComplete: Bool

    enum CodingKeys: String, CodingKey {
        case results
        case nextCursor = "next_cursor"
        case sizesComplete = "sizes_complete"
    }

    public init(results: [HubModel], nextCursor: String? = nil, sizesComplete: Bool = true) {
        self.results = results
        self.nextCursor = nextCursor
        self.sizesComplete = sizesComplete
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        results = try c.decodeIfPresent([HubModel].self, forKey: .results) ?? []
        let cursor = try c.decodeIfPresent(String.self, forKey: .nextCursor)
        nextCursor = cursor?.isEmpty == false ? cursor : nil
        sizesComplete = try c.decodeIfPresent(Bool.self, forKey: .sizesComplete) ?? true
    }
}

public struct HubFile: Sendable, Codable, Equatable, Identifiable {
    public var path: String
    public var sizeBytes: Int?
    public var sha256: String?
    public var lfs: Bool
    public var id: String { path }

    enum CodingKeys: String, CodingKey {
        case path, sha256, lfs
        case sizeBytes = "size_bytes"
    }

    public init(path: String, sizeBytes: Int? = nil, sha256: String? = nil, lfs: Bool = false) {
        self.path = path
        self.sizeBytes = sizeBytes
        self.sha256 = sha256
        self.lfs = lfs
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        path = try c.decode(String.self, forKey: .path)
        sizeBytes = try c.decodeIfPresent(Int.self, forKey: .sizeBytes)
        sha256 = try c.decodeIfPresent(String.self, forKey: .sha256)
        lfs = try c.decodeIfPresent(Bool.self, forKey: .lfs) ?? false
    }
}

/// One quantization of a GGUF repository.
public struct HubVariant: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var quantization: String?
    public var files: [String]
    public var sizeBytes: Int?
    public var weightsBytes: Int?
    public var fit: HubFit?

    enum CodingKeys: String, CodingKey {
        case id, quantization, files, fit
        case sizeBytes = "size_bytes"
        case weightsBytes = "weights_bytes"
    }

    public init(
        id: String, quantization: String? = nil, files: [String] = [], sizeBytes: Int? = nil,
        weightsBytes: Int? = nil, fit: HubFit? = nil
    ) {
        self.id = id
        self.quantization = quantization
        self.files = files
        self.sizeBytes = sizeBytes
        self.weightsBytes = weightsBytes
        self.fit = fit
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        quantization = try c.decodeIfPresent(String.self, forKey: .quantization)
        files = try c.decodeIfPresent([String].self, forKey: .files) ?? []
        sizeBytes = try c.decodeIfPresent(Int.self, forKey: .sizeBytes)
        weightsBytes = try c.decodeIfPresent(Int.self, forKey: .weightsBytes)
        fit = try c.decodeIfPresent(HubFit.self, forKey: .fit)
    }
}

/// `GET /admin/api/hub/models/{owner}/{name}`: the search entry plus commit, files and variants.
public struct HubModelDetail: Sendable, Codable, Equatable {
    public var model: HubModel
    public var revision: String
    public var commit: String?
    public var files: [HubFile]
    public var variants: [HubVariant]

    enum CodingKeys: String, CodingKey { case revision, commit, files, variants }

    public init(
        model: HubModel, revision: String = "main", commit: String? = nil, files: [HubFile] = [],
        variants: [HubVariant] = []
    ) {
        self.model = model
        self.revision = revision
        self.commit = commit
        self.files = files
        self.variants = variants
    }

    public init(from decoder: any Decoder) throws {
        model = try HubModel(from: decoder)
        let c = try decoder.container(keyedBy: CodingKeys.self)
        revision = try c.decodeIfPresent(String.self, forKey: .revision) ?? "main"
        commit = try c.decodeIfPresent(String.self, forKey: .commit)
        files = try c.decodeIfPresent([HubFile].self, forKey: .files) ?? []
        variants = try c.decodeIfPresent([HubVariant].self, forKey: .variants) ?? []
    }

    public func encode(to encoder: any Encoder) throws {
        try model.encode(to: encoder)
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(revision, forKey: .revision)
        try c.encodeIfPresent(commit, forKey: .commit)
        try c.encode(files, forKey: .files)
        try c.encode(variants, forKey: .variants)
    }
}

/// A "verified with silica" entry: a search entry plus the selection a download of it must use.
public struct HubFeaturedEntry: Sendable, Codable, Equatable, Identifiable {
    public var model: HubModel
    public var note: String?
    /// Empty when the repository has no variants.
    public var variant: String?
    public var files: [String]
    /// False when the entry only has its static data (the hub could not be reached).
    public var live: Bool
    public var id: String { model.id }

    enum CodingKeys: String, CodingKey { case note, variant, files, live }

    public init(model: HubModel, note: String? = nil, variant: String? = nil, files: [String] = [], live: Bool = true) {
        self.model = model
        self.note = note
        self.variant = variant
        self.files = files
        self.live = live
    }

    public init(from decoder: any Decoder) throws {
        model = try HubModel(from: decoder)
        let c = try decoder.container(keyedBy: CodingKeys.self)
        note = try c.decodeIfPresent(String.self, forKey: .note)
        let variant = try c.decodeIfPresent(String.self, forKey: .variant)
        self.variant = variant?.isEmpty == false ? variant : nil
        files = try c.decodeIfPresent([String].self, forKey: .files) ?? []
        live = try c.decodeIfPresent(Bool.self, forKey: .live) ?? true
    }

    public func encode(to encoder: any Encoder) throws {
        try model.encode(to: encoder)
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(note, forKey: .note)
        try c.encode(variant ?? "", forKey: .variant)
        try c.encode(files, forKey: .files)
        try c.encode(live, forKey: .live)
    }
}

public struct HubFeatured: Sendable, Codable, Equatable {
    public var models: [HubFeaturedEntry]
    public var offline: Bool

    public init(models: [HubFeaturedEntry], offline: Bool = false) {
        self.models = models
        self.offline = offline
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        models = try c.decodeIfPresent([HubFeaturedEntry].self, forKey: .models) ?? []
        offline = try c.decodeIfPresent(Bool.self, forKey: .offline) ?? false
    }

    enum CodingKeys: String, CodingKey { case models, offline }
}

/// Where the hub token comes from; never the token itself.
public enum HubTokenSource: String, Sendable, Codable, Equatable {
    case file, env, none, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = HubTokenSource(rawValue: raw) ?? .unknown
    }
}

public struct HubTokenStatus: Sendable, Codable, Equatable {
    public var configured: Bool
    public var source: HubTokenSource

    public init(configured: Bool, source: HubTokenSource) {
        self.configured = configured
        self.source = source
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        configured = try c.decodeIfPresent(Bool.self, forKey: .configured) ?? false
        source = try c.decodeIfPresent(HubTokenSource.self, forKey: .source) ?? .none
    }

    enum CodingKeys: String, CodingKey { case configured, source }
}

/// `GET /admin/api/hub`.
public struct HubStatus: Sendable, Codable, Equatable {
    public var baseURL: String
    public var downloadsEnabled: Bool
    public var modelsDir: String?
    public var token: HubTokenStatus
    /// The disk rule of the gateway for the models volume: a download of N bytes needs `free >= N + reserved + minFree`.
    public var freeBytes: Int?
    public var minFreeBytes: Int?
    /// What queued and running downloads still have to write.
    public var reservedBytes: Int?

    enum CodingKeys: String, CodingKey {
        case token
        case reservedBytes = "reserved_bytes"
        case baseURL = "base_url"
        case downloadsEnabled = "downloads_enabled"
        case modelsDir = "models_dir"
        case freeBytes = "free_bytes"
        case minFreeBytes = "min_free_bytes"
    }

    public init(
        baseURL: String, downloadsEnabled: Bool, modelsDir: String?, token: HubTokenStatus,
        freeBytes: Int? = nil, minFreeBytes: Int? = nil, reservedBytes: Int? = nil
    ) {
        self.reservedBytes = reservedBytes
        self.baseURL = baseURL
        self.downloadsEnabled = downloadsEnabled
        self.modelsDir = modelsDir
        self.token = token
        self.freeBytes = freeBytes
        self.minFreeBytes = minFreeBytes
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        baseURL = try c.decodeIfPresent(String.self, forKey: .baseURL) ?? ""
        downloadsEnabled = try c.decodeIfPresent(Bool.self, forKey: .downloadsEnabled) ?? false
        let dir = try c.decodeIfPresent(String.self, forKey: .modelsDir)
        modelsDir = dir?.isEmpty == false ? dir : nil
        token =
            try c.decodeIfPresent(HubTokenStatus.self, forKey: .token)
            ?? HubTokenStatus(configured: false, source: .none)
        freeBytes = try c.decodeIfPresent(Int.self, forKey: .freeBytes)
        minFreeBytes = try c.decodeIfPresent(Int.self, forKey: .minFreeBytes)
        reservedBytes = try c.decodeIfPresent(Int.self, forKey: .reservedBytes)
    }
}

// MARK: - Downloads

public enum DownloadState: String, Sendable, Codable, CaseIterable {
    case queued, running, paused, completed, failed, cancelled, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = DownloadState(rawValue: raw) ?? .unknown
    }

    /// Still moving, or waiting for its turn; the menu-bar panel counts these.
    public var isActive: Bool { self == .queued || self == .running }

    /// Over for good: it can be forgotten (`remove`).
    public var isFinished: Bool { self == .completed || self == .cancelled }
}

public enum DownloadPhase: String, Sendable, Codable {
    case preparing, downloading, verifying, waiting, installing, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = DownloadPhase(rawValue: raw) ?? .unknown
    }
}

public enum DownloadFileState: String, Sendable, Codable {
    case pending, downloading, done, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = DownloadFileState(rawValue: raw) ?? .unknown
    }
}

public struct DownloadError: Sendable, Codable, Equatable {
    public var code: String
    public var message: String

    public init(code: String, message: String) {
        self.code = code
        self.message = message
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        code = try c.decodeIfPresent(String.self, forKey: .code) ?? ""
        message = try c.decodeIfPresent(String.self, forKey: .message) ?? ""
    }

    enum CodingKeys: String, CodingKey { case code, message }
}

public struct DownloadFile: Sendable, Codable, Equatable, Identifiable {
    public var path: String
    public var sizeBytes: Int
    public var doneBytes: Int
    public var state: DownloadFileState
    public var id: String { path }

    enum CodingKeys: String, CodingKey {
        case path, state
        case sizeBytes = "size_bytes"
        case doneBytes = "done_bytes"
    }

    public init(path: String, sizeBytes: Int, doneBytes: Int, state: DownloadFileState) {
        self.path = path
        self.sizeBytes = sizeBytes
        self.doneBytes = doneBytes
        self.state = state
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        path = try c.decode(String.self, forKey: .path)
        sizeBytes = try c.decodeIfPresent(Int.self, forKey: .sizeBytes) ?? 0
        doneBytes = try c.decodeIfPresent(Int.self, forKey: .doneBytes) ?? 0
        state = try c.decodeIfPresent(DownloadFileState.self, forKey: .state) ?? .unknown
    }
}

/// A download job. The server owns it: the app only reads and steers it.
public struct Download: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var repo: String
    public var revision: String?
    public var commit: String?
    public var name: String
    public var variant: String?
    public var state: DownloadState
    public var phase: DownloadPhase?
    public var error: DownloadError?
    /// Paused because the gateway stopped while it ran.
    public var interrupted: Bool
    public var totalBytes: Int
    public var doneBytes: Int
    public var speedBps: Double?
    public var etaMs: Double?
    public var filesTotal: Int
    public var filesDone: Int
    public var attempt: Int
    public var retryAt: Date?
    public var createdAt: Date?
    public var updatedAt: Date?
    public var finishedAt: Date?
    public var installedAs: String?
    /// Only the detail view carries the files.
    public var files: [DownloadFile]?

    enum CodingKeys: String, CodingKey {
        case id, repo, revision, commit, name, variant, state, phase, error, interrupted, attempt, files
        case totalBytes = "total_bytes"
        case doneBytes = "done_bytes"
        case speedBps = "speed_bps"
        case etaMs = "eta_ms"
        case filesTotal = "files_total"
        case filesDone = "files_done"
        case retryAt = "retry_at"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case finishedAt = "finished_at"
        case installedAs = "installed_as"
    }

    public init(
        id: String, repo: String, name: String? = nil, revision: String? = "main", commit: String? = nil,
        variant: String? = nil, state: DownloadState = .queued, phase: DownloadPhase? = nil,
        error: DownloadError? = nil, interrupted: Bool = false, totalBytes: Int = 0, doneBytes: Int = 0,
        speedBps: Double? = nil, etaMs: Double? = nil, filesTotal: Int = 0, filesDone: Int = 0, attempt: Int = 0,
        retryAt: Date? = nil, createdAt: Date? = nil, updatedAt: Date? = nil, finishedAt: Date? = nil,
        installedAs: String? = nil, files: [DownloadFile]? = nil
    ) {
        self.id = id
        self.repo = repo
        self.name = name ?? repo.split(separator: "/").last.map(String.init) ?? repo
        self.revision = revision
        self.commit = commit
        self.variant = variant
        self.state = state
        self.phase = phase
        self.error = error
        self.interrupted = interrupted
        self.totalBytes = totalBytes
        self.doneBytes = doneBytes
        self.speedBps = speedBps
        self.etaMs = etaMs
        self.filesTotal = filesTotal
        self.filesDone = filesDone
        self.attempt = attempt
        self.retryAt = retryAt
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.finishedAt = finishedAt
        self.installedAs = installedAs
        self.files = files
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        repo = try c.decode(String.self, forKey: .repo)
        revision = try c.decodeIfPresent(String.self, forKey: .revision)
        commit = try c.decodeIfPresent(String.self, forKey: .commit)
        name =
            try c.decodeIfPresent(String.self, forKey: .name) ?? repo.split(separator: "/").last.map(String.init)
            ?? repo
        variant = try c.decodeIfPresent(String.self, forKey: .variant)
        state = try c.decodeIfPresent(DownloadState.self, forKey: .state) ?? .unknown
        phase = try c.decodeIfPresent(DownloadPhase.self, forKey: .phase)
        error = try c.decodeIfPresent(DownloadError.self, forKey: .error)
        interrupted = try c.decodeIfPresent(Bool.self, forKey: .interrupted) ?? false
        totalBytes = try c.decodeIfPresent(Int.self, forKey: .totalBytes) ?? 0
        doneBytes = try c.decodeIfPresent(Int.self, forKey: .doneBytes) ?? 0
        speedBps = try c.decodeIfPresent(Double.self, forKey: .speedBps)
        etaMs = try c.decodeIfPresent(Double.self, forKey: .etaMs)
        filesTotal = try c.decodeIfPresent(Int.self, forKey: .filesTotal) ?? 0
        filesDone = try c.decodeIfPresent(Int.self, forKey: .filesDone) ?? 0
        attempt = try c.decodeIfPresent(Int.self, forKey: .attempt) ?? 0
        retryAt = try c.decodeIfPresent(Date.self, forKey: .retryAt)
        createdAt = try c.decodeIfPresent(Date.self, forKey: .createdAt)
        updatedAt = try c.decodeIfPresent(Date.self, forKey: .updatedAt)
        finishedAt = try c.decodeIfPresent(Date.self, forKey: .finishedAt)
        installedAs = try c.decodeIfPresent(String.self, forKey: .installedAs)
        files = try c.decodeIfPresent([DownloadFile].self, forKey: .files)
    }
}

/// `data:` of the `downloads` event and the answer of the list route.
struct DownloadsEnvelope: Codable {
    var downloads: [Download]

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        downloads = try c.decodeIfPresent([Download].self, forKey: .downloads) ?? []
    }

    enum CodingKeys: String, CodingKey { case downloads }
}

/// Body of `POST /admin/api/hub/downloads`; only `repo` is required.
public struct DownloadRequest: Sendable, Codable, Equatable {
    public var repo: String
    public var revision: String?
    public var variant: String?
    public var files: [String]
    public var name: String?
    /// The user confirmed downloading a repository the engine cannot run.
    public var allowUnsupported = false

    public init(
        repo: String, revision: String? = nil, variant: String? = nil, files: [String] = [], name: String? = nil,
        allowUnsupported: Bool = false
    ) {
        self.allowUnsupported = allowUnsupported
        self.repo = repo
        self.revision = revision
        self.variant = variant
        self.files = files
        self.name = name
    }

    enum CodingKeys: String, CodingKey {
        case repo, revision, variant, files, name
        case allowUnsupported = "allow_unsupported"
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(repo, forKey: .repo)
        try c.encodeIfPresent(revision, forKey: .revision)
        try c.encodeIfPresent(variant, forKey: .variant)
        if !files.isEmpty { try c.encode(files, forKey: .files) }
        try c.encodeIfPresent(name, forKey: .name)
        if allowUnsupported { try c.encode(true, forKey: .allowUnsupported) }
    }
}

/// Search parameters of `GET /admin/api/hub/search`.
public struct HubSearchQuery: Sendable, Equatable {
    public static let defaultLimit = 20
    /// Search parameter that opts out of the gateway's "supported models only" default (`supported=false`).
    public static let supportedParameter = "supported"

    public var text = ""
    public var kind: ModelKind?
    public var format: HubFormat?
    public var sort: HubSort = .downloads
    public var limit = HubSearchQuery.defaultLimit
    public var cursor: String?
    /// Also list models the gateway cannot run (other formats, unknown kinds); the gateway hides them by default.
    public var includeUnsupported = false

    public init(
        text: String = "", kind: ModelKind? = nil, format: HubFormat? = nil, sort: HubSort = .downloads,
        limit: Int = HubSearchQuery.defaultLimit, cursor: String? = nil, includeUnsupported: Bool = false
    ) {
        self.includeUnsupported = includeUnsupported
        self.text = text
        self.kind = kind
        self.format = format
        self.sort = sort
        self.limit = limit
        self.cursor = cursor
    }
}

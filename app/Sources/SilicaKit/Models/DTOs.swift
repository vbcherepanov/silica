import Foundation

/// Lifecycle state of a model; values the app does not know decode to `.unknown`.
public enum ModelState: String, Sendable, Codable, CaseIterable {
    case unloaded, loading, ready, draining, stopping, failed, unavailable, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = ModelState(rawValue: raw) ?? .unknown
    }
}

public enum ModelSource: String, Sendable, Codable {
    case config, discovered, cli, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = ModelSource(rawValue: raw) ?? .unknown
    }
}

public enum RequestState: String, Sendable, Codable, CaseIterable {
    case queued, running, done, error, cancelled
    /// Answered from the response cache: no model ran.
    case cached
    case unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = RequestState(rawValue: raw) ?? .unknown
    }
}

/// What the response cache did with a request (`cache` of a journal entry); `absent` when it took no part.
public enum RequestCacheOutcome: String, Sendable, Codable, Equatable {
    case hit, stored, bypass, absent, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = raw.isEmpty ? .absent : (RequestCacheOutcome(rawValue: raw) ?? .unknown)
    }
}

public enum RequestRoute: String, Sendable, Codable {
    case chat, completion, completions, embeddings, rerank, transcription, speech, separation, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = RequestRoute(rawValue: raw) ?? .unknown
    }
}

public struct HostInfo: Sendable, Codable, Equatable {
    public var chip: String
    public var memoryTotalBytes: Int

    enum CodingKeys: String, CodingKey {
        case chip
        case memoryTotalBytes = "memory_total_bytes"
    }

    public init(chip: String, memoryTotalBytes: Int) {
        self.chip = chip
        self.memoryTotalBytes = memoryTotalBytes
    }
}

public struct MemoryInfo: Sendable, Codable, Equatable {
    public var limitBytes: Int
    public var reservedBytes: Int
    public var engineActiveBytes: Int
    /// Absent on gateways older than the swap check; 0 means the check is disabled.
    public var swapLimitBytes: Int?
    /// Sum of the real process footprints of all engines; absent on older gateways.
    public var engineFootprintBytes: Int?
    /// Sum of bytes the kernel keeps compressed or swapped out; absent on older gateways.
    public var engineSwappedBytes: Int?

    enum CodingKeys: String, CodingKey {
        case limitBytes = "limit_bytes"
        case reservedBytes = "reserved_bytes"
        case engineActiveBytes = "engine_active_bytes"
        case swapLimitBytes = "swap_limit_bytes"
        case engineFootprintBytes = "engine_footprint_bytes"
        case engineSwappedBytes = "engine_swapped_bytes"
    }

    public init(
        limitBytes: Int, reservedBytes: Int, engineActiveBytes: Int,
        swapLimitBytes: Int? = nil, engineFootprintBytes: Int? = nil, engineSwappedBytes: Int? = nil
    ) {
        self.limitBytes = limitBytes
        self.reservedBytes = reservedBytes
        self.engineActiveBytes = engineActiveBytes
        self.swapLimitBytes = swapLimitBytes
        self.engineFootprintBytes = engineFootprintBytes
        self.engineSwappedBytes = engineSwappedBytes
    }
}

public struct Totals: Sendable, Codable, Equatable {
    public var running: Int
    public var waiting: Int
    public var requestsTotal: Int
    public var errorsTotal: Int
    public var promptTokensTotal: Int
    public var generationTokensTotal: Int
    public var tokensPerSecond: Double
    public var requestsPerSecond: Double

    enum CodingKeys: String, CodingKey {
        case running, waiting
        case requestsTotal = "requests_total"
        case errorsTotal = "errors_total"
        case promptTokensTotal = "prompt_tokens_total"
        case generationTokensTotal = "generation_tokens_total"
        case tokensPerSecond = "tokens_per_second"
        case requestsPerSecond = "requests_per_second"
    }

    public init(
        running: Int, waiting: Int, requestsTotal: Int, errorsTotal: Int, promptTokensTotal: Int,
        generationTokensTotal: Int, tokensPerSecond: Double, requestsPerSecond: Double
    ) {
        self.running = running
        self.waiting = waiting
        self.requestsTotal = requestsTotal
        self.errorsTotal = errorsTotal
        self.promptTokensTotal = promptTokensTotal
        self.generationTokensTotal = generationTokensTotal
        self.tokensPerSecond = tokensPerSecond
        self.requestsPerSecond = requestsPerSecond
    }
}

public struct Overview: Sendable, Codable, Equatable {
    public var version: String
    public var startedAt: Date?
    public var uptimeMs: Double
    public var host: HostInfo
    public var memory: MemoryInfo
    public var totals: Totals
    public var defaultModel: String?
    public var authRequired: Bool

    enum CodingKeys: String, CodingKey {
        case version, host, memory, totals
        case startedAt = "started_at"
        case uptimeMs = "uptime_ms"
        case defaultModel = "default_model"
        case authRequired = "auth_required"
    }

    public init(
        version: String, startedAt: Date?, uptimeMs: Double, host: HostInfo, memory: MemoryInfo,
        totals: Totals, defaultModel: String?, authRequired: Bool
    ) {
        self.version = version
        self.startedAt = startedAt
        self.uptimeMs = uptimeMs
        self.host = host
        self.memory = memory
        self.totals = totals
        self.defaultModel = defaultModel
        self.authRequired = authRequired
    }
}

public struct Capabilities: Sendable, Codable, Equatable {
    public var chatTemplate: Bool
    public var thinking: Bool
    public var toolCalling: Bool

    enum CodingKeys: String, CodingKey {
        case chatTemplate = "chat_template"
        case thinking
        case toolCalling = "tool_calling"
    }

    public init(chatTemplate: Bool = false, thinking: Bool = false, toolCalling: Bool = false) {
        self.chatTemplate = chatTemplate
        self.thinking = thinking
        self.toolCalling = toolCalling
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        chatTemplate = try c.decodeIfPresent(Bool.self, forKey: .chatTemplate) ?? false
        thinking = try c.decodeIfPresent(Bool.self, forKey: .thinking) ?? false
        toolCalling = try c.decodeIfPresent(Bool.self, forKey: .toolCalling) ?? false
    }
}

/// Last `stats` event of the engine (docs/wire-protocol.md), passed through by the gateway.
/// Fields the engine does not send decode as 0.
public struct EngineStats: Sendable, Codable, Equatable {
    public var running = 0
    public var waiting = 0
    public var lanes = 0
    public var kvUsedBytes = 0
    public var kvBudgetBytes = 0
    public var activeMemoryBytes = 0
    public var peakMemoryBytes = 0
    public var mlxCacheBytes = 0
    public var prefixRamBytes = 0
    public var prefixRamEntries = 0
    public var prefixDiskBytes = 0
    public var prefixDiskEntries = 0
    public var prefixQueriesTotal = 0
    public var prefixHitsTotal = 0
    public var prefixCachedTokensTotal = 0
    public var spillsTotal = 0
    public var diskLoadsTotal = 0
    public var preemptionsTotal = 0
    public var promptTokensTotal = 0
    public var generationTokensTotal = 0
    public var stepsTotal = 0
    public var lastStepMs: Double = 0

    enum CodingKeys: String, CodingKey {
        case running, waiting, lanes
        case kvUsedBytes = "kv_used_bytes"
        case kvBudgetBytes = "kv_budget_bytes"
        case activeMemoryBytes = "active_memory_bytes"
        case peakMemoryBytes = "peak_memory_bytes"
        case mlxCacheBytes = "mlx_cache_bytes"
        case prefixRamBytes = "prefix_ram_bytes"
        case prefixRamEntries = "prefix_ram_entries"
        case prefixDiskBytes = "prefix_disk_bytes"
        case prefixDiskEntries = "prefix_disk_entries"
        case prefixQueriesTotal = "prefix_queries_total"
        case prefixHitsTotal = "prefix_hits_total"
        case prefixCachedTokensTotal = "prefix_cached_tokens_total"
        case spillsTotal = "spills_total"
        case diskLoadsTotal = "disk_loads_total"
        case preemptionsTotal = "preemptions_total"
        case promptTokensTotal = "prompt_tokens_total"
        case generationTokensTotal = "generation_tokens_total"
        case stepsTotal = "steps_total"
        case lastStepMs = "last_step_ms"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func int(_ key: CodingKeys) throws -> Int { try c.decodeIfPresent(Int.self, forKey: key) ?? 0 }
        running = try int(.running)
        waiting = try int(.waiting)
        lanes = try int(.lanes)
        kvUsedBytes = try int(.kvUsedBytes)
        kvBudgetBytes = try int(.kvBudgetBytes)
        activeMemoryBytes = try int(.activeMemoryBytes)
        peakMemoryBytes = try int(.peakMemoryBytes)
        mlxCacheBytes = try int(.mlxCacheBytes)
        prefixRamBytes = try int(.prefixRamBytes)
        prefixRamEntries = try int(.prefixRamEntries)
        prefixDiskBytes = try int(.prefixDiskBytes)
        prefixDiskEntries = try int(.prefixDiskEntries)
        prefixQueriesTotal = try int(.prefixQueriesTotal)
        prefixHitsTotal = try int(.prefixHitsTotal)
        prefixCachedTokensTotal = try int(.prefixCachedTokensTotal)
        spillsTotal = try int(.spillsTotal)
        diskLoadsTotal = try int(.diskLoadsTotal)
        preemptionsTotal = try int(.preemptionsTotal)
        promptTokensTotal = try int(.promptTokensTotal)
        generationTokensTotal = try int(.generationTokensTotal)
        stepsTotal = try int(.stepsTotal)
        lastStepMs = try c.decodeIfPresent(Double.self, forKey: .lastStepMs) ?? 0
    }
}

public struct Model: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var path: String
    public var aliases: [String]
    public var source: ModelSource
    public var state: ModelState
    public var pinned: Bool
    public var isDefault: Bool
    public var error: String?
    public var weightsBytes: Int
    /// Memory reservation of the model.
    public var footprintBytes: Int
    /// Real footprint of the model process now; absent on older gateways.
    public var footprintActualBytes: Int?
    /// Compressed or swapped out bytes of the process; absent on older gateways.
    public var swappedBytes: Int?
    /// Kernel ceiling of the process, 0 when not loaded; absent on older gateways.
    public var hardLimitBytes: Int?
    public var kvBudgetBytes: Int
    /// Loading overhead, scratch and process overhead inside the footprint; absent on older gateways.
    public var overheadBytes: Int?
    /// Parallel sequences the working-memory budget is sized for; absent on older gateways.
    public var kvSequences: Int?
    public var maxModelLen: Int
    public var maxNumSeqs: Int
    public var idleTtlMs: Double?
    public var loadedAt: Date?
    public var lastUsedAt: Date?
    public var loadMs: Double?
    public var inflight: Int
    public var waiting: Int
    public var tokensPerSecond: Double
    public var capabilities: Capabilities
    public var engine: EngineStats?
    /// What the model does. Gateways without model kinds do not send it, and every model is then a chat model.
    public var reportedKind: ModelKind?
    public var kind: ModelKind {
        get { reportedKind ?? .chat }
        set { reportedKind = newValue }
    }
    /// Limits of a non-chat model (`modality` of the admin view); nil until the model is probed or loaded.
    public var modality: ModalityCaps?
    /// Kinds this model is the server's default for (`chat`, `tts`, ...); absent on older gateways.
    public var defaultFor: [String]?

    enum CodingKeys: String, CodingKey {
        case id, path, aliases, source, state, pinned, error, inflight, waiting, capabilities, engine, modality
        case defaultFor = "default_for"
        case reportedKind = "kind"
        case isDefault = "is_default"
        case weightsBytes = "weights_bytes"
        case footprintBytes = "footprint_bytes"
        case footprintActualBytes = "footprint_actual_bytes"
        case swappedBytes = "swapped_bytes"
        case hardLimitBytes = "hard_limit_bytes"
        case kvBudgetBytes = "kv_budget_bytes"
        case overheadBytes = "overhead_bytes"
        case kvSequences = "kv_sequences"
        case maxModelLen = "max_model_len"
        case maxNumSeqs = "max_num_seqs"
        case idleTtlMs = "idle_ttl_ms"
        case loadedAt = "loaded_at"
        case lastUsedAt = "last_used_at"
        case loadMs = "load_ms"
        case tokensPerSecond = "tokens_per_second"
    }

    public init(
        id: String, path: String = "", aliases: [String] = [], source: ModelSource = .config,
        state: ModelState = .unloaded, pinned: Bool = false, isDefault: Bool = false, error: String? = nil,
        weightsBytes: Int = 0, footprintBytes: Int = 0, footprintActualBytes: Int? = nil,
        swappedBytes: Int? = nil, hardLimitBytes: Int? = nil, kvBudgetBytes: Int = 0, maxModelLen: Int = 0,
        maxNumSeqs: Int = 0, idleTtlMs: Double? = nil, loadedAt: Date? = nil, lastUsedAt: Date? = nil,
        loadMs: Double? = nil, inflight: Int = 0, waiting: Int = 0, tokensPerSecond: Double = 0,
        capabilities: Capabilities = Capabilities(), engine: EngineStats? = nil, kind: ModelKind = .chat,
        modality: ModalityCaps? = nil
    ) {
        reportedKind = kind
        self.modality = modality
        self.id = id
        self.path = path
        self.aliases = aliases
        self.source = source
        self.state = state
        self.pinned = pinned
        self.isDefault = isDefault
        self.error = error
        self.weightsBytes = weightsBytes
        self.footprintBytes = footprintBytes
        self.footprintActualBytes = footprintActualBytes
        self.swappedBytes = swappedBytes
        self.hardLimitBytes = hardLimitBytes
        self.kvBudgetBytes = kvBudgetBytes
        self.maxModelLen = maxModelLen
        self.maxNumSeqs = maxNumSeqs
        self.idleTtlMs = idleTtlMs
        self.loadedAt = loadedAt
        self.lastUsedAt = lastUsedAt
        self.loadMs = loadMs
        self.inflight = inflight
        self.waiting = waiting
        self.tokensPerSecond = tokensPerSecond
        self.capabilities = capabilities
        self.engine = engine
    }
}

public struct Snapshot: Sendable, Codable, Equatable {
    public var overview: Overview
    public var models: [Model]

    public init(overview: Overview, models: [Model]) {
        self.overview = overview
        self.models = models
    }
}

public struct RequestRecord: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var model: String
    public var route: RequestRoute
    public var stream: Bool
    public var state: RequestState
    public var startedAt: Date?
    public var queueMs: Double?
    public var ttftMs: Double?
    public var durationMs: Double?
    public var promptTokens: Int?
    public var cachedTokens: Int?
    public var completionTokens: Int?
    public var tokensPerSecond: Double?
    public var finishReason: String?
    public var error: String?
    /// Name the client sent; present on gateways with routing rules.
    public var requestedModel: String?
    /// Id of the routing rule that chose the model, if one did.
    public var rule: String?
    /// Token that made the request and its label (the `client` of routing rules); absent when no token was used.
    public var tokenID: String?
    public var client: String?
    /// Kind of the model that served the request; absent on gateways without model kinds (then it was a chat).
    public var modality: ModelKind?
    /// What a non-chat request processed: texts or documents, seconds of audio in and out, characters.
    public var items: Int?
    public var audioInSeconds: Double?
    public var audioOutSeconds: Double?
    public var chars: Int?
    /// What the response cache did; nil on gateways without the cache.
    public var cache: RequestCacheOutcome?

    /// True when the answer came from the response cache.
    public var isCacheHit: Bool { cache == .hit || state == .cached }

    /// Kind of the request for display and filtering: the reported one, or the route's when the gateway sent none.
    public var kind: ModelKind {
        if let modality, modality != .unknown { return modality }
        switch route {
        case .embeddings: return .embedding
        case .rerank: return .rerank
        case .transcription: return .asr
        case .speech: return .tts
        case .separation: return .separation
        case .chat, .completion, .completions: return modality ?? .chat
        case .unknown: return modality ?? .unknown
        }
    }

    enum CodingKeys: String, CodingKey {
        case id, model, route, stream, state, error, rule, client, modality, items, chars, cache
        case audioInSeconds = "audio_in_seconds"
        case audioOutSeconds = "audio_out_seconds"
        case tokenID = "token_id"
        case requestedModel = "requested_model"
        case startedAt = "started_at"
        case queueMs = "queue_ms"
        case ttftMs = "ttft_ms"
        case durationMs = "duration_ms"
        case promptTokens = "prompt_tokens"
        case cachedTokens = "cached_tokens"
        case completionTokens = "completion_tokens"
        case tokensPerSecond = "tokens_per_second"
        case finishReason = "finish_reason"
    }

    public init(
        id: String, model: String, route: RequestRoute = .chat, stream: Bool = false,
        state: RequestState = .done, startedAt: Date? = nil, queueMs: Double? = nil, ttftMs: Double? = nil,
        durationMs: Double? = nil, promptTokens: Int? = nil, cachedTokens: Int? = nil,
        completionTokens: Int? = nil, tokensPerSecond: Double? = nil, finishReason: String? = nil,
        error: String? = nil, requestedModel: String? = nil, rule: String? = nil, tokenID: String? = nil,
        client: String? = nil, modality: ModelKind? = nil, items: Int? = nil, audioInSeconds: Double? = nil,
        audioOutSeconds: Double? = nil, chars: Int? = nil, cache: RequestCacheOutcome? = nil
    ) {
        self.cache = cache
        self.modality = modality
        self.items = items
        self.audioInSeconds = audioInSeconds
        self.audioOutSeconds = audioOutSeconds
        self.chars = chars
        self.id = id
        self.model = model
        self.route = route
        self.stream = stream
        self.state = state
        self.startedAt = startedAt
        self.queueMs = queueMs
        self.ttftMs = ttftMs
        self.durationMs = durationMs
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.completionTokens = completionTokens
        self.tokensPerSecond = tokensPerSecond
        self.finishReason = finishReason
        self.error = error
        self.requestedModel = requestedModel
        self.rule = rule
        self.tokenID = tokenID
        self.client = client
    }
}

struct ModelsResponse: Codable { var models: [Model] }
struct RequestsResponse: Codable { var requests: [RequestRecord] }
struct StateResponse: Codable { var state: ModelState }
struct ErrorEnvelope: Codable {
    struct Body: Codable {
        var code: String?
        var message: String?
        var fields: [FieldError]?
    }
    var error: Body
}

public struct RescanResult: Sendable, Codable, Equatable {
    public var added: [String]
    public var removed: [String]

    public init(added: [String], removed: [String]) {
        self.added = added
        self.removed = removed
    }
}

/// One item of the `/admin/api/events` stream.
public enum AdminStreamEvent: Sendable, Equatable {
    /// The gateway accepted the stream (HTTP 200); nothing has been read yet.
    case opened
    case snapshot(Snapshot)
    case model(Model)
    /// Every download job of the hub; sent while one is active and after each change.
    case downloads([Download])
}

public enum AdminJSON {
    /// Decoder for all admin payloads: RFC 3339 timestamps with or without fractional seconds.
    public static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let text = try decoder.singleValueContainer().decode(String.self)
            if let date = parseTimestamp(text) { return date }
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: "Invalid RFC 3339 timestamp"))
        }
        return decoder
    }

    public static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }

    static func parseTimestamp(_ text: String) -> Date? {
        if let date = try? Date(text, strategy: Date.ISO8601FormatStyle(includingFractionalSeconds: true)) {
            return date
        }
        return try? Date(text, strategy: Date.ISO8601FormatStyle())
    }
}

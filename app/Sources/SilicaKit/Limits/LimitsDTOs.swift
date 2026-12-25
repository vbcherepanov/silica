import Foundation

/// Where an effective limit value comes from (docs/gateway-spec.md, "Limits").
public enum LimitSource: String, Codable, Sendable, Equatable {
    case `default`
    case config
    case override
    case utilization
    case absolute
    case unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = LimitSource(rawValue: raw) ?? .unknown
    }

    /// True when the value was set through the admin API and can be reset.
    public var isOverride: Bool { self == .override }
}

/// When a saved change takes effect.
public enum LimitApplies: String, Codable, Sendable, Equatable {
    case immediate
    case pendingUntilIdle = "pending_until_idle"
    case nextLoad = "next_load"
    case unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = LimitApplies(rawValue: raw) ?? .unknown
    }
}

/// How the figures of a model's next load are derived (`sizing` of a model's limits).
public enum SizingMode: String, Codable, Sendable, Equatable {
    case auto
    case fixed
    case unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = SizingMode(rawValue: raw) ?? .unknown
    }
}

/// What the plan of the next load rests on (`sizing_basis`): fixed allowances, a prior from the weights, or the
/// measurements of an earlier load.
public enum SizingBasis: String, Codable, Sendable, Equatable {
    case fixed
    case prior
    case calibrated
    case unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = SizingBasis(rawValue: raw) ?? .unknown
    }
}

public struct GlobalLimits: Codable, Sendable, Equatable {
    public var memoryLimitBytes: Int
    public var source: LimitSource
    public var utilization: Double
    public var physicalMemoryBytes: Int
    public var minimumMemoryLimitBytes: Int
    public var swapLimitBytes: Int
    public var swapLimitSource: LimitSource
    public var swapGrowthBytes: Int
    public var requireAvailable: Bool
    public var requireAvailableSource: LimitSource
    public var availableMemoryBytes: Int?

    enum CodingKeys: String, CodingKey {
        case source, utilization
        case memoryLimitBytes = "memory_limit_bytes"
        case physicalMemoryBytes = "physical_memory_bytes"
        case minimumMemoryLimitBytes = "minimum_memory_limit_bytes"
        case swapLimitBytes = "swap_limit_bytes"
        case swapLimitSource = "swap_limit_source"
        case swapGrowthBytes = "swap_growth_bytes"
        case requireAvailable = "require_available"
        case requireAvailableSource = "require_available_source"
        case availableMemoryBytes = "available_memory_bytes"
    }

    public init(
        memoryLimitBytes: Int, source: LimitSource, utilization: Double, physicalMemoryBytes: Int,
        minimumMemoryLimitBytes: Int = 0, swapLimitBytes: Int, swapLimitSource: LimitSource = .default,
        swapGrowthBytes: Int = 0, requireAvailable: Bool = true, requireAvailableSource: LimitSource = .default,
        availableMemoryBytes: Int? = nil
    ) {
        self.memoryLimitBytes = memoryLimitBytes
        self.source = source
        self.utilization = utilization
        self.physicalMemoryBytes = physicalMemoryBytes
        self.minimumMemoryLimitBytes = minimumMemoryLimitBytes
        self.swapLimitBytes = swapLimitBytes
        self.swapLimitSource = swapLimitSource
        self.swapGrowthBytes = swapGrowthBytes
        self.requireAvailable = requireAvailable
        self.requireAvailableSource = requireAvailableSource
        self.availableMemoryBytes = availableMemoryBytes
    }
}

public struct ModelLimits: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var state: ModelState
    public var loaded: Bool
    public var weightsBytes: Int
    /// Absent on gateways without model kinds: a chat model.
    public var kind: ModelKind
    /// The budget is the working memory of a model without a KV cache (embedding, rerank, asr, tts).
    public var kvBudgetIsScratch: Bool
    public var kvBudgetBytes: Int
    public var kvBudgetSource: LimitSource
    public var kvLimitedByCap: Bool
    /// A derived KV budget was lowered so the model fits the memory limit of silica. False on older gateways.
    public var kvShrunkToFit: Bool
    public var maxNumSeqs: Int
    public var maxNumSeqsSource: LimitSource
    public var maxModelLen: Int
    public var maxModelLenSource: LimitSource
    public var memoryCapBytes: Int?
    public var memoryCapSource: LimitSource
    public var hardLimitBytes: Int
    public var minimumBytes: Int
    public var footprintActualBytes: Int?
    public var reloadRequired: Bool
    public var activeKVBudgetBytes: Int?
    public var activeHardLimitBytes: Int?
    /// The smallest KV budget an override may set; 0 means any budget above zero. Nil on older gateways.
    public var minimumKVBudgetBytes: Int?
    /// Nil on gateways without automatic sizing.
    public var sizing: SizingMode?
    public var sizingBasis: SizingBasis?
    /// Kernel kills at the memory limit, which widened the plan of the next load.
    public var limitKills: Int
    /// Kernel kills put down to memory pressure on the Mac.
    public var pressureKills: Int

    enum CodingKeys: String, CodingKey {
        case id, state, loaded, kind
        case weightsBytes = "weights_bytes"
        case kvBudgetIsScratch = "kv_budget_is_scratch"
        case kvBudgetBytes = "kv_budget_bytes"
        case kvBudgetSource = "kv_budget_source"
        case kvLimitedByCap = "kv_limited_by_cap"
        case kvShrunkToFit = "kv_shrunk_to_fit"
        case maxNumSeqs = "max_num_seqs"
        case maxNumSeqsSource = "max_num_seqs_source"
        case maxModelLen = "max_model_len"
        case maxModelLenSource = "max_model_len_source"
        case memoryCapBytes = "memory_cap_bytes"
        case memoryCapSource = "memory_cap_source"
        case hardLimitBytes = "hard_limit_bytes"
        case minimumBytes = "minimum_bytes"
        case footprintActualBytes = "footprint_actual_bytes"
        case reloadRequired = "reload_required"
        case activeKVBudgetBytes = "active_kv_budget_bytes"
        case activeHardLimitBytes = "active_hard_limit_bytes"
        case minimumKVBudgetBytes = "minimum_kv_budget_bytes"
        case sizing
        case sizingBasis = "sizing_basis"
        case limitKills = "limit_kills"
        case pressureKills = "pressure_kills"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        state = (try? c.decode(ModelState.self, forKey: .state)) ?? .unknown
        loaded = try c.decodeIfPresent(Bool.self, forKey: .loaded) ?? false
        weightsBytes = try c.decodeIfPresent(Int.self, forKey: .weightsBytes) ?? 0
        kind = (try? c.decodeIfPresent(ModelKind.self, forKey: .kind)) ?? .chat
        kvBudgetIsScratch = try c.decodeIfPresent(Bool.self, forKey: .kvBudgetIsScratch) ?? false
        kvBudgetBytes = try c.decodeIfPresent(Int.self, forKey: .kvBudgetBytes) ?? 0
        kvBudgetSource = try c.decodeIfPresent(LimitSource.self, forKey: .kvBudgetSource) ?? .default
        kvLimitedByCap = try c.decodeIfPresent(Bool.self, forKey: .kvLimitedByCap) ?? false
        kvShrunkToFit = try c.decodeIfPresent(Bool.self, forKey: .kvShrunkToFit) ?? false
        maxNumSeqs = try c.decodeIfPresent(Int.self, forKey: .maxNumSeqs) ?? 0
        maxNumSeqsSource = try c.decodeIfPresent(LimitSource.self, forKey: .maxNumSeqsSource) ?? .default
        maxModelLen = try c.decodeIfPresent(Int.self, forKey: .maxModelLen) ?? 0
        maxModelLenSource = try c.decodeIfPresent(LimitSource.self, forKey: .maxModelLenSource) ?? .default
        memoryCapBytes = try c.decodeIfPresent(Int.self, forKey: .memoryCapBytes)
        memoryCapSource = try c.decodeIfPresent(LimitSource.self, forKey: .memoryCapSource) ?? .default
        hardLimitBytes = try c.decodeIfPresent(Int.self, forKey: .hardLimitBytes) ?? 0
        minimumBytes = try c.decodeIfPresent(Int.self, forKey: .minimumBytes) ?? 0
        footprintActualBytes = try c.decodeIfPresent(Int.self, forKey: .footprintActualBytes)
        reloadRequired = try c.decodeIfPresent(Bool.self, forKey: .reloadRequired) ?? false
        activeKVBudgetBytes = try c.decodeIfPresent(Int.self, forKey: .activeKVBudgetBytes)
        activeHardLimitBytes = try c.decodeIfPresent(Int.self, forKey: .activeHardLimitBytes)
        minimumKVBudgetBytes = try c.decodeIfPresent(Int.self, forKey: .minimumKVBudgetBytes)
        sizing = try c.decodeIfPresent(SizingMode.self, forKey: .sizing)
        sizingBasis = try c.decodeIfPresent(SizingBasis.self, forKey: .sizingBasis)
        limitKills = try c.decodeIfPresent(Int.self, forKey: .limitKills) ?? 0
        pressureKills = try c.decodeIfPresent(Int.self, forKey: .pressureKills) ?? 0
    }

    /// True when the plan rests on what earlier loads measured (automatic sizing only).
    public var isMeasured: Bool { sizing == .auto && sizingBasis == .calibrated }

    /// True when the plan is a prior from the weights: nothing was measured for this model yet.
    public var isPrior: Bool { sizing == .auto && sizingBasis == .prior }

    public var hasOverride: Bool {
        [kvBudgetSource, maxNumSeqsSource, maxModelLenSource, memoryCapSource].contains { $0.isOverride }
    }
}

extension GlobalLimits {
    /// The swap limit is the figure the gateway chose from the memory of this Mac: no override and not set in the
    /// config file. The API sends the resolved number plus `swap_limit_source`, no separate flag.
    public var swapLimitIsAutomatic: Bool { swapLimitSource == .default && swapLimitBytes > 0 }
}

public struct LimitsSnapshot: Codable, Sendable, Equatable {
    public var global: GlobalLimits
    public var models: [ModelLimits]
}

/// Answer of a PUT or DELETE on the global scope.
public struct GlobalLimitsChange: Codable, Sendable, Equatable {
    public var limits: GlobalLimits
    public var applies: LimitApplies
    public var pendingUntilIdle: Bool
    public var evicting: [String]

    enum CodingKeys: String, CodingKey {
        case limits, applies, evicting
        case pendingUntilIdle = "pending_until_idle"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        limits = try c.decode(GlobalLimits.self, forKey: .limits)
        applies = try c.decodeIfPresent(LimitApplies.self, forKey: .applies) ?? .immediate
        pendingUntilIdle = try c.decodeIfPresent(Bool.self, forKey: .pendingUntilIdle) ?? false
        evicting = try c.decodeIfPresent([String].self, forKey: .evicting) ?? []
    }
}

/// Answer of a PUT or DELETE on a model scope.
public struct ModelLimitsChange: Codable, Sendable, Equatable {
    public var limits: ModelLimits
    public var applies: LimitApplies
    public var reloadRequired: Bool

    enum CodingKeys: String, CodingKey {
        case limits, applies
        case reloadRequired = "reload_required"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        limits = try c.decode(ModelLimits.self, forKey: .limits)
        applies = try c.decodeIfPresent(LimitApplies.self, forKey: .applies) ?? .nextLoad
        reloadRequired = try c.decodeIfPresent(Bool.self, forKey: .reloadRequired) ?? limits.reloadRequired
    }
}

/// One field of a PUT body: left out, removed (`null`) or set. The gateway treats the three differently.
public enum LimitField<Value: Encodable & Sendable & Equatable>: Sendable, Equatable {
    case keep
    case clear
    case set(Value)
}

public struct GlobalLimitsPatch: Sendable, Equatable {
    public var memoryLimitBytes: LimitField<Int> = .keep
    public var utilization: LimitField<Double> = .keep
    public var swapLimitBytes: LimitField<Int> = .keep
    public var requireAvailable: LimitField<Bool> = .keep
    public var force = false

    public init() {}
}

public struct ModelLimitsPatch: Sendable, Equatable {
    public var kvBudgetBytes: LimitField<Int> = .keep
    public var maxNumSeqs: LimitField<Int> = .keep
    public var maxModelLen: LimitField<Int> = .keep
    public var memoryCapBytes: LimitField<Int> = .keep

    public init() {}
}

/// Encodes only the fields that are not `.keep`, with `null` for `.clear`.
struct LimitsBody: Encodable {
    private struct Key: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }
        init(_ name: String) { stringValue = name }
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    private var entries: [(String, @Sendable (inout KeyedEncodingContainer<Key>, Key) throws -> Void)] = []

    mutating func add<V: Encodable & Sendable & Equatable>(_ name: String, _ field: LimitField<V>) {
        switch field {
        case .keep: break
        case .clear: entries.append((name, { try $0.encodeNil(forKey: $1) }))
        case .set(let value): entries.append((name, { try $0.encode(value, forKey: $1) }))
        }
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: Key.self)
        for (name, write) in entries { try write(&container, Key(name)) }
    }

    init(_ patch: GlobalLimitsPatch) {
        add("memory_limit_bytes", patch.memoryLimitBytes)
        add("utilization", patch.utilization)
        add("swap_limit_bytes", patch.swapLimitBytes)
        add("require_available", patch.requireAvailable)
        if patch.force { add("force", LimitField<Bool>.set(true)) }
    }

    init(_ patch: ModelLimitsPatch) {
        add("kv_budget_bytes", patch.kvBudgetBytes)
        add("max_num_seqs", patch.maxNumSeqs)
        add("max_model_len", patch.maxModelLen)
        add("memory_cap_bytes", patch.memoryCapBytes)
    }
}

import Foundation

/// Inclusive numeric range; at least one bound is set in a valid rule.
public struct NumericRange<Value: Codable & Sendable & Equatable & Comparable>: Codable, Sendable, Equatable {
    public var min: Value?
    public var max: Value?

    public init(min: Value? = nil, max: Value? = nil) {
        self.min = min
        self.max = max
    }
}

public struct TimeWindow: Codable, Sendable, Equatable {
    public var weekdays: [String]?
    public var from: String?
    public var to: String?
    public var timezone: String?

    public init(weekdays: [String]? = nil, from: String? = nil, to: String? = nil, timezone: String? = nil) {
        self.weekdays = weekdays
        self.from = from
        self.to = to
        self.timezone = timezone
    }
}

/// Conditions of a rule (docs/gateway-spec.md, "Routing rules"). An absent condition does not restrict.
public struct RuleConditions: Codable, Sendable, Equatable {
    public var requestedModel: [String]?
    public var route: String?
    public var client: [String]?
    public var promptChars: NumericRange<Int>?
    public var promptTokens: NumericRange<Int>?
    public var maxTokens: NumericRange<Int>?
    public var hasTools: Bool?
    public var hasImages: Bool?
    public var jsonOutput: Bool?
    public var stream: Bool?
    public var textMatches: String?
    public var time: TimeWindow?
    public var activeRequests: NumericRange<Int>?
    public var availableMemoryBytes: NumericRange<Int>?
    public var loadedModel: [String]?

    enum CodingKeys: String, CodingKey {
        case route, client, stream, time
        case requestedModel = "requested_model"
        case promptChars = "prompt_chars"
        case promptTokens = "prompt_tokens"
        case maxTokens = "max_tokens"
        case hasTools = "has_tools"
        case hasImages = "has_images"
        case jsonOutput = "json_output"
        case textMatches = "text_matches"
        case activeRequests = "active_requests"
        case availableMemoryBytes = "available_memory_bytes"
        case loadedModel = "loaded_model"
    }

    public init() {}
}

public enum IfNotLoaded: String, Codable, Sendable, CaseIterable, Identifiable {
    case load
    case preferLoaded = "prefer_loaded"
    case loadedOnly = "loaded_only"

    public var id: String { rawValue }
}

public enum RuleSource: String, Codable, Sendable {
    case config, api, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = RuleSource(rawValue: raw) ?? .unknown
    }
}

public struct RoutingRule: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var enabled: Bool
    public var priority: Int
    public var source: RuleSource
    public var when: RuleConditions
    public var use: [String]
    public var ifNotLoaded: IfNotLoaded
    public var matches: Int
    public var lastMatchedAt: Date?

    enum CodingKeys: String, CodingKey {
        case id, name, enabled, priority, source, when, use, matches
        case ifNotLoaded = "if_not_loaded"
        case lastMatchedAt = "last_matched_at"
    }

    public init(
        id: String, name: String, enabled: Bool = true, priority: Int = 0, source: RuleSource = .api,
        when: RuleConditions = RuleConditions(), use: [String], ifNotLoaded: IfNotLoaded = .load,
        matches: Int = 0, lastMatchedAt: Date? = nil
    ) {
        self.id = id
        self.name = name
        self.enabled = enabled
        self.priority = priority
        self.source = source
        self.when = when
        self.use = use
        self.ifNotLoaded = ifNotLoaded
        self.matches = matches
        self.lastMatchedAt = lastMatchedAt
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        priority = try c.decodeIfPresent(Int.self, forKey: .priority) ?? 0
        source = try c.decodeIfPresent(RuleSource.self, forKey: .source) ?? .api
        when = try c.decodeIfPresent(RuleConditions.self, forKey: .when) ?? RuleConditions()
        use = try c.decode([String].self, forKey: .use)
        ifNotLoaded = try c.decodeIfPresent(IfNotLoaded.self, forKey: .ifNotLoaded) ?? .load
        matches = try c.decodeIfPresent(Int.self, forKey: .matches) ?? 0
        lastMatchedAt = try c.decodeIfPresent(Date.self, forKey: .lastMatchedAt)
    }

    public var isEditable: Bool { source == .api }
}

/// Body of create and replace: only these fields are accepted by the gateway (unknown ones are rejected).
public struct RuleBody: Codable, Sendable, Equatable {
    public var name: String
    public var enabled: Bool
    public var when: RuleConditions
    public var use: [String]
    public var ifNotLoaded: IfNotLoaded

    enum CodingKeys: String, CodingKey {
        case name, enabled, when, use
        case ifNotLoaded = "if_not_loaded"
    }

    public init(name: String, enabled: Bool, when: RuleConditions, use: [String], ifNotLoaded: IfNotLoaded) {
        self.name = name
        self.enabled = enabled
        self.when = when
        self.use = use
        self.ifNotLoaded = ifNotLoaded
    }

    public init(_ rule: RoutingRule) {
        self.init(name: rule.name, enabled: rule.enabled, when: rule.when, use: rule.use, ifNotLoaded: rule.ifNotLoaded)
    }
}

public struct RoutingState: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var minDwellMs: Int
    public var rules: [RoutingRule]

    enum CodingKeys: String, CodingKey {
        case enabled, rules
        case minDwellMs = "min_dwell_ms"
    }

    public init(enabled: Bool, minDwellMs: Int = 0, rules: [RoutingRule]) {
        self.enabled = enabled
        self.minDwellMs = minDwellMs
        self.rules = rules
    }
}

struct RoutingOrderRequest: Codable { var order: [String] }
struct RoutingOrderResponse: Codable { var rules: [RoutingRule] }
struct RoutingEnabledBody: Codable { var enabled: Bool }

/// Minimal JSON value for the free-form `facts` of a dry run.
public enum JSONValue: Codable, Sendable, Equatable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            self = .null
        } else if let value = try? c.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? c.decode(Double.self) {
            self = .number(value)
        } else if let value = try? c.decode(String.self) {
            self = .string(value)
        } else if let value = try? c.decode([JSONValue].self) {
            self = .array(value)
        } else {
            self = .object(try c.decode([String: JSONValue].self))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .string(let value): try c.encode(value)
        case .number(let value): try c.encode(value)
        case .bool(let value): try c.encode(value)
        case .array(let value): try c.encode(value)
        case .object(let value): try c.encode(value)
        case .null: try c.encodeNil()
        }
    }

    public var display: String {
        switch self {
        case .string(let value): value
        case .number(let value): value == value.rounded() && abs(value) < 1e15 ? String(Int(value)) : String(value)
        case .bool(let value): value ? "true" : "false"
        case .array(let values): values.map(\.display).joined(separator: ", ")
        case .object(let values):
            values.keys.sorted().map { "\($0): \(values[$0]?.display ?? "")" }.joined(separator: ", ")
        case .null: "–"
        }
    }
}

public struct RoutingTestRequest: Codable, Sendable, Equatable {
    public struct Overrides: Codable, Sendable, Equatable {
        public var time: String?
        public var activeRequests: Int?
        public var availableMemoryBytes: Int?
        public var loadedModels: [String]?

        enum CodingKeys: String, CodingKey {
            case time
            case activeRequests = "active_requests"
            case availableMemoryBytes = "available_memory_bytes"
            case loadedModels = "loaded_models"
        }

        public init(
            time: String? = nil, activeRequests: Int? = nil, availableMemoryBytes: Int? = nil,
            loadedModels: [String]? = nil
        ) {
            self.time = time
            self.activeRequests = activeRequests
            self.availableMemoryBytes = availableMemoryBytes
            self.loadedModels = loadedModels
        }

        public var isEmpty: Bool { self == Overrides() }
    }

    public var route: String
    public var client: String?
    public var request: JSONValue
    public var overrides: Overrides?

    public init(route: String = "chat", client: String? = nil, request: JSONValue, overrides: Overrides? = nil) {
        self.route = route
        self.client = client
        self.request = request
        self.overrides = overrides
    }
}

public struct RoutingCandidate: Codable, Sendable, Equatable {
    public var model: String
    public var status: String
    public var detail: String?
}

public struct RoutingRuleVerdict: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var enabled: Bool
    public var matched: Bool
    public var failedCondition: String?
    public var detail: String?
    public var candidates: [RoutingCandidate]

    enum CodingKeys: String, CodingKey {
        case id, name, enabled, matched, detail, candidates
        case failedCondition = "failed_condition"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? id
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        matched = try c.decode(Bool.self, forKey: .matched)
        failedCondition = try c.decodeIfPresent(String.self, forKey: .failedCondition)
        detail = try c.decodeIfPresent(String.self, forKey: .detail)
        candidates = try c.decodeIfPresent([RoutingCandidate].self, forKey: .candidates) ?? []
    }
}

public struct RoutingTestResult: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var matchedRule: String?
    public var model: String?
    public var path: String
    public var facts: [String: JSONValue]
    public var rules: [RoutingRuleVerdict]

    enum CodingKeys: String, CodingKey {
        case enabled, model, path, facts, rules
        case matchedRule = "matched_rule"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        matchedRule = try c.decodeIfPresent(String.self, forKey: .matchedRule)
        model = try c.decodeIfPresent(String.self, forKey: .model)
        path = try c.decodeIfPresent(String.self, forKey: .path) ?? "requested"
        facts = try c.decodeIfPresent([String: JSONValue].self, forKey: .facts) ?? [:]
        rules = try c.decodeIfPresent([RoutingRuleVerdict].self, forKey: .rules) ?? []
    }
}

/// One rejected field of a rule body (`invalid_rule`).
public struct FieldError: Codable, Sendable, Equatable {
    public var path: String
    public var message: String
}

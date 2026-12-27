import Foundation

/// Who shares a stored answer (`scope` of the response cache).
public enum ResponseCacheScope: String, Codable, Sendable, Equatable, CaseIterable {
    case shared
    case token
    case unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = ResponseCacheScope(rawValue: raw) ?? .unknown
    }
}

/// Size cap of the cache: a number of bytes, or `auto` (derived from the free space of the volume).
public enum ResponseCacheSize: Sendable, Equatable, Codable {
    case auto
    case bytes(Int)

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let bytes = try? container.decode(Int.self) {
            self = .bytes(bytes)
            return
        }
        let text = try container.decode(String.self)
        guard text.lowercased() == "auto" else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "A size is a number of bytes or \"auto\"")
        }
        self = .auto
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .auto: try container.encode("auto")
        case .bytes(let bytes): try container.encode(bytes)
        }
    }
}

/// `settings` of `GET /admin/api/response-cache` and the answer of `PUT .../settings`.
public struct ResponseCacheSettings: Sendable, Codable, Equatable {
    public var enabled: Bool
    public var scope: ResponseCacheScope
    public var allowSampled: Bool
    /// A Go duration such as `168h0m0s`.
    public var ttl: String
    public var maxBytes: ResponseCacheSize
    /// Largest single answer; 0 means only the cache cap applies.
    public var maxEntryBytes: Int
    public var kinds: [String: Bool]

    enum CodingKeys: String, CodingKey {
        case enabled, scope, ttl, kinds
        case allowSampled = "allow_sampled"
        case maxBytes = "max_bytes"
        case maxEntryBytes = "max_entry_bytes"
    }

    public init(
        enabled: Bool, scope: ResponseCacheScope, allowSampled: Bool, ttl: String, maxBytes: ResponseCacheSize,
        maxEntryBytes: Int, kinds: [String: Bool]
    ) {
        self.enabled = enabled
        self.scope = scope
        self.allowSampled = allowSampled
        self.ttl = ttl
        self.maxBytes = maxBytes
        self.maxEntryBytes = maxEntryBytes
        self.kinds = kinds
    }

    /// `ttl` in seconds; nil when the gateway sent a form this app does not read.
    public var ttlSeconds: Double? { GoDuration.seconds(ttl) }
}

/// Counters of one kind of answer since the gateway started.
public struct ResponseCacheKindStats: Sendable, Codable, Equatable {
    public var entries: Int
    public var hits: Int
    public var misses: Int
    public var stores: Int
    public var evictions: Int
    public var bypasses: Int
    public var inflightShared: Int

    enum CodingKeys: String, CodingKey {
        case entries, hits, misses, stores, evictions, bypasses
        case inflightShared = "inflight_shared"
    }

    public init(
        entries: Int = 0, hits: Int = 0, misses: Int = 0, stores: Int = 0, evictions: Int = 0, bypasses: Int = 0,
        inflightShared: Int = 0
    ) {
        self.entries = entries
        self.hits = hits
        self.misses = misses
        self.stores = stores
        self.evictions = evictions
        self.bypasses = bypasses
        self.inflightShared = inflightShared
    }
}

/// `GET /admin/api/response-cache`.
public struct ResponseCacheStats: Sendable, Codable, Equatable {
    public var enabled: Bool
    public var entries: Int
    public var bytes: Int
    /// The cap in force; 0 while the cache was never opened.
    public var maxBytes: Int
    /// Age of the oldest entry; 0 when there are none.
    public var oldestAgeSeconds: Double
    public var corruptEntriesDropped: Int
    public var kinds: [String: ResponseCacheKindStats]
    public var settings: ResponseCacheSettings

    enum CodingKeys: String, CodingKey {
        case enabled, entries, bytes, kinds, settings
        case maxBytes = "max_bytes"
        case oldestAgeSeconds = "oldest_age_seconds"
        case corruptEntriesDropped = "corrupt_entries_dropped"
    }

    public init(
        enabled: Bool, entries: Int, bytes: Int, maxBytes: Int, oldestAgeSeconds: Double = 0,
        corruptEntriesDropped: Int = 0, kinds: [String: ResponseCacheKindStats], settings: ResponseCacheSettings
    ) {
        self.enabled = enabled
        self.entries = entries
        self.bytes = bytes
        self.maxBytes = maxBytes
        self.oldestAgeSeconds = oldestAgeSeconds
        self.corruptEntriesDropped = corruptEntriesDropped
        self.kinds = kinds
        self.settings = settings
    }

    public var totalHits: Int { kinds.values.reduce(0) { $0 + $1.hits } }
    public var totalMisses: Int { kinds.values.reduce(0) { $0 + $1.misses } }

    /// Hits over hits plus misses; nil while nothing was looked up.
    public var hitRate: Double? {
        let lookups = totalHits + totalMisses
        return lookups > 0 ? Double(totalHits) / Double(lookups) : nil
    }
}

/// Body of `PUT /admin/api/response-cache/settings`: a field left nil keeps its value on the gateway.
public struct ResponseCachePatch: Sendable, Encodable, Equatable {
    public var enabled: Bool?
    public var scope: ResponseCacheScope?
    public var allowSampled: Bool?
    public var ttl: String?
    public var maxBytes: ResponseCacheSize?
    public var maxEntryBytes: Int?
    public var kinds: [String: Bool]?

    enum CodingKeys: String, CodingKey {
        case enabled, scope, ttl, kinds
        case allowSampled = "allow_sampled"
        case maxBytes = "max_bytes"
        case maxEntryBytes = "max_entry_bytes"
    }

    public init(
        enabled: Bool? = nil, scope: ResponseCacheScope? = nil, allowSampled: Bool? = nil, ttl: String? = nil,
        maxBytes: ResponseCacheSize? = nil, maxEntryBytes: Int? = nil, kinds: [String: Bool]? = nil
    ) {
        self.enabled = enabled
        self.scope = scope
        self.allowSampled = allowSampled
        self.ttl = ttl
        self.maxBytes = maxBytes
        self.maxEntryBytes = maxEntryBytes
        self.kinds = kinds?.isEmpty == true ? nil : kinds
    }

    public var isEmpty: Bool {
        enabled == nil && scope == nil && allowSampled == nil && ttl == nil && maxBytes == nil && maxEntryBytes == nil
            && kinds == nil
    }
}

/// Body of `POST /admin/api/response-cache/clear`; both fields together narrow what is removed.
struct ResponseCacheClearRequest: Encodable {
    var kind: String?
    var model: String?
}

/// What a clear removed.
public struct ResponseCacheCleared: Sendable, Codable, Equatable {
    public var removedEntries: Int
    public var removedBytes: Int

    enum CodingKeys: String, CodingKey {
        case removedEntries = "removed_entries"
        case removedBytes = "removed_bytes"
    }

    public init(removedEntries: Int, removedBytes: Int) {
        self.removedEntries = removedEntries
        self.removedBytes = removedBytes
    }
}

/// The kinds of answers the cache stores, in the order the gateway lists them.
public enum ResponseCacheKinds {
    public static let all = [
        "chat", "completions", "embeddings", "rerank", "transcriptions", "speech", "images",
        "separations",
    ]
}

/// Reads the durations the gateway prints (`168h0m0s`, `90s`, `1.5s`).
enum GoDuration {
    static func seconds(_ text: String) -> Double? {
        guard !text.isEmpty else { return nil }
        let units: [Character: Double] = ["h": 3600, "m": 60, "s": 1]
        var total = 0.0
        var number = ""
        for character in text {
            if character.isNumber || character == "." {
                number.append(character)
            } else if let unit = units[character], let value = Double(number) {
                total += value * unit
                number = ""
            } else {
                return nil
            }
        }
        return number.isEmpty ? total : nil
    }
}

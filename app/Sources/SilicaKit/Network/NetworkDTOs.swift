import Foundation

// Contract: docs/gateway-spec.md, sections "Network access" and "Tokens". Kept apart from the rest of the
// DTOs so a change in the contract touches only this file and its tests.

public struct NetworkListen: Codable, Sendable, Equatable {
    public var host: String
    public var port: Int
    public var loopback: Bool
}

public struct CAInfo: Codable, Sendable, Equatable {
    public var fingerprintSHA256: String
    public var notAfter: Date?
    public var path: String?

    enum CodingKeys: String, CodingKey {
        case path
        case fingerprintSHA256 = "fingerprint_sha256"
        case notAfter = "not_after"
    }
}

public struct CertificateInfo: Codable, Sendable, Equatable {
    public var fingerprintSHA256: String
    public var notBefore: Date?
    public var notAfter: Date?
    public var dnsNames: [String]
    public var ipAddresses: [String]

    enum CodingKeys: String, CodingKey {
        case fingerprintSHA256 = "fingerprint_sha256"
        case notBefore = "not_before"
        case notAfter = "not_after"
        case dnsNames = "dns_names"
        case ipAddresses = "ip_addresses"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        fingerprintSHA256 = try c.decode(String.self, forKey: .fingerprintSHA256)
        notBefore = try c.decodeIfPresent(Date.self, forKey: .notBefore)
        notAfter = try c.decodeIfPresent(Date.self, forKey: .notAfter)
        dnsNames = try c.decodeIfPresent([String].self, forKey: .dnsNames) ?? []
        ipAddresses = try c.decodeIfPresent([String].self, forKey: .ipAddresses) ?? []
    }
}

public enum TLSMode: String, Codable, Sendable, Equatable {
    case none, `operator`, localCA = "local_ca", unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = TLSMode(rawValue: raw) ?? .unknown
    }
}

public struct TLSInfo: Codable, Sendable, Equatable {
    public var mode: TLSMode
    public var minVersion: String?
    public var hsts: Bool
    public var ca: CAInfo?
    public var certificate: CertificateInfo?

    enum CodingKeys: String, CodingKey {
        case mode, hsts, ca, certificate
        case minVersion = "min_version"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        mode = try c.decodeIfPresent(TLSMode.self, forKey: .mode) ?? .none
        minVersion = try c.decodeIfPresent(String.self, forKey: .minVersion)
        hsts = try c.decodeIfPresent(Bool.self, forKey: .hsts) ?? false
        ca = try c.decodeIfPresent(CAInfo.self, forKey: .ca)
        certificate = try c.decodeIfPresent(CertificateInfo.self, forKey: .certificate)
    }
}

public struct TokenRequirement: Codable, Sendable, Equatable {
    public var required: Bool
    public var usable: Int
}

/// `GET /admin/api/network`.
public struct NetworkStatus: Codable, Sendable, Equatable {
    public var listen: NetworkListen
    public var tls: TLSInfo
    public var tokens: TokenRequirement
    public var baseURLs: [String]

    enum CodingKeys: String, CodingKey {
        case listen, tls, tokens
        case baseURLs = "base_urls"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        listen = try c.decode(NetworkListen.self, forKey: .listen)
        tls = try c.decode(TLSInfo.self, forKey: .tls)
        tokens = try c.decode(TokenRequirement.self, forKey: .tokens)
        baseURLs = try c.decodeIfPresent([String].self, forKey: .baseURLs) ?? []
    }
}

public enum TokenState: String, Codable, Sendable, Equatable {
    case active, expired, revoked, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = TokenState(rawValue: raw) ?? .unknown
    }
}

/// A managed token as the gateway lists it. The secret and its hash are never part of it.
public struct TokenInfo: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var label: String
    public var models: [String]
    public var ratePerMin: Int
    public var maxParallel: Int
    public var cidrs: [String]
    public var createdAt: Date?
    public var expiresAt: Date?
    public var lastUsedAt: Date?
    public var revoked: Bool
    public var state: TokenState
    public var previousValidUntil: Date?

    enum CodingKeys: String, CodingKey {
        case id, label, models, cidrs, revoked, state
        case ratePerMin = "rate_per_min"
        case maxParallel = "max_parallel"
        case createdAt = "created_at"
        case expiresAt = "expires_at"
        case lastUsedAt = "last_used_at"
        case previousValidUntil = "previous_valid_until"
    }

    public init(
        id: String, label: String, models: [String] = [], ratePerMin: Int = 0, maxParallel: Int = 0,
        cidrs: [String] = [], createdAt: Date? = nil, expiresAt: Date? = nil, lastUsedAt: Date? = nil,
        revoked: Bool = false, state: TokenState = .active, previousValidUntil: Date? = nil
    ) {
        self.id = id
        self.label = label
        self.models = models
        self.ratePerMin = ratePerMin
        self.maxParallel = maxParallel
        self.cidrs = cidrs
        self.createdAt = createdAt
        self.expiresAt = expiresAt
        self.lastUsedAt = lastUsedAt
        self.revoked = revoked
        self.state = state
        self.previousValidUntil = previousValidUntil
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? id
        models = try c.decodeIfPresent([String].self, forKey: .models) ?? []
        ratePerMin = try c.decodeIfPresent(Int.self, forKey: .ratePerMin) ?? 0
        maxParallel = try c.decodeIfPresent(Int.self, forKey: .maxParallel) ?? 0
        cidrs = try c.decodeIfPresent([String].self, forKey: .cidrs) ?? []
        createdAt = try c.decodeIfPresent(Date.self, forKey: .createdAt)
        expiresAt = try c.decodeIfPresent(Date.self, forKey: .expiresAt)
        lastUsedAt = try c.decodeIfPresent(Date.self, forKey: .lastUsedAt)
        revoked = try c.decodeIfPresent(Bool.self, forKey: .revoked) ?? false
        state = try c.decodeIfPresent(TokenState.self, forKey: .state) ?? (revoked ? .revoked : .active)
        previousValidUntil = try c.decodeIfPresent(Date.self, forKey: .previousValidUntil)
    }
}

/// A token from the config file or `--api-key`: read-only, no scopes.
public struct ConfigTokenInfo: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var label: String
    public var source: String

    public init(id: String, label: String, source: String = "config") {
        self.id = id
        self.label = label
        self.source = source
    }
}

public struct TokenList: Codable, Sendable, Equatable {
    public var tokens: [TokenInfo]
    public var configTokens: [ConfigTokenInfo]

    enum CodingKeys: String, CodingKey {
        case tokens
        case configTokens = "config_tokens"
    }

    public init(tokens: [TokenInfo], configTokens: [ConfigTokenInfo] = []) {
        self.tokens = tokens
        self.configTokens = configTokens
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        tokens = try c.decodeIfPresent([TokenInfo].self, forKey: .tokens) ?? []
        configTokens = try c.decodeIfPresent([ConfigTokenInfo].self, forKey: .configTokens) ?? []
    }
}

/// Body of `POST /admin/api/tokens`. Only `label` is required.
public struct TokenSpec: Codable, Sendable, Equatable {
    public var label: String
    public var models: [String]
    /// A Go duration or days, e.g. `90d`. Nil: never expires.
    public var expiresIn: String?
    public var ratePerMin: Int
    public var maxParallel: Int
    public var cidrs: [String]

    enum CodingKeys: String, CodingKey {
        case label, models, cidrs
        case expiresIn = "expires_in"
        case ratePerMin = "rate_per_min"
        case maxParallel = "max_parallel"
    }

    public init(
        label: String, models: [String] = [], expiresIn: String? = nil, ratePerMin: Int = 0, maxParallel: Int = 0,
        cidrs: [String] = []
    ) {
        self.label = label
        self.models = models
        self.expiresIn = expiresIn
        self.ratePerMin = ratePerMin
        self.maxParallel = maxParallel
        self.cidrs = cidrs
    }

    /// Only what is set is sent, so the gateway's defaults apply to the rest.
    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(label, forKey: .label)
        if !models.isEmpty { try c.encode(models, forKey: .models) }
        if let expiresIn { try c.encode(expiresIn, forKey: .expiresIn) }
        if ratePerMin > 0 { try c.encode(ratePerMin, forKey: .ratePerMin) }
        if maxParallel > 0 { try c.encode(maxParallel, forKey: .maxParallel) }
        if !cidrs.isEmpty { try c.encode(cidrs, forKey: .cidrs) }
    }
}

/// Answer to create and rotate: the secret appears here, once, and nowhere else.
public struct IssuedToken: Codable, Sendable, Equatable {
    public var token: Secret
    public var info: TokenInfo

    enum CodingKeys: String, CodingKey { case token, info }

    public init(token: Secret, info: TokenInfo) {
        self.token = token
        self.info = info
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        token = Secret(try c.decode(String.self, forKey: .token))
        info = try c.decode(TokenInfo.self, forKey: .info)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(token.reveal(), forKey: .token)
        try c.encode(info, forKey: .info)
    }
}

struct TokenRotateBody: Codable { var overlap: String? }

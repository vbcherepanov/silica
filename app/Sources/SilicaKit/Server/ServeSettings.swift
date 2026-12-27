import Foundation

/// The `silica serve` options an operator cares about. Turned into an argument list by `ServeArguments`.
public struct ServeSettings: Codable, Equatable, Sendable {
    public enum LogLevel: String, Codable, Sendable, CaseIterable, Identifiable {
        case debug, info, warn, error
        public var id: String { rawValue }
    }

    /// Empty: look next to the app, then in PATH.
    public var binaryPath = ""
    public var enginePython = ""
    public var modelDirs: [String] = []
    public var host = "127.0.0.1"
    public var port = 8000
    /// Fraction of RAM all engines may use; ignored when `memoryLimitGiB` is set.
    public var memoryUtilization = 0.70
    public var memoryLimitGiB: Double?
    /// Nil: the gateway sizes the swap limit from the memory of this Mac. 0 disables the swap check.
    public var swapLimitGiB: Double?
    /// The swap limit older versions of the app always saved and passed. It was a default, not a choice, so a
    /// saved value equal to it is read as "automatic" now that the gateway sizes the limit itself.
    static let legacyDefaultSwapLimitGiB = 1.0
    public var maxNumSeqs = 32
    public var kvBudgetGiB: Double?
    public var maxModelLen: Int?
    public var maxQueue = 512
    public var idleTTLMinutes = 0
    public var requireAvailableMemory = true
    public var cacheDir = ""
    public var logLevel: LogLevel = .info
    /// Operator-supplied certificate and key. Empty: the local CA made by `silica tls init` is used.
    public var tlsCertFile = ""
    public var tlsKeyFile = ""
    public var allowCIDRs: [String] = []
    /// Extra Host header names the server answers to, such as `host.docker.internal` for containers.
    public var allowedHosts: [String] = []
    /// Off by default: the app never starts a server on its own unless the user opts in.
    public var startServerOnLaunch = false
    /// Per-model settings by model id, written to the gateway config at launch.
    public var modelOverrides: [String: ModelOverride] = [:]

    public init() {}

    /// Settings saved by an older version lack newer keys; those keep their defaults.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        binaryPath = try c.decodeIfPresent(String.self, forKey: .binaryPath) ?? binaryPath
        enginePython = try c.decodeIfPresent(String.self, forKey: .enginePython) ?? enginePython
        modelDirs = try c.decodeIfPresent([String].self, forKey: .modelDirs) ?? modelDirs
        host = try c.decodeIfPresent(String.self, forKey: .host) ?? host
        port = try c.decodeIfPresent(Int.self, forKey: .port) ?? port
        memoryUtilization = try c.decodeIfPresent(Double.self, forKey: .memoryUtilization) ?? memoryUtilization
        memoryLimitGiB = try c.decodeIfPresent(Double.self, forKey: .memoryLimitGiB)
        swapLimitGiB = try c.decodeIfPresent(Double.self, forKey: .swapLimitGiB).flatMap {
            $0 == Self.legacyDefaultSwapLimitGiB ? nil : $0
        }
        maxNumSeqs = try c.decodeIfPresent(Int.self, forKey: .maxNumSeqs) ?? maxNumSeqs
        kvBudgetGiB = try c.decodeIfPresent(Double.self, forKey: .kvBudgetGiB)
        maxModelLen = try c.decodeIfPresent(Int.self, forKey: .maxModelLen)
        maxQueue = try c.decodeIfPresent(Int.self, forKey: .maxQueue) ?? maxQueue
        idleTTLMinutes = try c.decodeIfPresent(Int.self, forKey: .idleTTLMinutes) ?? idleTTLMinutes
        requireAvailableMemory =
            try c.decodeIfPresent(Bool.self, forKey: .requireAvailableMemory) ?? requireAvailableMemory
        cacheDir = try c.decodeIfPresent(String.self, forKey: .cacheDir) ?? cacheDir
        logLevel = try c.decodeIfPresent(LogLevel.self, forKey: .logLevel) ?? logLevel
        tlsCertFile = try c.decodeIfPresent(String.self, forKey: .tlsCertFile) ?? tlsCertFile
        tlsKeyFile = try c.decodeIfPresent(String.self, forKey: .tlsKeyFile) ?? tlsKeyFile
        allowCIDRs = try c.decodeIfPresent([String].self, forKey: .allowCIDRs) ?? allowCIDRs
        allowedHosts = try c.decodeIfPresent([String].self, forKey: .allowedHosts) ?? allowedHosts
        startServerOnLaunch = try c.decodeIfPresent(Bool.self, forKey: .startServerOnLaunch) ?? startServerOnLaunch
        modelOverrides = try c.decodeIfPresent([String: ModelOverride].self, forKey: .modelOverrides) ?? modelOverrides
    }

    public var isLoopbackHost: Bool { Self.isLoopback(host) }

    public static func isLoopback(_ host: String) -> Bool {
        ["127.0.0.1", "::1", "localhost", "[::1]"].contains(host.lowercased())
    }

    /// Host a client on this Mac uses to reach the server.
    public var clientHost: String {
        let trimmed = host.trimmingCharacters(in: .whitespaces)
        return trimmed == "0.0.0.0" || trimmed == "::" || trimmed.isEmpty ? "127.0.0.1" : trimmed
    }
}

public enum ServeSettingsError: Error, Equatable, Sendable, LocalizedError {
    case invalidHost
    case invalidPort
    case invalidNumber(String)
    case invalidCIDR(String)
    case invalidAllowedHost(String)
    case missingFile(String)
    case notReady([String])

    public var errorDescription: String? {
        switch self {
        case .invalidHost: Loc.tr("The listen host must be a host name or IP address.")
        case .invalidPort: Loc.tr("The port must be between 1 and 65535.")
        case .invalidNumber(let name): Loc.format("%@ is out of range.", name)
        case .invalidCIDR(let value): Loc.format("%@ is not a CIDR block like 10.0.0.0/8.", value)
        case .invalidAllowedHost(let value):
            Loc.format("%@ is not a plain host name or IP address, like host.docker.internal.", value)
        case .missingFile(let name): Loc.format("%@ is required.", name)
        case .notReady(let missing):
            Loc.format("Not ready for network access: %@", missing.joined(separator: "; "))
        }
    }
}

/// Everything the child process needs, validated.
public struct ServeLaunchPlan: Equatable, Sendable {
    public var arguments: [String]
    public var port: Int
}

/// What exists on disk that a network bind needs (docs/gateway-spec.md, "Network access").
public struct NetworkReadiness: Equatable, Sendable {
    /// The local CA and the server certificate made by `silica tls init` exist.
    public var localCAReady: Bool
    /// Managed tokens that can authenticate now (not revoked, not expired).
    public var usableTokens: Int

    public init(localCAReady: Bool = false, usableTokens: Int = 0) {
        self.localCAReady = localCAReady
        self.usableTokens = usableTokens
    }
}

public struct ExposureRequirement: Equatable, Sendable, Identifiable {
    public var id: String
    public var title: String
    public var satisfied: Bool
}

public enum ServeArguments {
    /// What the gateway demands before it listens on a non-loopback address. Empty for loopback.
    public static func exposureRequirements(_ settings: ServeSettings, readiness: NetworkReadiness)
        -> [ExposureRequirement]
    {
        guard !settings.isLoopbackHost else { return [] }
        let ownCertificate = !settings.tlsCertFile.isEmpty && !settings.tlsKeyFile.isEmpty
        let halfCertificate = settings.tlsCertFile.isEmpty != settings.tlsKeyFile.isEmpty
        return [
            ExposureRequirement(
                id: "tls",
                title: halfCertificate
                    ? Loc.tr("Both a certificate file and a key file")
                    : Loc.tr("A certificate: your own files or the local CA (run Set up the local CA)"),
                satisfied: !halfCertificate && (ownCertificate || readiness.localCAReady)),
            ExposureRequirement(
                id: "token", title: Loc.tr("At least one usable token (create one on the Tokens screen)"),
                satisfied: readiness.usableTokens >= 1),
        ]
    }

    /// `modelsConfig` is the file `ModelsConfigFile.sync` wrote for the per-model settings; nil when there is none.
    public static func plan(
        settings: ServeSettings, adminSocket: String, readiness: NetworkReadiness, modelsConfig: String? = nil
    ) throws -> ServeLaunchPlan {
        let host = settings.host.trimmingCharacters(in: .whitespaces)
        let hostChars = CharacterSet(
            charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:[]")
        guard !host.isEmpty, host.unicodeScalars.allSatisfy(hostChars.contains) else {
            throw ServeSettingsError.invalidHost
        }
        guard (1...65535).contains(settings.port) else { throw ServeSettingsError.invalidPort }
        guard (0.1...0.95).contains(settings.memoryUtilization) else {
            throw ServeSettingsError.invalidNumber(Loc.tr("Memory utilization"))
        }
        if let limit = settings.memoryLimitGiB, !(limit >= 1) {
            throw ServeSettingsError.invalidNumber(Loc.tr("Memory limit"))
        }
        if let swap = settings.swapLimitGiB, !(swap >= 0) {
            throw ServeSettingsError.invalidNumber(Loc.tr("Swap limit"))
        }
        guard settings.maxNumSeqs >= 1 else { throw ServeSettingsError.invalidNumber(Loc.tr("Parallel sequences")) }
        if let kv = settings.kvBudgetGiB, !(kv > 0) { throw ServeSettingsError.invalidNumber(Loc.tr("KV budget")) }
        if let length = settings.maxModelLen, length < 1 {
            throw ServeSettingsError.invalidNumber(Loc.tr("Context length"))
        }
        guard settings.maxQueue >= 1 else { throw ServeSettingsError.invalidNumber(Loc.tr("Queue length")) }
        guard settings.idleTTLMinutes >= 0 else { throw ServeSettingsError.invalidNumber(Loc.tr("Idle timeout")) }
        for cidr in settings.allowCIDRs where !isCIDR(cidr) { throw ServeSettingsError.invalidCIDR(cidr) }
        for name in settings.allowedHosts where !isHostName(name) { throw ServeSettingsError.invalidAllowedHost(name) }
        let missing = exposureRequirements(settings, readiness: readiness).filter { !$0.satisfied }.map(\.title)
        guard missing.isEmpty else { throw ServeSettingsError.notReady(missing) }

        var args = ["serve", "-host", host, "-port", String(settings.port)]
        if !adminSocket.isEmpty { args += ["-admin-socket", adminSocket] }
        if let limit = settings.memoryLimitGiB {
            args += ["-memory-limit", size(gib: limit)]
        } else {
            args += ["-gpu-memory-utilization", String(settings.memoryUtilization)]
        }
        if let swap = settings.swapLimitGiB { args += ["-swap-limit", swap == 0 ? "0" : size(gib: swap)] }
        args += ["-max-num-seqs", String(settings.maxNumSeqs), "-max-queue", String(settings.maxQueue)]
        if let kv = settings.kvBudgetGiB { args += ["-kv-budget", size(gib: kv)] }
        if let length = settings.maxModelLen { args += ["-max-model-len", String(length)] }
        if settings.idleTTLMinutes > 0 { args += ["-idle-ttl", "\(settings.idleTTLMinutes)m"] }
        args.append("-require-available-memory=\(settings.requireAvailableMemory)")
        args += ["-log-level", settings.logLevel.rawValue]
        for dir in settings.modelDirs where !dir.isEmpty { args += ["-models-dir", dir] }
        if !settings.enginePython.isEmpty { args += ["-engine-python", settings.enginePython] }
        if !settings.cacheDir.isEmpty { args += ["-cache-dir", settings.cacheDir] }
        if !settings.tlsCertFile.isEmpty {
            args += ["-tls-cert", settings.tlsCertFile, "-tls-key", settings.tlsKeyFile]
        }
        for cidr in settings.allowCIDRs { args += ["-allow-cidr", cidr] }
        for name in settings.allowedHosts { args += ["-allowed-hosts", name] }
        if let modelsConfig { args += ["-config", modelsConfig] }
        return ServeLaunchPlan(arguments: args, port: settings.port)
    }

    /// `SizeGiB` as whole MiB, the unit the gateway parses exactly.
    static func size(gib: Double) -> String {
        "\(Int((gib * 1024).rounded()))MiB"
    }

    /// The names typed in one field (separated by commas, spaces or new lines): trimmed, lowercased, without repeats.
    public static func allowedHosts(from text: String) throws -> [String] {
        var names: [String] = []
        let separators = CharacterSet(charactersIn: ",").union(.whitespacesAndNewlines)
        for part in text.components(separatedBy: separators) where !part.isEmpty {
            let name = part.lowercased()
            guard isHostName(name) else { throw ServeSettingsError.invalidAllowedHost(part) }
            if !names.contains(name) { names.append(name) }
        }
        return names
    }

    /// A plain host name (labels of letters, digits and hyphens) or an IPv4 or IPv6 literal: no scheme, port, path or wildcard.
    public static func isHostName(_ text: String) -> Bool {
        var v4 = in_addr()
        var v6 = in6_addr()
        if inet_pton(AF_INET, text, &v4) == 1 || inet_pton(AF_INET6, text, &v6) == 1 { return true }
        guard (1...253).contains(text.utf8.count) else { return false }
        let allowed = Set("abcdefghijklmnopqrstuvwxyz0123456789-".unicodeScalars)
        return text.split(separator: ".", omittingEmptySubsequences: false).allSatisfy { label in
            (1...63).contains(label.utf8.count) && !label.hasPrefix("-") && !label.hasSuffix("-")
                && label.unicodeScalars.allSatisfy(allowed.contains)
        }
    }

    public static func isCIDR(_ text: String) -> Bool {
        let parts = text.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, let prefix = Int(parts[1]), prefix >= 0 else { return false }
        let address = String(parts[0])
        var v4 = in_addr()
        var v6 = in6_addr()
        if inet_pton(AF_INET, address, &v4) == 1 { return prefix <= 32 }
        if inet_pton(AF_INET6, address, &v6) == 1 { return prefix <= 128 }
        return false
    }
}

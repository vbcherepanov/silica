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
    /// 0 disables the swap check.
    public var swapLimitGiB = 1.0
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
    /// Off by default: the app never starts a server on its own unless the user opts in.
    public var startServerOnLaunch = false

    public init() {}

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
    case missingFile(String)
    case notReady([String])

    public var errorDescription: String? {
        switch self {
        case .invalidHost: Loc.tr("The listen host must be a host name or IP address.")
        case .invalidPort: Loc.tr("The port must be between 1 and 65535.")
        case .invalidNumber(let name): Loc.format("%@ is out of range.", name)
        case .invalidCIDR(let value): Loc.format("%@ is not a CIDR block like 10.0.0.0/8.", value)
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

    public static func plan(settings: ServeSettings, adminSocket: String, readiness: NetworkReadiness) throws
        -> ServeLaunchPlan
    {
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
        guard settings.swapLimitGiB >= 0 else { throw ServeSettingsError.invalidNumber(Loc.tr("Swap limit")) }
        guard settings.maxNumSeqs >= 1 else { throw ServeSettingsError.invalidNumber(Loc.tr("Parallel sequences")) }
        if let kv = settings.kvBudgetGiB, !(kv > 0) { throw ServeSettingsError.invalidNumber(Loc.tr("KV budget")) }
        if let length = settings.maxModelLen, length < 1 {
            throw ServeSettingsError.invalidNumber(Loc.tr("Context length"))
        }
        guard settings.maxQueue >= 1 else { throw ServeSettingsError.invalidNumber(Loc.tr("Queue length")) }
        guard settings.idleTTLMinutes >= 0 else { throw ServeSettingsError.invalidNumber(Loc.tr("Idle timeout")) }
        for cidr in settings.allowCIDRs where !isCIDR(cidr) { throw ServeSettingsError.invalidCIDR(cidr) }
        let missing = exposureRequirements(settings, readiness: readiness).filter { !$0.satisfied }.map(\.title)
        guard missing.isEmpty else { throw ServeSettingsError.notReady(missing) }

        var args = ["serve", "-host", host, "-port", String(settings.port)]
        if !adminSocket.isEmpty { args += ["-admin-socket", adminSocket] }
        if let limit = settings.memoryLimitGiB {
            args += ["-memory-limit", size(gib: limit)]
        } else {
            args += ["-gpu-memory-utilization", String(settings.memoryUtilization)]
        }
        args += ["-swap-limit", settings.swapLimitGiB == 0 ? "0" : size(gib: settings.swapLimitGiB)]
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
        return ServeLaunchPlan(arguments: args, port: settings.port)
    }

    /// `SizeGiB` as whole MiB, the unit the gateway parses exactly.
    static func size(gib: Double) -> String {
        "\(Int((gib * 1024).rounded()))MiB"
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

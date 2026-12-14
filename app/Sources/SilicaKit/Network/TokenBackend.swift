import Foundation

/// Where the Tokens screen gets its data: the running gateway, or (while it is stopped, e.g. to make the
/// first token before the first network start) the `silica token` command and `tokens.json`.
public protocol TokenBackend: Sendable {
    func list() async throws -> TokenList
    func create(_ spec: TokenSpec) async throws -> IssuedToken
    func revoke(id: String) async throws
    func rotate(id: String, overlap: String?) async throws -> IssuedToken
}

public struct OnlineTokenBackend: TokenBackend {
    private let client: any AdminClient

    public init(client: any AdminClient) {
        self.client = client
    }

    public func list() async throws -> TokenList { try await client.tokens() }
    public func create(_ spec: TokenSpec) async throws -> IssuedToken { try await client.createToken(spec) }
    public func revoke(id: String) async throws { _ = try await client.revokeToken(id: id) }
    public func rotate(id: String, overlap: String?) async throws -> IssuedToken {
        try await client.rotateToken(id: id, overlap: overlap)
    }
}

/// Reads `tokens.json` (hashes only) and drives `silica token ...`, which edits that file when no gateway answers.
public struct OfflineTokenBackend: TokenBackend {
    private let files: any ModelFileAccess
    private let runner: any CommandRunner
    private let binary: @Sendable () throws -> String
    private let stateDirectory: String
    private let socketPath: String
    private let now: @Sendable () -> Date

    public init(
        files: any ModelFileAccess, runner: any CommandRunner, binary: @escaping @Sendable () throws -> String,
        stateDirectory: String, socketPath: String, now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.files = files
        self.runner = runner
        self.binary = binary
        self.stateDirectory = stateDirectory
        self.socketPath = socketPath
        self.now = now
    }

    public func list() async throws -> TokenList {
        TokenList(tokens: TokensFile.read(files: files, stateDirectory: stateDirectory, now: now()))
    }

    public func create(_ spec: TokenSpec) async throws -> IssuedToken {
        var args = ["token", "create", "--label", spec.label]
        if !spec.models.isEmpty { args += ["--models", spec.models.joined(separator: ",")] }
        if let expires = spec.expiresIn { args += ["--expires", expires] }
        if spec.ratePerMin > 0 { args += ["--rate", "\(spec.ratePerMin)/min"] }
        if spec.maxParallel > 0 { args += ["--max-parallel", String(spec.maxParallel)] }
        for cidr in spec.cidrs { args += ["--cidr", cidr] }
        let output = try await runToken(args)
        return try await issued(from: output)
    }

    public func revoke(id: String) async throws {
        _ = try await runToken(["token", "revoke", id])
    }

    public func rotate(id: String, overlap: String?) async throws -> IssuedToken {
        var args = ["token", "rotate", id]
        if let overlap { args += ["--overlap", overlap] }
        return try await issued(from: try await runToken(args))
    }

    private func runToken(_ args: [String]) async throws -> String {
        let result = try await runner.run(
            executable: try binary(), arguments: args + ["--socket", socketPath, "--state-dir", stateDirectory])
        guard result.succeeded else { throw AdminError.commandFailed(message: result.failureText) }
        return result.stdout
    }

    /// First line is the secret, then `id: ...`.
    private func issued(from stdout: String) async throws -> IssuedToken {
        let lines = stdout.split(whereSeparator: \.isNewline).map { String($0).trimmingCharacters(in: .whitespaces) }
        guard let secret = lines.first, secret.hasPrefix("sk-silica-") else {
            throw AdminError.invalidResponse("token command output")
        }
        let id = lines.dropFirst().first { $0.hasPrefix("id:") }.map {
            $0.dropFirst(3).trimmingCharacters(in: .whitespaces)
        }
        let tokens = try await list().tokens
        let info = tokens.first { $0.id == id } ?? TokenInfo(id: id ?? "", label: "")
        return IssuedToken(token: Secret(secret), info: info)
    }
}

extension OfflineTokenBackend {
    /// Stand-in used only while the app model is being torn down.
    static var unavailable: OfflineTokenBackend {
        OfflineTokenBackend(
            files: FileSystemModelAccess(), runner: ProcessCommandRunner(),
            binary: { throw AdminError.configuration(Loc.tr("Not connected")) }, stateDirectory: "", socketPath: "")
    }
}

enum TokensFile {
    struct Stored: Decodable {
        struct Entry: Decodable {
            var id: String
            var label: String
            var models: [String]?
            var ratePerMin: Int?
            var maxParallel: Int?
            var cidrs: [String]?
            var createdAt: Date?
            var expiresAt: Date?
            var lastUsedAt: Date?
            var revoked: Bool?
            var previousUntil: Date?

            enum CodingKeys: String, CodingKey {
                case id, label, models, cidrs, revoked
                case ratePerMin = "rate_per_min"
                case maxParallel = "max_parallel"
                case createdAt = "created_at"
                case expiresAt = "expires_at"
                case lastUsedAt = "last_used_at"
                case previousUntil = "previous_until"
            }
        }
        var tokens: [Entry]
    }

    static func read(files: any ModelFileAccess, stateDirectory: String, now: Date) -> [TokenInfo] {
        let path = (stateDirectory as NSString).appendingPathComponent("tokens.json")
        guard let data = try? files.read(path, maxBytes: 4 * 1024 * 1024),
            let stored = try? AdminJSON.makeDecoder().decode(Stored.self, from: data)
        else { return [] }
        return stored.tokens.map { entry in
            let revoked = entry.revoked ?? false
            let expired = entry.expiresAt.map { $0 <= now } ?? false
            return TokenInfo(
                id: entry.id, label: entry.label, models: entry.models ?? [], ratePerMin: entry.ratePerMin ?? 0,
                maxParallel: entry.maxParallel ?? 0, cidrs: entry.cidrs ?? [], createdAt: entry.createdAt,
                expiresAt: entry.expiresAt, lastUsedAt: entry.lastUsedAt, revoked: revoked,
                state: revoked ? .revoked : (expired ? .expired : .active), previousValidUntil: entry.previousUntil)
        }
    }

    static func usableCount(files: any ModelFileAccess, stateDirectory: String, now: Date) -> Int {
        read(files: files, stateDirectory: stateDirectory, now: now).filter { $0.state == .active }.count
    }
}

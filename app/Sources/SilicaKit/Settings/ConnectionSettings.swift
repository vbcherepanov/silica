import Foundation

/// How the app reaches the gateway: the local admin socket, nothing else. To manage another Mac the user
/// forwards its socket over SSH and points the app at the local path.
public struct ConnectionSettings: Codable, Equatable, Sendable {
    /// Empty means `defaultSocketPath`.
    public var socketPath: String

    public init(socketPath: String = "") {
        self.socketPath = socketPath
    }

    public static var defaultSocketPath: String { defaultSocketPath(instance: nil) }

    /// The default socket of a named instance lives in its own state folder (`silica.NAME`), so a second copy of the
    /// app never shares a socket, tokens or TLS files with the normal one.
    public static func defaultSocketPath(instance: String?) -> String {
        let support =
            FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let folder = instance.map { "silica.\($0)" } ?? "silica"
        return support.appendingPathComponent(folder).appendingPathComponent("admin.sock").path
    }

    /// Directory that holds the admin socket and everything the gateway persists (tokens, TLS, routing).
    public var stateDirectory: String {
        let raw = socketPath.trimmingCharacters(in: .whitespaces)
        let path = raw.isEmpty ? Self.defaultSocketPath : (raw as NSString).expandingTildeInPath
        return (path as NSString).deletingLastPathComponent
    }
}

/// Settings that passed validation; the only input the client factory accepts.
public enum ValidatedConnection: Equatable, Sendable {
    case local(socketPath: String)
}

public enum SettingsError: Error, Equatable, Sendable, LocalizedError {
    case invalidSocketPath

    public var errorDescription: String? {
        switch self {
        case .invalidSocketPath: Loc.tr("The socket path must be absolute and shorter than 104 bytes.")
        }
    }
}

extension ConnectionSettings {
    public func validated() throws -> ValidatedConnection {
        let raw = socketPath.trimmingCharacters(in: .whitespaces)
        let path = raw.isEmpty ? Self.defaultSocketPath : (raw as NSString).expandingTildeInPath
        guard path.hasPrefix("/"), path.utf8.count <= UnixSocketConnection.maxPathBytes else {
            throw SettingsError.invalidSocketPath
        }
        return .local(socketPath: path)
    }
}

public protocol ConnectionSettingsStore: Sendable {
    func load() -> ConnectionSettings
    func save(_ settings: ConnectionSettings)
}

public final class UserDefaultsSettingsStore: ConnectionSettingsStore, @unchecked Sendable {
    private static let storageKey = "connection.settings.v1"
    private let defaults: UserDefaults

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    public func load() -> ConnectionSettings {
        guard let data = defaults.data(forKey: Self.storageKey),
            let settings = try? JSONDecoder().decode(ConnectionSettings.self, from: data)
        else { return ConnectionSettings() }
        return settings
    }

    public func save(_ settings: ConnectionSettings) {
        if let data = try? JSONEncoder().encode(settings) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }
}

/// Builds a client for validated settings.
public protocol AdminClientFactory: Sendable {
    func makeClient(for connection: ValidatedConnection) throws -> any AdminClient
}

public struct DefaultAdminClientFactory: AdminClientFactory {
    public init() {}

    public func makeClient(for connection: ValidatedConnection) throws -> any AdminClient {
        switch connection {
        case .local(let path):
            return HTTPAdminClient(transport: ConnectionTransport(factory: UnixSocketConnectionFactory(path: path)))
        }
    }
}

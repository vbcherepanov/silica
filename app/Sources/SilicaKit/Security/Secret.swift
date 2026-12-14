import Foundation

/// A credential that never prints itself: logging or string interpolation yields a placeholder.
public struct Secret: Sendable, Equatable, CustomStringConvertible, CustomDebugStringConvertible,
    CustomReflectable
{
    private let value: String

    public init(_ value: String) {
        self.value = value
    }

    public var description: String { "<redacted>" }
    public var debugDescription: String { "<redacted>" }
    public var customMirror: Mirror { Mirror(self, children: []) }

    /// The only way to read the value: at the point where it is put on the wire.
    public func reveal() -> String { value }
}

public enum SecretStoreError: Error, Equatable, Sendable {
    case keychain(status: Int32)
    case invalidData
}

/// Storage for admin keys. Production: the macOS Keychain. Tests: in memory.
public protocol SecretStore: Sendable {
    func read(account: String) throws -> Secret?
    func write(_ secret: Secret, account: String) throws
    func delete(account: String) throws
    /// Whether an item exists, without reading its secret (which can raise a system authorisation dialog).
    func exists(account: String) -> Bool
}

extension SecretStore {
    public func exists(account: String) -> Bool { ((try? read(account: account)) ?? nil) != nil }
}

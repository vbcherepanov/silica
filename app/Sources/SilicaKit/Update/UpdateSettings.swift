import Foundation

/// What the user chose about updates and the one-shot note that an update stopped the server, kept in the same
/// defaults as the other settings of this instance.
public final class UpdateSettings: @unchecked Sendable {
    /// What a new copy reads once at launch after an update stopped the server.
    public struct Restart: Equatable, Sendable {
        /// The model that was active before the update.
        public let model: String?
    }

    private struct Stored: Codable {
        var model: String?
        var at: Double
    }

    static let automaticKey = "update.automatic"
    static let restartKey = "update.restartServer"
    /// A note older than this belongs to an update that did not finish; starting a server for it would surprise.
    static let restartLifetime: TimeInterval = 600

    private let defaults: UserDefaults
    private let now: @Sendable () -> Date

    public init(defaults: UserDefaults = .standard, now: @escaping @Sendable () -> Date = { Date() }) {
        self.defaults = defaults
        self.now = now
    }

    /// On unless the user turned it off.
    public var checksAutomatically: Bool {
        get { defaults.object(forKey: Self.automaticKey) as? Bool ?? true }
        set { defaults.set(newValue, forKey: Self.automaticKey) }
    }

    /// Leaves a note for the next launch: the server was running and must start again, with this model.
    public func noteRestart(model: String?) {
        let stored = Stored(model: model, at: now().timeIntervalSince1970)
        guard let data = try? JSONEncoder().encode(stored) else { return }
        defaults.set(String(decoding: data, as: UTF8.self), forKey: Self.restartKey)
    }

    public func clearRestart() { defaults.removeObject(forKey: Self.restartKey) }

    /// Reads the note and removes it, so it works once. A stale, malformed or foreign value gives nil.
    public func consumeRestart() -> Restart? {
        let text = defaults.string(forKey: Self.restartKey)
        clearRestart()
        guard let text, let stored = try? JSONDecoder().decode(Stored.self, from: Data(text.utf8)) else { return nil }
        let age = now().timeIntervalSince1970 - stored.at
        guard age >= 0, age <= Self.restartLifetime else { return nil }
        let model = stored.model?.trimmingCharacters(in: .whitespacesAndNewlines)
        return Restart(model: model?.isEmpty == false ? model : nil)
    }
}

import Foundation

public protocol ServeSettingsStore: Sendable {
    func load() -> ServeSettings
    func save(_ settings: ServeSettings)
}

public final class UserDefaultsServeSettingsStore: ServeSettingsStore, @unchecked Sendable {
    private static let storageKey = "serve.settings.v1"
    private let defaults: UserDefaults

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    public func load() -> ServeSettings {
        guard let data = defaults.data(forKey: Self.storageKey),
            let settings = try? JSONDecoder().decode(ServeSettings.self, from: data)
        else { return ServeSettings() }
        return settings
    }

    public func save(_ settings: ServeSettings) {
        if let data = try? JSONEncoder().encode(settings) { defaults.set(data, forKey: Self.storageKey) }
    }
}

public protocol Clipboard: Sendable {
    @MainActor func copy(_ text: String)
    /// For tokens and anything that contains one: kept out of clipboard history and cleared after a minute.
    @MainActor func copySecret(_ text: String)
}

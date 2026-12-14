import Foundation
import Observation

public enum ConnectionTestResult: Equatable, Sendable {
    case success(String)
    case failure(String)
}

/// Edits the connection settings (the admin socket path).
@MainActor
@Observable
public final class SettingsViewModel {
    public var draft: ConnectionSettings
    public private(set) var validationError: String?
    public private(set) var testing = false
    public private(set) var testResult: ConnectionTestResult?

    private let settingsStore: any ConnectionSettingsStore
    private let factory: any AdminClientFactory
    /// Called after a successful save; the app model hooks its reconnect in here.
    public var onApply: @MainActor () async -> Void

    public init(
        settingsStore: any ConnectionSettingsStore, factory: any AdminClientFactory,
        onApply: @escaping @MainActor () async -> Void = {}
    ) {
        self.settingsStore = settingsStore
        self.factory = factory
        self.onApply = onApply
        draft = settingsStore.load()
    }

    public func testConnection() async {
        testing = true
        testResult = nil
        defer { testing = false }
        do {
            let client = try factory.makeClient(for: try draft.validated())
            let overview = try await client.overview()
            testResult = .success(Strings.settingsTestOK(version: overview.version))
        } catch {
            testResult = .failure(ModelsViewModel.message(of: error))
        }
    }

    /// Validates, saves the settings and reconnects.
    public func save() async {
        validationError = nil
        do {
            _ = try draft.validated()
        } catch {
            validationError = ModelsViewModel.message(of: error)
            return
        }
        settingsStore.save(draft)
        Log.settings.info("settings saved")
        await onApply()
    }
}

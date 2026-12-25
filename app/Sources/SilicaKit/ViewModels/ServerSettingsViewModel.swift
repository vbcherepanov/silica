import Foundation
import Observation

/// Which Python runs the engine, in words for the settings screen.
public struct EngineRuntimeSummary: Equatable, Sendable {
    public enum Kind: Equatable, Sendable { case builtIn, custom, environment, missing }

    public var kind: Kind
    public var title: String
    /// The version line of the built-in runtime, or the path of another interpreter.
    public var detail: String?
    /// The app carries a runtime and it is not the one in use, so "use the built-in Python" does something.
    public var canSwitchToBuiltIn: Bool
}

/// Edits `ServeSettings`. Network exposure is handled by `NetworkViewModel`, tokens by `TokensViewModel`.
@MainActor
@Observable
public final class ServerSettingsViewModel {
    public var draft: ServeSettings
    /// The allowed host names as typed; parsed when saving.
    public var allowedHostsText: String
    public private(set) var message: String?
    public private(set) var error: String?

    private let store: any ServeSettingsStore
    private let readiness: @MainActor () -> NetworkReadiness
    /// Looked up once: the runtime lives in the bundle and does not change while the app runs.
    private let bundled: BundledRuntime?
    private let environment: @Sendable () -> [String: String]
    public var onSaved: @MainActor () -> Void = {}

    public init(
        store: any ServeSettingsStore, readiness: @escaping @MainActor () -> NetworkReadiness = { NetworkReadiness() },
        runtime: any BundledRuntimeLocating = BundleRuntimeLocator(),
        environment: @escaping @Sendable () -> [String: String] = { ProcessInfo.processInfo.environment }
    ) {
        self.store = store
        self.readiness = readiness
        bundled = runtime.locate()
        self.environment = environment
        let stored = store.load()
        draft = stored
        allowedHostsText = stored.allowedHosts.joined(separator: ", ")
    }

    /// The runtime the server would use with the Python field as it stands now; same order as the start check.
    public var runtimeSummary: EngineRuntimeSummary {
        let interpreter = EngineInterpreter.resolve(
            setting: draft.enginePython, environment: environment(), bundled: bundled)
        switch interpreter?.source {
        case .bundled:
            return EngineRuntimeSummary(
                kind: .builtIn, title: Loc.tr("Built-in"), detail: bundled?.summary, canSwitchToBuiltIn: false)
        case .setting:
            return EngineRuntimeSummary(
                kind: .custom, title: Loc.tr("Your own Python"), detail: interpreter?.path,
                canSwitchToBuiltIn: bundled != nil)
        case .environment:
            return EngineRuntimeSummary(
                kind: .environment, title: Loc.format("From %1$@", EngineInterpreter.environmentVariable),
                detail: interpreter?.path, canSwitchToBuiltIn: false)
        case nil:
            return EngineRuntimeSummary(
                kind: .missing, title: Loc.tr("No Python is set"), detail: nil, canSwitchToBuiltIn: false)
        }
    }

    /// Whether this build of the app carries a Python runtime at all.
    public var hasBuiltInRuntime: Bool { bundled != nil }

    /// Clears the chosen Python so the runtime inside the app is used, and saves.
    public func useBuiltInRuntime() {
        guard hasBuiltInRuntime else { return }
        draft.enginePython = ""
        save()
    }

    public func addModelDirectory(_ path: String) {
        let clean = path.trimmingCharacters(in: .whitespaces)
        guard !clean.isEmpty, !draft.modelDirs.contains(clean) else { return }
        draft.modelDirs.append(clean)
    }

    public func removeModelDirectory(_ path: String) {
        draft.modelDirs.removeAll { $0 == path }
    }

    public func clearMessage() {
        message = nil
    }

    /// Validates with the same rules that run before launch (including the network ones), then stores.
    public func save() {
        message = nil
        error = nil
        do {
            draft.allowedHosts = try ServeArguments.allowedHosts(from: allowedHostsText)
            allowedHostsText = draft.allowedHosts.joined(separator: ", ")
            _ = try ServeArguments.plan(settings: draft, adminSocket: "", readiness: readiness())
        } catch {
            self.error = ModelsViewModel.message(of: error)
            return
        }
        // Per-model settings are edited on the model cards, not here: keep what is stored.
        var stored = draft
        stored.modelOverrides = store.load().modelOverrides
        store.save(stored)
        message = Loc.tr("Server settings saved. Restart the server to apply them.")
        onSaved()
    }
}

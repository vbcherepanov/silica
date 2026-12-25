import Foundation
import Observation

public struct ActionFailure: Sendable, Equatable {
    public var action: ModelAction
    public var message: String
    public var code: String
}

public struct RescanState: Sendable, Equatable {
    public var pending = false
    public var result: RescanResult?
    public var error: String?
}

public enum ModelSort: String, CaseIterable, Sendable, Identifiable {
    case state, name, lastUsed
    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .state: Strings.sortState
        case .name: Strings.sortName
        case .lastUsed: Strings.sortLastUsed
        }
    }
}

/// An action that must be confirmed by the user before it is sent.
public enum PendingConfirmation: Sendable, Equatable {
    case unload(modelID: String, inflight: Int)
    case activate(modelID: String)

    public var modelID: String {
        switch self {
        case .unload(let id, _), .activate(let id): id
        }
    }
}

@MainActor
@Observable
public final class ModelsViewModel {
    public private(set) var models: [Model] = []
    public private(set) var loaded = false
    public private(set) var pending: [String: ModelAction] = [:]
    public private(set) var failures: [String: ActionFailure] = [:]
    public private(set) var announcement = ""
    public private(set) var rescan = RescanState()
    public var confirmation: PendingConfirmation?

    public var searchText = ""
    public var stateFilter: ModelState?
    public var kindFilter: ModelKind?
    public var sort: ModelSort = .state

    /// The thinking choice of each model that has one, as saved.
    public private(set) var thinkingChoices: [String: ThinkingChoice] = [:]

    private let client: any AdminClient
    private let serveStore: (any ServeSettingsStore)?

    public init(client: any AdminClient, serveStore: (any ServeSettingsStore)? = nil) {
        self.client = client
        self.serveStore = serveStore
        thinkingChoices = Self.choices(in: serveStore?.load())
    }

    private static func choices(in settings: ServeSettings?) -> [String: ThinkingChoice] {
        guard let settings else { return [:] }
        return settings.modelOverrides.mapValues { ThinkingChoice.choice(in: $0.chatTemplateKwargs) }
    }

    /// The control is for text models; a model without a thinking mode ignores the setting.
    public func offersThinking(_ model: Model) -> Bool {
        serveStore != nil && model.kind.servesChat && model.state != .unavailable
    }

    public func thinking(for model: Model) -> ThinkingChoice {
        thinkingChoices[model.id] ?? .modelDefault
    }

    /// Saved for the next server start: the gateway reads its model settings once.
    public func setThinking(_ choice: ThinkingChoice, for model: Model) {
        guard let serveStore else { return }
        var settings = serveStore.load()
        settings.setThinking(choice, for: model.id, path: model.path)
        serveStore.save(settings)
        thinkingChoices = Self.choices(in: settings)
    }

    public func actions(for model: Model) -> ActionAvailability {
        ModelRules.availableActions(for: model, among: models)
    }

    public var visible: [Model] {
        let needle = searchText.trimmingCharacters(in: .whitespaces).lowercased()
        let filtered = models.filter { model in
            (stateFilter == nil || model.state == stateFilter) && (kindFilter == nil || model.kind == kindFilter)
                && (needle.isEmpty
                    || ([model.id, model.path] + model.aliases).contains { $0.lowercased().contains(needle) })
        }
        return filtered.sorted(by: comparator)
    }

    private var comparator: (Model, Model) -> Bool {
        switch sort {
        case .name:
            return { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
        case .lastUsed:
            return {
                let (a, b) = ($0.lastUsedAt ?? .distantPast, $1.lastUsedAt ?? .distantPast)
                return a != b ? a > b : $0.id < $1.id
            }
        case .state:
            return {
                let (a, b) = (Self.rank($0.state), Self.rank($1.state))
                return a != b ? a < b : $0.id < $1.id
            }
        }
    }

    private static func rank(_ state: ModelState) -> Int {
        ModelRules.stateOrder.firstIndex(of: state) ?? ModelRules.stateOrder.count
    }

    public func clearFilters() {
        searchText = ""
        stateFilter = nil
        kindFilter = nil
    }

    /// Kinds that exist among the models, in display order; the filter menu offers only these.
    public var availableKinds: [ModelKind] {
        Array(Set(models.map(\.kind))).sorted { $0.sortRank < $1.sortRank }
    }

    // MARK: - Data in

    public func applySnapshot(_ next: [Model]) {
        models = next
        loaded = true
    }

    public func applyModel(_ model: Model) {
        var next = models
        if let index = next.firstIndex(where: { $0.id == model.id }) {
            next[index] = model
        } else {
            next.append(model)
        }
        if model.isDefault {
            for index in next.indices where next[index].id != model.id && next[index].isDefault {
                next[index].isDefault = false
            }
        }
        models = next
        loaded = true
    }

    private func patchState(_ id: String, _ state: ModelState) {
        guard var current = models.first(where: { $0.id == id }) else { return }
        current.state = state
        if state == .loading { current.error = nil }
        applyModel(current)
    }

    // MARK: - Actions

    public func load(_ id: String) async {
        await run(id, .load) { [client] in self.patchState(id, try await client.load(modelID: id)) }
    }

    public func togglePin(_ model: Model) async {
        let id = model.id
        let target = !model.pinned
        await run(id, .pin) { [client] in self.applyModel(try await client.pin(modelID: id, pinned: target)) }
    }

    public func makeDefault(_ id: String) async {
        await run(id, .default) { [client] in self.applyModel(try await client.makeDefault(modelID: id)) }
    }

    /// Destructive actions never run directly: they are staged here and need `confirmPending`.
    public func requestUnload(_ id: String) {
        confirmation = .unload(modelID: id, inflight: models.first { $0.id == id }?.inflight ?? 0)
    }

    public func requestActivate(_ id: String) {
        confirmation = .activate(modelID: id)
    }

    public func cancelConfirmation() {
        confirmation = nil
    }

    /// Sends the staged action. `force` only matters for unload.
    public func confirmPending(force: Bool = false) async {
        guard let staged = confirmation else { return }
        confirmation = nil
        switch staged {
        case .unload(let id, _):
            await run(id, .unload) { [client] in
                let state = try await client.unload(modelID: id, force: force)
                if state != .unloaded { self.patchState(id, state) }
            }
        case .activate(let id):
            await run(id, .activate) { [client] in self.patchState(id, try await client.activate(modelID: id)) }
        }
    }

    public func rescanFolder() async {
        guard !rescan.pending else { return }
        rescan = RescanState(pending: true)
        do {
            let result = try await client.rescan()
            rescan = RescanState(result: result)
            announcement = Strings.rescanAnnounce(added: result.added.count, removed: result.removed.count)
        } catch {
            let message = Self.message(of: error)
            rescan = RescanState(error: message)
            announcement = Strings.rescanFailed(message)
            Log.models.error("rescan failed: \(message, privacy: .public)")
        }
    }

    public func dismissFailure(_ id: String) {
        failures[id] = nil
    }

    public func dismissRescan() {
        rescan = RescanState()
    }

    public func reset() {
        models = []
        loaded = false
        pending = [:]
        failures = [:]
        announcement = ""
        confirmation = nil
        rescan = RescanState()
    }

    private func run(_ id: String, _ action: ModelAction, _ call: () async throws -> Void) async {
        guard pending[id] == nil else { return }
        pending[id] = action
        failures[id] = nil
        defer { pending[id] = nil }
        do {
            try await call()
            announcement = Strings.announceRequested(action: action.title, id: id)
            Log.models.info("action \(action.rawValue, privacy: .public) accepted")
        } catch {
            let failure = ActionFailure(action: action, message: Self.message(of: error), code: Self.code(of: error))
            failures[id] = failure
            announcement = Strings.announceFailed(action: action.title, id: id, message: failure.message)
            Log.models.error("action \(action.rawValue, privacy: .public) failed: \(failure.code, privacy: .public)")
        }
    }

    nonisolated static func message(of error: any Error) -> String {
        (error as? any LocalizedError)?.errorDescription ?? SystemFailure.describe(error).text
    }

    nonisolated static func code(of error: any Error) -> String {
        (error as? AdminError)?.code ?? "unknown"
    }
}

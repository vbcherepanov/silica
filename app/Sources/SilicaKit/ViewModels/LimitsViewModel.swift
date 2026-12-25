import Foundation
import Observation

/// What the server answered to a change, in plain words.
public struct LimitsOutcome: Equatable, Sendable {
    public var headline: String
    public var detail: String?
    /// Models that run with the old values until they are reloaded.
    public var reloadModels: [String]
}

/// Editable copy of the global limits. Values are GiB, as the user types them.
public struct GlobalLimitsDraft: Equatable, Sendable {
    public var limitGiB: Double
    public var swapEnabled: Bool
    public var swapGiB: Double
    public var requireAvailable: Bool
    public var force = false

    public init(_ limits: GlobalLimits) {
        limitGiB = Usage.gib(limits.memoryLimitBytes)
        swapEnabled = limits.swapLimitBytes > 0
        swapGiB = limits.swapLimitBytes > 0 ? Usage.gib(limits.swapLimitBytes) : 1
        requireAvailable = limits.requireAvailable
    }
}

/// Editable copy of one model's limits. A nil cap means "no explicit cap".
public struct ModelLimitsDraft: Equatable, Sendable {
    public var modelID: String
    public var kvGiB: Double
    public var maxNumSeqs: Int
    public var maxModelLen: Int
    public var capEnabled: Bool
    public var capGiB: Double

    public init(_ limits: ModelLimits) {
        modelID = limits.id
        kvGiB = Usage.gib(limits.kvBudgetBytes)
        maxNumSeqs = limits.maxNumSeqs
        maxModelLen = limits.maxModelLen
        capEnabled = limits.memoryCapBytes != nil
        capGiB = Usage.gib(limits.memoryCapBytes ?? limits.hardLimitBytes)
    }
}

@MainActor
@Observable
public final class LimitsViewModel {
    nonisolated public static let refreshSeconds = 5.0
    /// The smallest KV budget of a gateway that does not send `minimum_kv_budget_bytes` (older than automatic
    /// sizing). A newer gateway states the figure per model, so this is only the fallback for that older one.
    nonisolated public static let fallbackMinKVBudgetBytes = 256 * 1024 * 1024
    /// Any KV budget above zero is valid when the gateway states a floor of 0.
    nonisolated static let absoluteMinKVBudgetBytes = 1
    nonisolated public static let maxSeqs = 1024
    nonisolated public static let maxModelLen = 4_194_304

    public private(set) var snapshot: LimitsSnapshot?
    public private(set) var loaded = false
    public private(set) var error: String?
    public private(set) var busy = false
    public private(set) var outcome: LimitsOutcome?
    public var globalDraft: GlobalLimitsDraft?
    public var modelDraft: ModelLimitsDraft?
    public private(set) var fieldErrors: [String: String] = [:]
    public var pendingReload: String?
    /// True while the user is asked to confirm forgetting the measured sizing.
    public var pendingCalibrationReset = false
    public var selectedModelID: String? {
        didSet { if selectedModelID != oldValue { beginEditingSelected() } }
    }

    private let client: @MainActor () -> any AdminClient
    private let reload: @MainActor (String) async throws -> Void
    private let sleep: EventStreamRunner.Sleep
    private var loop: Task<Void, Never>?

    public init(
        client: @escaping @MainActor () -> any AdminClient,
        reload: @escaping @MainActor (String) async throws -> Void,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) }
    ) {
        self.client = client
        self.reload = reload
        self.sleep = sleep
    }

    // MARK: - Loading

    public func refresh() async {
        do {
            let next = try await client().limits()
            snapshot = next
            loaded = true
            error = nil
            // Never overwrite what the user is typing; take the server's values when nothing is being edited.
            if globalDraft == nil { globalDraft = GlobalLimitsDraft(next.global) }
            if modelDraft == nil { beginEditingSelected() }
        } catch is CancellationError {
            return
        } catch {
            self.error = ModelsViewModel.message(of: error)
            loaded = true
        }
    }

    public func start() {
        guard loop == nil else { return }
        loop = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refresh()
                let sleep = self.sleep
                do { try await sleep(Self.refreshSeconds) } catch { return }
            }
        }
    }

    public func stop() {
        loop?.cancel()
        loop = nil
    }

    public var selectedModel: ModelLimits? { snapshot?.models.first { $0.id == selectedModelID } }

    private func beginEditingSelected() {
        fieldErrors = fieldErrors.filter { !$0.key.hasPrefix("model.") }
        modelDraft = selectedModel.map(ModelLimitsDraft.init)
    }

    // MARK: - Global

    public var globalPercent: Double? {
        guard let draft = globalDraft, let physical = snapshot?.global.physicalMemoryBytes, physical > 0 else {
            return nil
        }
        return Usage.bytes(gib: draft.limitGiB).doubleValue / Double(physical)
    }

    public func setGlobalPercent(_ share: Double) {
        guard let physical = snapshot?.global.physicalMemoryBytes else { return }
        globalDraft?.limitGiB = Usage.gib(Int((Double(physical) * share).rounded()))
    }

    /// Problems found before anything is sent (the server checks again). Keys: `limit`, `swap`.
    public func globalProblems() -> [String: String] {
        guard let draft = globalDraft, let global = snapshot?.global else { return [:] }
        var problems: [String: String] = [:]
        let limit = Usage.bytes(gib: draft.limitGiB)
        if !(draft.limitGiB > 0) {
            problems["limit"] = Loc.tr("The memory limit must be above zero.")
        } else if limit > global.physicalMemoryBytes {
            problems["limit"] = Loc.format(
                "The memory limit cannot be above the memory of this Mac (%1$@).", Fmt.bytes(global.physicalMemoryBytes)
            )
        } else if limit < global.minimumMemoryLimitBytes && !draft.force {
            problems["limit"] = Loc.format(
                "Loaded or pinned models need at least %1$@. Lower it only with \"Apply anyway\".",
                Fmt.bytes(global.minimumMemoryLimitBytes))
        }
        if draft.swapEnabled && !(draft.swapGiB > 0) {
            problems["swap"] = Loc.tr("The swap limit must be above zero, or switch the check off.")
        }
        return problems
    }

    public var globalIsDirty: Bool {
        guard let draft = globalDraft, let global = snapshot?.global else { return false }
        return !globalPatch(draft, global).isEmpty
    }

    private func globalPatch(_ draft: GlobalLimitsDraft, _ global: GlobalLimits) -> GlobalLimitsPatch {
        var patch = GlobalLimitsPatch()
        let limit = Usage.bytes(gib: draft.limitGiB)
        if abs(limit - global.memoryLimitBytes) > 1024 { patch.memoryLimitBytes = .set(limit) }
        let swap = draft.swapEnabled ? Usage.bytes(gib: draft.swapGiB) : 0
        if abs(swap - global.swapLimitBytes) > 1024 { patch.swapLimitBytes = .set(swap) }
        if draft.requireAvailable != global.requireAvailable { patch.requireAvailable = .set(draft.requireAvailable) }
        patch.force = draft.force
        return patch
    }

    public func saveGlobal() async {
        guard let draft = globalDraft, let global = snapshot?.global else { return }
        let problems = globalProblems()
        guard problems.isEmpty else {
            fieldErrors = Dictionary(uniqueKeysWithValues: problems.map { ("global." + $0.key, $0.value) })
            return
        }
        let patch = globalPatch(draft, global)
        guard !patch.isEmpty else {
            outcome = LimitsOutcome(headline: Loc.tr("Nothing changed."), detail: nil, reloadModels: [])
            return
        }
        await applyGlobal { try await $0.setGlobalLimits(patch) }
    }

    public func resetGlobal() async {
        await applyGlobal { try await $0.resetGlobalLimits() }
    }

    /// Removes the override of one global value; `field` is `limit`, `swap` or `require`.
    public func resetGlobalField(_ field: String) async {
        var patch = GlobalLimitsPatch()
        switch field {
        case "limit":
            patch.memoryLimitBytes = .clear
            patch.utilization = .clear
        case "swap": patch.swapLimitBytes = .clear
        default: patch.requireAvailable = .clear
        }
        await applyGlobal { try await $0.setGlobalLimits(patch) }
    }

    private func applyGlobal(_ call: (any AdminClient) async throws -> GlobalLimitsChange) async {
        busy = true
        defer { busy = false }
        fieldErrors = fieldErrors.filter { !$0.key.hasPrefix("global.") }
        do {
            let change = try await call(client())
            outcome = Self.describe(change)
            error = nil
            globalDraft = GlobalLimitsDraft(change.limits)
            await refresh()
        } catch {
            fail(error, scope: "global")
        }
    }

    // MARK: - Models

    public func modelProblems() -> [String: String] {
        guard let draft = modelDraft, let model = selectedModel, let global = snapshot?.global else { return [:] }
        var problems: [String: String] = [:]
        let kv = Usage.bytes(gib: draft.kvGiB)
        let minimumKV = Self.minKVBudgetBytes(of: model)
        // A budget the user did not touch is never a problem: the gateway may have derived one below the floor.
        if abs(kv - model.kvBudgetBytes) > 1024, kv < minimumKV {
            problems["kv"] = Loc.format("The KV budget must be at least %1$@.", Fmt.bytes(minimumKV))
        }
        if draft.maxNumSeqs != model.maxNumSeqs, !(1...Self.maxSeqs).contains(draft.maxNumSeqs) {
            problems["seqs"] = Loc.format("Parallel requests: from 1 to %1$@.", Fmt.int(Self.maxSeqs))
        }
        // 0 is the engine default; it is only valid while the value is left as it is.
        if draft.maxModelLen != model.maxModelLen, !(1...Self.maxModelLen).contains(draft.maxModelLen) {
            problems["len"] = Loc.format("Context length: from 1 to %1$@.", Fmt.int(Self.maxModelLen))
        }
        if draft.capEnabled {
            let cap = Usage.bytes(gib: draft.capGiB)
            if cap < model.minimumBytes {
                problems["cap"] = Loc.format(
                    "The cap must be at least %1$@: that is the least this model can run with.",
                    Fmt.bytes(model.minimumBytes))
            } else if cap > global.memoryLimitBytes {
                problems["cap"] = Loc.format(
                    "The cap cannot be above the memory limit of silica (%1$@).", Fmt.bytes(global.memoryLimitBytes))
            }
        }
        return problems
    }

    /// The floor of the KV budget of `model`: the figure of the gateway, else the fallback of an older gateway.
    nonisolated static func minKVBudgetBytes(of model: ModelLimits) -> Int {
        max(model.minimumKVBudgetBytes ?? fallbackMinKVBudgetBytes, absoluteMinKVBudgetBytes)
    }

    private func modelPatch(_ draft: ModelLimitsDraft, _ model: ModelLimits) -> ModelLimitsPatch {
        var patch = ModelLimitsPatch()
        let kv = Usage.bytes(gib: draft.kvGiB)
        if abs(kv - model.kvBudgetBytes) > 1024 { patch.kvBudgetBytes = .set(kv) }
        if draft.maxNumSeqs != model.maxNumSeqs { patch.maxNumSeqs = .set(draft.maxNumSeqs) }
        if draft.maxModelLen != model.maxModelLen { patch.maxModelLen = .set(draft.maxModelLen) }
        if draft.capEnabled {
            let cap = Usage.bytes(gib: draft.capGiB)
            if model.memoryCapBytes.map({ abs($0 - cap) > 1024 }) ?? true { patch.memoryCapBytes = .set(cap) }
        } else if model.memoryCapBytes != nil {
            patch.memoryCapBytes = .clear
        }
        return patch
    }

    public var modelIsDirty: Bool {
        guard let draft = modelDraft, let model = selectedModel else { return false }
        return !modelPatch(draft, model).isEmpty
    }

    public func saveModel() async {
        guard let draft = modelDraft, let model = selectedModel else { return }
        let problems = modelProblems()
        guard problems.isEmpty else {
            fieldErrors = Dictionary(uniqueKeysWithValues: problems.map { ("model." + $0.key, $0.value) })
            return
        }
        let patch = modelPatch(draft, model)
        guard !patch.isEmpty else {
            outcome = LimitsOutcome(headline: Loc.tr("Nothing changed."), detail: nil, reloadModels: [])
            return
        }
        await applyModel(model.id) { try await $0.setModelLimits(id: model.id, patch) }
    }

    public func resetModel() async {
        guard let model = selectedModel else { return }
        await applyModel(model.id) { try await $0.resetModelLimits(id: model.id) }
    }

    /// Removes one override of the selected model; `field` is `kv`, `seqs`, `len` or `cap`.
    public func resetModelField(_ field: String) async {
        guard let model = selectedModel else { return }
        var patch = ModelLimitsPatch()
        switch field {
        case "kv": patch.kvBudgetBytes = .clear
        case "seqs": patch.maxNumSeqs = .clear
        case "len": patch.maxModelLen = .clear
        default: patch.memoryCapBytes = .clear
        }
        await applyModel(model.id) { try await $0.setModelLimits(id: model.id, patch) }
    }

    private func applyModel(_ id: String, _ call: (any AdminClient) async throws -> ModelLimitsChange) async {
        busy = true
        defer { busy = false }
        fieldErrors = fieldErrors.filter { !$0.key.hasPrefix("model.") }
        do {
            let change = try await call(client())
            outcome = Self.describe(change)
            error = nil
            modelDraft = nil
            await refresh()
            beginEditingSelected()
        } catch {
            fail(error, scope: "model")
        }
    }

    private func fail(_ failure: any Error, scope: String) {
        if case AdminError.invalidLimits(let message, let fields) = failure {
            var map: [String: String] = [:]
            for field in fields { map[scope + "." + Self.shortKey(field.path)] = field.message }
            fieldErrors.merge(map) { _, new in new }
            if map.isEmpty { error = message }
            return
        }
        error = ModelsViewModel.message(of: failure)
    }

    /// Server body keys to the keys of `globalProblems()` / `modelProblems()`.
    static func shortKey(_ path: String) -> String {
        switch path {
        case "memory_limit_bytes", "utilization": "limit"
        case "swap_limit_bytes": "swap"
        case "require_available": "require"
        case "kv_budget_bytes": "kv"
        case "max_num_seqs": "seqs"
        case "max_model_len": "len"
        case "memory_cap_bytes": "cap"
        default: path
        }
    }

    public func fieldError(_ key: String) -> String? { fieldErrors[key] }

    public func dismissOutcome() { outcome = nil }

    // MARK: - Measured sizing

    /// Where the plan of the next load comes from, in words; nil when the gateway does not say.
    nonisolated public static func sizingText(_ model: ModelLimits) -> String? {
        switch (model.sizing, model.sizingBasis) {
        case (.some(.fixed), _), (_, .some(.fixed)): Loc.tr("Fixed allowances")
        case (.some(.auto), .some(.calibrated)): Loc.tr("Measured on earlier loads")
        case (.some(.auto), .some(.prior)): Loc.tr("Estimated from the weights; not measured yet")
        default: nil
        }
    }

    /// Kernel kills of the model, in words; nil while there were none.
    nonisolated public static func killsText(_ model: ModelLimits) -> String? {
        var parts: [String] = []
        if model.limitKills > 0 {
            parts.append(Loc.format("Stopped at its memory limit: %1$@.", Fmt.int(model.limitKills)))
        }
        if model.pressureKills > 0 {
            parts.append(Loc.format("Stopped by memory pressure on the Mac: %1$@.", Fmt.int(model.pressureKills)))
        }
        return parts.isEmpty ? nil : parts.joined(separator: " ")
    }

    public func requestCalibrationReset() { pendingCalibrationReset = true }

    public func cancelCalibrationReset() { pendingCalibrationReset = false }

    public func confirmCalibrationReset() async {
        guard pendingCalibrationReset else { return }
        pendingCalibrationReset = false
        busy = true
        defer { busy = false }
        do {
            let next = try await client().resetCalibration()
            snapshot = next
            loaded = true
            error = nil
            outcome = LimitsOutcome(
                headline: Loc.tr("Measured sizing was reset."),
                detail: Loc.tr(
                    "Models are planned from their weights again until they load. Loaded models keep running as they are."
                ), reloadModels: [])
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    // MARK: - Reload after a per-model change

    public func requestReload(_ id: String) { pendingReload = id }

    public func cancelReload() { pendingReload = nil }

    public func confirmReload() async {
        guard let id = pendingReload else { return }
        pendingReload = nil
        busy = true
        defer { busy = false }
        do {
            try await reload(id)
            outcome = LimitsOutcome(
                headline: Loc.format("%1$@ is reloading with the new limits.", id), detail: nil, reloadModels: [])
            await refresh()
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    // MARK: - What the server said

    static func describe(_ change: GlobalLimitsChange) -> LimitsOutcome {
        var headline: String
        var detail: String?
        switch change.applies {
        case .immediate where change.pendingUntilIdle:
            headline = Loc.tr("Saved. The rest takes effect as soon as the busy models are idle.")
        case .pendingUntilIdle:
            headline = Loc.tr("Saved. It takes effect as soon as the busy models are idle.")
        case .nextLoad:
            headline = Loc.tr("Saved. It takes effect the next time a model loads.")
        case .immediate, .unknown:
            headline = Loc.tr("Applied now.")
        }
        if !change.evicting.isEmpty {
            detail = Loc.format(
                "Stopped to fit the new limit: %1$@. They load again on the next request.",
                change.evicting.joined(separator: ", "))
        }
        if change.pendingUntilIdle && change.applies == .immediate {
            detail = [
                detail, Loc.tr("The gateway keeps retrying once a second; busy and pinned models are never killed."),
            ]
            .compactMap { $0 }.joined(separator: " ")
        }
        return LimitsOutcome(headline: headline, detail: detail, reloadModels: [])
    }

    static func describe(_ change: ModelLimitsChange) -> LimitsOutcome {
        let id = change.limits.id
        if change.reloadRequired {
            return LimitsOutcome(
                headline: Loc.tr("Saved. The loaded model still runs with the old values."),
                detail: Loc.tr("Reload the model to use the new values; until then nothing changes for clients."),
                reloadModels: [id])
        }
        switch change.applies {
        case .immediate: return LimitsOutcome(headline: Loc.tr("Applied now."), detail: nil, reloadModels: [])
        case .pendingUntilIdle:
            return LimitsOutcome(
                headline: Loc.tr("Saved. It takes effect as soon as the busy models are idle."), detail: nil,
                reloadModels: [])
        case .nextLoad, .unknown:
            return LimitsOutcome(
                headline: Loc.tr("Saved. It takes effect the next time the model loads."), detail: nil,
                reloadModels: [])
        }
    }
}

extension GlobalLimitsPatch {
    var isEmpty: Bool {
        memoryLimitBytes == .keep && utilization == .keep && swapLimitBytes == .keep && requireAvailable == .keep
    }
}

extension ModelLimitsPatch {
    var isEmpty: Bool {
        kvBudgetBytes == .keep && maxNumSeqs == .keep && maxModelLen == .keep && memoryCapBytes == .keep
    }
}

extension Int {
    fileprivate var doubleValue: Double { Double(self) }
}

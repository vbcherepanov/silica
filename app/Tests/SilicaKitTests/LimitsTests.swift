import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

enum LimitsFixtures {
    static let global = """
        {"memory_limit_bytes":12884901888,"source":"utilization","utilization":0.75,
         "physical_memory_bytes":17179869184,"minimum_memory_limit_bytes":2147483648,
         "swap_limit_bytes":1073741824,"swap_limit_source":"default","swap_growth_bytes":209715200,
         "require_available":true,"require_available_source":"default","available_memory_bytes":null}
        """
    static let model = """
        {"id":"qwen","state":"ready","loaded":true,"weights_bytes":2156723200,"kv_budget_bytes":6442450944,
         "kv_budget_source":"default","kv_limited_by_cap":false,"max_num_seqs":8,"max_num_seqs_source":"config",
         "max_model_len":0,"max_model_len_source":"default","memory_cap_bytes":null,"memory_cap_source":"default",
         "hard_limit_bytes":8068792320,"minimum_bytes":2156723200,"footprint_actual_bytes":5300000000,
         "reload_required":false,"active_kv_budget_bytes":6442450944,"active_hard_limit_bytes":8068792320}
        """
    /// A gateway with automatic sizing: the same model with the new keys.
    static let autoModel = model.replacingOccurrences(
        of: #""reload_required":false"#,
        with: #""reload_required":false,"kv_shrunk_to_fit":true,"sizing":"auto","sizing_basis":"calibrated","#
            + #""limit_kills":2,"pressure_kills":1,"minimum_kv_budget_bytes":134217728,"kernel_limit_bytes":0"#)
    static let snapshot = #"{"global":\#(global),"models":[\#(model)]}"#
    static let globalChange =
        #"{"limits":\#(global),"applies":"immediate","pending_until_idle":true,"evicting":["other"]}"#
    static let modelChange = #"{"limits":\#(model),"applies":"next_load","reload_required":true}"#

    static func snapshotValue() throws -> LimitsSnapshot { try decode(LimitsSnapshot.self, snapshot) }
}

@Suite(.english) struct LimitsDTOTests {
    @Test func snapshotDecodes() throws {
        let value = try LimitsFixtures.snapshotValue()
        #expect(value.global.memoryLimitBytes == 12_884_901_888 && value.global.source == .utilization)
        #expect(value.global.availableMemoryBytes == nil && value.global.swapLimitSource == .default)
        let model = try #require(value.models.first)
        #expect(model.maxNumSeqsSource == .config && model.memoryCapBytes == nil && model.maxModelLen == 0)
        #expect(!model.hasOverride)
    }

    @Test func oldServerKeepsSafeDefaults() throws {
        let model = try #require(try LimitsFixtures.snapshotValue().models.first)
        #expect(!model.kvShrunkToFit && model.sizing == nil && model.sizingBasis == nil)
        #expect(model.limitKills == 0 && model.pressureKills == 0 && model.minimumKVBudgetBytes == nil)
        #expect(!model.isMeasured && !model.isPrior)
        #expect(LimitsViewModel.minKVBudgetBytes(of: model) == LimitsViewModel.fallbackMinKVBudgetBytes)
        #expect(LimitsViewModel.sizingText(model) == nil && LimitsViewModel.killsText(model) == nil)
    }

    @Test func newServerFieldsDecode() throws {
        let model = try decode(ModelLimits.self, LimitsFixtures.autoModel)
        #expect(model.kvShrunkToFit && model.sizing == .auto && model.sizingBasis == .calibrated)
        #expect(model.limitKills == 2 && model.pressureKills == 1 && model.minimumKVBudgetBytes == 134_217_728)
        #expect(model.isMeasured && !model.isPrior)
        #expect(LimitsViewModel.minKVBudgetBytes(of: model) == 134_217_728)
        #expect(LimitsViewModel.sizingText(model) != nil && LimitsViewModel.killsText(model) != nil)
    }

    @Test func unknownSizingValuesDoNotFail() throws {
        let json = LimitsFixtures.autoModel.replacingOccurrences(of: "calibrated", with: "learned")
            .replacingOccurrences(of: #""auto""#, with: #""adaptive""#)
        let model = try decode(ModelLimits.self, json)
        #expect(model.sizing == .unknown && model.sizingBasis == .unknown && !model.isMeasured)
    }

    @Test func zeroMinimumMeansAnyBudgetAboveZero() throws {
        let json = LimitsFixtures.autoModel.replacingOccurrences(of: "134217728", with: "0")
        let model = try decode(ModelLimits.self, json)
        #expect(LimitsViewModel.minKVBudgetBytes(of: model) == LimitsViewModel.absoluteMinKVBudgetBytes)
    }

    @Test func swapLimitIsAutomaticOnlyFromTheDefaultSource() throws {
        var global = try decode(GlobalLimits.self, LimitsFixtures.global)
        #expect(global.swapLimitIsAutomatic)
        global.swapLimitSource = .config
        #expect(!global.swapLimitIsAutomatic)
        global.swapLimitSource = .default
        global.swapLimitBytes = 0
        #expect(!global.swapLimitIsAutomatic)
    }

    @Test func unknownSourceAndAppliesDoNotFail() throws {
        let json = LimitsFixtures.globalChange.replacingOccurrences(of: "immediate", with: "later")
        let change = try decode(GlobalLimitsChange.self, json)
        #expect(change.applies == .unknown)
    }

    @Test func patchEncodesOnlyChosenFieldsAndNullForClear() throws {
        var patch = GlobalLimitsPatch()
        patch.memoryLimitBytes = .set(1024)
        patch.swapLimitBytes = .clear
        patch.force = true
        let data = try JSONEncoder().encode(LimitsBody(patch))
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(Set(object.keys) == ["memory_limit_bytes", "swap_limit_bytes", "force"])
        #expect(object["memory_limit_bytes"] as? Int == 1024)
        #expect(object["swap_limit_bytes"] is NSNull)
        #expect(object["force"] as? Bool == true)
    }

    @Test func emptyPatchEncodesEmptyObject() throws {
        let data = try JSONEncoder().encode(LimitsBody(ModelLimitsPatch()))
        #expect(String(decoding: data, as: UTF8.self) == "{}")
    }

    @Test func clientUsesTheContractPaths() async throws {
        let transport = StubTransport { request in
            switch (request.method, request.target) {
            case (.get, "/admin/api/limits"): return StubTransport.json(200, LimitsFixtures.snapshot)
            case (_, "/admin/api/limits/global"): return StubTransport.json(200, LimitsFixtures.globalChange)
            case (_, "/admin/api/limits/calibration"): return StubTransport.json(200, LimitsFixtures.snapshot)
            default: return StubTransport.json(200, LimitsFixtures.modelChange)
            }
        }
        let client = HTTPAdminClient(transport: transport)
        _ = try await client.limits()
        var patch = GlobalLimitsPatch()
        patch.utilization = .set(0.6)
        _ = try await client.setGlobalLimits(patch)
        _ = try await client.resetGlobalLimits()
        var modelPatch = ModelLimitsPatch()
        modelPatch.memoryCapBytes = .clear
        _ = try await client.setModelLimits(id: "a/b", modelPatch)
        _ = try await client.resetModelLimits(id: "a/b")
        _ = try await client.resetCalibration()
        let targets = transport.requests.map { "\($0.method.rawValue) \($0.target)" }
        #expect(
            targets == [
                "GET /admin/api/limits", "PUT /admin/api/limits/global", "DELETE /admin/api/limits/global",
                "PUT /admin/api/limits/models/a%2Fb", "DELETE /admin/api/limits/models/a%2Fb",
                "DELETE /admin/api/limits/calibration",
            ])
        let body = try #require(transport.requests[1].body)
        #expect(String(decoding: body, as: UTF8.self) == #"{"utilization":0.6}"#)
    }

    @Test func invalidLimitsCarriesFieldPaths() {
        let body =
            #"{"error":{"code":"invalid_limits","message":"bad","fields":[{"path":"memory_cap_bytes","message":"too small"}]}}"#
        let head = HTTPResponseHead(status: 400, reason: "Bad Request", headers: HTTPHeaders())
        let error = HTTPAdminClient.failure(for: head, body: Data(body.utf8))
        #expect(
            error
                == .invalidLimits(message: "bad", fields: [FieldError(path: "memory_cap_bytes", message: "too small")]))
    }
}

@MainActor
@Suite(.english) struct LimitsViewModelTests {
    func make(
        reloads: @escaping @MainActor (String) async throws -> Void = { _ in }
    ) throws -> (vm: LimitsViewModel, client: StubClient) {
        let client = StubClient()
        let snapshot = try LimitsFixtures.snapshotValue()
        client.onLimits = { snapshot }
        let vm = LimitsViewModel(client: { client }, reload: reloads, sleep: InstantSleeper().sleep)
        return (vm, client)
    }

    @Test func refreshFillsTheDraftsOnce() async throws {
        let s = try make()
        s.vm.selectedModelID = "qwen"
        await s.vm.refresh()
        #expect(s.vm.globalDraft?.limitGiB == 12 && s.vm.modelDraft?.modelID == "qwen")
        s.vm.globalDraft?.limitGiB = 9
        await s.vm.refresh()
        #expect(s.vm.globalDraft?.limitGiB == 9)
    }

    @Test func kvFloorComesFromTheServerAndOnlyChecksChangedValues() async throws {
        let client = StubClient()
        let model = try decode(ModelLimits.self, LimitsFixtures.autoModel)
        let snapshot = LimitsSnapshot(global: try decode(GlobalLimits.self, LimitsFixtures.global), models: [model])
        client.onLimits = { snapshot }
        let vm = LimitsViewModel(client: { client }, reload: { _ in }, sleep: InstantSleeper().sleep)
        vm.selectedModelID = "qwen"
        await vm.refresh()
        #expect(vm.modelProblems()["kv"] == nil)
        vm.modelDraft?.kvGiB = 0.0625
        #expect(vm.modelProblems()["kv"] != nil)
        vm.modelDraft?.kvGiB = 0.125
        #expect(vm.modelProblems()["kv"] == nil)
    }

    @Test func resettingMeasuredSizingAsksFirst() async throws {
        let s = try make()
        await s.vm.confirmCalibrationReset()
        #expect(!s.client.calls.contains("resetCalibration"))
        s.vm.requestCalibrationReset()
        s.vm.cancelCalibrationReset()
        await s.vm.confirmCalibrationReset()
        #expect(!s.client.calls.contains("resetCalibration"))
        s.vm.requestCalibrationReset()
        await s.vm.confirmCalibrationReset()
        #expect(s.client.calls.contains("resetCalibration") && !s.vm.pendingCalibrationReset)
        #expect(s.vm.outcome != nil && s.vm.error == nil && s.vm.snapshot != nil)
    }

    @Test func percentOfPhysicalMemory() async throws {
        let s = try make()
        await s.vm.refresh()
        #expect(s.vm.globalPercent == 0.75)
        s.vm.setGlobalPercent(0.5)
        #expect(s.vm.globalDraft?.limitGiB == 8)
    }

    @Test func globalValidation() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.globalDraft?.limitGiB = 32
        #expect(s.vm.globalProblems()["limit"] != nil)
        s.vm.globalDraft?.limitGiB = 1
        #expect(s.vm.globalProblems()["limit"] != nil)
        s.vm.globalDraft?.force = true
        #expect(s.vm.globalProblems()["limit"] == nil)
        s.vm.globalDraft?.swapEnabled = true
        s.vm.globalDraft?.swapGiB = 0
        #expect(s.vm.globalProblems()["swap"] != nil)
        s.vm.globalDraft?.swapEnabled = false
        #expect(s.vm.globalProblems()["swap"] == nil)
    }

    @Test func invalidGlobalDraftIsNotSent() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.globalDraft?.limitGiB = 64
        await s.vm.saveGlobal()
        #expect(s.client.calls.filter { $0.hasPrefix("setGlobalLimits") }.isEmpty)
        #expect(s.vm.fieldError("global.limit") != nil)
    }

    @Test func savingSendsOnlyWhatChangedAndSwapOffIsZero() async throws {
        let s = try make()
        let seen = LockedBox<GlobalLimitsPatch?>(nil)
        s.client.onSetGlobal = { patch in
            seen.value = patch
            return try decode(GlobalLimitsChange.self, LimitsFixtures.globalChange)
        }
        await s.vm.refresh()
        s.vm.globalDraft?.swapEnabled = false
        await s.vm.saveGlobal()
        let patch = try #require(seen.value)
        #expect(patch.swapLimitBytes == .set(0) && patch.memoryLimitBytes == .keep && patch.requireAvailable == .keep)
    }

    @Test func pendingUntilIdleAndEvictionsAreExplained() async throws {
        let s = try make()
        s.client.onSetGlobal = { _ in try decode(GlobalLimitsChange.self, LimitsFixtures.globalChange) }
        await s.vm.refresh()
        s.vm.globalDraft?.limitGiB = 10
        await s.vm.saveGlobal()
        let outcome = try #require(s.vm.outcome)
        #expect(outcome.headline.contains("busy models are idle"))
        #expect(outcome.detail?.contains("other") == true)
    }

    @Test func modelChangeThatNeedsReloadOffersIt() async throws {
        let reloaded = LockedBox<[String]>([])
        let s = try make { id in reloaded.value.append(id) }
        s.client.onSetModel = { _, _ in try decode(ModelLimitsChange.self, LimitsFixtures.modelChange) }
        s.vm.selectedModelID = "qwen"
        await s.vm.refresh()
        s.vm.modelDraft?.maxNumSeqs = 4
        await s.vm.saveModel()
        #expect(s.vm.outcome?.reloadModels == ["qwen"] && s.vm.pendingReload == nil)
        #expect(reloaded.value.isEmpty)
        s.vm.requestReload("qwen")
        await s.vm.confirmReload()
        #expect(reloaded.value == ["qwen"] && s.vm.pendingReload == nil)
    }

    @Test func cancellingTheReloadDoesNothing() async throws {
        let reloaded = LockedBox<[String]>([])
        let s = try make { id in reloaded.value.append(id) }
        s.vm.requestReload("qwen")
        s.vm.cancelReload()
        await s.vm.confirmReload()
        #expect(reloaded.value.isEmpty)
    }

    @Test func modelValidationUsesMinimumBytesAndGlobalLimit() async throws {
        let s = try make()
        s.vm.selectedModelID = "qwen"
        await s.vm.refresh()
        s.vm.modelDraft?.capEnabled = true
        s.vm.modelDraft?.capGiB = 1
        #expect(s.vm.modelProblems()["cap"] != nil)
        s.vm.modelDraft?.capGiB = 20
        #expect(s.vm.modelProblems()["cap"] != nil)
        s.vm.modelDraft?.capGiB = 8
        #expect(s.vm.modelProblems()["cap"] == nil)
        s.vm.modelDraft?.kvGiB = 0.1
        s.vm.modelDraft?.maxNumSeqs = 0
        s.vm.modelDraft?.maxModelLen = 5_000_000
        let problems = s.vm.modelProblems()
        #expect(problems["kv"] != nil && problems["seqs"] != nil && problems["len"] != nil)
    }

    @Test func serverFieldErrorsLandOnTheirFields() async throws {
        let s = try make()
        s.client.onSetModel = { _, _ in
            throw AdminError.invalidLimits(
                message: "bad", fields: [FieldError(path: "memory_cap_bytes", message: "below the minimum")])
        }
        s.vm.selectedModelID = "qwen"
        await s.vm.refresh()
        s.vm.modelDraft?.maxNumSeqs = 2
        await s.vm.saveModel()
        #expect(s.vm.fieldError("model.cap") == "below the minimum" && s.vm.error == nil)
    }

    @Test func clearingTheCapSendsNull() async throws {
        let s = try make()
        let capped = LockedBox<ModelLimitsPatch?>(nil)
        var snapshot = try LimitsFixtures.snapshotValue()
        snapshot.models[0].memoryCapBytes = 8 * Usage.bytesPerGiB
        let fixed = snapshot
        s.client.onLimits = { fixed }
        s.client.onSetModel = { _, patch in
            capped.value = patch
            return try decode(ModelLimitsChange.self, LimitsFixtures.modelChange)
        }
        s.vm.selectedModelID = "qwen"
        await s.vm.refresh()
        s.vm.modelDraft?.capEnabled = false
        await s.vm.saveModel()
        #expect(capped.value?.memoryCapBytes == .clear)
    }

    @Test func absurdTypedValuesDoNotTrap() {
        #expect(Usage.bytes(gib: .nan) == -1)
        #expect(Usage.bytes(gib: .infinity) == Usage.maxBytes)
        #expect(Usage.bytes(gib: 1e300) == Usage.maxBytes)
        #expect(Usage.bytes(gib: -5) == -1)
        #expect(Fmt.duration(1e300) != Strings.none)
    }

    @Test func overshootIsNotHiddenByTheClamp() {
        let text = Usage.text(used: 11 * Usage.bytesPerGiB, limit: 10 * Usage.bytesPerGiB)
        #expect(text.hasSuffix("(110%)"), "\(text)")
    }

    @Test func absurdGlobalLimitIsRejectedByValidation() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.globalDraft?.limitGiB = .nan
        #expect(s.vm.globalProblems()["limit"] != nil)
        s.vm.globalDraft?.limitGiB = 1e300
        #expect(s.vm.globalProblems()["limit"] != nil)
    }

    @Test func usageTextIsTheSameEverywhere() {
        let text = Usage.text(used: 5 * Usage.bytesPerGiB, limit: 10 * Usage.bytesPerGiB)
        #expect(text == "\(Fmt.bytes(5 * Usage.bytesPerGiB)) of \(Fmt.bytes(10 * Usage.bytesPerGiB)) (50%)")
    }
}

final class LockedBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value
    init(_ value: Value) { stored = value }
    var value: Value {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
    /// Atomic read-modify-write; `value.append(...)` from concurrent tasks loses updates.
    func mutate(_ change: (inout Value) -> Void) { lock.withLock { change(&stored) } }
}

@MainActor
@Suite(.russian) struct LimitsRussianTests {
    @Test func usageAndMessagesAreRussian() throws {
        let text = Usage.text(used: 5 * Usage.bytesPerGiB, limit: 10 * Usage.bytesPerGiB)
        #expect(text.contains("из") && text.contains("ГиБ"))
        #expect(
            LimitsViewModel.describe(try GlobalLimitsChange.sample(applies: .immediate)).headline == "Применено сразу.")
    }
}

extension GlobalLimitsChange {
    static func sample(applies: LimitApplies) throws -> GlobalLimitsChange {
        let json = LimitsFixtures.globalChange.replacingOccurrences(of: "immediate", with: applies.rawValue)
            .replacingOccurrences(of: "\"pending_until_idle\":true", with: "\"pending_until_idle\":false")
            .replacingOccurrences(of: "[\"other\"]", with: "[]")
        return try decode(GlobalLimitsChange.self, json)
    }
}

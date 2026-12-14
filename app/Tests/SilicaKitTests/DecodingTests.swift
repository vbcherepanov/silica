import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

@Suite(.english) struct DecodingTests {
    @Test func overviewFromSpec() throws {
        let value = try decode(Overview.self, Fixtures.overview)
        #expect(value.version == "0.1.0")
        #expect(value.uptimeMs == 123456)
        #expect(value.host == HostInfo(chip: "Apple M2 Max", memoryTotalBytes: 68_719_476_736))
        #expect(value.memory.limitBytes == 48_103_633_715)
        #expect(value.memory.engineFootprintBytes == 5_300_000_000)
        #expect(value.memory.swapLimitBytes == 1_073_741_824)
        #expect(value.totals.tokensPerSecond == 1180.5)
        #expect(value.totals.requestsTotal == 9812)
        #expect(value.defaultModel == "qwen3-1.7b")
        #expect(value.authRequired)
        #expect(value.startedAt == Date(timeIntervalSince1970: 1_796_896_800))
    }

    @Test func overviewFromOlderGatewayHasNoSwapFieldsAndFractionalTimestamp() throws {
        let value = try decode(Overview.self, Fixtures.overviewOld)
        #expect(value.memory.swapLimitBytes == nil)
        #expect(value.memory.engineFootprintBytes == nil)
        #expect(value.defaultModel == nil)
        #expect(!value.authRequired)
        let figures = MemoryFigures(value.memory)
        #expect(figures == MemoryFigures(MemoryInfo(limitBytes: 100, reservedBytes: 10, engineActiveBytes: 5)))
        #expect(figures.swapLimitBytes == 0)
        let start = try #require(value.startedAt)
        #expect(abs(start.timeIntervalSince1970 - 1_796_896_800.123456) < 0.001)
    }

    @Test func modelWithEngineStats() throws {
        let model = try decode(Model.self, Fixtures.modelReady)
        #expect(model.state == .ready)
        #expect(model.isDefault)
        #expect(model.aliases == ["gpt-4o-mini"])
        #expect(model.hardLimitBytes == 8_068_792_320)
        #expect(model.idleTtlMs == 900_000)
        #expect(model.capabilities == Capabilities(chatTemplate: true, thinking: true, toolCalling: true))
        let engine = try #require(model.engine)
        #expect(engine.kvUsedBytes == 3_221_225_472)
        #expect(engine.preemptionsTotal == 7)
        #expect(engine.lastStepMs == 12.5)
        #expect(model.loadedAt == Date(timeIntervalSince1970: 1_796_896_860.5))
        #expect(model.lastUsedAt == Date(timeIntervalSince1970: 1_796_897_100))
    }

    @Test func modelWithoutOptionalFields() throws {
        let model = try decode(Model.self, Fixtures.modelUnloaded)
        #expect(model.state == .unloaded)
        #expect(model.source == .discovered)
        #expect(model.engine == nil)
        #expect(model.idleTtlMs == nil)
        #expect(model.loadMs == nil)
        #expect(model.footprintActualBytes == nil)
        #expect(!ModelMemoryFigures(model).hasProcess)
    }

    @Test func failedModelKeepsErrorText() throws {
        let model = try decode(Model.self, Fixtures.modelFailed)
        #expect(model.state == .failed)
        #expect(model.error?.contains("hard limit 8068792320") == true)
        #expect(model.pinned)
    }

    @Test func unknownEnumValuesDoNotBreakDecoding() throws {
        let json = Fixtures.modelUnloaded
            .replacingOccurrences(of: "\"unloaded\"", with: "\"hibernating\"")
            .replacingOccurrences(of: "\"discovered\"", with: "\"cloud\"")
        let model = try decode(Model.self, json)
        #expect(model.state == .unknown)
        #expect(model.source == .unknown)
    }

    @Test func modelsAndSnapshotEnvelopes() throws {
        #expect(
            try decode(ModelsResponse.self, Fixtures.models).models.map(\.id) == ["qwen3-1.7b", "llama-8b", "big-70b"])
        let snapshot = try decode(Snapshot.self, Fixtures.snapshot)
        #expect(snapshot.models.count == 3)
        #expect(snapshot.overview.totals.running == 12)
    }

    @Test func requestsIncludingNulls() throws {
        let records = try decode(RequestsResponse.self, Fixtures.requests).requests
        #expect(records.count == 3)
        let running = records[0]
        #expect(running.state == .running && running.stream && running.route == .chat)
        #expect(running.ttftMs == 44.0 && running.cachedTokens == 768 && running.finishReason == nil)
        let failed = records[1]
        #expect(failed.state == .error && failed.route == .completions)
        #expect(failed.queueMs == nil && failed.promptTokens == nil)
        #expect(failed.error == "engine_crashed")
        #expect(records[2].finishReason == "stop")
        #expect(running.requestedModel == "auto" && running.rule == "cfg-short-chat-to-the-small-model")
        #expect(failed.requestedModel == nil && failed.rule == nil)
    }

    @Test func stateAndRescanResponses() throws {
        #expect(try decode(StateResponse.self, #"{"state":"loading"}"#).state == .loading)
        let rescan = try decode(RescanResult.self, #"{"added":["a"],"removed":["b","c"]}"#)
        #expect(rescan == RescanResult(added: ["a"], removed: ["b", "c"]))
    }

    @Test func missingRequiredFieldIsAnError() {
        #expect(throws: DecodingError.self) { try decode(Overview.self, #"{"version":"1"}"#) }
    }

    @Test func timestampVariants() {
        #expect(AdminJSON.parseTimestamp("2026-12-10T10:00:00Z") != nil)
        #expect(AdminJSON.parseTimestamp("2026-12-10T10:00:00.5Z") != nil)
        #expect(
            AdminJSON.parseTimestamp("2026-12-10T13:00:00+03:00") == AdminJSON.parseTimestamp("2026-12-10T10:00:00Z"))
        #expect(AdminJSON.parseTimestamp("yesterday") == nil)
    }
}

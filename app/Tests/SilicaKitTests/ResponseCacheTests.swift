import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

/// Bodies copied from the gateway's own encoding (admin/respcache.go: ResponseCacheView, ResponseCacheSettingsView).
enum ResponseCacheFixtures {
    static let settings = """
        {"enabled":true,"scope":"shared","allow_sampled":false,"ttl":"168h0m0s","max_bytes":"auto",
         "max_entry_bytes":67108864,"kinds":{"chat":true,"completions":true,"embeddings":false,"rerank":true,
         "transcriptions":true,"speech":true,"images":true,"separations":true}}
        """
    static let stats = """
        {"enabled":true,"entries":12,"bytes":3145728,"max_bytes":10737418240,"oldest_age_seconds":86400.5,
         "corrupt_entries_dropped":1,
         "kinds":{"chat":{"entries":10,"hits":30,"misses":10,"stores":10,"evictions":0,"bypasses":4,"inflight_shared":2},
         "embeddings":{"entries":2,"hits":0,"misses":0,"stores":2,"evictions":1,"bypasses":0,"inflight_shared":0}},
         "settings":\(settings)}
        """
    static let neverOpened = """
        {"enabled":false,"entries":0,"bytes":0,"max_bytes":0,"oldest_age_seconds":0,"corrupt_entries_dropped":0,
         "kinds":{},"settings":{"enabled":false,"scope":"token","allow_sampled":true,"ttl":"1h30m0s",
         "max_bytes":21474836480,"max_entry_bytes":0,"kinds":{"chat":false}}}
        """
    static let cleared = #"{"removed_entries":3,"removed_bytes":4096}"#

    static func statsValue() throws -> ResponseCacheStats { try decode(ResponseCacheStats.self, stats) }
}

@Suite(.english) struct ResponseCacheDTOTests {
    @Test func statsDecodeAndSumUp() throws {
        let value = try ResponseCacheFixtures.statsValue()
        #expect(value.enabled && value.entries == 12 && value.bytes == 3_145_728 && value.maxBytes == 10_737_418_240)
        #expect(value.oldestAgeSeconds == 86400.5 && value.corruptEntriesDropped == 1)
        #expect(
            value.kinds["chat"]
                == ResponseCacheKindStats(
                    entries: 10, hits: 30, misses: 10, stores: 10, evictions: 0, bypasses: 4, inflightShared: 2))
        #expect(value.totalHits == 30 && value.totalMisses == 10 && value.hitRate == 0.75)
        #expect(value.settings.maxBytes == .auto && value.settings.scope == .shared)
        #expect(value.settings.ttlSeconds == 604_800 && value.settings.kinds["embeddings"] == false)
        #expect(value.settings.kinds["separations"] == true)
        #expect(value.settings.maxEntryBytes == 67_108_864)
    }

    @Test func aCacheNeverOpenedHasNoHitRateAndByteSizes() throws {
        let value = try decode(ResponseCacheStats.self, ResponseCacheFixtures.neverOpened)
        #expect(!value.enabled && value.maxBytes == 0 && value.hitRate == nil && value.kinds.isEmpty)
        #expect(value.settings.scope == .token && value.settings.allowSampled)
        #expect(value.settings.maxBytes == .bytes(21_474_836_480) && value.settings.ttlSeconds == 5400)
    }

    @Test func settingsAloneDecodeAsThePutAnswers() throws {
        let value = try decode(ResponseCacheSettings.self, ResponseCacheFixtures.settings)
        #expect(value.enabled && !value.allowSampled)
    }

    @Test func goDurationsAreRead() {
        #expect(GoDuration.seconds("168h0m0s") == 604_800)
        #expect(GoDuration.seconds("1h30m0s") == 5400)
        #expect(GoDuration.seconds("1.5s") == 1.5)
        #expect(GoDuration.seconds("0s") == 0)
        #expect(GoDuration.seconds("") == nil && GoDuration.seconds("12") == nil && GoDuration.seconds("3d") == nil)
    }

    @Test func aSizeIsBytesOrAuto() throws {
        #expect(try decode(ResponseCacheSize.self, "\"auto\"") == .auto)
        #expect(try decode(ResponseCacheSize.self, "1024") == .bytes(1024))
        #expect(throws: DecodingError.self) { try decode(ResponseCacheSize.self, "\"10GiB\"") }
    }

    @Test func separationsAreACacheKindWithATitle() {
        #expect(ResponseCacheKinds.all.contains("separations"))
        #expect(ResponseCacheViewModel.kindTitle("separations") == "Voice separations")
    }

    @Test func clearedDecodes() throws {
        let value = try decode(ResponseCacheCleared.self, ResponseCacheFixtures.cleared)
        #expect(value == ResponseCacheCleared(removedEntries: 3, removedBytes: 4096))
    }

    @Test func journalEntryWithACacheHit() throws {
        let hit = try decode(
            RequestRecord.self,
            #"{"id":"r1","model":"m","route":"chat","stream":false,"state":"cached","cache":"hit"}"#)
        #expect(hit.state == .cached && hit.cache == .hit && hit.isCacheHit && hit.state != .unknown)
        #expect(Strings.cacheOutcome(hit.cache, state: hit.state) == "From cache")
        let stored = try decode(
            RequestRecord.self,
            #"{"id":"r2","model":"m","route":"chat","stream":false,"state":"done","cache":"stored"}"#)
        #expect(!stored.isCacheHit && Strings.cacheOutcome(stored.cache, state: stored.state) == "Stored")
        let bypass = try decode(
            RequestRecord.self,
            #"{"id":"r3","model":"m","route":"chat","stream":false,"state":"done","cache":"bypass"}"#)
        #expect(Strings.cacheOutcome(bypass.cache, state: bypass.state) == "Not cached")
        let none = try decode(
            RequestRecord.self, #"{"id":"r4","model":"m","route":"chat","stream":false,"state":"done","cache":""}"#)
        #expect(none.cache == RequestCacheOutcome.absent && Strings.cacheOutcome(none.cache, state: none.state) == nil)
        let old = try decode(
            RequestRecord.self, #"{"id":"r5","model":"m","route":"chat","stream":false,"state":"done"}"#)
        #expect(old.cache == nil && !old.isCacheHit)
    }

    @Test func cachedIsAKnownStateWithItsOwnWordAndFilter() {
        #expect(Strings.state(RequestState.cached) == "Cached")
        #expect(ModelRules.requestStates.contains(.cached))
        #expect(ModelRules.tone(RequestState.cached) == .info)
    }
}

@Suite(.english) struct ResponseCacheClientTests {
    @Test func routesBodiesAndAnswers() async throws {
        let transport = StubTransport { request in
            switch request.target {
            case "/admin/api/response-cache": return StubTransport.json(200, ResponseCacheFixtures.stats)
            case "/admin/api/response-cache/settings": return StubTransport.json(200, ResponseCacheFixtures.settings)
            default: return StubTransport.json(200, ResponseCacheFixtures.cleared)
            }
        }
        let client = HTTPAdminClient(transport: transport)
        _ = try await client.responseCache()
        let saved = try await client.setResponseCacheSettings(
            ResponseCachePatch(enabled: true, ttl: "3600s", maxBytes: .auto, kinds: ["chat": false]))
        #expect(saved.enabled)
        _ = try await client.clearResponseCache(kind: nil, model: nil)
        _ = try await client.clearResponseCache(kind: "chat", model: "qwen")
        let sent = transport.requests.map { "\($0.method.rawValue) \($0.target)" }
        #expect(
            sent == [
                "GET /admin/api/response-cache", "PUT /admin/api/response-cache/settings",
                "POST /admin/api/response-cache/clear", "POST /admin/api/response-cache/clear",
            ])
        let bodies = transport.requests.map { String(decoding: $0.body ?? Data(), as: UTF8.self) }
        #expect(bodies[1] == #"{"enabled":true,"kinds":{"chat":false},"max_bytes":"auto","ttl":"3600s"}"#)
        #expect(bodies[2] == "{}")
        #expect(bodies[3] == #"{"kind":"chat","model":"qwen"}"#)
    }

    @Test func aRejectedChangeKeepsTheGatewaysWords() async {
        let transport = StubTransport { _ in
            StubTransport.json(
                400, #"{"error":{"code":"bad_request","message":"invalid settings: ttl must be positive"}}"#)
        }
        await #expect(throws: AdminError.badRequest(message: "invalid settings: ttl must be positive")) {
            try await HTTPAdminClient(transport: transport).setResponseCacheSettings(ResponseCachePatch(ttl: "0s"))
        }
    }
}

@MainActor @Suite(.english) struct ResponseCacheViewModelTests {
    func make() throws -> (vm: ResponseCacheViewModel, client: StubClient) {
        let client = StubClient()
        let stats = try ResponseCacheFixtures.statsValue()
        client.onResponseCache = { stats }
        let vm = ResponseCacheViewModel(client: { client }, sleep: InstantSleeper().sleep)
        return (vm, client)
    }

    @Test func refreshFillsTheDraftFromTheServer() async throws {
        let s = try make()
        await s.vm.refresh()
        let draft = try #require(s.vm.draft)
        #expect(draft.enabled && draft.sizeIsAutomatic && draft.ttlHours == 168 && draft.maxEntryMiB == 64)
        #expect(draft.kinds["embeddings"] == false && !s.vm.isDirty && s.vm.error == nil)
    }

    @Test func onlyChangedFieldsAreSent() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.draft?.allowSampled = true
        s.vm.draft?.ttlHours = 24
        s.vm.draft?.kinds["embeddings"] = true
        s.vm.draft?.sizeIsAutomatic = false
        s.vm.draft?.sizeGiB = 5
        #expect(s.vm.isDirty)
        let sent = LockedBox<ResponseCachePatch?>(nil)
        let saved = try decode(ResponseCacheSettings.self, ResponseCacheFixtures.settings)
        s.client.onSetResponseCache = { patch in
            sent.value = patch
            return saved
        }
        await s.vm.save()
        let patch = try #require(sent.value)
        #expect(patch.allowSampled == true && patch.ttl == "86400s" && patch.kinds == ["embeddings": true])
        #expect(patch.maxBytes == .bytes(5 * 1024 * 1024 * 1024))
        #expect(patch.enabled == nil && patch.scope == nil && patch.maxEntryBytes == nil)
        #expect(s.vm.message != nil && s.vm.error == nil && !s.vm.isDirty)
    }

    @Test func aDraftBeingEditedSurvivesARefresh() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.draft?.scope = .token
        await s.vm.refresh()
        #expect(s.vm.draft?.scope == .token)
    }

    @Test func badValuesAreCaughtBeforeSending() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.draft?.ttlHours = 0
        s.vm.draft?.sizeIsAutomatic = false
        s.vm.draft?.sizeGiB = 0
        s.vm.draft?.maxEntryMiB = -1
        #expect(Set(s.vm.problems().keys) == ["ttl", "size", "entry"])
        await s.vm.save()
        #expect(!s.client.calls.contains("setResponseCacheSettings"))
    }

    @Test func aServerErrorIsShownAndTheDraftKept() async throws {
        let s = try make()
        await s.vm.refresh()
        s.vm.draft?.allowSampled = true
        s.client.onSetResponseCache = { _ in throw AdminError.badRequest(message: "invalid settings: nope") }
        await s.vm.save()
        #expect(s.vm.error?.contains("nope") == true)
        #expect(s.vm.draft?.allowSampled == true && s.vm.isDirty)
    }

    @Test func clearAsksFirstAndRemovesOneKindOrAll() async throws {
        let s = try make()
        await s.vm.refresh()
        s.client.onClearResponseCache = { _, _ in ResponseCacheCleared(removedEntries: 3, removedBytes: 4096) }
        s.vm.requestClear(.kind("chat"))
        #expect(s.vm.pendingClear == .kind("chat") && !s.client.calls.contains { $0.hasPrefix("clearResponseCache") })
        await s.vm.confirmClear()
        #expect(s.client.calls.contains("clearResponseCache chat -") && s.vm.pendingClear == nil)
        s.vm.requestClear(.all)
        s.vm.cancelClear()
        await s.vm.confirmClear()
        #expect(s.client.calls.filter { $0.hasPrefix("clearResponseCache") }.count == 1)
        s.vm.requestClear(.all)
        await s.vm.confirmClear()
        #expect(s.client.calls.contains("clearResponseCache - -") && s.vm.message?.contains("3") == true)
    }

    @Test func aFailedLoadIsReported() async {
        let client = StubClient()
        client.onResponseCache = { throw AdminError.unauthorized(message: "invalid admin key") }
        let vm = ResponseCacheViewModel(client: { client }, sleep: InstantSleeper().sleep)
        await vm.refresh()
        #expect(vm.error != nil && vm.loaded && vm.stats == nil)
    }
}

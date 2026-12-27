import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

@Suite(.english) struct HubDecodingTests {
    @Test func statusCarriesTheDiskRule() throws {
        let status = try decode(
            HubStatus.self,
            #"{"base_url":"https://huggingface.co","downloads_enabled":true,"models_dir":"/m","token":{"configured":false,"source":"none"},"free_bytes":157604900864,"min_free_bytes":1073741824,"reserved_bytes":5}"#
        )
        #expect(status.freeBytes == 157_604_900_864 && status.minFreeBytes == 1 << 30 && status.reservedBytes == 5)
        #expect(try decode(HubStatus.self, HubFixtures.statusNoDir).freeBytes == nil)
    }

    @Test func statusAndTokenStatus() throws {
        let status = try decode(HubStatus.self, HubFixtures.status)
        #expect(status.downloadsEnabled && status.modelsDir == "/Users/me/models")
        #expect(status.token == HubTokenStatus(configured: false, source: .none))
        let noDir = try decode(HubStatus.self, HubFixtures.statusNoDir)
        #expect(!noDir.downloadsEnabled && noDir.modelsDir == nil && noDir.token.source == .env)
        #expect(try decode(HubTokenStatus.self, #"{"configured":true,"source":"vault"}"#).source == .unknown)
    }

    @Test func searchPageFromTheSpec() throws {
        let page = try decode(HubSearchPage.self, HubFixtures.search)
        let model = try #require(page.results.first)
        #expect(page.nextCursor == "eyJ" && page.sizesComplete)
        #expect(model.id == "mlx-community/Qwen3-1.7B-4bit" && model.author == "mlx-community")
        #expect(model.kind == .chat && model.format == .mlx && model.quantization == "4-bit")
        #expect(model.downloads == 123_456 && model.likes == 12 && model.license == "apache-2.0")
        #expect(model.sizeBytes == 984_000_000 && model.variantCount == 0 && !model.gated && !model.installed)
        #expect(model.fit == HubFit(verdict: .fits, footprintBytes: 3_000_000_000, limitBytes: 25_769_803_776))
        #expect(model.lastModified != nil && model.installedAs == nil)
    }

    @Test func unknownValuesAndExtraFieldsDecodeLeniently() throws {
        let page = try decode(HubSearchPage.self, HubFixtures.searchFuture)
        let model = try #require(page.results.first)
        #expect(model.kind == .unknown && model.format == .unknown && model.gated)
        #expect(model.fit?.verdict == .unknown && model.fit?.footprintBytes == 5)
        #expect(model.name == "odd-model" && model.sizeBytes == nil && model.lastModified != nil)
        #expect(page.nextCursor == nil && !page.sizesComplete)
        #expect(try decode(HubSearchPage.self, "{}").results.isEmpty)
    }

    @Test(arguments: [
        ("fits", HubFitVerdict.fits), ("fits_now", .fits), ("fits_after_unloading", .fitsAfterUnloading),
        ("needs_unloading", .fitsAfterUnloading), ("exceeds_limit", .exceedsLimit), ("unknown", .unknown),
        ("something_new", .unknown),
    ])
    func verdictNames(raw: String, expected: HubFitVerdict) throws {
        #expect(try decode(HubFit.self, #"{"verdict":"\#(raw)"}"#).verdict == expected)
    }

    @Test func detailKeepsFilesAndVariants() throws {
        let detail = try decode(HubModelDetail.self, HubFixtures.detail)
        #expect(detail.model.id == "Qwen/Qwen3-8B-GGUF" && detail.model.variantCount == 2)
        #expect(detail.commit?.count == 40 && detail.revision == "main")
        #expect(detail.files.count == 3 && detail.files[2].sha256 == nil && !detail.files[2].lfs)
        #expect(detail.variants.map(\.id) == ["Q4_K_M", "Q8_0"])
        #expect(detail.variants[1].fit?.verdict == .exceedsLimit)
    }

    @Test func featuredEntriesCarryTheSelection() throws {
        let featured = try decode(HubFeatured.self, HubFixtures.featured)
        #expect(featured.offline && featured.models.count == 2)
        #expect(featured.models[0].variant == nil && featured.models[0].files.isEmpty && featured.models[0].live)
        #expect(featured.models[0].note?.hasPrefix("Smallest") == true)
        #expect(featured.models[1].variant == "Q4_K_M" && featured.models[1].files == ["*.json"])
        #expect(!featured.models[1].live && featured.models[1].model.kind == .embedding)
    }

    @Test func downloadFromTheSpec() throws {
        let download = try decode(Download.self, HubFixtures.download)
        #expect(download.id == "dl_0123456789abcdef" && download.state == .running && download.phase == .downloading)
        #expect(download.totalBytes == 984_000_000 && download.doneBytes == 10_485_760)
        #expect(download.speedBps == 52_428_800 && download.etaMs == 18_000)
        #expect(download.filesTotal == 6 && download.filesDone == 2 && download.attempt == 0)
        #expect(download.variant == nil && download.error == nil && download.installedAs == nil)
        #expect(download.files?.first?.state == .downloading && download.files?.first?.doneBytes == 10_485_760)
    }

    @Test func unknownDownloadStatesAreKept() throws {
        let raw = HubFixtures.download(state: "teleporting", phase: "warming_up")
        let download = try decode(Download.self, raw)
        #expect(download.state == .unknown && download.phase == .unknown)
        let failed = try decode(
            Download.self,
            HubFixtures.download(state: "failed", error: #"{"code":"insufficient_disk","message":"no room"}"#))
        #expect(failed.error == DownloadError(code: "insufficient_disk", message: "no room"))
    }

    @Test func downloadsEnvelope() throws {
        let list = try decode(
            DownloadsEnvelope.self,
            #"{"downloads":[\#(HubFixtures.download(id: "a")),\#(HubFixtures.download(id: "b"))]}"#)
        #expect(list.downloads.map(\.id) == ["a", "b"])
        #expect(try decode(DownloadsEnvelope.self, "{}").downloads.isEmpty)
    }

    @Test func requestBodyOmitsWhatIsEmpty() throws {
        let plain = try AdminJSON.makeEncoder().encode(DownloadRequest(repo: "a/b"))
        #expect(String(decoding: plain, as: UTF8.self) == #"{"repo":"a\/b"}"#)
        let full = try AdminJSON.makeEncoder().encode(
            DownloadRequest(repo: "a/b", revision: "main", variant: "Q4", files: ["*.json"], name: "x"))
        #expect(
            String(decoding: full, as: UTF8.self)
                == #"{"files":["*.json"],"name":"x","repo":"a\/b","revision":"main","variant":"Q4"}"#)
    }
}

@Suite(.english) struct HubClientRequestTests {
    private func client(_ answer: @escaping @Sendable (HTTPRequest) -> HTTPResponse) -> (HTTPHubClient, StubTransport) {
        let transport = StubTransport { answer($0) }
        return (HTTPHubClient(transport: transport), transport)
    }

    @Test func routesAndMethods() async throws {
        let (hub, transport) = client { request in
            switch request.target {
            case "/admin/api/hub": return StubTransport.json(200, HubFixtures.status)
            case "/admin/api/hub/featured": return StubTransport.json(200, HubFixtures.featured)
            case "/admin/api/hub/downloads" where request.method == .get:
                return StubTransport.json(200, #"{"downloads":[]}"#)
            case "/admin/api/hub/downloads/clear": return StubTransport.json(200, #"{"removed":3}"#)
            case "/admin/api/hub/downloads/dl_1" where request.method == .delete:
                return StubTransport.json(200, #"{"removed":1}"#)
            case "/admin/api/hub/token": return StubTransport.json(200, #"{"configured":true,"source":"file"}"#)
            default: return StubTransport.json(200, HubFixtures.download)
            }
        }
        _ = try await hub.status()
        _ = try await hub.featured()
        #expect(try await hub.downloads().isEmpty)
        _ = try await hub.download(id: "dl_1")
        _ = try await hub.pause(id: "dl_1")
        _ = try await hub.resume(id: "dl_1")
        _ = try await hub.cancel(id: "dl_1")
        try await hub.remove(id: "dl_1")
        #expect(try await hub.clearFinished() == 3)
        _ = try await hub.tokenStatus()
        _ = try await hub.deleteToken()
        let seen = transport.requests.map { "\($0.method.rawValue) \($0.target)" }
        #expect(
            seen == [
                "GET /admin/api/hub", "GET /admin/api/hub/featured", "GET /admin/api/hub/downloads",
                "GET /admin/api/hub/downloads/dl_1", "POST /admin/api/hub/downloads/dl_1/pause",
                "POST /admin/api/hub/downloads/dl_1/resume", "POST /admin/api/hub/downloads/dl_1/cancel",
                "DELETE /admin/api/hub/downloads/dl_1", "POST /admin/api/hub/downloads/clear",
                "GET /admin/api/hub/token", "DELETE /admin/api/hub/token",
            ])
        #expect(transport.requests.allSatisfy { $0.headers.value(for: "Accept") == "application/json" })
    }

    @Test func searchQueryIsEncodedAndBounded() async throws {
        let (hub, transport) = client { _ in StubTransport.json(200, HubFixtures.search) }
        _ = try await hub.search(
            HubSearchQuery(
                text: " qwen 3 & co+x ", kind: .vision, format: .gguf, sort: .trending, limit: 500, cursor: "a b=="))
        _ = try await hub.search(HubSearchQuery(text: "  ", kind: .unknown, format: .other, limit: 0))
        _ = try await hub.search(HubSearchQuery(limit: 5, includeUnsupported: true))
        let targets = transport.requests.map(\.target)
        #expect(targets[2] == "/admin/api/hub/search?supported=false&sort=downloads&limit=5")
        #expect(
            targets[0]
                == "/admin/api/hub/search?q=qwen%203%20%26%20co%2Bx&kind=vision&format=gguf&sort=trending&limit=50&cursor=a%20b%3D%3D"
        )
        #expect(targets[1] == "/admin/api/hub/search?sort=downloads&limit=1")
    }

    @Test func detailPathKeepsOwnerAndNameApart() async throws {
        let (hub, transport) = client { _ in StubTransport.json(200, HubFixtures.detail) }
        _ = try await hub.detail(repo: "Qwen/Qwen3-8B-GGUF", revision: nil)
        _ = try await hub.detail(repo: "Qwen/Qwen3-8B-GGUF", revision: "refs/pr/1")
        #expect(transport.requests[0].target == "/admin/api/hub/models/Qwen/Qwen3-8B-GGUF")
        #expect(transport.requests[1].target == "/admin/api/hub/models/Qwen/Qwen3-8B-GGUF?revision=refs%2Fpr%2F1")
        for bad in ["noslash", "a/b/c", "/b", "a/"] {
            await #expect(throws: HubError.self) { try await hub.detail(repo: bad, revision: nil) }
        }
        #expect(transport.requests.count == 2)
    }

    @Test func startSendsOnlyWhatWasChosen() async throws {
        let (hub, transport) = client { _ in StubTransport.json(202, HubFixtures.download) }
        let started = try await hub.startDownload(DownloadRequest(repo: "a/b", variant: "Q4_K_M", files: ["*.json"]))
        #expect(started.id == "dl_0123456789abcdef")
        let request = try #require(transport.requests.first)
        #expect(request.method == .post && request.target == "/admin/api/hub/downloads")
        #expect(request.headers.value(for: "Content-Type") == "application/json")
        #expect(
            String(decoding: request.body ?? Data(), as: UTF8.self)
                == #"{"files":["*.json"],"repo":"a\/b","variant":"Q4_K_M"}"#)
    }

    @Test func tokenGoesInTheBodyOnlyAndIsNeverEchoedInErrors() async throws {
        let secret = "hf_SuperSecretValue123"
        let (hub, transport) = client { request in
            request.method == .put
                ? StubTransport.json(400, HubFixtures.error("invalid_hub_token", "bad token \(secret)"))
                : StubTransport.json(200, #"{"configured":true,"source":"file"}"#)
        }
        do {
            _ = try await hub.setToken(Secret(secret))
            Issue.record("expected a failure")
        } catch let error as HubError {
            #expect(error == .invalidToken)
            #expect(!(error.errorDescription ?? "").contains(secret))
            #expect(!"\(error)".contains(secret))
        }
        let request = try #require(transport.requests.first)
        #expect(request.method == .put && request.target == "/admin/api/hub/token")
        #expect(!request.target.contains(secret))
        #expect(String(decoding: request.body ?? Data(), as: UTF8.self) == #"{"token":"\#(secret)"}"#)
        #expect("\(Secret(secret))" == "<redacted>")
    }

    @Test func cancellationIsNotAHubError() async {
        let transport = StubTransport { _ in throw CancellationError() }
        await #expect(throws: CancellationError.self) { try await HTTPHubClient(transport: transport).status() }
    }

    @Test func undecodableAnswerIsInvalidResponse() async {
        let (hub, _) = client { _ in StubTransport.json(200, #"{"results":"nope"}"#) }
        do {
            _ = try await hub.search(HubSearchQuery())
            Issue.record("expected a failure")
        } catch HubError.admin(.invalidResponse(let detail)) {
            #expect(!detail.isEmpty)
        } catch {
            Issue.record("wrong error \(error)")
        }
    }

    @Test func transportFailuresAreServerUnreachable() async {
        let hub = HTTPHubClient(transport: StubTransport { _ in throw TransportError.connectFailed("refused") })
        do {
            _ = try await hub.status()
            Issue.record("expected a failure")
        } catch let error as HubError {
            #expect(error.isServerUnreachable)
        } catch {
            Issue.record("wrong error \(error)")
        }
    }
}

@Suite(.english) struct HubErrorMappingTests {
    private func map(_ status: Int, _ body: String, headers: [(String, String)] = [], mustExist: Bool = false)
        -> HubError
    {
        let response = StubTransport.json(status, body, headers: headers)
        return HTTPHubClient.failure(for: response.head, body: response.body, routeMustExist: mustExist)
    }

    @Test func hubCodes() {
        #expect(map(401, HubFixtures.error("hub_auth_required")) == .authRequired)
        #expect(map(403, HubFixtures.error("gated_repo")) == .gated)
        #expect(map(400, HubFixtures.error("invalid_hub_token")) == .invalidToken)
        #expect(map(404, HubFixtures.error("download_not_found")) == .downloadNotFound)
        #expect(map(404, HubFixtures.error("not_found_or_private")) == .notFoundOrPrivate)
        #expect(map(401, HubFixtures.error("hub_auth_required")) == .authRequired)
        #expect(HubError.notFoundOrPrivate.errorDescription != HubError.notFound(message: "").errorDescription)
        #expect(HubError.notFoundOrPrivate.errorDescription != HubError.authRequired.errorDescription)
        #expect(map(404, HubFixtures.error("not_found", "no such repo")) == .notFound(message: "no such repo"))
        #expect(map(409, HubFixtures.error("no_models_dir", "no dir")) == .noModelsDir(message: "no dir"))
        #expect(map(409, HubFixtures.error("already_installed")) == .alreadyInstalled)
        #expect(map(409, HubFixtures.error("conflict", "busy")) == .conflict(message: "busy"))
        #expect(map(502, HubFixtures.error("hub_unavailable")) == .hubUnavailable)
        #expect(map(502, HubFixtures.error("hub_bad_response")) == .hubBadResponse)
    }

    @Test func detailsAreCarried() {
        #expect(
            map(409, HubFixtures.error("insufficient_disk", details: #"{"need_bytes":10,"free_bytes":3}"#))
                == .insufficientDisk(needBytes: 10, freeBytes: 3))
        #expect(
            map(409, HubFixtures.error("download_in_progress", details: #"{"job_id":"dl_9"}"#))
                == .downloadInProgress(jobID: "dl_9"))
        #expect(
            map(400, HubFixtures.error("variant_required", details: #"{"variants":["Q4","Q8"]}"#))
                == .variantRequired(variants: ["Q4", "Q8"]))
        #expect(
            map(400, HubFixtures.error("unknown_variant", details: #"{"variants":["Q4"]}"#))
                == .unknownVariant(variants: ["Q4"]))
    }

    @Test func rateLimitTakesTheBodyThenTheHeader() {
        #expect(
            map(429, HubFixtures.error("hub_rate_limited", details: #"{"retry_after_ms":42000}"#))
                == .rateLimited(retryAfter: 42))
        #expect(map(429, HubFixtures.error("hub_rate_limited")) == .rateLimited(retryAfter: nil))
        #expect(map(429, "", headers: [("Retry-After", "7")]) == .rateLimited(retryAfter: 7))
    }

    @Test func missingRoutesMeanAnOldServer() {
        #expect(map(404, "404 page not found", mustExist: true) == .unsupported)
        #expect(map(404, HubFixtures.error("not_found", "unknown route"), mustExist: true) == .unsupported)
        #expect(map(404, "404 page not found") == .unsupported)
        #expect(map(404, HubFixtures.error("download_not_found"), mustExist: true) == .downloadNotFound)
    }

    @Test func otherAdminErrorsStayAdminErrors() {
        #expect(
            map(401, HubFixtures.error("unauthorized", "invalid admin key"))
                == .admin(.unauthorized(message: "invalid admin key")))
        #expect(map(500, "boom") == .admin(.server(status: 500, code: "http", message: "HTTP 500: boom")))
    }

    @Test func messagesAreWordedForPeople() {
        func text(_ error: HubError) -> String { error.errorDescription ?? "" }
        #expect(text(.rateLimited(retryAfter: 90)).contains("1 min 30 s"))
        #expect(text(.rateLimited(retryAfter: nil)).contains("minute"))
        #expect(text(.gated).contains("token"))
        #expect(text(.authRequired).contains("Settings"))
        #expect(text(.hubUnavailable).contains("network"))
        #expect(text(.insufficientDisk(needBytes: 2 << 30, freeBytes: 1 << 30)).contains("2.00 GiB"))
        #expect(text(.unsupported).contains("too old"))
        #expect(text(.noModelsDir(message: "")).contains("models folder"))
    }
}

@Suite(.english) struct DownloadEventTests {
    @Test func downloadsEventIsDecodedAndOtherEventsStillWork() async throws {
        let transport = StubTransport { _ in StubTransport.json(200, "{}") }
        let list =
            #"{"downloads":[\#(HubFixtures.download(id: "a")),\#(HubFixtures.download(id: "b", state: "paused"))]}"#
        let wire = "event: downloads\ndata: \(list.replacingOccurrences(of: "\n", with: " "))\n\n"
        transport.streamHandler = { _ in
            let (stream, continuation) = AsyncThrowingStream<Data, any Error>.makeStream()
            continuation.yield(Data(wire.utf8))
            continuation.finish()
            return HTTPStreamResponse(
                head: HTTPResponseHead(status: 200, reason: "OK", headers: HTTPHeaders()), body: stream)
        }
        var events: [AdminStreamEvent] = []
        for try await event in HTTPAdminClient(transport: transport).events() { events.append(event) }
        guard events.count == 2, case .downloads(let downloads) = events[1] else {
            Issue.record("unexpected events \(events)")
            return
        }
        #expect(downloads.map(\.id) == ["a", "b"] && downloads[1].state == .paused)
    }

    @Test func malformedDownloadsPayloadFailsTheStream() async {
        let transport = StubTransport { _ in StubTransport.json(200, "{}") }
        transport.streamHandler = { _ in
            let (stream, continuation) = AsyncThrowingStream<Data, any Error>.makeStream()
            continuation.yield(Data("event: downloads\ndata: {\"downloads\":[{\"id\":1}]}\n\n".utf8))
            continuation.finish()
            return HTTPStreamResponse(
                head: HTTPResponseHead(status: 200, reason: "OK", headers: HTTPHeaders()), body: stream)
        }
        do {
            for try await _ in HTTPAdminClient(transport: transport).events() {}
            Issue.record("expected failure")
        } catch AdminError.invalidResponse {
        } catch {
            Issue.record("wrong error \(error)")
        }
    }

    @Test func clientsWithoutAGatewayHaveAHubThatSaysSo() async {
        let stub = StubClient()
        await #expect(throws: HubError.self) { try await stub.hub.status() }
        let unavailable = UnavailableClient(error: .configuration("settings are wrong"))
        do {
            _ = try await unavailable.hub.downloads()
            Issue.record("expected a failure")
        } catch let error as HubError {
            #expect(error.isServerUnreachable && error.errorDescription == "settings are wrong")
        } catch {
            Issue.record("wrong error \(error)")
        }
    }
}

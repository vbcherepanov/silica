import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

@Suite(.english) struct AdminClientTests {
    @Test func requestShapes() async throws {
        let transport = StubTransport { request in
            switch request.target {
            case "/admin/api/overview": return StubTransport.json(200, Fixtures.overview)
            case "/admin/api/models": return StubTransport.json(200, Fixtures.models)
            case "/admin/api/requests?limit=50": return StubTransport.json(200, Fixtures.requests)
            case "/admin/api/rescan": return StubTransport.json(200, #"{"added":[],"removed":[]}"#)
            default: return StubTransport.json(202, #"{"state":"loading"}"#)
            }
        }
        let client = HTTPAdminClient(transport: transport)
        _ = try await client.overview()
        _ = try await client.models()
        _ = try await client.requests(limit: 50)
        _ = try await client.rescan()
        _ = try await client.load(modelID: "a")
        _ = try await client.activate(modelID: "a")
        let targets = transport.requests.map { "\($0.method.rawValue) \($0.target)" }
        #expect(
            targets == [
                "GET /admin/api/overview", "GET /admin/api/models", "GET /admin/api/requests?limit=50",
                "POST /admin/api/rescan", "POST /admin/api/models/a/load", "POST /admin/api/models/a/activate",
            ])
        #expect(transport.requests.allSatisfy { $0.headers.value(for: "Accept") == "application/json" })
    }

    @Test func modelIDIsPercentEncodedAsOnePathSegment() async throws {
        let transport = StubTransport { _ in StubTransport.json(202, #"{"state":"loading"}"#) }
        _ = try await HTTPAdminClient(transport: transport).load(modelID: "org/model v1?x#y")
        #expect(transport.requests.first?.target == "/admin/api/models/org%2Fmodel%20v1%3Fx%23y/load")
    }

    @Test func pinAndUnloadBodies() async throws {
        let transport = StubTransport { request in
            request.target.hasSuffix("/pin")
                ? StubTransport.json(200, Fixtures.modelReady) : StubTransport.json(202, #"{"state":"draining"}"#)
        }
        let client = HTTPAdminClient(transport: transport)
        _ = try await client.pin(modelID: "m", pinned: true)
        #expect(try await client.unload(modelID: "m", force: false) == .draining)
        let bodies = transport.requests.map { String(decoding: $0.body ?? Data(), as: UTF8.self) }
        #expect(bodies == [#"{"pinned":true}"#, #"{"force":false}"#])
        #expect(transport.requests.allSatisfy { $0.headers.value(for: "Content-Type") == "application/json" })
    }

    @Test(arguments: [
        (401, Fixtures.errorUnauthorized, AdminError.unauthorized(message: "invalid admin key")),
        (401, "", AdminError.unauthorized(message: "HTTP 401")),
        (
            404, #"{"error":{"code":"not_found","message":"unknown model x"}}"#,
            AdminError.notFound(message: "unknown model x")
        ),
        (409, #"{"error":{"code":"conflict","message":"busy"}}"#, AdminError.conflict(message: "busy")),
        (400, #"{"error":{"code":"bad_request","message":"bad"}}"#, AdminError.badRequest(message: "bad")),
        (
            503, Fixtures.errorInsufficientMemory,
            AdminError.insufficientMemory(message: "needs 9000000000 bytes, the Mac has 100 bytes available right now")
        ),
        (403, #"{"error":{"message":"denied"}}"#, AdminError.forbidden(message: "denied")),
        (500, "boom", AdminError.server(status: 500, code: "http", message: "HTTP 500: boom")),
        (
            502, #"{"error":{"code":"upstream","message":"bad gateway"}}"#,
            AdminError.server(status: 502, code: "upstream", message: "bad gateway")
        ),
    ])
    func errorMapping(status: Int, body: String, expected: AdminError) async {
        let client = HTTPAdminClient(transport: StubTransport { _ in StubTransport.json(status, body) })
        await #expect(throws: expected) { try await client.overview() }
    }

    @Test func rateLimitCarriesRetryAfter() async {
        let transport = StubTransport { _ in StubTransport.json(429, "", headers: [("Retry-After", "42")]) }
        await #expect(throws: AdminError.rateLimited(retryAfter: 42)) {
            try await HTTPAdminClient(transport: transport).overview()
        }
    }

    @Test func undecodableSuccessBodyIsInvalidResponse() async {
        let client = HTTPAdminClient(transport: StubTransport { _ in StubTransport.json(200, #"{"version":"1"}"#) })
        do {
            _ = try await client.overview()
            Issue.record("expected failure")
        } catch let AdminError.invalidResponse(detail) {
            #expect(detail.contains("host") || detail.contains("missing"))
        } catch {
            Issue.record("wrong error \(error)")
        }
    }

    @Test func transportErrorsAreWrapped() async {
        let client = HTTPAdminClient(transport: StubTransport { _ in throw TransportError.timeout })
        await #expect(throws: AdminError.transport(.timeout)) { try await client.overview() }
    }

    @Test func eventStreamParsesEventsAndIgnoresUnknownOnes() async throws {
        let transport = StubTransport { _ in StubTransport.json(200, "{}") }
        let model = Fixtures.modelUnloaded.replacingOccurrences(of: "\n", with: " ")
        let snapshot = Fixtures.snapshot.replacingOccurrences(of: "\n", with: " ")
        let wire =
            "event: snapshot\ndata: \(snapshot)\n\nevent: mystery\ndata: 1\n\n: ping\n\nevent: model\ndata: \(model)\n\n"
        transport.streamHandler = { request in
            #expect(request.target == "/admin/api/events")
            #expect(request.headers.value(for: "Accept") == "text/event-stream")
            let (stream, continuation) = AsyncThrowingStream<Data, any Error>.makeStream()
            let bytes = Array(wire.utf8)
            for start in stride(from: 0, to: bytes.count, by: 13) {
                continuation.yield(Data(bytes[start..<min(start + 13, bytes.count)]))
            }
            continuation.finish()
            return HTTPStreamResponse(
                head: HTTPResponseHead(status: 200, reason: "OK", headers: HTTPHeaders()), body: stream)
        }
        var events: [AdminStreamEvent] = []
        for try await event in HTTPAdminClient(transport: transport).events() { events.append(event) }
        #expect(events.count == 3)
        #expect(events[0] == .opened)
        guard case .snapshot(let value) = events[1], case .model(let changed) = events[2] else {
            Issue.record("unexpected events \(events)")
            return
        }
        #expect(value.models.count == 3)
        #expect(changed.id == "llama-8b")
    }

    @Test func malformedEventPayloadFailsTheStream() async {
        let transport = StubTransport { _ in StubTransport.json(200, "{}") }
        transport.streamHandler = { _ in
            let (stream, continuation) = AsyncThrowingStream<Data, any Error>.makeStream()
            continuation.yield(Data("event: snapshot\ndata: {oops}\n\n".utf8))
            continuation.finish()
            return HTTPStreamResponse(
                head: HTTPResponseHead(status: 200, reason: "OK", headers: HTTPHeaders()), body: stream)
        }
        do {
            for try await _ in HTTPAdminClient(transport: transport).events() {}
            Issue.record("expected failure")
        } catch let AdminError.invalidResponse(detail) {
            #expect(!detail.isEmpty)
        } catch {
            Issue.record("wrong error \(error)")
        }
    }
}

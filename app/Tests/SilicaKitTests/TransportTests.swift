import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

/// Short socket path: `sun_path` allows 103 bytes, the temp directory of a sandbox is long.
private func socketPath() -> String {
    "/tmp/silica-test-\(UUID().uuidString.prefix(8)).sock"
}

private func get(_ target: String = "/admin/api/overview") -> HTTPRequest {
    HTTPRequest(method: .get, target: target)
}

@Suite(.english) struct ConnectionTransportTests {
    @Test func readsContentLengthResponseSplitIntoTinyReads() async throws {
        let wire = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
        let connection = ScriptedConnection(chunks: wire.map { Data(String($0).utf8) })
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection))
        let response = try await transport.send(get())
        #expect(response.head.status == 200)
        #expect(String(decoding: response.body, as: UTF8.self) == "hello")
        #expect(connection.closed)
        let sent = String(decoding: connection.sent, as: UTF8.self)
        #expect(sent.hasPrefix("GET /admin/api/overview HTTP/1.1\r\nHost: localhost\r\n"))
    }

    @Test func peerClosingMidBodyIsConnectionClosed() async {
        let connection = ScriptedConnection(chunks: [Data("HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc".utf8)])
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection))
        await #expect(throws: TransportError.connectionClosed) { try await transport.send(get()) }
    }

    @Test func emptyAnswerIsConnectionClosed() async {
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: ScriptedConnection(chunks: [])))
        await #expect(throws: TransportError.connectionClosed) { try await transport.send(get()) }
    }

    @Test func garbageIsMalformedResponse() async {
        let connection = ScriptedConnection(chunks: [Data("not http at all\r\n\r\n".utf8)])
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection))
        await #expect(throws: TransportError.malformedResponse(.malformedStatusLine)) {
            try await transport.send(get())
        }
    }

    @Test func oversizedBodyIsRejected() async {
        let body = String(repeating: "x", count: 2000)
        let connection = ScriptedConnection(chunks: [
            Data("HTTP/1.1 200 OK\r\nContent-Length: 2000\r\n\r\n\(body)".utf8)
        ])
        let limits = ConnectionTransport.Limits(maxBodyBytes: 1000)
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection), limits: limits)
        await #expect(throws: TransportError.responseTooLarge) { try await transport.send(get()) }
    }

    @Test func slowPeerHitsTheRequestTimeout() async {
        let connection = ScriptedConnection(chunks: [Data("HTTP/1.1 200 OK\r\n".utf8)], delayBetweenChunks: 5)
        let limits = ConnectionTransport.Limits(requestTimeout: 0.2)
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection), limits: limits)
        await #expect(throws: TransportError.timeout) { try await transport.send(get()) }
    }

    @Test func connectFailureIsReported() async {
        let transport = ConnectionTransport(factory: FailingFactory())
        await #expect(throws: TransportError.connectFailed("refused")) { try await transport.send(get()) }
    }

    @Test func cancellationStopsTheRequest() async {
        let connection = ScriptedConnection(chunks: [Data("HTTP/1.1 200 OK\r\n".utf8)], delayBetweenChunks: 30)
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection))
        let task = Task { try await transport.send(get()) }
        try? await Task.sleep(for: .milliseconds(50))
        task.cancel()
        let result = await task.result
        #expect(throws: (any Error).self) { try result.get() }
    }

    @Test func streamDeliversLeftoverBodyAndLaterChunks() async throws {
        let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        let connection = ScriptedConnection(chunks: [
            Data((head + "3\r\nabc\r\n").utf8), Data("3\r\ndef\r\n0\r\n\r\n".utf8),
        ])
        let transport = ConnectionTransport(factory: ScriptedFactory(connection: connection))
        let response = try await transport.openStream(get("/admin/api/events"))
        #expect(response.head.status == 200)
        var body = Data()
        for try await chunk in response.body { body.append(chunk) }
        #expect(String(decoding: body, as: UTF8.self) == "abcdef")
    }

    @Test func streamIdleTimeout() async throws {
        let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        let connection = ScriptedConnection(chunks: [Data(head.utf8), Data("1\r\nx\r\n".utf8)], delayBetweenChunks: 0)
        let silent = SilentAfterFirst(wrapped: connection)
        let limits = ConnectionTransport.Limits(requestTimeout: 1, streamIdleTimeout: 0.2)
        let transport = ConnectionTransport(factory: SilentFactory(connection: silent), limits: limits)
        let response = try await transport.openStream(get("/admin/api/events"))
        await #expect(throws: TransportError.timeout) {
            for try await _ in response.body {}
        }
    }
}

/// Delivers two chunks, then blocks forever.
private final class SilentAfterFirst: ByteConnection, @unchecked Sendable {
    let wrapped: ScriptedConnection
    private let lock = NSLock()
    private var served = 0

    init(wrapped: ScriptedConnection) { self.wrapped = wrapped }

    func send(_ data: Data) async throws { try await wrapped.send(data) }

    func receive() async throws -> Data? {
        let index = lock.withLock { () -> Int in
            served += 1
            return served
        }
        if index > 2 { try await Task.sleep(for: .seconds(60)) }
        return try await wrapped.receive()
    }

    func close() { wrapped.close() }
}

private struct SilentFactory: ConnectionFactory {
    let connection: SilentAfterFirst
    func open() async throws -> any ByteConnection { connection }
}

/// Real Unix socket, real Network.framework connection, fake server on the other side.
@Suite(.serialized, .english) struct UnixSocketTransportTests {
    private func makeTransport(path: String, limits: ConnectionTransport.Limits = .init()) -> ConnectionTransport {
        ConnectionTransport(factory: UnixSocketConnectionFactory(path: path, connectTimeout: 2), limits: limits)
    }

    @Test func jsonRoundTrip() async throws {
        let path = socketPath()
        let server = FakeUnixServer(path: path) { _ in .json(200, Fixtures.overview) }
        try server.start()
        defer { server.stop() }
        let client = HTTPAdminClient(transport: makeTransport(path: path))
        let overview = try await client.overview()
        #expect(overview.version == "0.1.0")
        let seen = try #require(server.requests.first)
        #expect(seen.method == "GET" && seen.target == "/admin/api/overview")
        #expect(seen.header("host") == "localhost")
        #expect(seen.header("authorization") == nil)
    }

    @Test func postWithBody() async throws {
        let path = socketPath()
        let server = FakeUnixServer(path: path) { _ in .json(202, #"{"state":"unloaded"}"#) }
        try server.start()
        defer { server.stop() }
        let client = HTTPAdminClient(transport: makeTransport(path: path))
        #expect(try await client.unload(modelID: "qwen3-1.7b", force: true) == .unloaded)
        let seen = try #require(server.requests.first)
        #expect(seen.method == "POST" && seen.target == "/admin/api/models/qwen3-1.7b/unload")
        #expect(String(decoding: seen.body, as: UTF8.self) == #"{"force":true}"#)
    }

    @Test func serverWritingByteByByteWithPauses() async throws {
        let path = socketPath()
        let body = Fixtures.models
        let wire = Data("HTTP/1.1 200 OK\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)".utf8)
        let server = FakeUnixServer(path: path) { _ in
            var steps: [FakeStep] = []
            for start in stride(from: 0, to: wire.count, by: 7) {
                steps.append(.send(wire[start..<min(start + 7, wire.count)]))
                if start % 70 == 0 { steps.append(.pause(0.005)) }
            }
            return FakeReply(steps: steps + [.close])
        }
        try server.start()
        defer { server.stop() }
        let models = try await HTTPAdminClient(transport: makeTransport(path: path)).models()
        #expect(models.count == 3)
    }

    @Test func chunkedResponseFromServer() async throws {
        let path = socketPath()
        let body = Fixtures.requests
        let half = body.index(body.startIndex, offsetBy: body.count / 2)
        let chunked =
            FakeGateway.chunk(String(body[..<half])) + FakeGateway.chunk(String(body[half...])) + Data("0\r\n\r\n".utf8)
        let head = Data("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".utf8)
        let server = FakeUnixServer(path: path) { _ in .raw(head + chunked) }
        try server.start()
        defer { server.stop() }
        let records = try await HTTPAdminClient(transport: makeTransport(path: path)).requests(limit: 100)
        #expect(records.count == 3)
    }

    @Test func missingSocketIsConnectFailure() async {
        let transport = makeTransport(path: "/tmp/silica-missing-\(UUID().uuidString.prefix(8)).sock")
        await #expect(throws: TransportError.self) { try await transport.send(get()) }
    }

    @Test func overlongSocketPathIsRejectedBeforeConnecting() async {
        let long = "/tmp/" + String(repeating: "a", count: 120)
        let transport = makeTransport(path: long)
        await #expect(throws: TransportError.self) { try await transport.send(get()) }
    }

    @Test func serverThatNeverAnswersTimesOut() async throws {
        let path = socketPath()
        let server = FakeUnixServer(path: path) { _ in FakeReply(steps: [.pause(2), .close]) }
        try server.start()
        defer { server.stop() }
        let transport = makeTransport(path: path, limits: .init(requestTimeout: 0.3))
        await #expect(throws: TransportError.timeout) { try await transport.send(get()) }
    }

    @Test func serverClosingWithoutAnswer() async throws {
        let path = socketPath()
        let server = FakeUnixServer(path: path) { _ in FakeReply(steps: [.close]) }
        try server.start()
        defer { server.stop() }
        await #expect(throws: TransportError.connectionClosed) { try await makeTransport(path: path).send(get()) }
    }

    @Test func eventStreamDeliversSnapshotsAndStopsOnCancel() async throws {
        let path = socketPath()
        let gateway = FakeGateway(options: .init(snapshotInterval: 0.05))
        let server = FakeUnixServer(path: path) { gateway.handle($0) }
        try server.start()
        defer { server.stop() }
        let client = HTTPAdminClient(transport: makeTransport(path: path))
        var seen: [AdminStreamEvent] = []
        for try await event in client.events() {
            seen.append(event)
            if seen.count == 3 { break }
        }
        #expect(seen.first == .opened)
        guard case .snapshot(let snapshot) = seen[1] else {
            Issue.record("expected a snapshot, got \(seen[1])")
            return
        }
        #expect(snapshot.models.count == 3)
    }

    @Test func fakeGatewayServesNetworkAndTokenEndpoints() async throws {
        let path = socketPath()
        let gateway = FakeGateway()
        let server = FakeUnixServer(path: path) { gateway.handle($0) }
        try server.start()
        defer { server.stop() }
        let client = HTTPAdminClient(transport: makeTransport(path: path))
        let network = try await client.network()
        #expect(network.listen.loopback && network.tls.mode == .none)
        #expect(try await client.tokens().tokens.map(\.label) == ["laptop-anna"])
        var spec = TokenSpec(label: "ci")
        let issued = try await client.createToken(spec)
        #expect(issued.token.reveal().hasPrefix("sk-silica-") && issued.info.label == "ci")
        let rotated = try await client.rotateToken(id: issued.info.id, overlap: "10m")
        #expect(rotated.token.reveal() != issued.token.reveal())
        _ = try await client.revokeToken(id: issued.info.id)
        let after = try await client.tokens().tokens
        #expect(after.first { $0.id == issued.info.id }?.state == .revoked)
        spec.label = ""
        await #expect(throws: AdminError.self) { _ = try await client.createToken(spec) }
    }

    @Test func streamEndingWithErrorStatusThrowsDomainError() async throws {
        let path = socketPath()
        let server = FakeUnixServer(path: path) { _ in .json(401, Fixtures.errorUnauthorized) }
        try server.start()
        defer { server.stop() }
        let client = HTTPAdminClient(transport: makeTransport(path: path))
        await #expect(throws: AdminError.unauthorized(message: "invalid admin key")) {
            for try await _ in client.events() {}
        }
    }
}

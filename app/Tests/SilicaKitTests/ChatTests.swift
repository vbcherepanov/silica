import Foundation
import Testing

@testable import SilicaKit

/// Serves canned streaming answers to URLSession, keyed by the request's port.
final class StubURLProtocol: URLProtocol, @unchecked Sendable {
    struct Answer {
        var status = 200
        var chunks: [String]
        var headers: [String: String]?
        /// Raw chunks, sent after `chunks`.
        var binary: [Data] = []
    }

    nonisolated(unsafe) private static var answers: [Int: Answer] = [:]
    nonisolated(unsafe) private static var seen: [Int: URLRequest] = [:]
    private static let lock = NSLock()

    static func set(port: Int, _ answer: Answer) { lock.withLock { answers[port] = answer } }
    static func lastRequest(port: Int) -> URLRequest? { lock.withLock { seen[port] } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let port = request.url?.port ?? 0
        let answer = Self.lock.withLock { () -> Answer? in
            Self.seen[port] = request
            return Self.answers[port]
        }
        guard let answer, let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost))
            return
        }
        let response = HTTPURLResponse(
            url: url, statusCode: answer.status, httpVersion: "HTTP/1.1", headerFields: answer.headers)
        if let response { client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed) }
        for chunk in answer.chunks { client?.urlProtocol(self, didLoad: Data(chunk.utf8)) }
        for chunk in answer.binary { client?.urlProtocol(self, didLoad: chunk) }
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

private func configuration() -> URLSessionConfiguration {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubURLProtocol.self]
    return configuration
}

private func sse(_ objects: [String], done: Bool = true) -> [String] {
    objects.map { "data: \($0)\n\n" } + (done ? ["data: [DONE]\n\n"] : [])
}

private func collect(_ client: OpenAIChatClient, _ parameters: ChatParameters) async throws -> [ChatEvent] {
    var events: [ChatEvent] = []
    for try await event in client.stream(parameters) { events.append(event) }
    return events
}

private let parameters = ChatParameters(model: "m", messages: [ChatTurn(role: "user", content: "hi")], temperature: 0.2)

@Suite(.serialized, .english) struct OpenAIChatClientTests {
    @Test func streamsContentReasoningAndUsage() async throws {
        let chunks = sse([
            #"{"choices":[{"delta":{"role":"assistant","reasoning_content":"think"}}]}"#,
            #"{"choices":[{"delta":{"content":"Hel"}}]}"#,
            #"{"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
            #"{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}"#,
        ])
        StubURLProtocol.set(
            port: 18001, .init(chunks: chunks.flatMap { [String($0.prefix(7)), String($0.dropFirst(7))] }))
        let client = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: 18001), key: nil,
            configuration: configuration())
        let events = try await collect(client, parameters)
        #expect(
            events == [
                .reasoning("think"), .content("Hel"), .content("lo"), .finished(reason: "stop"),
                .usage(prompt: 5, completion: 2),
            ])
    }

    @Test func requestCarriesKeyJSONAndStreamOptions() async throws {
        StubURLProtocol.set(port: 18002, .init(chunks: sse([])))
        let client = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "localhost", port: 18002), key: Secret("k-123"),
            configuration: configuration())
        _ = try await collect(client, parameters)
        let request = try #require(StubURLProtocol.lastRequest(port: 18002))
        #expect(request.url?.path == "/v1/chat/completions" && request.httpMethod == "POST")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer k-123")
        let bodyData = try #require(
            request.httpBody
                ?? request.httpBodyStream.map { stream -> Data in
                    stream.open()
                    defer { stream.close() }
                    var data = Data()
                    var buffer = [UInt8](repeating: 0, count: 1024)
                    while stream.hasBytesAvailable {
                        let count = stream.read(&buffer, maxLength: buffer.count)
                        if count <= 0 { break }
                        data.append(buffer, count: count)
                    }
                    return data
                })
        let body = try #require(try JSONSerialization.jsonObject(with: bodyData) as? [String: Any])
        #expect(
            body["stream"] as? Bool == true && body["model"] as? String == "m" && body["temperature"] as? Double == 0.2)
        #expect((body["stream_options"] as? [String: Any])?["include_usage"] as? Bool == true)
    }

    @Test func noKeyMeansNoAuthorizationHeader() async throws {
        StubURLProtocol.set(port: 18003, .init(chunks: sse([])))
        let client = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: 18003), key: nil,
            configuration: configuration())
        _ = try await collect(client, parameters)
        #expect(StubURLProtocol.lastRequest(port: 18003)?.value(forHTTPHeaderField: "Authorization") == nil)
    }

    @Test func unauthorizedAnswer() async throws {
        StubURLProtocol.set(
            port: 18004, .init(status: 401, chunks: [#"{"error":{"message":"invalid api key","type":"auth"}}"#]))
        let client = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: 18004), key: nil,
            configuration: configuration())
        await #expect(throws: ChatError.unauthorized("invalid api key")) { try await collect(client, parameters) }
    }

    @Test func serverErrorStatusAndMidStreamError() async throws {
        StubURLProtocol.set(port: 18005, .init(status: 503, chunks: [#"{"error":{"message":"queue full"}}"#]))
        let failing = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: 18005), key: nil,
            configuration: configuration())
        await #expect(throws: ChatError.http(status: 503, message: "queue full")) {
            try await collect(failing, parameters)
        }
        StubURLProtocol.set(port: 18006, .init(chunks: sse([#"{"error":{"message":"engine_crashed"}}"#])))
        let mid = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: 18006), key: nil,
            configuration: configuration())
        await #expect(throws: ChatError.server("engine_crashed")) { try await collect(mid, parameters) }
    }

    @Test func garbageEventIsReported() async throws {
        StubURLProtocol.set(port: 18007, .init(chunks: ["data: not json\n\n"]))
        let client = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: 18007), key: nil,
            configuration: configuration())
        await #expect(throws: ChatError.invalidEvent) { try await collect(client, parameters) }
    }

    @Test func plainHTTPToAnotherHostIsRefused() {
        #expect(throws: ChatError.insecureEndpoint) {
            _ = try OpenAIChatClient(
                endpoint: ChatEndpoint(secure: false, host: "192.168.1.5", port: 8000), key: Secret("k"))
        }
        #expect(throws: Never.self) {
            _ = try OpenAIChatClient(
                endpoint: ChatEndpoint(secure: true, host: "192.168.1.5", port: 8000), key: Secret("k"))
        }
        #expect(throws: Never.self) {
            _ = try OpenAIChatClient(endpoint: ChatEndpoint(secure: false, host: "::1", port: 8000), key: nil)
        }
    }

    @Test func endpointFromSettings() {
        var settings = ServeSettings()
        settings.host = "0.0.0.0"
        let pem = Data("pem".utf8)
        let network = ChatEndpoint(settings: settings, caCertificatePEM: pem)
        #expect(network.secure && network.host == "127.0.0.1" && network.caCertificatePEM == pem)
        #expect(network.baseURL?.absoluteString == "https://127.0.0.1:8000")
        let local = ChatEndpoint(settings: ServeSettings(), caCertificatePEM: pem)
        #expect(!local.secure && local.baseURL?.scheme == "http")
        settings.tlsCertFile = "/c.pem"
        settings.tlsKeyFile = "/k.pem"
        #expect(ChatEndpoint(settings: settings, caCertificatePEM: pem).caCertificatePEM == nil)
    }
}

struct ScriptedChat: ChatClient {
    var script: @Sendable (ChatParameters) -> AsyncThrowingStream<ChatEvent, any Error>

    func stream(_ parameters: ChatParameters) -> AsyncThrowingStream<ChatEvent, any Error> { script(parameters) }
}

final class FakeClock: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 100.0

    var now: Double { lock.withLock { value } }
    func tick(_ seconds: Double) { lock.withLock { value += seconds } }
}

@MainActor
@Suite(.english) struct ChatViewModelTests {
    @Test func streamedAnswerWithMetrics() async {
        let clock = FakeClock()
        let seen = Collector<ChatParameters>()
        let (stream, continuation) = AsyncThrowingStream<ChatEvent, any Error>.makeStream()
        let chat = ChatViewModel(
            makeClient: {
                ScriptedChat { parameters in
                    Task { await seen.add(parameters) }
                    return stream
                }
            }, clock: { clock.now })
        chat.systemPrompt = " be brief "
        chat.model = "qwen"
        chat.temperature = 0.1
        chat.input = "  hi  "
        chat.send()
        #expect(chat.sending && chat.input.isEmpty)
        clock.tick(0.5)
        continuation.yield(.content("Hel"))
        #expect(await waitUntil { chat.messages.last?.content == "Hel" })
        clock.tick(1)
        continuation.yield(.content("lo"))
        #expect(await waitUntil { chat.messages.last?.content == "Hello" })
        clock.tick(1)
        continuation.yield(.usage(prompt: 4, completion: 10))
        continuation.finish()
        #expect(await waitUntil { !chat.sending })
        #expect(chat.messages.map(\.role) == ["user", "assistant"])
        #expect(chat.metrics.timeToFirstToken == 0.5)
        #expect(chat.metrics.completionTokens == 10 && chat.metrics.promptTokens == 4)
        #expect(chat.metrics.tokensPerSecond == 5 && !chat.metrics.estimated)
        let sent = await seen.values.first
        #expect(sent?.model == "qwen" && sent?.temperature == 0.1)
        #expect(
            sent?.messages == [ChatTurn(role: "system", content: "be brief"), ChatTurn(role: "user", content: "hi")])
    }

    @Test func rateIsEstimatedWithoutUsage() async {
        let clock = FakeClock()
        let (stream, continuation) = AsyncThrowingStream<ChatEvent, any Error>.makeStream()
        let chat = ChatViewModel(makeClient: { ScriptedChat { _ in stream } }, clock: { clock.now })
        chat.input = "x"
        chat.send()
        for (index, piece) in ["a", "b", "c"].enumerated() {
            clock.tick(1)
            continuation.yield(.content(piece))
            #expect(await waitUntil { chat.messages.last?.content.count == index + 1 })
        }
        continuation.finish()
        #expect(await waitUntil { !chat.sending })
        #expect(chat.metrics.tokensPerSecond == 1 && chat.metrics.estimated)
    }

    @Test func stopKeepsPartialTextAndEndsSending() async {
        let (stream, continuation) = AsyncThrowingStream<ChatEvent, any Error>.makeStream()
        let chat = ChatViewModel(makeClient: { ScriptedChat { _ in stream } })
        chat.input = "x"
        chat.send()
        continuation.yield(.content("partial"))
        #expect(await waitUntil { chat.messages.last?.content == "partial" })
        chat.stop()
        #expect(await waitUntil { !chat.sending })
        #expect(chat.messages.last?.content == "partial" && chat.error == nil)
    }

    @Test func errorBeforeAnyTokenRemovesTheEmptyAnswerAndShowsTheMessage() async {
        let chat = ChatViewModel(
            makeClient: {
                ScriptedChat { _ in
                    AsyncThrowingStream { $0.finish(throwing: ChatError.unauthorized("invalid api key")) }
                }
            })
        chat.input = "x"
        chat.send()
        #expect(await waitUntil { !chat.sending })
        #expect(chat.error?.contains("invalid api key") == true && chat.messages.map(\.role) == ["user"])
        #expect(chat.needsToken)
    }

    @Test func aRefusedTokenIsRenewedAndTheAnswerIsRequestedAgain() async {
        nonisolated(unsafe) var attempts = 0
        let chat = ChatViewModel(
            makeClient: {
                ScriptedChat { _ in
                    attempts += 1
                    let first = attempts == 1
                    return AsyncThrowingStream {
                        if first {
                            $0.finish(throwing: ChatError.unauthorized("Incorrect API key provided"))
                        } else {
                            $0.yield(.content("hello"))
                            $0.finish()
                        }
                    }
                }
            })
        chat.recoverCredentials = { nil }
        chat.input = "x"
        chat.send()
        #expect(await waitUntil { !chat.sending })
        #expect(attempts == 2 && chat.error == nil && !chat.needsToken)
        #expect(chat.messages.map(\.content) == ["x", "hello"])
    }

    @Test func aFailedRenewalShowsItsReasonAndOffersTheButton() async {
        let chat = ChatViewModel(
            makeClient: {
                ScriptedChat { _ in
                    AsyncThrowingStream { $0.finish(throwing: ChatError.unauthorized("Incorrect API key provided")) }
                }
            })
        chat.recoverCredentials = { "Keychain is locked" }
        chat.input = "x"
        chat.send()
        #expect(await waitUntil { !chat.sending })
        #expect(chat.error?.contains("Keychain is locked") == true && chat.needsToken)
        chat.credentialsChanged()
        #expect(chat.error == nil && !chat.needsToken)
    }

    @Test func clientCreationFailureIsShownAndKeepsInput() {
        let chat = ChatViewModel(makeClient: { throw ChatError.insecureEndpoint })
        chat.input = "x"
        chat.send()
        #expect(chat.error == ChatError.insecureEndpoint.errorDescription && chat.input == "x" && !chat.sending)
    }

    @Test func emptyInputCannotBeSentAndSecondSendWhileStreamingIsIgnored() async {
        let (stream, continuation) = AsyncThrowingStream<ChatEvent, any Error>.makeStream()
        let chat = ChatViewModel(makeClient: { ScriptedChat { _ in stream } })
        chat.input = "   "
        #expect(!chat.canSend)
        chat.input = "one"
        chat.send()
        chat.input = "two"
        #expect(!chat.canSend)
        chat.send()
        #expect(chat.messages.filter { $0.role == "user" }.count == 1)
        continuation.finish()
        #expect(await waitUntil { !chat.sending })
    }

    @Test func historyIsSentWithFollowUps() async {
        let seen = Collector<ChatParameters>()
        let chat = ChatViewModel(
            makeClient: {
                ScriptedChat { parameters in
                    AsyncThrowingStream { continuation in
                        Task {
                            await seen.add(parameters)
                            continuation.yield(.content("answer"))
                            continuation.finish()
                        }
                    }
                }
            })
        chat.input = "q1"
        chat.send()
        #expect(await waitUntil { !chat.sending })
        chat.input = "q2"
        chat.send()
        #expect(await waitUntil { !chat.sending })
        let last = await seen.values.last
        #expect(last?.messages.map(\.content) == ["q1", "answer", "q2"])
        chat.clear()
        #expect(chat.messages.isEmpty)
    }
}

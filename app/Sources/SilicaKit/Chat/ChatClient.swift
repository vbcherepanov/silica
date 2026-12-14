import Foundation
import Security

/// An image the user attached to a message. Sent as a `data:` URL; the gateway accepts no other source by default.
public struct ChatImage: Sendable, Equatable, Identifiable {
    public let id: UUID
    public var data: Data
    /// `image/png`, `image/jpeg`, …, from the file header.
    public var mimeType: String
    public var width: Int
    public var height: Int
    public var name: String

    public init(
        id: UUID = UUID(), data: Data, mimeType: String, width: Int, height: Int, name: String
    ) {
        self.id = id
        self.data = data
        self.mimeType = mimeType
        self.width = width
        self.height = height
        self.name = name
    }

    var dataURL: String { "data:\(mimeType);base64,\(data.base64EncodedString())" }
}

public struct ChatTurn: Sendable, Equatable, Codable {
    public var role: String
    public var content: String
    public var images: [ChatImage]

    public init(role: String, content: String, images: [ChatImage] = []) {
        self.role = role
        self.content = content
        self.images = images
    }

    enum CodingKeys: String, CodingKey { case role, content }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.decode(String.self, forKey: .role)
        content = try c.decode(String.self, forKey: .content)
        images = []
    }

    /// Plain text stays a string; a message with images becomes the OpenAI list of parts.
    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(role, forKey: .role)
        if images.isEmpty {
            try c.encode(content, forKey: .content)
            return
        }
        struct ImageURL: Encodable { var url: String }
        struct Part: Encodable {
            var type: String
            var text: String?
            var image_url: ImageURL?
        }
        var parts = images.map { Part(type: "image_url", text: nil, image_url: ImageURL(url: $0.dataURL)) }
        if !content.isEmpty { parts.append(Part(type: "text", text: content, image_url: nil)) }
        try c.encode(parts, forKey: .content)
    }
}

public struct ChatParameters: Sendable, Equatable {
    public var model: String
    public var messages: [ChatTurn]
    public var temperature: Double

    public init(model: String, messages: [ChatTurn], temperature: Double) {
        self.model = model
        self.messages = messages
        self.temperature = temperature
    }
}

public enum ChatEvent: Sendable, Equatable {
    case content(String)
    case reasoning(String)
    case usage(prompt: Int, completion: Int)
    case finished(reason: String?)
}

public enum ChatError: Error, Equatable, Sendable, LocalizedError {
    case insecureEndpoint
    case unauthorized(String)
    case http(status: Int, message: String)
    case server(String)
    case transport(String)
    case invalidEvent

    public var errorDescription: String? {
        switch self {
        case .insecureEndpoint: Loc.tr("Plain HTTP is only used for this Mac. Use HTTPS for any other host.")
        case .unauthorized(let message):
            Loc.format(
                "The server did not accept the app's token (%1$@). Press “Create chat token” to replace it.", message)
        case .http(let status, let message):
            Self.reason(message, fallback: Loc.format("The server answered with an error (HTTP %1$lld).", status))
        case .server(let message): Self.reason(message, fallback: Loc.tr("The server reported an error."))
        case .transport(let detail): Loc.format("Network error: %1$@", detail)
        case .invalidEvent: Loc.tr("The server sent an unreadable stream event.")
        }
    }
}

extension ChatError {
    /// The server's words as a sentence the app knows, or `fallback`; the original text stays as the detail.
    fileprivate static func reason(_ message: String, fallback: String) -> String {
        let known = ServerReason.describe(message)
        return LocalizedReason(
            summary: known.isRecognised ? known.summary : fallback, detail: message.isEmpty ? nil : message
        ).text
    }
}

public protocol ChatClient: Sendable {
    func stream(_ parameters: ChatParameters) -> AsyncThrowingStream<ChatEvent, any Error>
}

/// Where `/v1` lives. Plain HTTP is accepted for loopback only. HTTPS to a server whose certificate comes from
/// the local CA is checked against that CA alone; otherwise the system trust store decides.
public struct ChatEndpoint: Sendable, Equatable {
    public var secure: Bool
    public var host: String
    public var port: Int
    public var caCertificatePEM: Data?

    public init(secure: Bool, host: String, port: Int, caCertificatePEM: Data? = nil) {
        self.secure = secure
        self.host = host
        self.port = port
        self.caCertificatePEM = caCertificatePEM
    }

    public init(settings: ServeSettings, caCertificatePEM: Data? = nil) {
        self.init(
            secure: !settings.isLoopbackHost || !settings.tlsCertFile.isEmpty, host: settings.clientHost,
            port: settings.port, caCertificatePEM: settings.tlsCertFile.isEmpty ? caCertificatePEM : nil)
    }

    var baseURL: URL? {
        var components = URLComponents()
        components.scheme = secure ? "https" : "http"
        let bare = host.hasPrefix("[") ? String(host.dropFirst().dropLast()) : host
        components.host = bare.contains(":") ? "[\(bare)]" : bare
        components.port = port
        return components.url
    }
}

/// Trusts exactly the local CA for the server certificate of a chat request; no CA given means system trust.
final class LocalCATrustDelegate: NSObject, URLSessionDelegate, URLSessionTaskDelegate, @unchecked Sendable {
    private let anchor: SecCertificate?

    init(caPEM: Data?) {
        anchor = caPEM.flatMap(Self.certificate(fromPEM:))
        super.init()
    }

    static func certificate(fromPEM pem: Data) -> SecCertificate? {
        guard let text = String(data: pem, encoding: .utf8) else { return nil }
        let body = text.split(whereSeparator: \.isNewline).filter { !$0.hasPrefix("-----") }.joined()
        guard let der = Data(base64Encoded: body) else { return nil }
        return SecCertificateCreateWithData(nil, der as CFData)
    }

    /// Requests made with the async `bytes(for:)` API deliver their challenge to the task-level callback only.
    func urlSession(
        _ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        urlSession(session, didReceive: challenge, completionHandler: completionHandler)
    }

    func urlSession(
        _ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
            let trust = challenge.protectionSpace.serverTrust, let anchor
        else {
            completionHandler(.performDefaultHandling, nil)
            return
        }
        SecTrustSetAnchorCertificates(trust, [anchor] as CFArray)
        SecTrustSetAnchorCertificatesOnly(trust, true)
        if SecTrustEvaluateWithError(trust, nil) {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }
}

public struct OpenAIChatClient: ChatClient {
    private let baseURL: URL
    private let key: Secret?
    private let session: URLSession

    /// `configuration` lets tests install a URLProtocol; production uses an ephemeral one.
    public init(
        endpoint: ChatEndpoint, key: Secret?, configuration: URLSessionConfiguration = .ephemeral
    ) throws {
        guard let url = endpoint.baseURL else { throw ChatError.insecureEndpoint }
        guard endpoint.secure || ServeSettings.isLoopback(endpoint.host) else { throw ChatError.insecureEndpoint }
        configuration.httpCookieStorage = nil
        configuration.urlCache = nil
        configuration.timeoutIntervalForRequest = 600
        configuration.tlsMinimumSupportedProtocolVersion = .TLSv12
        baseURL = url
        self.key = key
        session = URLSession(
            configuration: configuration, delegate: LocalCATrustDelegate(caPEM: endpoint.caCertificatePEM),
            delegateQueue: nil)
    }

    public func stream(_ parameters: ChatParameters) -> AsyncThrowingStream<ChatEvent, any Error> {
        let (stream, continuation) = AsyncThrowingStream<ChatEvent, any Error>.makeStream()
        let task = Task {
            do {
                try await run(parameters, continuation)
                continuation.finish()
            } catch is CancellationError {
                continuation.finish()
            } catch let error as ChatError {
                continuation.finish(throwing: error)
            } catch let error as URLError where error.code == .cancelled {
                continuation.finish()
            } catch {
                continuation.finish(throwing: ChatError.transport(SystemFailure.describe(error).text))
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    private func run(
        _ parameters: ChatParameters, _ continuation: AsyncThrowingStream<ChatEvent, any Error>.Continuation
    ) async throws {
        var request = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let key { request.setValue("Bearer \(key.reveal())", forHTTPHeaderField: "Authorization") }
        request.httpBody = try JSONEncoder().encode(Self.body(parameters))
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse else { throw ChatError.invalidEvent }
        guard (200..<300).contains(http.statusCode) else {
            var body = Data()
            for try await byte in bytes {
                body.append(byte)
                if body.count > 16 * 1024 { break }
            }
            throw Self.failure(status: http.statusCode, body: body)
        }
        var parser = SSEParser()
        var line = Data()
        for try await byte in bytes {
            line.append(byte)
            guard byte == 0x0A else { continue }
            let messages: [SSEMessage]
            do { messages = try parser.feed(line) } catch { throw ChatError.invalidEvent }
            line.removeAll(keepingCapacity: true)
            for message in messages {
                if message.data == "[DONE]" { return }
                for event in try Self.events(from: message.data) { continuation.yield(event) }
            }
        }
    }

    struct Body: Encodable {
        struct StreamOptions: Encodable { var include_usage = true }
        var model: String
        var messages: [ChatTurn]
        var temperature: Double
        var stream = true
        var stream_options = StreamOptions()
    }

    static func body(_ parameters: ChatParameters) -> Body {
        Body(model: parameters.model, messages: parameters.messages, temperature: parameters.temperature)
    }

    static func events(from json: String) throws -> [ChatEvent] {
        guard let object = (try? JSONSerialization.jsonObject(with: Data(json.utf8))) as? [String: Any] else {
            throw ChatError.invalidEvent
        }
        if let error = object["error"] as? [String: Any] {
            throw ChatError.server(error["message"] as? String ?? Loc.tr("The server reported an error."))
        }
        var events: [ChatEvent] = []
        if let choice = (object["choices"] as? [[String: Any]])?.first {
            let delta = choice["delta"] as? [String: Any]
            if let reasoning = delta?["reasoning_content"] as? String, !reasoning.isEmpty {
                events.append(.reasoning(reasoning))
            }
            if let content = delta?["content"] as? String, !content.isEmpty { events.append(.content(content)) }
            if let reason = choice["finish_reason"] as? String { events.append(.finished(reason: reason)) }
        }
        if let usage = object["usage"] as? [String: Any], let completion = usage["completion_tokens"] as? Int {
            events.append(.usage(prompt: usage["prompt_tokens"] as? Int ?? 0, completion: completion))
        }
        return events
    }

    static func failure(status: Int, body: Data) -> ChatError {
        let message =
            ((try? JSONSerialization.jsonObject(with: body)) as? [String: Any])
            .flatMap { ($0["error"] as? [String: Any])?["message"] as? String }
            ?? "HTTP \(status)"
        return status == 401 || status == 403 ? .unauthorized(message) : .http(status: status, message: message)
    }
}

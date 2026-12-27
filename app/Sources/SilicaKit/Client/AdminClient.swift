import Foundation

/// Typed view of the gateway's admin API (docs/gateway-spec.md, "Admin API").
public protocol AdminClient: Sendable {
    func overview() async throws -> Overview
    func models() async throws -> [Model]
    func requests(limit: Int) async throws -> [RequestRecord]
    func load(modelID: String) async throws -> ModelState
    func unload(modelID: String, force: Bool) async throws -> ModelState
    func pin(modelID: String, pinned: Bool) async throws -> Model
    func makeDefault(modelID: String) async throws -> Model
    func activate(modelID: String) async throws -> ModelState
    func rescan() async throws -> RescanResult
    func routing() async throws -> RoutingState
    func createRule(_ body: RuleBody) async throws -> RoutingRule
    func replaceRule(id: String, _ body: RuleBody) async throws -> RoutingRule
    func deleteRule(id: String) async throws
    func setRuleOrder(_ order: [String]) async throws -> [RoutingRule]
    func setRoutingEnabled(_ enabled: Bool) async throws -> Bool
    func testRouting(_ request: RoutingTestRequest) async throws -> RoutingTestResult
    func network() async throws -> NetworkStatus
    func tokens() async throws -> TokenList
    func createToken(_ spec: TokenSpec) async throws -> IssuedToken
    func revokeToken(id: String) async throws -> TokenInfo
    func rotateToken(id: String, overlap: String?) async throws -> IssuedToken
    func limits() async throws -> LimitsSnapshot
    func setGlobalLimits(_ patch: GlobalLimitsPatch) async throws -> GlobalLimitsChange
    func resetGlobalLimits() async throws -> GlobalLimitsChange
    func setModelLimits(id: String, _ patch: ModelLimitsPatch) async throws -> ModelLimitsChange
    func resetModelLimits(id: String) async throws -> ModelLimitsChange
    /// Forgets what the engines measured; models are planned from their weights again.
    func resetCalibration() async throws -> LimitsSnapshot
    func responseCache() async throws -> ResponseCacheStats
    func setResponseCacheSettings(_ patch: ResponseCachePatch) async throws -> ResponseCacheSettings
    /// Removes stored answers; `kind` and `model` together narrow what goes, neither removes everything.
    func clearResponseCache(kind: String?, model: String?) async throws -> ResponseCacheCleared
    /// Event stream: `.opened`, then `snapshot` / `model` events until it fails or is cancelled.
    func events() -> AsyncThrowingStream<AdminStreamEvent, any Error>
    /// The model-hub routes of the same gateway.
    var hub: any HubClient { get }
}

extension AdminClient {
    /// Clients that do not talk to a gateway have no hub; every call says so.
    public var hub: any HubClient { UnavailableHub(error: .admin(.configuration(Loc.tr("Not connected")))) }
}

public struct HTTPAdminClient: AdminClient {
    private static let base = "/admin/api"
    private static let pathSegmentAllowed = CharacterSet(
        charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")

    let transport: any AdminTransport
    private let decoder = AdminJSON.makeDecoder()
    private let encoder = AdminJSON.makeEncoder()

    public init(transport: any AdminTransport) {
        self.transport = transport
    }

    public func overview() async throws -> Overview {
        try await get("/overview")
    }

    public func models() async throws -> [Model] {
        let response: ModelsResponse = try await get("/models")
        return response.models
    }

    public func requests(limit: Int) async throws -> [RequestRecord] {
        let response: RequestsResponse = try await get("/requests?limit=\(max(1, limit))")
        return response.requests
    }

    public func load(modelID: String) async throws -> ModelState {
        let response: StateResponse = try await post(modelPath(modelID, "load"))
        return response.state
    }

    public func unload(modelID: String, force: Bool) async throws -> ModelState {
        let response: StateResponse = try await post(modelPath(modelID, "unload"), body: ["force": force])
        return response.state
    }

    public func pin(modelID: String, pinned: Bool) async throws -> Model {
        try await post(modelPath(modelID, "pin"), body: ["pinned": pinned])
    }

    public func makeDefault(modelID: String) async throws -> Model {
        try await post(modelPath(modelID, "default"))
    }

    public func activate(modelID: String) async throws -> ModelState {
        let response: StateResponse = try await post(modelPath(modelID, "activate"))
        return response.state
    }

    public func rescan() async throws -> RescanResult {
        try await post("/rescan")
    }

    public func routing() async throws -> RoutingState {
        try await get("/routing")
    }

    public func createRule(_ body: RuleBody) async throws -> RoutingRule {
        try await send(.post, "/routing/rules", body: body)
    }

    public func replaceRule(id: String, _ body: RuleBody) async throws -> RoutingRule {
        try await send(.put, "/routing/rules/\(Self.encodeSegment(id))", body: body)
    }

    public func deleteRule(id: String) async throws {
        let request = Self.request(.delete, "/routing/rules/\(Self.encodeSegment(id))")
        let response: HTTPResponse
        do {
            response = try await transport.send(request)
        } catch {
            throw Self.adminError(from: error)
        }
        guard response.head.isSuccess else { throw Self.failure(for: response.head, body: response.body) }
    }

    public func setRuleOrder(_ order: [String]) async throws -> [RoutingRule] {
        let response: RoutingOrderResponse = try await send(
            .put, "/routing/order", body: RoutingOrderRequest(order: order))
        return response.rules
    }

    public func setRoutingEnabled(_ enabled: Bool) async throws -> Bool {
        let response: RoutingEnabledBody = try await send(
            .put, "/routing/enabled", body: RoutingEnabledBody(enabled: enabled))
        return response.enabled
    }

    public func testRouting(_ request: RoutingTestRequest) async throws -> RoutingTestResult {
        try await send(.post, "/routing/test", body: request)
    }

    public func network() async throws -> NetworkStatus {
        try await get("/network")
    }

    public func tokens() async throws -> TokenList {
        try await get("/tokens")
    }

    public func createToken(_ spec: TokenSpec) async throws -> IssuedToken {
        try await send(.post, "/tokens", body: spec)
    }

    public func revokeToken(id: String) async throws -> TokenInfo {
        var request = Self.request(.delete, "/tokens/\(Self.encodeSegment(id))")
        request.headers.add("Accept", "application/json")
        return try await perform(request)
    }

    public func rotateToken(id: String, overlap: String?) async throws -> IssuedToken {
        try await send(.post, "/tokens/\(Self.encodeSegment(id))/rotate", body: TokenRotateBody(overlap: overlap))
    }

    public func limits() async throws -> LimitsSnapshot {
        try await get("/limits")
    }

    public func setGlobalLimits(_ patch: GlobalLimitsPatch) async throws -> GlobalLimitsChange {
        try await send(.put, "/limits/global", body: LimitsBody(patch))
    }

    public func resetGlobalLimits() async throws -> GlobalLimitsChange {
        try await delete("/limits/global")
    }

    public func setModelLimits(id: String, _ patch: ModelLimitsPatch) async throws -> ModelLimitsChange {
        try await send(.put, "/limits/models/\(Self.encodeSegment(id))", body: LimitsBody(patch))
    }

    public func resetModelLimits(id: String) async throws -> ModelLimitsChange {
        try await delete("/limits/models/\(Self.encodeSegment(id))")
    }

    public func resetCalibration() async throws -> LimitsSnapshot {
        try await delete("/limits/calibration")
    }

    public func responseCache() async throws -> ResponseCacheStats {
        try await get("/response-cache")
    }

    public func setResponseCacheSettings(_ patch: ResponseCachePatch) async throws -> ResponseCacheSettings {
        try await send(.put, "/response-cache/settings", body: patch)
    }

    public func clearResponseCache(kind: String?, model: String?) async throws -> ResponseCacheCleared {
        try await send(.post, "/response-cache/clear", body: ResponseCacheClearRequest(kind: kind, model: model))
    }

    private func delete<T: Decodable>(_ path: String) async throws -> T {
        var request = Self.request(.delete, path)
        request.headers.add("Accept", "application/json")
        return try await perform(request)
    }

    public func events() -> AsyncThrowingStream<AdminStreamEvent, any Error> {
        let (stream, continuation) = AsyncThrowingStream<AdminStreamEvent, any Error>.makeStream()
        let transport = transport
        let decoder = decoder
        let task = Task {
            do {
                var request = Self.request(.get, "/events")
                request.headers.set("Accept", "text/event-stream")
                request.headers.set("Cache-Control", "no-cache")
                let response = try await transport.openStream(request)
                guard response.head.isSuccess else {
                    var body = Data()
                    for try await chunk in response.body {
                        body.append(chunk)
                        if body.count > 64 * 1024 { break }
                    }
                    throw Self.failure(for: response.head, body: body)
                }
                continuation.yield(.opened)
                var parser = SSEParser()
                for try await chunk in response.body {
                    for message in try parser.feed(chunk) {
                        if let event = try Self.decodeEvent(message, decoder: decoder) { continuation.yield(event) }
                    }
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: Self.adminError(from: error))
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    // MARK: - Requests

    private func modelPath(_ id: String, _ action: String) -> String {
        "/models/\(Self.encodeSegment(id))/\(action)"
    }

    private static func encodeSegment(_ id: String) -> String {
        id.addingPercentEncoding(withAllowedCharacters: pathSegmentAllowed) ?? id
    }

    private func send<T: Decodable, Body: Encodable>(_ method: HTTPMethod, _ path: String, body: Body) async throws -> T
    {
        var request = Self.request(method, path)
        request.body = try encoder.encode(body)
        request.headers.add("Content-Type", "application/json")
        return try await perform(request)
    }

    private static func request(_ method: HTTPMethod, _ path: String) -> HTTPRequest {
        var headers = HTTPHeaders()
        headers.add("Accept", "application/json")
        return HTTPRequest(method: method, target: base + path, headers: headers)
    }

    private func get<T: Decodable>(_ path: String) async throws -> T {
        try await perform(Self.request(.get, path))
    }

    private func post<T: Decodable>(_ path: String, body: [String: Bool]? = nil) async throws -> T {
        var request = Self.request(.post, path)
        if let body {
            request.body = try encoder.encode(body)
            request.headers.add("Content-Type", "application/json")
        }
        return try await perform(request)
    }

    private func perform<T: Decodable>(_ request: HTTPRequest) async throws -> T {
        let response: HTTPResponse
        do {
            response = try await transport.send(request)
        } catch {
            throw Self.adminError(from: error)
        }
        guard response.head.isSuccess else { throw Self.failure(for: response.head, body: response.body) }
        do {
            return try decoder.decode(T.self, from: response.body)
        } catch {
            throw AdminError.invalidResponse(Self.describe(decoding: error))
        }
    }

    // MARK: - Decoding

    static func decodeEvent(_ message: SSEMessage, decoder: JSONDecoder) throws -> AdminStreamEvent? {
        let payload = Data(message.data.utf8)
        do {
            switch message.event {
            case "snapshot": return .snapshot(try decoder.decode(Snapshot.self, from: payload))
            case "model": return .model(try decoder.decode(Model.self, from: payload))
            case "downloads": return .downloads(try decoder.decode(DownloadsEnvelope.self, from: payload).downloads)
            default: return nil
            }
        } catch {
            throw AdminError.invalidResponse(describe(decoding: error))
        }
    }

    static func adminError(from error: any Error) -> any Error {
        switch error {
        case let error as AdminError: error
        case let error as TransportError: AdminError.transport(error)
        case let error as SSEError:
            AdminError.invalidResponse("event stream: \(error)")
        default: error
        }
    }

    /// Maps a non-2xx answer to a domain error, using the gateway's `{"error":{code,message}}` body.
    static func failure(for head: HTTPResponseHead, body: Data) -> AdminError {
        let envelope = try? JSONDecoder().decode(ErrorEnvelope.self, from: body)
        let code = envelope?.error.code
        let fallback = "HTTP \(head.status)"
        let message: String
        if let text = envelope?.error.message, !text.isEmpty {
            message = text
        } else if let raw = String(data: body.prefix(200), encoding: .utf8), !raw.isEmpty {
            message = "\(fallback): \(raw)"
        } else {
            message = fallback
        }
        if code == "invalid_rule" {
            return .invalidRule(message: message, fields: envelope?.error.fields ?? [])
        }
        if code == "invalid_limits" {
            return .invalidLimits(message: message, fields: envelope?.error.fields ?? [])
        }
        if code == "invalid_token_spec" {
            return .invalidTokenSpec(message: message, fields: envelope?.error.fields ?? [])
        }
        if head.status == 429 {
            return .rateLimited(retryAfter: head.headers.value(for: "Retry-After").flatMap { TimeInterval($0) })
        }
        if head.status == 401 || code == "unauthorized" { return .unauthorized(message: message) }
        switch (head.status, code) {
        case (_, "insufficient_memory"): return .insufficientMemory(message: message)
        case (403, _): return .forbidden(message: message)
        case (404, _), (_, "not_found"): return .notFound(message: message)
        case (_, "conflict"), (409, _): return .conflict(message: message)
        case (_, "bad_request"), (400, _): return .badRequest(message: message)
        default: return .server(status: head.status, code: code ?? "http", message: message)
        }
    }

    private static func describe(decoding error: any Error) -> String {
        guard let error = error as? DecodingError else { return error.localizedDescription }
        switch error {
        case .keyNotFound(let key, _): return "missing field \(key.stringValue)"
        case .typeMismatch(_, let context), .valueNotFound(_, let context), .dataCorrupted(let context):
            let path = context.codingPath.map(\.stringValue).joined(separator: ".")
            return path.isEmpty ? context.debugDescription : "\(path): \(context.debugDescription)"
        @unknown default: return "decoding failed"
        }
    }
}

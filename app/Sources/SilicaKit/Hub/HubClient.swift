import Foundation

/// Typed view of the gateway's model-hub routes (docs/gateway-spec.md, "Model hub").
public protocol HubClient: Sendable {
    func status() async throws -> HubStatus
    func search(_ query: HubSearchQuery) async throws -> HubSearchPage
    func detail(repo: String, revision: String?) async throws -> HubModelDetail
    func featured() async throws -> HubFeatured
    func downloads() async throws -> [Download]
    func download(id: String) async throws -> Download
    func startDownload(_ request: DownloadRequest) async throws -> Download
    func pause(id: String) async throws -> Download
    func resume(id: String) async throws -> Download
    func cancel(id: String) async throws -> Download
    func remove(id: String) async throws
    func clearFinished() async throws -> Int
    func tokenStatus() async throws -> HubTokenStatus
    func setToken(_ token: Secret) async throws -> HubTokenStatus
    func deleteToken() async throws -> HubTokenStatus
}

/// Failure of a hub call, as the app tells it. Gateway errors that are not about the hub stay `AdminError`.
public enum HubError: Error, Equatable, Sendable {
    /// The gateway has no hub routes (an older build): the screen explains instead of failing.
    case unsupported
    /// The gateway runs without a models directory, so nothing can be downloaded.
    case noModelsDir(message: String)
    /// The hub wants a token, or rejects the stored one.
    case authRequired
    /// A gated repository: the licence must be accepted on the hub and a token set.
    case gated
    case invalidToken
    case notFound(message: String)
    /// No token is set and the hub answered 401: the repository does not exist or is private.
    case notFoundOrPrivate
    case downloadNotFound
    case insufficientDisk(needBytes: Int?, freeBytes: Int?)
    case downloadInProgress(jobID: String?)
    case alreadyInstalled
    /// The repository is one the engine cannot run and the request did not allow it.
    case unsupportedModel(reason: String?)
    case conflict(message: String)
    case variantRequired(variants: [String])
    case unknownVariant(variants: [String])
    case rateLimited(retryAfter: TimeInterval?)
    case hubUnavailable
    case hubBadResponse
    case badRequest(message: String)
    case admin(AdminError)

    /// The gateway could not be reached or is not the one the app expects: no hub call can work right now.
    public var isServerUnreachable: Bool {
        guard case .admin(let error) = self else { return false }
        switch error {
        case .transport, .configuration: return true
        default: return false
        }
    }

    public var code: String {
        switch self {
        case .unsupported: "unsupported"
        case .noModelsDir: "no_models_dir"
        case .authRequired: "hub_auth_required"
        case .gated: "gated_repo"
        case .invalidToken: "invalid_hub_token"
        case .notFound: "not_found"
        case .notFoundOrPrivate: "not_found_or_private"
        case .downloadNotFound: "download_not_found"
        case .insufficientDisk: "insufficient_disk"
        case .downloadInProgress: "download_in_progress"
        case .alreadyInstalled: "already_installed"
        case .unsupportedModel: "unsupported_model"
        case .conflict: "conflict"
        case .variantRequired: "variant_required"
        case .unknownVariant: "unknown_variant"
        case .rateLimited: "hub_rate_limited"
        case .hubUnavailable: "hub_unavailable"
        case .hubBadResponse: "hub_bad_response"
        case .badRequest: "bad_request"
        case .admin(let error): error.code
        }
    }
}

extension HubError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .unsupported:
            return Loc.tr("This server is too old for the model catalog. Update silica and restart the server.")
        case .noModelsDir:
            return Loc.tr(
                "The server has no models folder, so it cannot download models. Choose a folder in Settings, Server, then restart the server."
            )
        case .authRequired:
            return Loc.tr("Hugging Face asks for an access token for this. Add one in Settings, Server.")
        case .gated:
            return Loc.tr(
                "This model is gated. Accept its licence on huggingface.co, then add an access token in Settings, Server."
            )
        case .invalidToken:
            return Loc.tr("This is not a valid Hugging Face token.")
        case .notFound:
            return Loc.tr("Hugging Face does not have this model or revision.")
        case .notFoundOrPrivate:
            return Loc.tr(
                "Hugging Face has no such model, or it is private. If it is private, add an access token in Settings, Server."
            )
        case .downloadNotFound:
            return Loc.tr("The server no longer knows this download.")
        case .insufficientDisk(let need, let free):
            if let need, let free {
                return Loc.format(
                    "Not enough free disk space: %1$@ needed, %2$@ free.", Fmt.bytes(need), Fmt.bytes(free))
            }
            return Loc.tr("Not enough free disk space.")
        case .downloadInProgress:
            return Loc.tr("This model is already being downloaded.")
        case .alreadyInstalled:
            return Loc.tr(
                "A model with this folder name is already installed. Choose another folder name to install this one next to it."
            )
        case .unsupportedModel(let reason):
            guard let reason, !reason.isEmpty else {
                return Loc.tr("silica cannot run this model, so the server refused to download it.")
            }
            return Loc.format("silica cannot run this model (%1$@), so the server refused to download it.", reason)
        case .conflict(let message):
            let reason = ServerReason.describe(message)
            return reason.isRecognised ? reason.text : Loc.tr("The download is not in a state where this is possible.")
        case .variantRequired:
            return Loc.tr("This repository has several quantizations. Choose one first.")
        case .unknownVariant:
            return Loc.tr("The repository has no such quantization.")
        case .rateLimited(let retryAfter):
            if let retryAfter {
                let seconds = Int(retryAfter.rounded(.up))
                let wait = seconds < 60 ? Loc.format("%1$@ s", Fmt.int(seconds)) : Fmt.duration(Double(seconds) * 1000)
                return Loc.format("Hugging Face is limiting requests. Try again in %1$@.", wait)
            }
            return Loc.tr("Hugging Face is limiting requests. Try again in a minute.")
        case .hubUnavailable:
            return Loc.tr("Hugging Face cannot be reached. Check the network connection and try again.")
        case .hubBadResponse:
            return Loc.tr("Hugging Face sent an answer the server could not use. Try again later.")
        case .badRequest(let message):
            return message
        case .admin(let error):
            return error.errorDescription
        }
    }
}

/// Client of a gateway that cannot be reached or configured: every call reports why.
public struct UnavailableHub: HubClient {
    let error: HubError

    public init(error: HubError) {
        self.error = error
    }

    public func status() async throws -> HubStatus { throw error }
    public func search(_ query: HubSearchQuery) async throws -> HubSearchPage { throw error }
    public func detail(repo: String, revision: String?) async throws -> HubModelDetail { throw error }
    public func featured() async throws -> HubFeatured { throw error }
    public func downloads() async throws -> [Download] { throw error }
    public func download(id: String) async throws -> Download { throw error }
    public func startDownload(_ request: DownloadRequest) async throws -> Download { throw error }
    public func pause(id: String) async throws -> Download { throw error }
    public func resume(id: String) async throws -> Download { throw error }
    public func cancel(id: String) async throws -> Download { throw error }
    public func remove(id: String) async throws { throw error }
    public func clearFinished() async throws -> Int { throw error }
    public func tokenStatus() async throws -> HubTokenStatus { throw error }
    public func setToken(_ token: Secret) async throws -> HubTokenStatus { throw error }
    public func deleteToken() async throws -> HubTokenStatus { throw error }
}

/// The hub routes over the admin transport.
public struct HTTPHubClient: HubClient {
    private static let base = "/admin/api/hub"
    private static let valueAllowed = CharacterSet(
        charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")

    private let transport: any AdminTransport
    private let decoder = AdminJSON.makeDecoder()
    private let encoder = AdminJSON.makeEncoder()

    public init(transport: any AdminTransport) {
        self.transport = transport
    }

    public func status() async throws -> HubStatus {
        try await send(.get, "", routeMustExist: true)
    }

    public func search(_ query: HubSearchQuery) async throws -> HubSearchPage {
        var items: [(String, String)] = []
        let text = query.text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty { items.append(("q", text)) }
        if let kind = query.kind, kind != .unknown { items.append(("kind", kind.rawValue)) }
        if let format = query.format, format == .mlx || format == .gguf { items.append(("format", format.rawValue)) }
        if query.includeUnsupported { items.append((HubSearchQuery.supportedParameter, "false")) }
        items.append(("sort", query.sort.rawValue))
        items.append(("limit", String(min(max(query.limit, 1), 50))))
        if let cursor = query.cursor, !cursor.isEmpty { items.append(("cursor", cursor)) }
        let encoded = items.map { "\($0.0)=\(Self.encode($0.1))" }.joined(separator: "&")
        return try await send(.get, "/search?\(encoded)")
    }

    public func detail(repo: String, revision: String?) async throws -> HubModelDetail {
        var path = "/models/\(try Self.repoPath(repo))"
        if let revision, !revision.isEmpty { path += "?revision=\(Self.encode(revision))" }
        return try await send(.get, path)
    }

    public func featured() async throws -> HubFeatured {
        try await send(.get, "/featured")
    }

    public func downloads() async throws -> [Download] {
        let envelope: DownloadsEnvelope = try await send(.get, "/downloads", routeMustExist: true)
        return envelope.downloads
    }

    public func download(id: String) async throws -> Download {
        try await send(.get, "/downloads/\(Self.encode(id))")
    }

    public func startDownload(_ request: DownloadRequest) async throws -> Download {
        try await send(.post, "/downloads", body: request)
    }

    public func pause(id: String) async throws -> Download { try await act(id, "pause") }
    public func resume(id: String) async throws -> Download { try await act(id, "resume") }
    public func cancel(id: String) async throws -> Download { try await act(id, "cancel") }

    public func remove(id: String) async throws {
        let _: RemovedCount = try await send(.delete, "/downloads/\(Self.encode(id))")
    }

    public func clearFinished() async throws -> Int {
        let result: RemovedCount = try await send(.post, "/downloads/clear")
        return result.removed
    }

    public func tokenStatus() async throws -> HubTokenStatus {
        try await send(.get, "/token")
    }

    public func setToken(_ token: Secret) async throws -> HubTokenStatus {
        try await send(.put, "/token", body: TokenBody(token: token.reveal()))
    }

    public func deleteToken() async throws -> HubTokenStatus {
        try await send(.delete, "/token")
    }

    // MARK: - Requests

    private struct RemovedCount: Decodable { var removed: Int }

    /// The only place the token is turned into bytes; it is never part of a description or an error.
    private struct TokenBody: Encodable { var token: String }

    private func act(_ id: String, _ action: String) async throws -> Download {
        try await send(.post, "/downloads/\(Self.encode(id))/\(action)")
    }

    private func send<T: Decodable>(
        _ method: HTTPMethod, _ path: String, routeMustExist: Bool = false
    ) async throws -> T {
        try await perform(Self.request(method, path), routeMustExist: routeMustExist)
    }

    private func send<T: Decodable, Body: Encodable>(_ method: HTTPMethod, _ path: String, body: Body) async throws -> T
    {
        var request = Self.request(method, path)
        request.body = try encoder.encode(body)
        request.headers.add("Content-Type", "application/json")
        return try await perform(request, routeMustExist: false)
    }

    private static func request(_ method: HTTPMethod, _ path: String) -> HTTPRequest {
        var headers = HTTPHeaders()
        headers.add("Accept", "application/json")
        return HTTPRequest(method: method, target: base + path, headers: headers)
    }

    private func perform<T: Decodable>(_ request: HTTPRequest, routeMustExist: Bool) async throws -> T {
        let response: HTTPResponse
        do {
            response = try await transport.send(request)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw HubError.admin(Self.adminError(error))
        }
        guard response.head.isSuccess else {
            throw Self.failure(for: response.head, body: response.body, routeMustExist: routeMustExist)
        }
        do {
            return try decoder.decode(T.self, from: response.body)
        } catch {
            throw HubError.admin(.invalidResponse(Self.describe(decoding: error)))
        }
    }

    // MARK: - Errors

    private static func adminError(_ error: any Error) -> AdminError {
        (HTTPAdminClient.adminError(from: error) as? AdminError) ?? .transport(.io(SystemFailure.describe(error).text))
    }

    private struct Envelope: Decodable {
        struct Details: Decodable {
            var needBytes: Int?
            var freeBytes: Int?
            var retryAfterMs: Double?
            var variants: [String]?
            var jobID: String?

            enum CodingKeys: String, CodingKey {
                case variants
                case needBytes = "need_bytes"
                case freeBytes = "free_bytes"
                case retryAfterMs = "retry_after_ms"
                case jobID = "job_id"
            }
        }

        struct Body: Decodable {
            var code: String?
            var message: String?
            var details: Details?
        }

        var error: Body
    }

    /// Maps a non-2xx answer. Hub codes get their own cases; anything else is a plain admin error.
    static func failure(for head: HTTPResponseHead, body: Data, routeMustExist: Bool = false) -> HubError {
        let envelope = try? JSONDecoder().decode(Envelope.self, from: body)
        let code = envelope?.error.code
        let message = envelope?.error.message ?? ""
        let details = envelope?.error.details
        switch code {
        case "hub_auth_required": return .authRequired
        case "gated_repo": return .gated
        case "not_found_or_private": return .notFoundOrPrivate
        case "invalid_hub_token": return .invalidToken
        case "download_not_found": return .downloadNotFound
        case "no_models_dir": return .noModelsDir(message: message)
        case "insufficient_disk": return .insufficientDisk(needBytes: details?.needBytes, freeBytes: details?.freeBytes)
        case "download_in_progress": return .downloadInProgress(jobID: details?.jobID)
        case "already_installed": return .alreadyInstalled
        case "unsupported_model": return .unsupportedModel(reason: message.isEmpty ? nil : message)
        case "variant_required": return .variantRequired(variants: details?.variants ?? [])
        case "unknown_variant": return .unknownVariant(variants: details?.variants ?? [])
        case "hub_unavailable": return .hubUnavailable
        case "hub_bad_response": return .hubBadResponse
        case "hub_rate_limited":
            let seconds =
                details?.retryAfterMs.map { $0 / 1000 }
                ?? head.headers.value(for: "Retry-After").flatMap { TimeInterval($0) }
            return .rateLimited(retryAfter: seconds)
        default: break
        }
        if head.status == 429 {
            let seconds =
                details?.retryAfterMs.map { $0 / 1000 }
                ?? head.headers.value(for: "Retry-After").flatMap { TimeInterval($0) }
            return .rateLimited(retryAfter: seconds)
        }
        // A route that cannot legitimately answer "not found" tells an older gateway from a missing repository.
        if head.status == 404 && (routeMustExist || code == nil) { return .unsupported }
        switch (head.status, code) {
        case (404, _): return .notFound(message: message)
        case (_, "conflict"), (409, _): return .conflict(message: message)
        case (_, "bad_request"), (400, _):
            return .badRequest(message: ServerReason.describe(message).text)
        default: return .admin(HTTPAdminClient.failure(for: head, body: body))
        }
    }

    private static func describe(decoding error: any Error) -> String {
        guard let error = error as? DecodingError else { return "unreadable answer" }
        switch error {
        case .keyNotFound(let key, _): return "missing field \(key.stringValue)"
        case .typeMismatch(_, let context), .valueNotFound(_, let context), .dataCorrupted(let context):
            let path = context.codingPath.map(\.stringValue).joined(separator: ".")
            return path.isEmpty ? context.debugDescription : "\(path): \(context.debugDescription)"
        @unknown default: return "decoding failed"
        }
    }

    // MARK: - Encoding

    private static func encode(_ value: String) -> String {
        value.addingPercentEncoding(withAllowedCharacters: valueAllowed) ?? value
    }

    /// `owner/name`, each part encoded on its own.
    private static func repoPath(_ repo: String) throws -> String {
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ !$0.isEmpty }) else {
            throw HubError.badRequest(message: Loc.tr("A repository is written owner/name."))
        }
        return parts.map { encode(String($0)) }.joined(separator: "/")
    }
}

extension HTTPAdminClient {
    public var hub: any HubClient { HTTPHubClient(transport: transport) }
}

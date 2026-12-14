import Foundation

/// Failure of the byte pipe or of HTTP framing; knows nothing about the admin API.
public enum TransportError: Error, Equatable, Sendable {
    case invalidRequest(String)
    case connectFailed(String)
    case timeout
    /// The peer closed the connection before the response was complete.
    case connectionClosed
    case malformedResponse(HTTPParseError)
    case responseTooLarge
    case io(String)
}

/// Failure of an admin API call, as seen by the app. Transport failures are wrapped, not mixed in.
public enum AdminError: Error, Equatable, Sendable {
    case unauthorized(message: String)
    case forbidden(message: String)
    case notFound(message: String)
    case badRequest(message: String)
    case conflict(message: String)
    case insufficientMemory(message: String)
    case rateLimited(retryAfter: TimeInterval?)
    /// A routing rule was rejected; `fields` names the offending paths.
    case invalidRule(message: String, fields: [FieldError])
    /// A token spec was rejected (`invalid_token_spec`); `fields` names the offending paths.
    case invalidTokenSpec(message: String, fields: [FieldError])
    /// A limits change was rejected (`invalid_limits`); `fields` names the offending body keys.
    case invalidLimits(message: String, fields: [FieldError])
    case server(status: Int, code: String, message: String)
    /// A command of the gateway binary (`silica token ...`, `silica tls ...`) failed; `message` is its own stderr.
    case commandFailed(message: String)
    case invalidResponse(String)
    case transport(TransportError)
    case configuration(String)

    public var isUnauthorized: Bool {
        if case .unauthorized = self { return true }
        return false
    }

    /// Machine-readable code shown next to action failures (matches the gateway's error codes).
    public var code: String {
        switch self {
        case .unauthorized: "unauthorized"
        case .forbidden: "forbidden"
        case .notFound: "not_found"
        case .badRequest: "bad_request"
        case .conflict: "conflict"
        case .insufficientMemory: "insufficient_memory"
        case .rateLimited: "rate_limited"
        case .invalidRule: "invalid_rule"
        case .invalidTokenSpec: "invalid_token_spec"
        case .invalidLimits: "invalid_limits"
        case .server(_, let code, _): code
        case .commandFailed: "command_failed"
        case .invalidResponse: "invalid_response"
        case .transport(.timeout): "timeout"
        case .transport: "network"
        case .configuration: "configuration"
        }
    }
}

extension AdminError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .unauthorized(let message), .forbidden(let message), .notFound(let message),
            .invalidRule(let message, _), .invalidTokenSpec(let message, _), .invalidLimits(let message, _):
            return message
        case .badRequest(let message), .conflict(let message):
            // Validation texts of the gateway are exact already; only the reasons the app knows are translated.
            let reason = ServerReason.describe(message)
            return reason.isRecognised ? reason.text : message
        case .insufficientMemory(let message), .commandFailed(let message):
            return ServerReason.describe(message).text
        case .rateLimited(let retryAfter):
            if let retryAfter {
                return Loc.format("Too many failed attempts, retry in %1$lld s", Int(retryAfter.rounded(.up)))
            }
            return Loc.tr("Too many failed attempts, retry later")
        case .server(_, _, let message):
            return ServerReason.describe(message).text
        case .invalidResponse(let detail):
            return Loc.format("The server returned an unreadable response (%1$@)", detail)
        case .transport(let error):
            return error.errorDescription
        case .configuration(let message):
            return message
        }
    }
}

extension TransportError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let detail): Loc.format("Invalid request: %1$@", detail)
        case .connectFailed(let detail): Loc.format("Could not connect: %1$@", detail)
        case .timeout: Loc.tr("The gateway did not answer in time")
        case .connectionClosed: Loc.tr("The connection was closed before the response was complete")
        case .malformedResponse(let error): Loc.format("Malformed HTTP response (%1$@)", "\(error)")
        case .responseTooLarge: Loc.tr("The response is larger than the allowed limit")
        case .io(let detail): Loc.format("Network error: %1$@", detail)
        }
    }
}

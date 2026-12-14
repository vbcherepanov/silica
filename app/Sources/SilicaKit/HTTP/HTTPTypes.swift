import Foundation

public enum HTTPMethod: String, Sendable {
    case get = "GET"
    case post = "POST"
    case put = "PUT"
    case delete = "DELETE"
}

/// Case-insensitive, order-preserving header list.
public struct HTTPHeaders: Sendable, Equatable {
    public struct Field: Sendable, Equatable {
        public let name: String
        public let value: String
    }

    public private(set) var fields: [Field] = []

    public init(_ pairs: [(String, String)] = []) {
        for (name, value) in pairs { add(name, value) }
    }

    public mutating func add(_ name: String, _ value: String) {
        fields.append(Field(name: name, value: value))
    }

    public mutating func set(_ name: String, _ value: String) {
        fields.removeAll { $0.name.caseInsensitiveCompare(name) == .orderedSame }
        add(name, value)
    }

    public func values(for name: String) -> [String] {
        fields.filter { $0.name.caseInsensitiveCompare(name) == .orderedSame }.map(\.value)
    }

    public func value(for name: String) -> String? {
        values(for: name).first
    }
}

public struct HTTPRequest: Sendable, Equatable {
    public var method: HTTPMethod
    /// Origin-form target: absolute path plus optional query, already percent-encoded.
    public var target: String
    public var headers: HTTPHeaders
    public var body: Data?

    public init(method: HTTPMethod, target: String, headers: HTTPHeaders = HTTPHeaders(), body: Data? = nil) {
        self.method = method
        self.target = target
        self.headers = headers
        self.body = body
    }

    /// Wire form of the request (HTTP/1.1, `Connection: close`). Rejects anything that could inject
    /// extra lines into the header block.
    public func serialized(host: String) throws -> Data {
        guard target.hasPrefix("/"), target.utf8.allSatisfy({ $0 > 0x20 && $0 != 0x7f }) else {
            throw TransportError.invalidRequest("bad request target")
        }
        guard Self.isSafeValue(host) else { throw TransportError.invalidRequest("bad host") }
        var text = "\(method.rawValue) \(target) HTTP/1.1\r\nHost: \(host)\r\nConnection: close\r\n"
        for field in headers.fields {
            guard Self.isToken(field.name), Self.isSafeValue(field.value) else {
                throw TransportError.invalidRequest("bad header \(field.name)")
            }
            let lower = field.name.lowercased()
            guard lower != "host", lower != "content-length", lower != "connection", lower != "transfer-encoding" else {
                throw TransportError.invalidRequest("header \(field.name) is set by the client")
            }
            text += "\(field.name): \(field.value)\r\n"
        }
        if let body {
            text += "Content-Length: \(body.count)\r\n"
        } else if method == .post || method == .put {
            text += "Content-Length: 0\r\n"
        }
        text += "\r\n"
        var data = Data(text.utf8)
        if let body { data.append(body) }
        return data
    }

    static func isToken(_ text: String) -> Bool {
        let allowed = Set("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
        return !text.isEmpty && text.allSatisfy { allowed.contains($0) }
    }

    static func isSafeValue(_ text: String) -> Bool {
        text.utf8.allSatisfy { $0 == 0x09 || ($0 >= 0x20 && $0 != 0x7f) }
    }
}

public struct HTTPResponseHead: Sendable, Equatable {
    public let status: Int
    public let reason: String
    public let headers: HTTPHeaders

    public init(status: Int, reason: String, headers: HTTPHeaders) {
        self.status = status
        self.reason = reason
        self.headers = headers
    }

    public var isSuccess: Bool { (200..<300).contains(status) }
}

public struct HTTPResponse: Sendable, Equatable {
    public let head: HTTPResponseHead
    public let body: Data

    public init(head: HTTPResponseHead, body: Data) {
        self.head = head
        self.body = body
    }
}

/// Response whose body is still being delivered (event stream).
public struct HTTPStreamResponse: Sendable {
    public let head: HTTPResponseHead
    public let body: AsyncThrowingStream<Data, any Error>

    public init(head: HTTPResponseHead, body: AsyncThrowingStream<Data, any Error>) {
        self.head = head
        self.body = body
    }
}

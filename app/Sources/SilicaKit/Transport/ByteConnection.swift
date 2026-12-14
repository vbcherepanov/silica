import Foundation

/// A bidirectional byte pipe (Unix socket in production, scripted fake in tests).
public protocol ByteConnection: Sendable {
    func send(_ data: Data) async throws
    /// Next bytes from the peer, or nil at end of stream.
    func receive() async throws -> Data?
    func close()
}

public protocol ConnectionFactory: Sendable {
    func open() async throws -> any ByteConnection
}

/// Request/response channel to the gateway. Implementations: HTTP/1.1 over a Unix socket and
/// HTTPS through URLSession with certificate pinning.
public protocol AdminTransport: Sendable {
    /// Whole response; the body is limited by the transport.
    func send(_ request: HTTPRequest) async throws -> HTTPResponse
    /// Returns once the response head arrived; the body then streams until the peer ends it.
    func openStream(_ request: HTTPRequest) async throws -> HTTPStreamResponse
}

/// Runs `operation` and fails with `TransportError.timeout` when it takes longer than `seconds`.
func withDeadline<T: Sendable>(
    seconds: Double, operation: @escaping @Sendable () async throws -> T
) async throws -> T {
    try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            try await Task.sleep(for: .seconds(seconds))
            throw TransportError.timeout
        }
        defer { group.cancelAll() }
        guard let first = try await group.next() else { throw TransportError.timeout }
        return first
    }
}

import Foundation
import Network
import os

/// Resumes a continuation exactly once, whichever callback wins.
private final class OneShot<Value: Sendable>: Sendable {
    private let continuation = OSAllocatedUnfairLock<CheckedContinuation<Value, any Error>?>(initialState: nil)

    func install(_ next: CheckedContinuation<Value, any Error>) {
        continuation.withLock { $0 = next }
    }

    func resume(with result: Result<Value, any Error>) {
        let pending = continuation.withLock { state -> CheckedContinuation<Value, any Error>? in
            defer { state = nil }
            return state
        }
        pending?.resume(with: result)
    }
}

/// Client end of a stream-oriented Unix domain socket, built on Network.framework.
public final class UnixSocketConnection: ByteConnection {
    /// `sockaddr_un.sun_path` holds 104 bytes on macOS, including the terminator.
    static let maxPathBytes = 103
    private static let readSize = 64 * 1024

    private let connection: NWConnection
    private let state = OSAllocatedUnfairLock(initialState: false)

    private init(connection: NWConnection) {
        self.connection = connection
    }

    public static func open(path: String, timeout: Double) async throws -> UnixSocketConnection {
        guard !path.isEmpty, path.utf8.count <= maxPathBytes else {
            throw TransportError.invalidRequest("socket path is empty or longer than \(maxPathBytes) bytes")
        }
        let connection = NWConnection(to: .unix(path: path), using: .tcp)
        let wrapper = UnixSocketConnection(connection: connection)
        let queue = DispatchQueue(label: "dev.silica.admin.unix-socket")
        let ready = OneShot<Void>()
        connection.stateUpdateHandler = { newState in
            switch newState {
            case .ready:
                ready.resume(with: .success(()))
            case .failed(let error), .waiting(let error):
                ready.resume(with: .failure(TransportError.connectFailed(describe(error))))
            case .cancelled:
                ready.resume(with: .failure(CancellationError()))
            default:
                break
            }
        }
        do {
            try await withDeadline(seconds: timeout) {
                try await withTaskCancellationHandler {
                    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                        ready.install(continuation)
                        connection.start(queue: queue)
                    }
                } onCancel: {
                    connection.cancel()
                }
            }
        } catch {
            connection.cancel()
            throw error
        }
        connection.stateUpdateHandler = nil
        return wrapper
    }

    public func send(_ data: Data) async throws {
        let done = OneShot<Void>()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                done.install(continuation)
                connection.send(
                    content: data, contentContext: .defaultMessage, isComplete: true,
                    completion: .contentProcessed { error in
                        if let error {
                            done.resume(with: .failure(TransportError.io(Self.describe(error))))
                        } else {
                            done.resume(with: .success(()))
                        }
                    })
            }
        } onCancel: {
            close()
        }
    }

    public func receive() async throws -> Data? {
        if state.withLock({ $0 }) { return nil }
        let result = OneShot<Data?>()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data?, any Error>) in
                result.install(continuation)
                connection.receive(minimumIncompleteLength: 1, maximumLength: Self.readSize) {
                    data, _, isComplete, error in
                    if let data, !data.isEmpty {
                        if isComplete { self.state.withLock { $0 = true } }
                        result.resume(with: .success(data))
                    } else if let error {
                        result.resume(with: .failure(TransportError.io(Self.describe(error))))
                    } else if isComplete {
                        self.state.withLock { $0 = true }
                        result.resume(with: .success(nil))
                    } else {
                        result.resume(with: .success(Data()))
                    }
                }
            }
        } onCancel: {
            close()
        }
    }

    public func close() {
        connection.cancel()
    }

    fileprivate static func describe(_ error: NWError) -> String {
        switch error {
        case .posix(let code): String(cString: strerror(code.rawValue))
        default: "\(error)"
        }
    }
}

private func describe(_ error: NWError) -> String { UnixSocketConnection.describe(error) }

public struct UnixSocketConnectionFactory: ConnectionFactory {
    public let path: String
    public let connectTimeout: Double

    public init(path: String, connectTimeout: Double = 3) {
        self.path = path
        self.connectTimeout = connectTimeout
    }

    public func open() async throws -> any ByteConnection {
        try await UnixSocketConnection.open(path: path, timeout: connectTimeout)
    }
}

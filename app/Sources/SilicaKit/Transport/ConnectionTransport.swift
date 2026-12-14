import Foundation

/// HTTP/1.1 client over any `ByteConnection` factory. One connection per request
/// (`Connection: close`), so there is no pooling state to get wrong.
public struct ConnectionTransport: AdminTransport {
    public struct Limits: Sendable {
        public var requestTimeout: Double
        /// Longest silence tolerated on an event stream (the gateway sends a snapshot every second).
        public var streamIdleTimeout: Double
        public var maxBodyBytes: Int

        public init(requestTimeout: Double = 10, streamIdleTimeout: Double = 15, maxBodyBytes: Int = 8 * 1024 * 1024) {
            self.requestTimeout = requestTimeout
            self.streamIdleTimeout = streamIdleTimeout
            self.maxBodyBytes = maxBodyBytes
        }
    }

    private let factory: any ConnectionFactory
    private let hostHeader: String
    private let limits: Limits

    public init(factory: any ConnectionFactory, hostHeader: String = "localhost", limits: Limits = Limits()) {
        self.factory = factory
        self.hostHeader = hostHeader
        self.limits = limits
    }

    public func send(_ request: HTTPRequest) async throws -> HTTPResponse {
        let wire = try request.serialized(host: hostHeader)
        let factory = factory
        let maxBody = limits.maxBodyBytes
        return try await withDeadline(seconds: limits.requestTimeout) {
            let connection = try await factory.open()
            defer { connection.close() }
            try await connection.send(wire)
            var parser = HTTPResponseParser()
            var head: HTTPResponseHead?
            var body = Data()
            func absorb(_ events: [HTTPResponseEvent]) throws {
                for event in events {
                    switch event {
                    case .head(let value): head = value
                    case .body(let chunk):
                        body.append(chunk)
                        if body.count > maxBody { throw TransportError.responseTooLarge }
                    case .end: break
                    }
                }
            }
            while !parser.isComplete {
                guard let chunk = try await connection.receive() else {
                    try absorb(try Self.finish(&parser))
                    break
                }
                try absorb(try Self.feed(&parser, chunk))
            }
            guard let head else { throw TransportError.connectionClosed }
            return HTTPResponse(head: head, body: body)
        }
    }

    public func openStream(_ request: HTTPRequest) async throws -> HTTPStreamResponse {
        let wire = try request.serialized(host: hostHeader)
        let factory = factory
        let idle = limits.streamIdleTimeout
        let connection = try await withDeadline(seconds: limits.requestTimeout) { () -> any ByteConnection in
            try await factory.open()
        }
        do {
            try await withDeadline(seconds: limits.requestTimeout) { try await connection.send(wire) }
        } catch {
            connection.close()
            throw error
        }

        var parser = HTTPResponseParser()
        var head: HTTPResponseHead?
        var leftover: [Data] = []
        var finished = false
        do {
            while head == nil {
                let received = try await withDeadline(seconds: limits.requestTimeout) { try await connection.receive() }
                let events = try received.map { try Self.feed(&parser, $0) } ?? Self.finish(&parser)
                for event in events {
                    switch event {
                    case .head(let value): head = value
                    case .body(let chunk): leftover.append(chunk)
                    case .end: finished = true
                    }
                }
                if received == nil && head == nil { throw TransportError.connectionClosed }
            }
        } catch {
            connection.close()
            throw error
        }
        guard let head else {
            connection.close()
            throw TransportError.connectionClosed
        }

        let (stream, continuation) = AsyncThrowingStream<Data, any Error>.makeStream()
        let pending = leftover
        let alreadyFinished = finished
        let pump = Task { [parser] in
            var parser = parser
            defer { connection.close() }
            do {
                for chunk in pending { continuation.yield(chunk) }
                var complete = alreadyFinished
                while !complete {
                    let received = try await withDeadline(seconds: idle) { try await connection.receive() }
                    let events = try received.map { try Self.feed(&parser, $0) } ?? Self.finish(&parser)
                    for event in events {
                        switch event {
                        case .body(let chunk): continuation.yield(chunk)
                        case .end: complete = true
                        case .head: break
                        }
                    }
                    if received == nil { complete = true }
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in
            pump.cancel()
            connection.close()
        }
        return HTTPStreamResponse(head: head, body: stream)
    }

    private static func feed(_ parser: inout HTTPResponseParser, _ data: Data) throws -> [HTTPResponseEvent] {
        do { return try parser.feed(data) } catch let error as HTTPParseError {
            throw TransportError.malformedResponse(error)
        }
    }

    private static func finish(_ parser: inout HTTPResponseParser) throws -> [HTTPResponseEvent] {
        do { return try parser.finish() } catch let error as HTTPParseError {
            if error == .incompleteHead || error == .truncatedBody { throw TransportError.connectionClosed }
            throw TransportError.malformedResponse(error)
        }
    }
}

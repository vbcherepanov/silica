import Foundation

public enum HTTPParseError: Error, Equatable, Sendable {
    case malformedStatusLine
    case malformedHeader
    case headersTooLarge
    case invalidContentLength
    case conflictingFraming
    case unsupportedTransferEncoding
    case invalidChunkSize
    case malformedChunk
    /// The stream ended before the head was complete.
    case incompleteHead
    /// The stream ended before the declared body was complete.
    case truncatedBody
}

public enum HTTPResponseEvent: Equatable, Sendable {
    case head(HTTPResponseHead)
    case body(Data)
    case end
}

/// Incremental HTTP/1.1 response parser. Feed it bytes as they arrive (any split); it emits the
/// head, body pieces and the end of the message. Supports Content-Length, chunked and
/// close-delimited bodies. It does not copy bodies more than once.
public struct HTTPResponseParser: Sendable {
    private enum State: Equatable {
        case head
        case fixedBody(remaining: Int)
        case chunkSize
        case chunkData(remaining: Int)
        case chunkDataEnd
        case trailers
        case untilClose
        case done
    }

    public static let defaultMaxHeaderBytes = 64 * 1024
    private static let maxChunkLineBytes = 1024
    private static let maxTrailerBytes = 16 * 1024

    private let maxHeaderBytes: Int
    private let expectsBody: Bool
    private var state: State = .head
    private var buffer: [UInt8] = []
    private var position = 0
    private var trailerBytes = 0
    private var sawAnyByte = false

    public init(expectsBody: Bool = true, maxHeaderBytes: Int = HTTPResponseParser.defaultMaxHeaderBytes) {
        self.expectsBody = expectsBody
        self.maxHeaderBytes = maxHeaderBytes
    }

    public var isComplete: Bool { state == .done }

    public mutating func feed(_ data: Data) throws -> [HTTPResponseEvent] {
        guard state != .done else { return [] }
        if !data.isEmpty { sawAnyByte = true }
        buffer.append(contentsOf: data)
        var events: [HTTPResponseEvent] = []
        try advance(into: &events)
        compact()
        return events
    }

    /// The peer closed the connection. Completes a close-delimited body, fails on truncation.
    public mutating func finish() throws -> [HTTPResponseEvent] {
        switch state {
        case .done: return []
        case .untilClose:
            state = .done
            return [.end]
        case .head: throw HTTPParseError.incompleteHead
        default: throw HTTPParseError.truncatedBody
        }
    }

    private var available: Int { buffer.count - position }

    private mutating func compact() {
        if position > 0, position >= 32 * 1024 || position == buffer.count {
            buffer.removeFirst(position)
            position = 0
        }
    }

    private mutating func advance(into events: inout [HTTPResponseEvent]) throws {
        while true {
            switch state {
            case .done:
                return
            case .head:
                guard let head = try parseHead() else { return }
                if (100..<200).contains(head.status) && head.status != 101 { continue }
                events.append(.head(head))
                try chooseFraming(for: head, into: &events)
            case .fixedBody(let remaining):
                guard available > 0 else { return }
                let take = min(remaining, available)
                events.append(.body(Data(buffer[position..<position + take])))
                position += take
                if take == remaining {
                    state = .done
                    events.append(.end)
                } else {
                    state = .fixedBody(remaining: remaining - take)
                }
            case .untilClose:
                guard available > 0 else { return }
                events.append(.body(Data(buffer[position...])))
                position = buffer.count
                return
            case .chunkSize:
                guard let line = try takeLine(limit: Self.maxChunkLineBytes, error: .invalidChunkSize) else { return }
                let size = try Self.parseChunkSize(line)
                state = size == 0 ? .trailers : .chunkData(remaining: size)
            case .chunkData(let remaining):
                guard available > 0 else { return }
                let take = min(remaining, available)
                events.append(.body(Data(buffer[position..<position + take])))
                position += take
                state = take == remaining ? .chunkDataEnd : .chunkData(remaining: remaining - take)
            case .chunkDataEnd:
                guard available >= 2 else { return }
                guard buffer[position] == 0x0D, buffer[position + 1] == 0x0A else {
                    throw HTTPParseError.malformedChunk
                }
                position += 2
                state = .chunkSize
            case .trailers:
                guard let line = try takeLine(limit: Self.maxTrailerBytes, error: .malformedChunk) else { return }
                trailerBytes += line.count
                if trailerBytes > Self.maxTrailerBytes { throw HTTPParseError.headersTooLarge }
                if line.isEmpty {
                    state = .done
                    events.append(.end)
                }
            }
        }
    }

    private mutating func chooseFraming(for head: HTTPResponseHead, into events: inout [HTTPResponseEvent]) throws {
        if !expectsBody || head.status == 204 || head.status == 304 || head.status == 101 {
            state = .done
            events.append(.end)
            return
        }
        let encodings = head.headers.values(for: "Transfer-Encoding")
        let lengths = head.headers.values(for: "Content-Length")
        if !encodings.isEmpty {
            guard lengths.isEmpty else { throw HTTPParseError.conflictingFraming }
            let codings = encodings.flatMap { $0.split(separator: ",") }
                .map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
            guard codings == ["chunked"] else { throw HTTPParseError.unsupportedTransferEncoding }
            state = .chunkSize
            return
        }
        if !lengths.isEmpty {
            let values = lengths.flatMap { $0.split(separator: ",", omittingEmptySubsequences: false) }
                .map { $0.trimmingCharacters(in: .whitespaces) }
            guard let first = values.first, !first.isEmpty, first.utf8.allSatisfy({ $0 >= 0x30 && $0 <= 0x39 }),
                values.allSatisfy({ $0 == first }), let length = Int(first)
            else { throw HTTPParseError.invalidContentLength }
            if length == 0 {
                state = .done
                events.append(.end)
            } else {
                state = .fixedBody(remaining: length)
            }
            return
        }
        state = .untilClose
    }

    private mutating func parseHead() throws -> HTTPResponseHead? {
        guard let end = findHeaderEnd() else {
            if available > maxHeaderBytes { throw HTTPParseError.headersTooLarge }
            return nil
        }
        if end - position > maxHeaderBytes { throw HTTPParseError.headersTooLarge }
        let block = buffer[position..<end]
        position = end + 4
        var lines = block.split(separator: 0x0A, omittingEmptySubsequences: false).map { Array($0) }
        // Every line must end with CR (the split removed the LF).
        for index in lines.indices.dropLast() {
            guard lines[index].last == 0x0D else { throw HTTPParseError.malformedHeader }
            lines[index].removeLast()
        }
        guard let statusLine = lines.first else { throw HTTPParseError.malformedStatusLine }
        let (status, reason) = try Self.parseStatusLine(statusLine)
        var headers = HTTPHeaders()
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: 0x3A), colon > 0 else { throw HTTPParseError.malformedHeader }
            let nameBytes = line[..<colon]
            guard !nameBytes.contains(where: { $0 == 0x20 || $0 == 0x09 }) else { throw HTTPParseError.malformedHeader }
            let name = String(decoding: nameBytes, as: UTF8.self)
            guard HTTPRequest.isToken(name) else { throw HTTPParseError.malformedHeader }
            let value = String(decoding: line[(colon + 1)...], as: UTF8.self)
                .trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
            guard !value.unicodeScalars.contains(where: { $0.value == 0 || ($0.value < 0x20 && $0.value != 0x09) })
            else {
                throw HTTPParseError.malformedHeader
            }
            headers.add(name, value)
        }
        return HTTPResponseHead(status: status, reason: reason, headers: headers)
    }

    /// Index of the CR of the first CRLFCRLF at or after `position`.
    private func findHeaderEnd() -> Int? {
        guard buffer.count - position >= 4 else { return nil }
        var index = position
        let last = buffer.count - 4
        while index <= last {
            if buffer[index] == 0x0D, buffer[index + 1] == 0x0A, buffer[index + 2] == 0x0D, buffer[index + 3] == 0x0A {
                return index
            }
            index += 1
        }
        return nil
    }

    private static func parseStatusLine(_ line: [UInt8]) throws -> (Int, String) {
        let text = String(decoding: line, as: UTF8.self)
        let parts = text.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: false)
        guard parts.count >= 2, parts[0] == "HTTP/1.1" || parts[0] == "HTTP/1.0",
            parts[1].count == 3, parts[1].utf8.allSatisfy({ $0 >= 0x30 && $0 <= 0x39 }),
            let status = Int(parts[1]), status >= 100
        else { throw HTTPParseError.malformedStatusLine }
        return (status, parts.count == 3 ? String(parts[2]) : "")
    }

    /// Takes one CRLF-terminated line (without the terminator), or nil when more bytes are needed.
    private mutating func takeLine(limit: Int, error: HTTPParseError) throws -> [UInt8]? {
        var index = position
        while index < buffer.count {
            if buffer[index] == 0x0A {
                guard index > position, buffer[index - 1] == 0x0D else { throw error }
                let line = Array(buffer[position..<index - 1])
                position = index + 1
                return line
            }
            if index - position > limit { throw error }
            index += 1
        }
        if available > limit { throw error }
        return nil
    }

    private static func parseChunkSize(_ line: [UInt8]) throws -> Int {
        let digits = line.prefix { $0 != 0x3B && $0 != 0x20 && $0 != 0x09 }
        guard !digits.isEmpty, digits.count <= 15 else { throw HTTPParseError.invalidChunkSize }
        var value = 0
        for byte in digits {
            let nibble: Int
            switch byte {
            case 0x30...0x39: nibble = Int(byte) - 0x30
            case 0x41...0x46: nibble = Int(byte) - 0x41 + 10
            case 0x61...0x66: nibble = Int(byte) - 0x61 + 10
            default: throw HTTPParseError.invalidChunkSize
            }
            value = value << 4 | nibble
        }
        return value
    }
}

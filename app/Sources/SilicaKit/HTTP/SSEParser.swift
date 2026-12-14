import Foundation

public struct SSEMessage: Equatable, Sendable {
    public var event: String
    public var data: String
    public var id: String?

    public init(event: String = "message", data: String, id: String? = nil) {
        self.event = event
        self.data = data
        self.id = id
    }
}

public enum SSEError: Error, Equatable, Sendable {
    case lineTooLong
}

/// Server-Sent Events line parser (WHATWG HTML, "Event stream interpretation").
/// Accepts LF, CRLF and CR line ends, split anywhere, including inside multi-byte characters.
public struct SSEParser: Sendable {
    public static let maxLineBytes = 1024 * 1024

    /// Last `retry:` value (milliseconds) the server sent, if any.
    public private(set) var retryMs: Int?
    public private(set) var lastEventID: String?

    private var line: [UInt8] = []
    private var previousWasCR = false
    private var atStart = true
    private var dataLines: [String] = []
    private var eventName = ""
    private var pendingID: String?

    public init() {}

    public mutating func feed(_ data: Data) throws -> [SSEMessage] {
        var messages: [SSEMessage] = []
        for byte in data {
            if previousWasCR {
                previousWasCR = false
                if byte == 0x0A { continue }
            }
            if byte == 0x0D || byte == 0x0A {
                previousWasCR = byte == 0x0D
                if let message = processLine() { messages.append(message) }
                line.removeAll(keepingCapacity: true)
            } else {
                line.append(byte)
                if line.count > Self.maxLineBytes { throw SSEError.lineTooLong }
            }
        }
        return messages
    }

    private mutating func processLine() -> SSEMessage? {
        if atStart {
            atStart = false
            if line.starts(with: [0xEF, 0xBB, 0xBF]) { line.removeFirst(3) }
        }
        if line.isEmpty { return dispatch() }
        if line[0] == 0x3A { return nil }
        let name: String
        var value: String
        if let colon = line.firstIndex(of: 0x3A) {
            name = String(decoding: line[..<colon], as: UTF8.self)
            var rest = line[(colon + 1)...]
            if rest.first == 0x20 { rest = rest.dropFirst() }
            value = String(decoding: rest, as: UTF8.self)
        } else {
            name = String(decoding: line, as: UTF8.self)
            value = ""
        }
        switch name {
        case "event": eventName = value
        case "data": dataLines.append(value)
        case "id": if !value.contains("\0") { pendingID = value }
        case "retry":
            if !value.isEmpty, value.utf8.allSatisfy({ $0 >= 0x30 && $0 <= 0x39 }), let ms = Int(value) { retryMs = ms }
        default: break
        }
        return nil
    }

    private mutating func dispatch() -> SSEMessage? {
        defer {
            dataLines.removeAll()
            eventName = ""
        }
        if let pendingID { lastEventID = pendingID }
        guard !dataLines.isEmpty else { return nil }
        return SSEMessage(
            event: eventName.isEmpty ? "message" : eventName, data: dataLines.joined(separator: "\n"),
            id: lastEventID)
    }
}

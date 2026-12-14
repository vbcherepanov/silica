import Foundation
import Observation

public struct LogLine: Identifiable, Equatable, Sendable {
    public let id: Int
    public let stream: ChildStream
    public let raw: String
    public let level: ServeSettings.LogLevel
    public let time: String?
    public let message: String
    /// `key=value` pairs of a structured line, space separated.
    public let attributes: String

    public var display: String {
        attributes.isEmpty ? message : "\(message)  \(attributes)"
    }
}

extension ServeSettings.LogLevel {
    public var rank: Int {
        switch self {
        case .debug: 0
        case .info: 1
        case .warn: 2
        case .error: 3
        }
    }
}

public enum LogParser {
    /// Parses one slog JSON line; anything else is kept verbatim (stderr counts as a warning).
    public static func parse(_ output: ChildOutput, id: Int) -> LogLine {
        let fallback = output.stream == .stderr ? ServeSettings.LogLevel.warn : .info
        guard output.line.hasPrefix("{"),
            let object = (try? JSONSerialization.jsonObject(with: Data(output.line.utf8))) as? [String: Any]
        else {
            return LogLine(
                id: id, stream: output.stream, raw: output.line, level: fallback, time: nil, message: output.line,
                attributes: "")
        }
        let levelText = (object["level"] as? String)?.lowercased() ?? ""
        let level: ServeSettings.LogLevel =
            levelText.hasPrefix("debug")
            ? .debug
            : levelText.hasPrefix("warn")
                ? .warn
                : levelText.hasPrefix("err")
                    ? .error
                    : levelText.hasPrefix("info") ? .info : fallback
        let reserved: Set<String> = ["time", "level", "msg"]
        let attributes = object.keys.filter { !reserved.contains($0) }.sorted().map { key in
            "\(key)=\(describe(object[key]))"
        }.joined(separator: " ")
        return LogLine(
            id: id, stream: output.stream, raw: output.line, level: level, time: object["time"] as? String,
            message: object["msg"] as? String ?? output.line, attributes: attributes)
    }

    private static func describe(_ value: Any?) -> String {
        switch value {
        case let text as String: text
        case let number as NSNumber: number.stringValue
        case .some(let other): "\(other)"
        case .none: ""
        }
    }
}

@MainActor
@Observable
public final class ServerLog {
    public static let capacity = 5000

    public private(set) var lines: [LogLine] = []
    public var minimumLevel: ServeSettings.LogLevel = .info
    public var searchText = ""
    private var nextID = 0

    public init() {}

    public func append(_ output: ChildOutput) {
        lines.append(LogParser.parse(output, id: nextID))
        nextID += 1
        if lines.count > Self.capacity { lines.removeFirst(lines.count - Self.capacity) }
    }

    public func clear() {
        lines.removeAll()
    }

    public var visible: [LogLine] {
        let needle = searchText.trimmingCharacters(in: .whitespaces).lowercased()
        return lines.filter {
            $0.level.rank >= minimumLevel.rank && (needle.isEmpty || $0.raw.lowercased().contains(needle))
        }
    }

    /// The last error or warning messages (at most 3): what a refusing gateway printed before it exited.
    public var lastProblemLines: [String] {
        lines.filter { $0.level == .error || $0.level == .warn || $0.stream == .stderr }.suffix(3).map(\.message)
    }

    /// True when one of the last `count` lines says `needle` (compared without case).
    public func recentlyMentioned(_ needle: String, last count: Int = 50) -> Bool {
        let lowered = needle.lowercased()
        return lines.suffix(count).contains { $0.raw.lowercased().contains(lowered) }
    }

    public var plainText: String {
        visible.map(\.raw).joined(separator: "\n")
    }
}

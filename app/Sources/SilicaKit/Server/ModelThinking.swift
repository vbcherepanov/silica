import Foundation

/// How much a model thinks before it answers. Becomes the model's default `chat_template_kwargs`; a request
/// can still override it.
public enum ThinkingChoice: String, CaseIterable, Codable, Sendable, Identifiable {
    case modelDefault, off, low, high, maximum

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .modelDefault: Loc.tr("Model default")
        case .off: Loc.tr("Off")
        case .low: Loc.tr("Low")
        case .high: Loc.tr("High")
        case .maximum: Loc.tr("Maximum")
        }
    }

    static let switchKey = "enable_thinking"
    static let effortKey = "reasoning_effort"

    /// The template arguments this choice sets. A template that does not read `reasoning_effort` ignores it.
    var keys: [String: JSONValue] {
        switch self {
        case .modelDefault: [:]
        case .off: [Self.switchKey: .bool(false)]
        case .low: [Self.effortKey: .string("low")]
        case .high: [Self.effortKey: .string("high")]
        case .maximum: [Self.effortKey: .string("xhigh")]
        }
    }

    /// The choice that `kwargs` express; anything else in them is not about thinking and is ignored.
    public static func choice(in kwargs: [String: JSONValue]) -> ThinkingChoice {
        if kwargs[switchKey] == .bool(false) { return .off }
        switch kwargs[effortKey] {
        case .string("low"): return .low
        case .string("high"): return .high
        case .string("xhigh"): return .maximum
        default: return .modelDefault
        }
    }

    /// `kwargs` with the thinking keys replaced by this choice's; every other key stays.
    public func applying(to kwargs: [String: JSONValue]) -> [String: JSONValue] {
        var result = kwargs
        result.removeValue(forKey: Self.switchKey)
        result.removeValue(forKey: Self.effortKey)
        return result.merging(keys) { _, new in new }
    }
}

/// What the app asks the gateway to set for one model, on top of what the model folder says.
public struct ModelOverride: Codable, Equatable, Sendable {
    /// The model folder: the gateway needs it to take the entry for the model it discovered.
    public var path: String
    public var chatTemplateKwargs: [String: JSONValue]

    public init(path: String, chatTemplateKwargs: [String: JSONValue] = [:]) {
        self.path = path
        self.chatTemplateKwargs = chatTemplateKwargs
    }

    enum CodingKeys: String, CodingKey {
        case path
        case chatTemplateKwargs = "chat_template_kwargs"
    }
}

extension ServeSettings {
    public func thinking(for modelID: String) -> ThinkingChoice {
        ThinkingChoice.choice(in: modelOverrides[modelID]?.chatTemplateKwargs ?? [:])
    }

    /// Keeps the model's other template arguments; an entry with nothing left is removed.
    public mutating func setThinking(_ choice: ThinkingChoice, for modelID: String, path: String) {
        let kept = modelOverrides[modelID]?.chatTemplateKwargs ?? [:]
        let updated = choice.applying(to: kept)
        if updated.isEmpty {
            modelOverrides.removeValue(forKey: modelID)
        } else {
            modelOverrides[modelID] = ModelOverride(path: path, chatTemplateKwargs: updated)
        }
    }
}

/// The gateway config file that carries the per-model overrides; `silica serve` reads it with `-config`.
public enum ModelsConfigFile {
    private struct Document: Encodable {
        struct Entry: Encodable {
            var id: String
            var path: String
            var chatTemplateKwargs: [String: JSONValue]

            enum CodingKeys: String, CodingKey {
                case id, path
                case chatTemplateKwargs = "chat_template_kwargs"
            }
        }
        var models: [Entry]
    }

    /// JSON (valid YAML) for the gateway, or nil when no model has an override. Entries whose folder is gone
    /// are left out: the gateway refuses to start on a model path that does not exist.
    public static func content(
        for settings: ServeSettings,
        folderExists: (String) -> Bool = { path in
            var isDirectory: ObjCBool = false
            return FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory) && isDirectory.boolValue
        }
    ) throws -> Data? {
        let entries = settings.modelOverrides
            .filter { !$0.value.chatTemplateKwargs.isEmpty && folderExists($0.value.path) }
            .sorted { $0.key < $1.key }
            .map { Document.Entry(id: $0.key, path: $0.value.path, chatTemplateKwargs: $0.value.chatTemplateKwargs) }
        guard !entries.isEmpty else { return nil }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        return try encoder.encode(Document(models: entries))
    }

    /// Writes the file for `settings` and returns its path, or removes a stale file and returns nil.
    public static func sync(settings: ServeSettings, at url: URL) throws -> String? {
        let fileManager = FileManager.default
        guard let data = try content(for: settings) else {
            if fileManager.fileExists(atPath: url.path) { try fileManager.removeItem(at: url) }
            return nil
        }
        try fileManager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        return url.path
    }
}

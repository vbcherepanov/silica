import Foundation

/// Editable copy of a rule, before it is sent to the gateway.
public struct RuleDraft: Equatable, Sendable {
    public static let maxNameLength = 80
    public static let maxUse = 16
    public static let maxRegexBytes = 512
    public static let maxLabelLength = 64
    public static let weekdays = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

    /// Id of the rule being replaced; nil for a new rule.
    public var editingID: String?
    public var name: String
    public var enabled: Bool
    public var when: RuleConditions
    public var use: [String]
    public var ifNotLoaded: IfNotLoaded

    public init(
        editingID: String? = nil, name: String = "", enabled: Bool = true, when: RuleConditions = RuleConditions(),
        use: [String] = [], ifNotLoaded: IfNotLoaded = .load
    ) {
        self.editingID = editingID
        self.name = name
        self.enabled = enabled
        self.when = when
        self.use = use
        self.ifNotLoaded = ifNotLoaded
    }

    public init(editing rule: RoutingRule) {
        self.init(
            editingID: rule.id, name: rule.name, enabled: rule.enabled, when: rule.when, use: rule.use,
            ifNotLoaded: rule.ifNotLoaded)
    }

    /// A read-only (config) rule becomes a new editable one.
    public init(duplicating rule: RoutingRule) {
        self.init(
            editingID: nil, name: Loc.format("%1$@ (copy)", rule.name), enabled: rule.enabled, when: rule.when,
            use: rule.use,
            ifNotLoaded: rule.ifNotLoaded)
    }

    public var body: RuleBody {
        RuleBody(
            name: name.trimmingCharacters(in: .whitespaces), enabled: enabled, when: when, use: use,
            ifNotLoaded: ifNotLoaded)
    }
}

public enum RuleValidator {
    /// Client-side checks that mirror the gateway's. The gateway has the final say (RE2 differs from ICU).
    public static func validate(_ draft: RuleDraft) -> [FieldError] {
        var errors: [FieldError] = []
        func fail(_ path: String, _ message: String) { errors.append(FieldError(path: path, message: message)) }

        let name = draft.name.trimmingCharacters(in: .whitespaces)
        if name.isEmpty { fail("name", Loc.tr("A name is required.")) }
        if name.count > RuleDraft.maxNameLength {
            fail("name", Loc.format("Longest allowed name: %1$lld characters.", RuleDraft.maxNameLength))
        }

        if draft.use.isEmpty { fail("use", Loc.tr("Pick at least one model.")) }
        if draft.use.count > RuleDraft.maxUse {
            fail("use", Loc.format("Most models allowed: %1$lld.", RuleDraft.maxUse))
        }
        for (index, id) in draft.use.enumerated() where id.trimmingCharacters(in: .whitespaces).isEmpty {
            fail("use[\(index)]", Loc.tr("Model id is empty."))
        }

        let when = draft.when
        checkList(when.requestedModel, "when.requested_model", &errors)
        checkList(when.loadedModel, "when.loaded_model", &errors)
        if let labels = when.client {
            if labels.isEmpty { fail("when.client", Loc.tr("Add a label or remove the condition.")) }
            for (index, label) in labels.enumerated() where label.isEmpty || label.count > RuleDraft.maxLabelLength {
                fail(
                    "when.client[\(index)]",
                    Loc.format("A label is 1 to %1$lld characters long.", RuleDraft.maxLabelLength))
            }
        }
        if let route = when.route, route != "chat", route != "completion" {
            fail("when.route", Loc.tr("Route must be chat or completion."))
        }
        checkRange(when.promptChars, "when.prompt_chars", &errors)
        checkRange(when.promptTokens, "when.prompt_tokens", &errors)
        checkRange(when.maxTokens, "when.max_tokens", &errors)
        checkRange(when.activeRequests, "when.active_requests", &errors)
        checkRange(when.availableMemoryBytes, "when.available_memory_bytes", &errors)
        if let pattern = when.textMatches { errors += checkRegex(pattern) }
        if let time = when.time { errors += checkTime(time) }
        return errors
    }

    /// Syntax check of a pattern with ICU as a stand-in for the server's RE2.
    public static func checkRegex(_ pattern: String) -> [FieldError] {
        let path = "when.text_matches"
        if pattern.isEmpty { return [FieldError(path: path, message: Loc.tr("The pattern is empty."))] }
        if pattern.utf8.count > RuleDraft.maxRegexBytes {
            return [
                FieldError(
                    path: path, message: Loc.format("Longest allowed pattern: %1$lld bytes.", RuleDraft.maxRegexBytes))
            ]
        }
        do {
            _ = try NSRegularExpression(pattern: pattern)
            return []
        } catch {
            return [FieldError(path: path, message: Loc.tr("Not a valid pattern."))]
        }
    }

    private static func checkList(_ list: [String]?, _ path: String, _ errors: inout [FieldError]) {
        guard let list else { return }
        if list.isEmpty {
            errors.append(FieldError(path: path, message: Loc.tr("Add a value or remove the condition.")))
        }
        for (index, value) in list.enumerated() where value.trimmingCharacters(in: .whitespaces).isEmpty {
            errors.append(FieldError(path: "\(path)[\(index)]", message: Loc.tr("Empty value.")))
        }
    }

    private static func checkRange(_ range: NumericRange<Int>?, _ path: String, _ errors: inout [FieldError]) {
        guard let range else { return }
        if range.min == nil && range.max == nil {
            errors.append(FieldError(path: path, message: Loc.tr("Set a minimum, a maximum or both.")))
        }
        if let min = range.min, min < 0 {
            errors.append(FieldError(path: "\(path).min", message: Loc.tr("Must not be negative.")))
        }
        if let max = range.max, max < 0 {
            errors.append(FieldError(path: "\(path).max", message: Loc.tr("Must not be negative.")))
        }
        if let min = range.min, let max = range.max, min > max {
            errors.append(
                FieldError(path: "\(path).max", message: Loc.tr("The maximum must not be below the minimum.")))
        }
    }

    private static func checkTime(_ time: TimeWindow) -> [FieldError] {
        var errors: [FieldError] = []
        let path = "when.time"
        if let days = time.weekdays {
            if days.isEmpty {
                errors.append(FieldError(path: "\(path).weekdays", message: Loc.tr("Pick at least one day.")))
            }
            if Set(days).count != days.count || !days.allSatisfy(RuleDraft.weekdays.contains) {
                errors.append(FieldError(path: "\(path).weekdays", message: Loc.tr("Days are mon..sun, each once.")))
            }
        }
        if (time.from == nil) != (time.to == nil) {
            errors.append(FieldError(path: "\(path).from", message: Loc.tr("Set both from and to, or neither.")))
        }
        for (key, value) in [("from", time.from), ("to", time.to)] {
            if let value, !isClock(value) {
                errors.append(FieldError(path: "\(path).\(key)", message: Loc.tr("Use HH:MM.")))
            }
        }
        if let zone = time.timezone, TimeZone(identifier: zone) == nil {
            errors.append(FieldError(path: "\(path).timezone", message: Loc.tr("Unknown time zone.")))
        }
        if time.weekdays == nil && time.from == nil && time.to == nil {
            errors.append(FieldError(path: path, message: Loc.tr("Set weekdays or a time window.")))
        }
        return errors
    }

    static func isClock(_ text: String) -> Bool {
        let parts = text.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 2, parts[0].count == 2, parts[1].count == 2, let hour = Int(parts[0]),
            let minute = Int(parts[1])
        else { return false }
        return (0..<24).contains(hour) && (0..<60).contains(minute)
    }
}

public enum RuleOrder {
    /// The id list after dragging `source` rows to `destination` (same semantics as SwiftUI's `onMove`).
    public static func move(_ ids: [String], from source: IndexSet, to destination: Int) -> [String] {
        let moving = source.filter { ids.indices.contains($0) }.map { ids[$0] }
        var rest = ids
        for index in source.sorted(by: >) where rest.indices.contains(index) { rest.remove(at: index) }
        let removedBefore = source.filter { $0 < destination }.count
        let target = max(0, min(destination - removedBefore, rest.count))
        rest.insert(contentsOf: moving, at: target)
        return rest
    }
}

public enum RuleSummary {
    /// One plain-language sentence for a rule, e.g. "When the request has tools and the prompt is at least
    /// 20,000 characters → qwen3-8b, loading it if needed." Every clause is a whole localized phrase, so the
    /// sentence is grammatical in each language (no English fragments glued together).
    public static func text(for rule: RuleBody) -> String {
        let clauses = conditionClauses(rule.when)
        let head =
            clauses.isEmpty
            ? Loc.tr("For every request") : Loc.format("When %1$@", clauses.joined(separator: Loc.tr(" and ")))
        let models = rule.use.isEmpty ? Loc.tr("(no model chosen)") : rule.use.joined(separator: Loc.tr(", then "))
        let tail: String
        switch rule.ifNotLoaded {
        case .load: tail = Loc.tr("loading it if needed")
        case .preferLoaded: tail = Loc.tr("preferring a model that is already loaded")
        case .loadedOnly: tail = Loc.tr("only if it is already loaded")
        }
        return Loc.format("%1$@ → %2$@, %3$@.", head, models, tail)
    }

    public static func conditionClauses(_ when: RuleConditions) -> [String] {
        var out: [String] = []
        if let names = when.requestedModel, !names.isEmpty {
            out.append(Loc.format("the requested model is %1$@", list(names)))
        }
        if let route = when.route { out.append(Loc.format("the endpoint is %1$@", route)) }
        if let labels = when.client, !labels.isEmpty { out.append(Loc.format("the client is %1$@", list(labels))) }
        if let range = when.promptChars { out.append(promptCharsText(range)) }
        if let range = when.promptTokens { out.append(promptTokensText(range)) }
        if let range = when.maxTokens { out.append(maxTokensText(range)) }
        if let value = when.hasTools {
            out.append(value ? Loc.tr("the request has tools") : Loc.tr("the request has no tools"))
        }
        if let value = when.hasImages {
            out.append(value ? Loc.tr("the request has images") : Loc.tr("the request has no images"))
        }
        if let value = when.jsonOutput {
            out.append(value ? Loc.tr("JSON output is requested") : Loc.tr("JSON output is not requested"))
        }
        if let value = when.stream {
            out.append(value ? Loc.tr("the request streams") : Loc.tr("the request does not stream"))
        }
        if let pattern = when.textMatches { out.append(Loc.format("the last message matches /%1$@/", pattern)) }
        if let time = when.time { out.append(timeText(time)) }
        if let range = when.activeRequests { out.append(activeRequestsText(range)) }
        if let range = when.availableMemoryBytes { out.append(availableMemoryText(range)) }
        if let ids = when.loadedModel, !ids.isEmpty { out.append(Loc.format("%1$@ is loaded", list(ids))) }
        return out
    }

    private static func list(_ values: [String]) -> String {
        values.count <= 1
            ? (values.first ?? "") : values.dropLast().joined(separator: ", ") + Loc.tr(" or ") + (values.last ?? "")
    }

    /// Number with the thousands separator of the language, as it reads in a sentence.
    private static func n(_ value: Int) -> String { Fmt.int(value) }

    private static func promptCharsText(_ range: NumericRange<Int>) -> String {
        switch (range.min, range.max) {
        case (let min?, let max?):
            return Loc.format(
                "the prompt is between %1$@ and %2$@ %3$@", n(min), n(max), Units.characters(max))
        case (let min?, nil): return Loc.format("the prompt is at least %1$@ %2$@", n(min), Units.characters(min))
        case (nil, let max?): return Loc.format("the prompt is at most %1$@ %2$@", n(max), Units.characters(max))
        case (nil, nil): return Loc.tr("the prompt length is unrestricted")
        }
    }

    private static func promptTokensText(_ range: NumericRange<Int>) -> String {
        switch (range.min, range.max) {
        case (let min?, let max?):
            return Loc.format(
                "the prompt is between %1$@ and %2$@ %3$@ long", n(min), n(max), Units.tokens(max))
        case (let min?, nil):
            return Loc.format("the prompt is at least %1$@ %2$@ long", n(min), Units.tokens(min))
        case (nil, let max?):
            return Loc.format("the prompt is at most %1$@ %2$@ long", n(max), Units.tokens(max))
        case (nil, nil): return Loc.tr("the prompt size in tokens is unrestricted")
        }
    }

    private static func maxTokensText(_ range: NumericRange<Int>) -> String {
        switch (range.min, range.max) {
        case (let min?, let max?): return Loc.format("max_tokens is between %1$@ and %2$@", n(min), n(max))
        case (let min?, nil): return Loc.format("max_tokens is at least %1$@", n(min))
        case (nil, let max?): return Loc.format("max_tokens is at most %1$@", n(max))
        case (nil, nil): return Loc.tr("max_tokens is unrestricted")
        }
    }

    private static func activeRequestsText(_ range: NumericRange<Int>) -> String {
        switch (range.min, range.max) {
        case (let min?, let max?):
            return Loc.format("the number of requests in flight is between %1$@ and %2$@", n(min), n(max))
        case (let min?, nil): return Loc.format("the number of requests in flight is at least %1$@", n(min))
        case (nil, let max?): return Loc.format("the number of requests in flight is at most %1$@", n(max))
        case (nil, nil): return Loc.tr("the number of requests in flight is unrestricted")
        }
    }

    private static func availableMemoryText(_ range: NumericRange<Int>) -> String {
        switch (range.min, range.max) {
        case (let min?, let max?):
            return Loc.format("available memory is between %1$@ and %2$@", Fmt.bytes(min), Fmt.bytes(max))
        case (let min?, nil): return Loc.format("available memory is at least %1$@", Fmt.bytes(min))
        case (nil, let max?): return Loc.format("available memory is at most %1$@", Fmt.bytes(max))
        case (nil, nil): return Loc.tr("available memory is unrestricted")
        }
    }

    private static func timeText(_ time: TimeWindow) -> String {
        var parts: [String] = []
        if let days = time.weekdays, !days.isEmpty {
            parts.append(Loc.format("on %1$@", days.map(weekday).joined(separator: ", ")))
        }
        if let from = time.from, let to = time.to { parts.append(Loc.format("from %1$@ to %2$@", from, to)) }
        if let zone = time.timezone { parts.append("(\(zone))") }
        return parts.isEmpty
            ? Loc.tr("the time is unrestricted") : Loc.format("the time is %1$@", parts.joined(separator: " "))
    }

    /// Weekday as it reads in a sentence; unknown codes are shown as they are.
    static func weekday(_ code: String) -> String {
        switch code {
        case "mon": Loc.tr("mon")
        case "tue": Loc.tr("tue")
        case "wed": Loc.tr("wed")
        case "thu": Loc.tr("thu")
        case "fri": Loc.tr("fri")
        case "sat": Loc.tr("sat")
        case "sun": Loc.tr("sun")
        default: code
        }
    }
}

/// Nouns that follow a number in a sentence. The plural variations of the string catalog pick the form, so the
/// Russian text agrees with the number (1 символа, 5 символов).
public enum Units {
    public static func characters(_ count: Int) -> String { Loc.noun("%lld characters", count) }
    public static func tokens(_ count: Int) -> String { Loc.noun("%lld tokens", count) }
}

/// Starter drafts. They only pre-fill the editor; nothing is created until the user saves.
public struct RuleTemplate: Identifiable, Sendable {
    public let id: String
    public let title: String
    public let detail: String
    let build: @Sendable (_ big: String?, _ small: String?) -> RuleDraft

    public func draft(big: String?, small: String?) -> RuleDraft { build(big, small) }

    public static let all: [RuleTemplate] = [
        RuleTemplate(
            id: "long-prompts", title: Loc.tr("Long prompts to the big model"),
            detail: Loc.tr("Prompts of 20,000 characters or more go to the largest model.")
        ) { big, _ in
            var when = RuleConditions()
            when.promptChars = NumericRange(min: 20_000)
            return RuleDraft(name: Loc.tr("Long prompts to the big model"), when: when, use: big.map { [$0] } ?? [])
        },
        RuleTemplate(
            id: "busy", title: Loc.tr("Many simultaneous requests to a small model"),
            detail: Loc.tr("With 4 or more requests in flight, prefer a loaded small model.")
        ) { _, small in
            var when = RuleConditions()
            when.activeRequests = NumericRange(min: 4)
            return RuleDraft(
                name: Loc.tr("Busy: use the small fast model"), when: when, use: small.map { [$0] } ?? [],
                ifNotLoaded: .preferLoaded)
        },
        RuleTemplate(
            id: "night", title: Loc.tr("Night hours to the big model"),
            detail: Loc.tr("Between 22:00 and 06:00 use the largest model.")
        ) { big, _ in
            var when = RuleConditions()
            when.time = TimeWindow(from: "22:00", to: "06:00", timezone: TimeZone.current.identifier)
            return RuleDraft(name: Loc.tr("Night: big model"), when: when, use: big.map { [$0] } ?? [])
        },
        RuleTemplate(
            id: "tools", title: Loc.tr("Requests with tools"),
            detail: Loc.tr("Requests that carry tools go to the model you pick.")
        ) { big, _ in
            var when = RuleConditions()
            when.hasTools = true
            return RuleDraft(name: Loc.tr("Tool requests"), when: when, use: big.map { [$0] } ?? [])
        },
    ]
}

/// The conditions the editor offers in its "Add condition" menu.
public enum RuleConditionKind: String, CaseIterable, Identifiable, Sendable {
    case requestedModel, route, client, promptChars, promptTokens, maxTokens, hasTools, hasImages, jsonOutput
    case stream, textMatches, time, activeRequests, availableMemory, loadedModel

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .requestedModel: Loc.tr("Requested model")
        case .route: Loc.tr("Endpoint")
        case .client: Loc.tr("Client label")
        case .promptChars: Loc.tr("Prompt length (characters)")
        case .promptTokens: Loc.tr("Prompt length (tokens)")
        case .maxTokens: Loc.tr("Max tokens")
        case .hasTools: Loc.tr("Has tools")
        case .hasImages: Loc.tr("Has images")
        case .jsonOutput: Loc.tr("JSON output")
        case .stream: Loc.tr("Streaming")
        case .textMatches: Loc.tr("Last message matches")
        case .time: Loc.tr("Time window")
        case .activeRequests: Loc.tr("Requests in flight")
        case .availableMemory: Loc.tr("Available memory")
        case .loadedModel: Loc.tr("A model is loaded")
        }
    }

    /// Path of the condition in the gateway's error messages.
    public var path: String {
        switch self {
        case .requestedModel: "when.requested_model"
        case .route: "when.route"
        case .client: "when.client"
        case .promptChars: "when.prompt_chars"
        case .promptTokens: "when.prompt_tokens"
        case .maxTokens: "when.max_tokens"
        case .hasTools: "when.has_tools"
        case .hasImages: "when.has_images"
        case .jsonOutput: "when.json_output"
        case .stream: "when.stream"
        case .textMatches: "when.text_matches"
        case .time: "when.time"
        case .activeRequests: "when.active_requests"
        case .availableMemory: "when.available_memory_bytes"
        case .loadedModel: "when.loaded_model"
        }
    }

    public func isSet(in when: RuleConditions) -> Bool {
        switch self {
        case .requestedModel: when.requestedModel != nil
        case .route: when.route != nil
        case .client: when.client != nil
        case .promptChars: when.promptChars != nil
        case .promptTokens: when.promptTokens != nil
        case .maxTokens: when.maxTokens != nil
        case .hasTools: when.hasTools != nil
        case .hasImages: when.hasImages != nil
        case .jsonOutput: when.jsonOutput != nil
        case .stream: when.stream != nil
        case .textMatches: when.textMatches != nil
        case .time: when.time != nil
        case .activeRequests: when.activeRequests != nil
        case .availableMemory: when.availableMemoryBytes != nil
        case .loadedModel: when.loadedModel != nil
        }
    }

    /// Adds the condition with a sensible starting value.
    public func add(to when: inout RuleConditions) {
        switch self {
        case .requestedModel: when.requestedModel = ["auto"]
        case .route: when.route = "chat"
        case .client: when.client = [""]
        case .promptChars: when.promptChars = NumericRange(min: 20_000)
        case .promptTokens: when.promptTokens = NumericRange(min: 5_000)
        case .maxTokens: when.maxTokens = NumericRange(max: 256)
        case .hasTools: when.hasTools = true
        case .hasImages: when.hasImages = true
        case .jsonOutput: when.jsonOutput = true
        case .stream: when.stream = true
        case .textMatches: when.textMatches = "(?i)"
        case .time: when.time = TimeWindow(from: "22:00", to: "06:00", timezone: TimeZone.current.identifier)
        case .activeRequests: when.activeRequests = NumericRange(min: 4)
        case .availableMemory: when.availableMemoryBytes = NumericRange(min: 8 * 1024 * 1024 * 1024)
        case .loadedModel: when.loadedModel = []
        }
    }

    public func remove(from when: inout RuleConditions) {
        switch self {
        case .requestedModel: when.requestedModel = nil
        case .route: when.route = nil
        case .client: when.client = nil
        case .promptChars: when.promptChars = nil
        case .promptTokens: when.promptTokens = nil
        case .maxTokens: when.maxTokens = nil
        case .hasTools: when.hasTools = nil
        case .hasImages: when.hasImages = nil
        case .jsonOutput: when.jsonOutput = nil
        case .stream: when.stream = nil
        case .textMatches: when.textMatches = nil
        case .time: when.time = nil
        case .activeRequests: when.activeRequests = nil
        case .availableMemory: when.availableMemoryBytes = nil
        case .loadedModel: when.loadedModel = nil
        }
    }
}

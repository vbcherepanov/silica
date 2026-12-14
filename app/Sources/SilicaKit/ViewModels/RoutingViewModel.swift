import Foundation
import Observation

public struct RuleEditorState: Equatable, Sendable {
    public var draft: RuleDraft
    /// Messages by field path: from the local checks and from the gateway's `invalid_rule` answer.
    public var fieldErrors: [String: String] = [:]
    public var generalError: String?
    public var saving = false
}

public struct RoutingTestInput: Equatable, Sendable {
    public var prompt = "Hello"
    public var route = "chat"
    public var model = "auto"
    public var client = ""
    public var maxTokens: Int?
    public var hasTools = false
    public var hasImages = false
    public var stream = false
    public var overrides = RoutingTestRequest.Overrides()

    static let samplePicture =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

    public init() {}

    public func request() -> RoutingTestRequest {
        var body: [String: JSONValue] = ["model": .string(model.isEmpty ? "auto" : model)]
        if route == "completion" {
            body["prompt"] = .string(prompt)
        } else {
            if hasImages {
                // A one-pixel picture: the dry run only looks at whether a picture is there.
                body["messages"] = .array([
                    .object([
                        "role": .string("user"),
                        "content": .array([
                            .object(["type": .string("text"), "text": .string(prompt)]),
                            .object([
                                "type": .string("image_url"),
                                "image_url": .object(["url": .string(Self.samplePicture)]),
                            ]),
                        ]),
                    ])
                ])
            } else {
                body["messages"] = .array([.object(["role": .string("user"), "content": .string(prompt)])])
            }
            if hasTools {
                body["tools"] = .array([
                    .object([
                        "type": .string("function"),
                        "function": .object([
                            "name": .string("sample_tool"), "parameters": .object(["type": .string("object")]),
                        ]),
                    ])
                ])
            }
        }
        if let maxTokens { body["max_tokens"] = .number(Double(maxTokens)) }
        if stream { body["stream"] = .bool(true) }
        return RoutingTestRequest(
            route: route, client: client.isEmpty ? nil : client, request: .object(body),
            overrides: overrides.isEmpty ? nil : overrides)
    }
}

/// The kind of model a request needs: a request with pictures needs a vision model.
public enum RequiredKind: Equatable, Sendable {
    case chatOrVision, vision

    public func accepts(_ kind: ModelKind) -> Bool {
        switch self {
        case .chatOrVision: kind.servesChat
        case .vision: kind == .vision || kind == .unknown
        }
    }

    public var title: String {
        switch self {
        case .chatOrVision: Loc.tr("a chat or vision model")
        case .vision: Loc.tr("a vision model")
        }
    }
}

@MainActor
@Observable
public final class RoutingViewModel {
    public static let refreshSeconds = 2.0

    public private(set) var enabled = false
    public private(set) var minDwellMs = 0
    public private(set) var rules: [RoutingRule] = []
    public private(set) var loaded = false
    public private(set) var error: String?
    public private(set) var busy = false
    public var editor: RuleEditorState?
    public var pendingDelete: RoutingRule?

    public var testInput = RoutingTestInput()
    public private(set) var testResult: RoutingTestResult?
    public private(set) var testError: String?
    public private(set) var testing = false

    private let client: any AdminClient
    private let models: ModelsViewModel
    private let sleep: EventStreamRunner.Sleep
    private var loop: Task<Void, Never>?

    public init(
        client: any AdminClient, models: ModelsViewModel,
        clientLabels: @escaping @MainActor () -> [String] = { [] },
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) }
    ) {
        self.client = client
        self.clientLabels = clientLabels
        self.models = models
        self.sleep = sleep
    }

    /// Model ids for pickers, plus `auto`, the name that always reaches the rules.
    /// Token labels offered by the `client` condition (the gateway matches a request's token label).
    public var clientChoices: [String] { clientLabels() }
    private let clientLabels: @MainActor () -> [String]

    /// Models a rule can use: chat and vision ones the server can run. Embedding, speech and the other kinds are
    /// never chosen by rules, which only route chat and completion requests.
    public var modelChoices: [String] { modelChoices(requiring: .chatOrVision) }

    public func modelChoices(requiring need: RequiredKind) -> [String] {
        models.models.filter { need.accepts($0.kind) && $0.state != .unavailable }.map(\.id).sorted()
    }

    /// A warning when `id` (a model id or alias) is of a kind the request cannot use; nil when it fits or is unknown.
    public func kindNote(for id: String, requiring need: RequiredKind) -> String? {
        guard !id.isEmpty, let model = models.models.first(where: { $0.id == id || $0.aliases.contains(id) }) else {
            return nil
        }
        if model.state == .unavailable {
            return Loc.format("%1$@ is unavailable on this server.", model.id)
        }
        guard !need.accepts(model.kind) else { return nil }
        return Loc.format("%1$@ is of kind %2$@; this request needs %3$@.", model.id, model.kind.title, need.title)
    }

    /// What kind of model the request of a dry run needed.
    public func requiredKind(of result: RoutingTestResult) -> RequiredKind {
        if case .bool(true)? = result.facts["has_images"] { return .vision }
        return .chatOrVision
    }

    public func template(_ template: RuleTemplate) -> RuleDraft {
        let sorted = models.models.sorted { $0.footprintBytes > $1.footprintBytes }
        return template.draft(big: sorted.first?.id, small: sorted.last?.id)
    }

    // MARK: - Loading

    public func refresh() async {
        do {
            let state = try await client.routing()
            enabled = state.enabled
            minDwellMs = state.minDwellMs
            if !busy { rules = state.rules }
            loaded = true
            error = nil
        } catch is CancellationError {
            return
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    public func start() {
        guard loop == nil else { return }
        loop = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refresh()
                let sleep = self.sleep
                do { try await sleep(Self.refreshSeconds) } catch { return }
            }
        }
    }

    public func stop() {
        loop?.cancel()
        loop = nil
    }

    // MARK: - Switches and order

    public func setEnabled(_ value: Bool) async {
        await mutate {
            self.enabled = try await self.client.setRoutingEnabled(value)
        }
    }

    public func setRuleEnabled(_ rule: RoutingRule, _ value: Bool) async {
        guard rule.isEditable else { return }
        var body = RuleBody(rule)
        body.enabled = value
        await mutate {
            let updated = try await self.client.replaceRule(id: rule.id, body)
            self.replace(updated)
        }
    }

    /// Drag-and-drop reorder: optimistic, rolled back when the gateway refuses.
    public func move(from source: IndexSet, to destination: Int) async {
        let before = rules
        let ids = RuleOrder.move(rules.map(\.id), from: source, to: destination)
        guard ids != rules.map(\.id) else { return }
        let byID = Dictionary(uniqueKeysWithValues: rules.map { ($0.id, $0) })
        rules = ids.compactMap { byID[$0] }
        busy = true
        defer { busy = false }
        do {
            rules = try await client.setRuleOrder(ids)
            error = nil
        } catch {
            rules = before
            self.error = ModelsViewModel.message(of: error)
        }
    }

    private func replace(_ rule: RoutingRule) {
        if let index = rules.firstIndex(where: { $0.id == rule.id }) { rules[index] = rule }
    }

    private func mutate(_ work: () async throws -> Void) async {
        guard !busy else { return }
        busy = true
        defer { busy = false }
        do {
            try await work()
            error = nil
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    // MARK: - Delete (always confirmed)

    public func requestDelete(_ rule: RoutingRule) {
        guard rule.isEditable else { return }
        pendingDelete = rule
    }

    public func cancelDelete() {
        pendingDelete = nil
    }

    public func confirmDelete() async {
        guard let rule = pendingDelete else { return }
        await delete(rule)
    }

    /// Takes the rule explicitly: SwiftUI clears the pending state when the dialog closes, which can happen
    /// before the button's own action runs.
    public func delete(_ rule: RoutingRule) async {
        pendingDelete = nil
        await mutate {
            try await self.client.deleteRule(id: rule.id)
            self.rules.removeAll { $0.id == rule.id }
        }
    }

    // MARK: - Editor

    public func beginNew(from template: RuleTemplate? = nil) {
        editor = RuleEditorState(draft: template.map(self.template) ?? RuleDraft())
    }

    public func beginEdit(_ rule: RoutingRule) {
        guard rule.isEditable else { return }
        editor = RuleEditorState(draft: RuleDraft(editing: rule))
    }

    public func beginDuplicate(_ rule: RoutingRule) {
        editor = RuleEditorState(draft: RuleDraft(duplicating: rule))
    }

    public func cancelEditor() {
        editor = nil
    }

    /// Re-validates the draft as the user types (regex, ranges, ...) without touching the server.
    public func revalidate() {
        guard var state = editor else { return }
        state.fieldErrors = Self.index(RuleValidator.validate(state.draft))
        editor = state
    }

    public func save() async {
        guard var state = editor, !state.saving else { return }
        let local = RuleValidator.validate(state.draft)
        state.fieldErrors = Self.index(local)
        state.generalError = nil
        guard local.isEmpty else {
            editor = state
            return
        }
        state.saving = true
        editor = state
        do {
            let body = state.draft.body
            if let id = state.draft.editingID {
                replace(try await client.replaceRule(id: id, body))
            } else {
                rules.append(try await client.createRule(body))
            }
            editor = nil
            await refresh()
        } catch let AdminError.invalidRule(message, fields) {
            var failed = state
            failed.saving = false
            failed.fieldErrors = Self.index(fields)
            failed.generalError = fields.isEmpty ? message : nil
            editor = failed
        } catch {
            var failed = state
            failed.saving = false
            failed.generalError = ModelsViewModel.message(of: error)
            editor = failed
        }
    }

    private static func index(_ errors: [FieldError]) -> [String: String] {
        var out: [String: String] = [:]
        for error in errors where out[error.path] == nil { out[error.path] = error.message }
        return out
    }

    // MARK: - Dry run

    public func runTest() async {
        guard !testing else { return }
        testing = true
        testError = nil
        defer { testing = false }
        do {
            testResult = try await client.testRouting(testInput.request())
        } catch {
            testResult = nil
            testError = ModelsViewModel.message(of: error)
        }
    }
}

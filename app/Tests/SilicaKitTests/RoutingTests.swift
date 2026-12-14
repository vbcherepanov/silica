import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

enum RoutingFixtures {
    static let rule = """
        {"id":"r-3f9c1a","name":"short chat to the small model","enabled":true,"priority":1,"source":"api",
         "when":{"requested_model":["auto","gpt-*"],"route":"chat","prompt_chars":{"max":4000},"has_tools":false},
         "use":["qwen3-1.7b","qwen3-8b"],"if_not_loaded":"load",
         "matches":128,"last_matched_at":"2026-12-11T10:12:03Z"}
        """
    static let configRule = """
        {"id":"cfg-night","name":"night","enabled":false,"priority":2,"source":"config",
         "when":{"time":{"weekdays":["mon","tue"],"from":"22:00","to":"06:00","timezone":"Europe/Berlin"},
                 "available_memory_bytes":{"min":1000},"loaded_model":["a"],"text_matches":"(?i)hi",
                 "client":["ide"],"json_output":true,"has_images":false,"stream":true,"active_requests":{"min":2,"max":9},
                 "prompt_tokens":{"min":1},"max_tokens":{"max":50}},
         "use":["big"],"if_not_loaded":"loaded_only","matches":0,"last_matched_at":null}
        """
    static let state = #"{"enabled":true,"min_dwell_ms":60000,"rules":[\#(rule),\#(configRule)]}"#
    static let testResult = """
        {"enabled":true,"matched_rule":"r-3f9c1a","model":"qwen3-1.7b","path":"rule",
         "facts":{"route":"chat","requested_model":"auto","prompt_chars":2,"prompt_tokens":1,"prompt_tokens_estimated":true,
                  "max_tokens":50,"has_tools":false,"loaded_models":["qwen3-8b"],"client":null},
         "rules":[{"id":"r-3f9c1a","name":"x","enabled":true,"matched":true,"failed_condition":null,"detail":null,
                   "candidates":[{"model":"qwen3-1.7b","status":"selected","detail":null}]},
                  {"id":"cfg-night","name":"night","enabled":false,"matched":false,"failed_condition":"enabled","detail":null,
                   "candidates":[]}]}
        """
    static let invalidRule = """
        {"error":{"code":"invalid_rule","message":"rule is invalid","fields":[{"path":"when.prompt_chars.max","message":"must be >= min"},{"path":"use[1]","message":"empty"}]}}
        """
}

@Suite(.english) struct RoutingDTOTests {
    @Test func ruleFromSpec() throws {
        let rule = try decode(RoutingRule.self, RoutingFixtures.rule)
        #expect(rule.id == "r-3f9c1a" && rule.priority == 1 && rule.source == .api && rule.isEditable)
        #expect(rule.when.requestedModel == ["auto", "gpt-*"])
        #expect(rule.when.promptChars == NumericRange(max: 4000))
        #expect(rule.when.hasTools == false && rule.when.route == "chat")
        #expect(rule.use == ["qwen3-1.7b", "qwen3-8b"] && rule.ifNotLoaded == .load)
        #expect(rule.matches == 128)
        #expect(rule.lastMatchedAt == Date(timeIntervalSince1970: 1_796_983_923))
    }

    @Test func configRuleWithEveryCondition() throws {
        let rule = try decode(RoutingRule.self, RoutingFixtures.configRule)
        #expect(!rule.isEditable && !rule.enabled && rule.ifNotLoaded == .loadedOnly)
        #expect(
            rule.when.time
                == TimeWindow(weekdays: ["mon", "tue"], from: "22:00", to: "06:00", timezone: "Europe/Berlin"))
        #expect(rule.when.availableMemoryBytes?.min == 1000 && rule.when.loadedModel == ["a"])
        #expect(rule.when.textMatches == "(?i)hi" && rule.when.client == ["ide"])
        #expect(rule.when.jsonOutput == true && rule.when.hasImages == false && rule.when.stream == true)
        #expect(rule.when.activeRequests == NumericRange(min: 2, max: 9))
        #expect(rule.lastMatchedAt == nil)
    }

    @Test func stateAndBodyRoundTrip() throws {
        let state = try decode(RoutingState.self, RoutingFixtures.state)
        #expect(state.enabled && state.minDwellMs == 60000 && state.rules.count == 2)
        let body = RuleBody(state.rules[0])
        let data = try AdminJSON.makeEncoder().encode(body)
        #expect(try JSONDecoder().decode(RuleBody.self, from: data) == body)
    }

    @Test func bodyContainsOnlyKeysTheGatewayAccepts() throws {
        var when = RuleConditions()
        when.promptChars = NumericRange(min: 5)
        let body = RuleBody(name: "n", enabled: true, when: when, use: ["a"], ifNotLoaded: .preferLoaded)
        let json = try #require(
            try JSONSerialization.jsonObject(with: AdminJSON.makeEncoder().encode(body)) as? [String: Any])
        #expect(Set(json.keys) == ["name", "enabled", "when", "use", "if_not_loaded"])
        #expect(json["if_not_loaded"] as? String == "prefer_loaded")
        let whenJSON = try #require(json["when"] as? [String: Any])
        #expect(Set(whenJSON.keys) == ["prompt_chars"])
        let range = try #require(whenJSON["prompt_chars"] as? [String: Any])
        #expect(Set(range.keys) == ["min"])
    }

    @Test func testResultDecoding() throws {
        let result = try decode(RoutingTestResult.self, RoutingFixtures.testResult)
        #expect(result.matchedRule == "r-3f9c1a" && result.model == "qwen3-1.7b" && result.path == "rule")
        #expect(result.facts["prompt_chars"] == .number(2) && result.facts["prompt_tokens_estimated"] == .bool(true))
        #expect(result.facts["client"] == .null)
        #expect(result.facts["loaded_models"]?.display == "qwen3-8b")
        #expect(result.rules[1].failedCondition == "enabled" && !result.rules[1].matched)
        #expect(result.rules[0].candidates == [RoutingCandidate(model: "qwen3-1.7b", status: "selected", detail: nil)])
    }

    @Test func invalidRuleErrorCarriesFieldPaths() {
        let head = HTTPResponseHead(status: 400, reason: "", headers: HTTPHeaders())
        let error = HTTPAdminClient.failure(for: head, body: Data(RoutingFixtures.invalidRule.utf8))
        #expect(
            error
                == .invalidRule(
                    message: "rule is invalid",
                    fields: [
                        FieldError(path: "when.prompt_chars.max", message: "must be >= min"),
                        FieldError(path: "use[1]", message: "empty"),
                    ]))
    }

    @Test func clientRoutes() async throws {
        let transport = StubTransport { request in
            switch (request.method, request.target) {
            case (.get, "/admin/api/routing"): return StubTransport.json(200, RoutingFixtures.state)
            case (.delete, _): return StubTransport.json(204, "")
            case (.put, "/admin/api/routing/enabled"): return StubTransport.json(200, #"{"enabled":false}"#)
            case (.put, "/admin/api/routing/order"):
                return StubTransport.json(200, #"{"rules":[\#(RoutingFixtures.rule)]}"#)
            case (.post, "/admin/api/routing/test"): return StubTransport.json(200, RoutingFixtures.testResult)
            default: return StubTransport.json(request.method == .post ? 201 : 200, RoutingFixtures.rule)
            }
        }
        let client = HTTPAdminClient(transport: transport)
        let body = RuleBody(name: "n", enabled: true, when: RuleConditions(), use: ["a"], ifNotLoaded: .load)
        _ = try await client.routing()
        _ = try await client.createRule(body)
        _ = try await client.replaceRule(id: "r-1", body)
        try await client.deleteRule(id: "r/1")
        #expect(try await client.setRuleOrder(["r-3f9c1a"]).count == 1)
        #expect(try await client.setRoutingEnabled(false) == false)
        _ = try await client.testRouting(RoutingTestInput().request())
        let seen = transport.requests.map { "\($0.method.rawValue) \($0.target)" }
        #expect(
            seen == [
                "GET /admin/api/routing", "POST /admin/api/routing/rules", "PUT /admin/api/routing/rules/r-1",
                "DELETE /admin/api/routing/rules/r%2F1", "PUT /admin/api/routing/order",
                "PUT /admin/api/routing/enabled",
                "POST /admin/api/routing/test",
            ])
        let orderBody = String(decoding: transport.requests[4].body ?? Data(), as: UTF8.self)
        #expect(orderBody == #"{"order":["r-3f9c1a"]}"#)
    }

    @Test func deleteFailureIsMappedToConflict() async {
        let transport = StubTransport { _ in
            StubTransport.json(409, #"{"error":{"code":"conflict","message":"config rules are read-only"}}"#)
        }
        await #expect(throws: AdminError.conflict(message: "config rules are read-only")) {
            try await HTTPAdminClient(transport: transport).deleteRule(id: "cfg-night")
        }
    }

    @Test func testRequestShape() throws {
        var input = RoutingTestInput()
        input.prompt = "hi"
        input.hasTools = true
        input.maxTokens = 50
        input.client = "ide"
        input.overrides.activeRequests = 4
        let request = input.request()
        #expect(request.route == "chat" && request.client == "ide")
        let json = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(request)) as? [String: Any])
        let body = try #require(json["request"] as? [String: Any])
        #expect(body["model"] as? String == "auto" && body["max_tokens"] as? Int == 50)
        #expect((body["messages"] as? [[String: Any]])?.first?["content"] as? String == "hi")
        #expect((body["tools"] as? [Any])?.count == 1)
        #expect((json["overrides"] as? [String: Any])?["active_requests"] as? Int == 4)
        var completion = RoutingTestInput()
        completion.route = "completion"
        let encoded = try JSONEncoder().encode(completion.request())
        #expect(String(decoding: encoded, as: UTF8.self).contains("\"prompt\""))
        #expect(completion.request().overrides == nil)
    }
}

@Suite(.english) struct RuleLogicTests {
    func draft(_ edit: (inout RuleDraft) -> Void) -> RuleDraft {
        var draft = RuleDraft(name: "ok", use: ["a"])
        edit(&draft)
        return draft
    }

    func paths(_ draft: RuleDraft) -> [String] { RuleValidator.validate(draft).map(\.path) }

    @Test func validDraftHasNoErrors() {
        #expect(paths(draft { _ in }).isEmpty)
    }

    @Test func nameAndUse() {
        #expect(paths(draft { $0.name = "  " }) == ["name"])
        #expect(paths(draft { $0.name = String(repeating: "x", count: 81) }) == ["name"])
        #expect(paths(draft { $0.use = [] }) == ["use"])
        #expect(paths(draft { $0.use = Array(repeating: "m", count: 17) }) == ["use"])
        #expect(paths(draft { $0.use = ["a", " "] }) == ["use[1]"])
    }

    @Test func rangeRules() {
        #expect(paths(draft { $0.when.promptChars = NumericRange() }) == ["when.prompt_chars"])
        #expect(paths(draft { $0.when.promptChars = NumericRange(min: 10, max: 5) }) == ["when.prompt_chars.max"])
        #expect(paths(draft { $0.when.maxTokens = NumericRange(min: -1) }) == ["when.max_tokens.min"])
        #expect(paths(draft { $0.when.activeRequests = NumericRange(min: 3, max: 3) }).isEmpty)
    }

    @Test func regexIsValidatedWhileTyping() {
        #expect(paths(draft { $0.when.textMatches = "(?i)hello" }).isEmpty)
        #expect(paths(draft { $0.when.textMatches = "(unclosed" }) == ["when.text_matches"])
        #expect(paths(draft { $0.when.textMatches = "" }) == ["when.text_matches"])
        #expect(paths(draft { $0.when.textMatches = String(repeating: "a", count: 513) }) == ["when.text_matches"])
    }

    @Test func timeWindowRules() {
        #expect(paths(draft { $0.when.time = TimeWindow(from: "22:00", to: "06:00") }).isEmpty)
        #expect(paths(draft { $0.when.time = TimeWindow(weekdays: ["mon"]) }).isEmpty)
        #expect(paths(draft { $0.when.time = TimeWindow(from: "22:00") }) == ["when.time.from"])
        #expect(paths(draft { $0.when.time = TimeWindow(from: "25:00", to: "06:00") }) == ["when.time.from"])
        #expect(paths(draft { $0.when.time = TimeWindow(from: "9:00", to: "10:00") }) == ["when.time.from"])
        #expect(paths(draft { $0.when.time = TimeWindow(weekdays: ["mon", "mon"]) }) == ["when.time.weekdays"])
        #expect(paths(draft { $0.when.time = TimeWindow(weekdays: ["funday"]) }) == ["when.time.weekdays"])
        #expect(
            paths(draft { $0.when.time = TimeWindow(weekdays: ["mon"], timezone: "Mars/Base") }) == [
                "when.time.timezone"
            ])
        #expect(paths(draft { $0.when.time = TimeWindow() }) == ["when.time"])
    }

    @Test func listsAndRoute() {
        #expect(paths(draft { $0.when.requestedModel = [] }) == ["when.requested_model"])
        #expect(paths(draft { $0.when.loadedModel = [""] }) == ["when.loaded_model[0]"])
        #expect(paths(draft { $0.when.route = "embeddings" }) == ["when.route"])
        #expect(paths(draft { $0.when.client = [String(repeating: "c", count: 65)] }) == ["when.client[0]"])
    }

    @Test func reorder() {
        let ids = ["a", "b", "c", "d"]
        #expect(RuleOrder.move(ids, from: [0], to: 3) == ["b", "c", "a", "d"])
        #expect(RuleOrder.move(ids, from: [3], to: 0) == ["d", "a", "b", "c"])
        #expect(RuleOrder.move(ids, from: [1], to: 1) == ids)
        #expect(RuleOrder.move(ids, from: [1], to: 2) == ids)
        #expect(RuleOrder.move(ids, from: [0], to: 4) == ["b", "c", "d", "a"])
        #expect(RuleOrder.move(ids, from: [0, 1], to: 4) == ["c", "d", "a", "b"])
        #expect(RuleOrder.move(ids, from: [9], to: 0) == ids)
    }

    @Test func summaryLines() throws {
        var when = RuleConditions()
        when.hasTools = true
        when.promptChars = NumericRange(min: 20_000)
        let body = RuleBody(name: "x", enabled: true, when: when, use: ["qwen3-8b"], ifNotLoaded: .preferLoaded)
        #expect(
            RuleSummary.text(for: body)
                == "When the prompt is at least 20,000 characters and the request has tools → qwen3-8b, preferring a model that is already loaded."
        )
        let all = RuleBody(name: "x", enabled: true, when: RuleConditions(), use: ["a", "b"], ifNotLoaded: .load)
        #expect(RuleSummary.text(for: all) == "For every request → a, then b, loading it if needed.")
        let rule = try decode(RoutingRule.self, RoutingFixtures.configRule)
        let text = RuleSummary.text(for: RuleBody(rule))
        #expect(text.contains("the time is on mon, tue from 22:00 to 06:00 (Europe/Berlin)"))
        #expect(text.contains("the last message matches /(?i)hi/") && text.hasSuffix("only if it is already loaded."))
        #expect(text.contains("available memory is at least 1,000 B"))
        let range = RuleConditions.self
        var between = range.init()
        between.maxTokens = NumericRange(min: 1, max: 9)
        #expect(RuleSummary.conditionClauses(between) == ["max_tokens is between 1 and 9"])
    }

    @Test func templatesOnlyPrefill() {
        let drafts = RuleTemplate.all.map { $0.draft(big: "big", small: "small") }
        #expect(drafts.count == 4)
        #expect(drafts.allSatisfy { $0.editingID == nil && RuleValidator.validate($0).isEmpty })
        #expect(drafts[0].use == ["big"] && drafts[1].use == ["small"] && drafts[1].ifNotLoaded == .preferLoaded)
        #expect(drafts[2].when.time?.from == "22:00")
        #expect(RuleTemplate.all[0].draft(big: nil, small: nil).use.isEmpty)
    }
}

@MainActor
@Suite(.english) struct RoutingViewModelTests {
    func make(_ configure: (StubClient) -> Void = { _ in }) throws -> (RoutingViewModel, StubClient) {
        let client = StubClient()
        let state = try decode(RoutingState.self, RoutingFixtures.state)
        client.onRouting = { state }
        configure(client)
        let models = ModelsViewModel(client: client)
        models.applySnapshot([
            Model(id: "big", footprintBytes: 40), Model(id: "small", footprintBytes: 2),
            Model(id: "mid", footprintBytes: 9),
        ])
        return (RoutingViewModel(client: client, models: models, sleep: InstantSleeper().sleep), client)
    }

    @Test func refreshLoadsRules() async throws {
        let (vm, _) = try make()
        await vm.refresh()
        #expect(vm.loaded && vm.enabled && vm.rules.map(\.id) == ["r-3f9c1a", "cfg-night"] && vm.error == nil)
    }

    @Test func refreshFailureKeepsOldRules() async throws {
        let (vm, client) = try make()
        await vm.refresh()
        client.onRouting = { throw AdminError.transport(.timeout) }
        await vm.refresh()
        #expect(vm.rules.count == 2 && vm.error != nil)
    }

    @Test func masterSwitch() async throws {
        let (vm, client) = try make { $0.onEnabled = { $0 } }
        await vm.refresh()
        await vm.setEnabled(false)
        #expect(!vm.enabled && client.calls.contains("enabled false"))
    }

    @Test func masterSwitchFailureKeepsStateAndReports() async throws {
        let (vm, _) = try make { $0.onEnabled = { _ in throw AdminError.transport(.timeout) } }
        await vm.refresh()
        await vm.setEnabled(false)
        #expect(vm.enabled && vm.error == "The gateway did not answer in time")
    }

    @Test func ruleToggleSendsFullBodyAndSkipsConfigRules() async throws {
        let (vm, client) = try make()
        client.onReplaceRule = { id, body in
            var rule = try decode(RoutingRule.self, RoutingFixtures.rule)
            rule.id = id
            rule.enabled = body.enabled
            return rule
        }
        await vm.refresh()
        await vm.setRuleEnabled(vm.rules[0], false)
        #expect(vm.rules[0].enabled == false)
        await vm.setRuleEnabled(vm.rules[1], true)
        #expect(client.calls.filter { $0.hasPrefix("replace") } == ["replace r-3f9c1a"])
    }

    @Test func reorderIsOptimisticAndSentAsFullIDList() async throws {
        let (vm, client) = try make()
        client.onOrder = { ids in
            let state = try decode(RoutingState.self, RoutingFixtures.state)
            return ids.compactMap { id in state.rules.first { $0.id == id } }
        }
        await vm.refresh()
        await vm.move(from: [1], to: 0)
        #expect(vm.rules.map(\.id) == ["cfg-night", "r-3f9c1a"])
        #expect(client.calls.contains("order cfg-night,r-3f9c1a"))
    }

    @Test func reorderIsRolledBackWhenRefused() async throws {
        let (vm, _) = try make { $0.onOrder = { _ in throw AdminError.conflict(message: "ids changed") } }
        await vm.refresh()
        await vm.move(from: [1], to: 0)
        #expect(vm.rules.map(\.id) == ["r-3f9c1a", "cfg-night"] && vm.error == "ids changed")
    }

    @Test func deleteWorksWhenThePendingStateWasAlreadyCleared() async throws {
        let (vm, client) = try make { $0.onDeleteRule = { _ in } }
        await vm.refresh()
        let rule = vm.rules[0]
        vm.requestDelete(rule)
        vm.cancelDelete()
        await vm.delete(rule)
        #expect(client.calls.contains { $0.hasPrefix("delete") } && vm.pendingDelete == nil)
    }

    @Test func deleteNeedsConfirmationAndNeverTouchesConfigRules() async throws {
        let (vm, client) = try make { $0.onDeleteRule = { _ in } }
        await vm.refresh()
        vm.requestDelete(vm.rules[1])
        #expect(vm.pendingDelete == nil)
        vm.requestDelete(vm.rules[0])
        #expect(vm.pendingDelete?.id == "r-3f9c1a" && !client.calls.contains { $0.hasPrefix("delete") })
        vm.cancelDelete()
        await vm.confirmDelete()
        #expect(!client.calls.contains { $0.hasPrefix("delete") })
        vm.requestDelete(vm.rules[0])
        await vm.confirmDelete()
        #expect(
            client.calls.contains("delete r-3f9c1a") && vm.rules.map(\.id) == ["cfg-night"] && vm.pendingDelete == nil)
    }

    @Test func localValidationBlocksTheRequest() async throws {
        let (vm, client) = try make()
        vm.beginNew()
        await vm.save()
        #expect(vm.editor?.fieldErrors["name"] != nil && vm.editor?.fieldErrors["use"] != nil)
        #expect(!client.calls.contains { $0.hasPrefix("create") })
        vm.editor?.draft.name = "n"
        vm.editor?.draft.use = ["big"]
        vm.revalidate()
        #expect(vm.editor?.fieldErrors.isEmpty == true)
    }

    @Test func createClosesEditorAndAppends() async throws {
        let (vm, client) = try make()
        client.onCreateRule = { body in RoutingRule(id: "r-new", name: body.name, use: body.use) }
        await vm.refresh()
        vm.beginNew(from: RuleTemplate.all[0])
        #expect(vm.editor?.draft.use == ["big"])
        await vm.save()
        #expect(vm.editor == nil)
        #expect(client.calls.contains("create Long prompts to the big model"))
    }

    @Test func serverValidationErrorsAreShownByFieldPath() async throws {
        let (vm, _) = try make {
            $0.onReplaceRule = { _, _ in
                throw AdminError.invalidRule(
                    message: "invalid",
                    fields: [
                        FieldError(path: "when.text_matches", message: "invalid RE2 syntax"),
                        FieldError(path: "use[0]", message: "unknown"),
                    ])
            }
        }
        await vm.refresh()
        vm.beginEdit(vm.rules[0])
        await vm.save()
        let editor = try #require(vm.editor)
        #expect(editor.fieldErrors == ["when.text_matches": "invalid RE2 syntax", "use[0]": "unknown"])
        #expect(!editor.saving && editor.generalError == nil)
    }

    @Test func otherSaveFailuresAreGeneral() async throws {
        let (vm, _) = try make { $0.onReplaceRule = { _, _ in throw AdminError.conflict(message: "read-only") } }
        await vm.refresh()
        vm.beginEdit(vm.rules[0])
        await vm.save()
        #expect(vm.editor?.generalError == "read-only" && vm.editor?.saving == false)
    }

    @Test func configRulesCanOnlyBeDuplicated() async throws {
        let (vm, _) = try make()
        await vm.refresh()
        vm.beginEdit(vm.rules[1])
        #expect(vm.editor == nil)
        vm.beginDuplicate(vm.rules[1])
        #expect(vm.editor?.draft.editingID == nil && vm.editor?.draft.name == "night (copy)")
    }

    @Test func templatesPickBiggestAndSmallestModel() async throws {
        let (vm, _) = try make()
        vm.beginNew(from: RuleTemplate.all[1])
        #expect(vm.editor?.draft.use == ["small"])
        #expect(vm.modelChoices == ["big", "mid", "small"])
    }

    @Test func dryRun() async throws {
        let (vm, client) = try make()
        client.onTest = { _ in try decode(RoutingTestResult.self, RoutingFixtures.testResult) }
        await vm.runTest()
        #expect(vm.testResult?.matchedRule == "r-3f9c1a" && vm.testError == nil)
        client.onTest = { _ in throw AdminError.badRequest(message: "bad sample") }
        await vm.runTest()
        #expect(vm.testResult == nil && vm.testError == "bad sample")
    }
}

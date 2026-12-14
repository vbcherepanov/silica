import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

enum TokenFixtures {
    static let list = """
        {"tokens":[
          {"id":"tok_1","label":"laptop-anna","models":["qwen"],"rate_per_min":60,"max_parallel":2,
           "cidrs":["192.168.1.0/24"],"created_at":"2026-12-01T10:00:00Z","expires_at":"2027-03-01T10:00:00Z",
           "last_used_at":"2026-12-10T09:00:00Z","revoked":false,"state":"active"},
          {"id":"tok_2","label":"ci","models":[],"rate_per_min":0,"max_parallel":0,"cidrs":[],
           "created_at":"2026-11-01T10:00:00Z","revoked":true,"state":"revoked"},
          {"id":"tok_3","label":"old","created_at":"2026-01-01T10:00:00Z","expires_at":"2026-02-01T10:00:00Z",
           "state":"expired","previous_valid_until":"2026-01-20T10:00:00Z"}
        ],"config_tokens":[{"id":"cfg-1a2b3c4d","label":"cfg-1a2b3c4d","source":"config"}]}
        """
    static let issued = """
        {"token":"sk-silica-SECRETSECRETSECRET","info":{"id":"tok_9","label":"new","state":"active"}}
        """
    static let network = """
        {"listen":{"host":"0.0.0.0","port":8000,"loopback":false},
         "tls":{"mode":"local_ca","min_version":"1.2","hsts":true,
                "ca":{"fingerprint_sha256":"AB:CD","not_after":"2036-12-01T00:00:00Z","path":"/s/tls/ca.crt"},
                "certificate":{"fingerprint_sha256":"EF:01","not_before":"2026-12-01T00:00:00Z",
                               "not_after":"2027-12-01T00:00:00Z","dns_names":["mac.local"],
                               "ip_addresses":["192.168.1.20"]}},
         "tokens":{"required":true,"usable":2},
         "base_urls":["https://mac.local:8000","https://192.168.1.20:8000"]}
        """
}

@Suite(.english) struct TokenDTOTests {
    let decoder = AdminJSON.makeDecoder()

    @Test func listDecodesManagedAndConfigTokens() throws {
        let list = try decoder.decode(TokenList.self, from: Data(TokenFixtures.list.utf8))
        #expect(list.tokens.map(\.id) == ["tok_1", "tok_2", "tok_3"])
        #expect(list.tokens[0].models == ["qwen"] && list.tokens[0].ratePerMin == 60 && list.tokens[0].maxParallel == 2)
        #expect(list.tokens[0].state == .active && list.tokens[1].state == .revoked && list.tokens[1].revoked)
        #expect(list.tokens[2].state == .expired && list.tokens[2].previousValidUntil != nil)
        #expect(list.tokens[2].models.isEmpty && list.tokens[2].lastUsedAt == nil)
        #expect(list.configTokens == [ConfigTokenInfo(id: "cfg-1a2b3c4d", label: "cfg-1a2b3c4d")])
    }

    @Test func unknownStateDoesNotBreakDecoding() throws {
        let json = #"{"tokens":[{"id":"t","label":"x","state":"suspended"}]}"#
        #expect(try decoder.decode(TokenList.self, from: Data(json.utf8)).tokens[0].state == .unknown)
    }

    @Test func issuedTokenKeepsTheSecretOutOfDescriptions() throws {
        let issued = try decoder.decode(IssuedToken.self, from: Data(TokenFixtures.issued.utf8))
        #expect(issued.token.reveal() == "sk-silica-SECRETSECRETSECRET" && issued.info.id == "tok_9")
        #expect(!"\(issued)".contains("SECRETSECRET") && !String(reflecting: issued).contains("SECRETSECRET"))
    }

    @Test func specSendsOnlyWhatIsSet() throws {
        let encoder = AdminJSON.makeEncoder()
        let minimal = try JSONSerialization.jsonObject(with: encoder.encode(TokenSpec(label: "a"))) as? [String: Any]
        #expect(minimal?.keys.sorted() == ["label"])
        let full = TokenSpec(
            label: "a", models: ["m"], expiresIn: "90d", ratePerMin: 30, maxParallel: 2, cidrs: ["10.0.0.0/8"])
        let object = try JSONSerialization.jsonObject(with: encoder.encode(full)) as? [String: Any]
        #expect(
            object?.keys.sorted() == ["cidrs", "expires_in", "label", "max_parallel", "models", "rate_per_min"])
        #expect(object?["expires_in"] as? String == "90d" && object?["rate_per_min"] as? Int == 30)
    }

    @Test func networkStatusDecodes() throws {
        let status = try decoder.decode(NetworkStatus.self, from: Data(TokenFixtures.network.utf8))
        #expect(!status.listen.loopback && status.listen.port == 8000)
        #expect(status.tls.mode == .localCA && status.tls.minVersion == "1.2" && status.tls.hsts)
        #expect(status.tls.ca?.fingerprintSHA256 == "AB:CD" && status.tls.certificate?.dnsNames == ["mac.local"])
        #expect(status.tokens.required && status.tokens.usable == 2 && status.baseURLs.count == 2)
    }

    @Test func networkStatusToleratesPlainLoopback() throws {
        let json =
            #"{"listen":{"host":"127.0.0.1","port":8000,"loopback":true},"tls":{"mode":"none"},"tokens":{"required":false,"usable":0}}"#
        let status = try decoder.decode(NetworkStatus.self, from: Data(json.utf8))
        #expect(status.tls.mode == .none && status.tls.ca == nil && status.baseURLs.isEmpty)
    }

    @Test func requestRecordCarriesTokenAndClient() throws {
        let json =
            #"{"id":"r","model":"m","route":"chat","stream":false,"state":"done","token_id":"tok_1","client":"laptop-anna"}"#
        let record = try decoder.decode(RequestRecord.self, from: Data(json.utf8))
        #expect(record.tokenID == "tok_1" && record.client == "laptop-anna")
    }
}

@Suite(.english) struct TokenClientTests {
    @Test func endpointsAndBodies() async throws {
        let transport = StubTransport { request in
            switch (request.method, request.target) {
            case (.get, "/admin/api/tokens"): return StubTransport.json(200, TokenFixtures.list)
            case (.get, "/admin/api/network"): return StubTransport.json(200, TokenFixtures.network)
            case (.post, "/admin/api/tokens"): return StubTransport.json(201, TokenFixtures.issued)
            case (.delete, "/admin/api/tokens/tok_1"):
                return StubTransport.json(200, #"{"id":"tok_1","label":"x","revoked":true,"state":"revoked"}"#)
            default: return StubTransport.json(200, TokenFixtures.issued)
            }
        }
        let client = HTTPAdminClient(transport: transport)
        _ = try await client.network()
        _ = try await client.tokens()
        _ = try await client.createToken(TokenSpec(label: "new", expiresIn: "30d"))
        let revoked = try await client.revokeToken(id: "tok_1")
        _ = try await client.rotateToken(id: "tok 2", overlap: "10m")
        #expect(revoked.state == .revoked)
        let targets = transport.requests.map { "\($0.method.rawValue) \($0.target)" }
        #expect(
            targets == [
                "GET /admin/api/network", "GET /admin/api/tokens", "POST /admin/api/tokens",
                "DELETE /admin/api/tokens/tok_1", "POST /admin/api/tokens/tok%202/rotate",
            ])
        let body = try #require(transport.requests[2].body)
        #expect(String(decoding: body, as: UTF8.self).contains(#""expires_in":"30d""#))
        let rotate = try #require(transport.requests[4].body)
        #expect(String(decoding: rotate, as: UTF8.self).contains(#""overlap":"10m""#))
    }

    @Test func invalidTokenSpecCarriesFieldPaths() {
        let body =
            #"{"error":{"code":"invalid_token_spec","message":"bad","fields":[{"path":"cidrs[0]","message":"not a CIDR"}]}}"#
        let head = HTTPResponseHead(status: 400, reason: "Bad Request", headers: HTTPHeaders())
        let error = HTTPAdminClient.failure(for: head, body: Data(body.utf8))
        #expect(
            error == .invalidTokenSpec(message: "bad", fields: [FieldError(path: "cidrs[0]", message: "not a CIDR")]))
        #expect(error.code == "invalid_token_spec")
    }

    @Test func readOnlyAndMissingTokensMapToDomainErrors() {
        let head409 = HTTPResponseHead(status: 409, reason: "Conflict", headers: HTTPHeaders())
        let head404 = HTTPResponseHead(status: 404, reason: "Not Found", headers: HTTPHeaders())
        let readOnly = #"{"error":{"code":"token_read_only","message":"config tokens cannot be revoked"}}"#
        let missing = #"{"error":{"code":"token_not_found","message":"no such token"}}"#
        #expect(
            HTTPAdminClient.failure(for: head409, body: Data(readOnly.utf8))
                == .conflict(message: "config tokens cannot be revoked"))
        #expect(HTTPAdminClient.failure(for: head404, body: Data(missing.utf8)) == .notFound(message: "no such token"))
    }
}

@MainActor
@Suite(.english) struct TokensViewModelTests {
    struct Setup {
        var vm: TokensViewModel
        var client: StubClient
        var secrets: InMemorySecretStore
        var clipboard: RecordingClipboard
    }

    func make(kind: TokenSourceKind = .gateway, backend: (any TokenBackend)? = nil) -> Setup {
        let client = StubClient()
        let list =
            (try? AdminJSON.makeDecoder().decode(TokenList.self, from: Data(TokenFixtures.list.utf8)))
            ?? TokenList(tokens: [])
        client.onTokens = { list }
        let secrets = InMemorySecretStore()
        let clipboard = RecordingClipboard()
        let vm = TokensViewModel(
            backend: { (backend ?? OnlineTokenBackend(client: client), kind) }, modelIDs: { ["qwen", "llama"] },
            secrets: secrets, clipboard: clipboard, sleep: { _ in try await Task.sleep(for: .seconds(60)) })
        return Setup(vm: vm, client: client, secrets: secrets, clipboard: clipboard)
    }

    @Test func refreshLoadsAndFilters() async {
        let s = make()
        await s.vm.refresh()
        #expect(s.vm.loaded && s.vm.tokens.count == 3 && s.vm.configTokens.count == 1)
        #expect(s.vm.usableCount == 1)
        s.vm.stateFilter = .revoked
        #expect(s.vm.visible.map(\.id) == ["tok_2"])
        s.vm.stateFilter = nil
        s.vm.searchText = "ANNA"
        #expect(s.vm.visible.map(\.id) == ["tok_1"])
        s.vm.searchText = "qwen"
        #expect(s.vm.visible.map(\.id) == ["tok_1"])
        s.vm.searchText = "nothing"
        #expect(s.vm.visible.isEmpty)
    }

    @Test func labelsForTheRulesEditorAreActiveAndConfigTokens() async {
        let s = make()
        await s.vm.refresh()
        #expect(s.vm.labels == ["cfg-1a2b3c4d", "laptop-anna"])
    }

    @Test func refreshFailureIsShown() async {
        let s = make()
        s.client.onTokens = { throw AdminError.transport(.connectFailed("down")) }
        await s.vm.refresh()
        #expect(s.vm.error?.contains("down") == true && !s.vm.loaded)
    }

    @Test func draftValidationMirrorsTheGateway() {
        var draft = TokenDraft()
        #expect(draft.validate().map(\.path) == ["label"])
        draft.label = String(repeating: "x", count: 65)
        #expect(draft.validate().map(\.path) == ["label"])
        draft.label = "ok"
        draft.cidrsText = "10.0.0.0/8, 192.168.1.5, fe80::/10\n300.0.0.0/8"
        #expect(draft.validate().map(\.path) == ["cidrs[1]", "cidrs[3]"])
        draft.cidrsText = ""
        draft.ratePerMin = -1
        draft.maxParallel = -2
        #expect(draft.validate().map(\.path) == ["rate_per_min", "max_parallel"])
    }

    @Test func specFromDraft() {
        var draft = TokenDraft()
        draft.label = "  anna  "
        draft.models = ["b", "a"]
        draft.expiry = .month
        draft.ratePerMin = 10
        draft.cidrsText = "10.0.0.0/8,192.168.0.0/16"
        #expect(
            draft.spec
                == TokenSpec(
                    label: "anna", models: ["a", "b"], expiresIn: "30d", ratePerMin: 10, maxParallel: 0,
                    cidrs: ["10.0.0.0/8", "192.168.0.0/16"]))
        #expect(TokenExpiry.never.expiresIn == nil)
    }

    @Test func createShowsTheSecretOnceAndNeverStoresIt() async throws {
        let s = make()
        let issued = try AdminJSON.makeDecoder().decode(IssuedToken.self, from: Data(TokenFixtures.issued.utf8))
        s.client.onCreateToken = { _ in issued }
        s.vm.beginCreate()
        s.vm.editor?.draft.label = "new"
        await s.vm.create()
        #expect(s.vm.editor == nil && s.vm.issued?.secret.reveal() == "sk-silica-SECRETSECRETSECRET")
        #expect(s.secrets.accounts.isEmpty && s.clipboard.copied.isEmpty)
        #expect(!s.vm.announcement.contains("SECRET"))
        s.vm.copyIssuedSecret()
        #expect(s.clipboard.secrets == ["sk-silica-SECRETSECRETSECRET"])
        #expect(s.clipboard.copied == ["sk-silica-SECRETSECRETSECRET"])
        s.vm.dismissIssued()
        #expect(s.vm.issued == nil)
        #expect(!s.vm.announcement.contains("SECRET"))
    }

    @Test func invalidInputIsNotSent() async {
        let s = make()
        s.vm.beginCreate()
        await s.vm.create()
        #expect(
            s.vm.editor?.fieldErrors["label"] != nil && s.client.calls.filter { $0.hasPrefix("createToken") }.isEmpty)
    }

    @Test func gatewayFieldErrorsAreMappedToTheForm() async {
        let s = make()
        s.client.onCreateToken = { _ in
            throw AdminError.invalidTokenSpec(
                message: "invalid token", fields: [FieldError(path: "models[0]", message: "unknown model")])
        }
        s.vm.beginCreate()
        s.vm.editor?.draft.label = "x"
        await s.vm.create()
        #expect(s.vm.editor?.fieldErrors["models[0]"] == "unknown model" && s.vm.editor?.saving == false)
        #expect(s.vm.issued == nil)
    }

    @Test func otherCreateFailuresStayInTheSheet() async {
        let s = make()
        s.client.onCreateToken = { _ in throw AdminError.transport(.timeout) }
        s.vm.beginCreate()
        s.vm.editor?.draft.label = "x"
        await s.vm.create()
        #expect(s.vm.editor?.generalError != nil && s.vm.editor?.saving == false)
    }

    @Test func revokeNeedsConfirmation() async throws {
        let s = make()
        await s.vm.refresh()
        s.client.onRevokeToken = { id in TokenInfo(id: id, label: "x", revoked: true, state: .revoked) }
        let token = try #require(s.vm.tokens.first)
        s.vm.requestRevoke(token)
        #expect(s.client.calls.filter { $0.hasPrefix("revokeToken") }.isEmpty)
        s.vm.cancelRevoke()
        await s.vm.confirmRevoke()
        #expect(s.client.calls.filter { $0.hasPrefix("revokeToken") }.isEmpty)
        s.vm.requestRevoke(token)
        await s.vm.confirmRevoke()
        #expect(s.client.calls.contains("revokeToken tok_1") && s.vm.pendingRevoke == nil)
    }

    /// SwiftUI clears the pending state when a dialog closes, which can happen before the button's action runs.
    @Test func revokeWorksWhenThePendingStateWasAlreadyCleared() async throws {
        let s = make()
        await s.vm.refresh()
        s.client.onRevokeToken = { id in TokenInfo(id: id, label: "x", revoked: true, state: .revoked) }
        let token = try #require(s.vm.tokens.first)
        s.vm.requestRevoke(token)
        s.vm.cancelRevoke()
        await s.vm.revoke(token)
        #expect(s.client.calls.contains("revokeToken tok_1") && s.vm.pendingRevoke == nil)
    }

    @Test func rotateSendsTheOverlapAndShowsTheNewSecret() async throws {
        let s = make()
        await s.vm.refresh()
        let issued = try AdminJSON.makeDecoder().decode(IssuedToken.self, from: Data(TokenFixtures.issued.utf8))
        s.client.onRotateToken = { _, _ in issued }
        let token = try #require(s.vm.tokens.first)
        s.vm.requestRotate(token)
        s.vm.pendingRotation?.overlap = .tenMinutes
        await s.vm.confirmRotate()
        #expect(s.client.calls.contains("rotateToken tok_1 10m"))
        #expect(s.vm.issued?.rotated == true && s.vm.issued?.label == "laptop-anna")
        #expect(RotationOverlap.none.argument == nil)
    }

    @Test func revokeFailureIsShown() async throws {
        let s = make()
        await s.vm.refresh()
        s.client.onRevokeToken = { _ in throw AdminError.conflict(message: "config tokens are read-only") }
        s.vm.requestRevoke(try #require(s.vm.tokens.first))
        await s.vm.confirmRevoke()
        #expect(s.vm.error == "config tokens are read-only")
    }

    @Test func chatTokenIsCreatedAndKeptOnlyInTheKeychain() async throws {
        let s = make()
        let issued = try AdminJSON.makeDecoder().decode(IssuedToken.self, from: Data(TokenFixtures.issued.utf8))
        s.client.onCreateToken = { spec in
            #expect(spec.label == TokensViewModel.chatTokenLabel)
            return issued
        }
        await s.vm.createChatToken()
        #expect(s.vm.hasChatToken && s.vm.issued == nil)
        #expect(
            try s.secrets.read(account: TokensViewModel.chatTokenAccount)?.reveal() == "sk-silica-SECRETSECRETSECRET")
        #expect(!s.vm.announcement.contains("SECRET"))
        await s.vm.forgetChatToken()
        #expect(!s.vm.hasChatToken)
    }

    @Test func creatingOrForgettingTheChatTokenRevokesTheOldOne() async throws {
        let s = make()
        let old = try AdminJSON.makeDecoder().decode(
            TokenList.self,
            from: Data(
                #"{"tokens":[{"id":"tok_chat","label":"silica-app","created_at":"2026-12-01T00:00:00Z","state":"active"}]}"#
                    .utf8))
        s.client.onTokens = { old }
        s.client.onRevokeToken = { id in TokenInfo(id: id, label: "silica-app", revoked: true, state: .revoked) }
        s.client.onCreateToken = { _ in
            try AdminJSON.makeDecoder().decode(IssuedToken.self, from: Data(TokenFixtures.issued.utf8))
        }
        await s.vm.refresh()
        await s.vm.createChatToken()
        #expect(s.client.calls.filter { $0 == "revokeToken tok_chat" }.count == 1)
        await s.vm.forgetChatToken()
        #expect(s.client.calls.filter { $0 == "revokeToken tok_chat" }.count == 2 && !s.vm.hasChatToken)
    }
}

@Suite(.english) struct OfflineTokenBackendTests {
    func files(_ json: String) -> MemoryFiles {
        let fs = MemoryFiles()
        fs.files["/state/tokens.json"] = json
        return fs
    }

    static let stored = """
        {"tokens":[
          {"id":"a","label":"live","created_at":"2026-12-01T10:00:00Z","expires_at":"2099-01-01T00:00:00Z"},
          {"id":"b","label":"gone","revoked":true},
          {"id":"c","label":"old","expires_at":"2020-01-01T00:00:00Z"}]}
        """

    @Test func tokensFileGivesStatesAndUsableCount() async throws {
        let fs = files(Self.stored)
        let backend = OfflineTokenBackend(
            files: fs, runner: FakeCommandRunner(), binary: { "/bin/silica" }, stateDirectory: "/state",
            socketPath: "/state/admin.sock")
        let list = try await backend.list()
        #expect(list.tokens.map(\.state) == [.active, .revoked, .expired])
        #expect(TokensFile.usableCount(files: fs, stateDirectory: "/state", now: Date()) == 1)
        #expect(TokensFile.usableCount(files: MemoryFiles(), stateDirectory: "/state", now: Date()) == 0)
    }

    @Test func createRunsTheCommandAndParsesTheFirstLine() async throws {
        let fs = files(Self.stored)
        let runner = FakeCommandRunner(results: [CommandResult(status: 0, stdout: "sk-silica-XYZ\nid: a\n")])
        let backend = OfflineTokenBackend(
            files: fs, runner: runner, binary: { "/bin/silica" }, stateDirectory: "/state", socketPath: "/s/admin.sock")
        let issued = try await backend.create(
            TokenSpec(
                label: "live", models: ["m1", "m2"], expiresIn: "30d", ratePerMin: 5, maxParallel: 1,
                cidrs: ["10.0.0.0/8"]))
        #expect(issued.token.reveal() == "sk-silica-XYZ" && issued.info.id == "a")
        let args = try #require(runner.invocations.first)
        #expect(args.starts(with: ["token", "create", "--label", "live"]))
        #expect(
            args.contains("--models") && args.contains("m1,m2") && args.contains("--expires") && args.contains("30d"))
        #expect(args.contains("--state-dir") && args.contains("--cidr"))
        #expect(!args.joined(separator: " ").contains("sk-silica"))
    }

    @Test func commandFailureBecomesAnError() async {
        let runner = FakeCommandRunner(results: [CommandResult(status: 1, stderr: "label already exists")])
        let backend = OfflineTokenBackend(
            files: MemoryFiles(), runner: runner, binary: { "/bin/silica" }, stateDirectory: "/state", socketPath: "")
        await #expect(throws: AdminError.commandFailed(message: "label already exists")) {
            _ = try await backend.create(TokenSpec(label: "x"))
        }
    }

    @Test func garbageOutputIsNotTreatedAsASecret() async {
        let runner = FakeCommandRunner(results: [CommandResult(status: 0, stdout: "something else\n")])
        let backend = OfflineTokenBackend(
            files: MemoryFiles(), runner: runner, binary: { "/bin/silica" }, stateDirectory: "/state", socketPath: "")
        await #expect(throws: AdminError.self) { _ = try await backend.create(TokenSpec(label: "x")) }
    }
}

@Suite(.english) struct ChartScaleTests {
    @Test func allZeroSeriesHasAMinimumSpanFromZero() {
        #expect(SparklineScale.upperBound([0, 0, 0]) == SparklineScale.minimumSpan)
        #expect(SparklineScale.upperBound([]) == SparklineScale.minimumSpan)
        #expect(SparklineScale.upperBound([.nan, 0]) == SparklineScale.minimumSpan)
    }

    @Test func constantSeriesIsNotAPlateauAtTheTop() {
        let bound = SparklineScale.upperBound([5, 5, 5])
        #expect(bound > 5 && bound == 5 * SparklineScale.headroom)
    }

    @Test func memoryAxisReachesTheLimit() {
        let limit = 48_103_633_715
        let ticks = MemoryAxis.ticks(limit: limit)
        #expect(ticks.first == 0 && ticks.last == limit && ticks.count == MemoryAxis.divisions + 1)
        #expect(ticks == ticks.sorted())
        #expect(MemoryAxis.ticks(limit: 0) == [0])
    }
}

@MainActor
final class FakePasteboard: PasteboardAccess {
    var changeCount = 0
    var text: String?
    var concealed = false

    func writeConcealed(_ text: String) -> Int {
        changeCount += 1
        self.text = text
        concealed = true
        return changeCount
    }

    func clear() {
        changeCount += 1
        text = nil
    }

    func userCopies(_ other: String) {
        changeCount += 1
        text = other
        concealed = false
    }
}

@MainActor
@Suite(.english) struct SecretPasteboardTests {
    @Test func secretIsConcealedAndClearedAfterTheLifetime() async {
        let board = FakePasteboard()
        let copier = SecretPasteboard(pasteboard: board, sleep: { _ in })
        copier.copy("sk-silica-SECRET")
        #expect(board.text == "sk-silica-SECRET" && board.concealed)
        await copier.waitForCleanup()
        #expect(board.text == nil)
    }

    @Test func somethingElseCopiedInTheMeantimeIsLeftAlone() async {
        let board = FakePasteboard()
        let copier = SecretPasteboard(pasteboard: board, sleep: { _ in })
        copier.copy("sk-silica-SECRET")
        board.userCopies("meeting notes")
        await copier.waitForCleanup()
        #expect(board.text == "meeting notes")
    }

}

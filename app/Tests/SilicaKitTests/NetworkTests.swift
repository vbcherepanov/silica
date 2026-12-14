import Foundation
import Testing

@testable import SilicaKit

@MainActor
@Suite(.english) struct NetworkViewModelTests {
    struct Setup {
        var vm: NetworkViewModel
        var settings: ServerSettingsViewModel
        var client: StubClient
        var runner: FakeCommandRunner
        var files: MemoryFiles
    }

    func make(results: [CommandResult] = [], binary: String = "/usr/bin/true") -> Setup {
        let files = MemoryFiles()
        let store = InMemoryServeStore()
        var serve = ServeSettings()
        serve.binaryPath = binary
        store.save(serve)
        let settings = ServerSettingsViewModel(
            store: store,
            readiness: { NetworkViewModel.readiness(files: files, stateDirectory: "/state", now: Date()) })
        let client = StubClient()
        let runner = FakeCommandRunner(results: results)
        let vm = NetworkViewModel(
            settings: settings, client: { client }, files: files, runner: runner,
            locator: BinaryLocator(resourceDirectory: nil, searchPath: []), interfaces: FakeInterfaces(),
            stateDirectory: { "/state" })
        return Setup(vm: vm, settings: settings, client: client, runner: runner, files: files)
    }

    static let tokens = #"{"tokens":[{"id":"a","label":"x","created_at":"2026-12-01T00:00:00Z"}]}"#

    @Test func startsAsThisMacOnly() {
        let s = make()
        #expect(!s.vm.isNetworkMode && s.vm.requirements.isEmpty && s.vm.canEnableNetwork)
        #expect(s.vm.baseURLs == ["http://127.0.0.1:8000"])
    }

    @Test func switchingToTheNetworkListsWhatIsMissing() {
        let s = make()
        s.vm.setNetwork(host: NetworkHosts.allInterfaces)
        #expect(s.vm.isNetworkMode && !s.vm.canEnableNetwork)
        #expect(s.vm.requirements.map(\.satisfied) == [false, false])
        s.vm.setThisMacOnly()
        #expect(!s.vm.isNetworkMode && s.settings.draft.host == "127.0.0.1")
    }

    @Test func savingNetworkModeIsRefusedUntilReadyThenAccepted() async {
        let s = make()
        s.vm.setNetwork(host: "0.0.0.0")
        s.settings.save()
        #expect(s.settings.error != nil)
        s.files.files["/state/tls/ca.crt"] = "pem"
        s.files.files["/state/tls/server.crt"] = "pem"
        s.files.files["/state/tls/server.key"] = "key"
        s.files.files["/state/tokens.json"] = Self.tokens
        await s.vm.reload()
        #expect(s.vm.readiness == NetworkReadiness(localCAReady: true, usableTokens: 1) && s.vm.canEnableNetwork)
        s.settings.save()
        #expect(s.settings.error == nil && s.settings.message != nil)
    }

    @Test func partialCAFilesAreNotReady() async {
        let s = make()
        s.files.files["/state/tls/ca.crt"] = "pem"
        await s.vm.reload()
        #expect(!s.vm.readiness.localCAReady)
    }

    @Test func revokedAndExpiredTokensDoNotCount() async {
        let s = make()
        s.files.files["/state/tokens.json"] =
            #"{"tokens":[{"id":"a","label":"a","revoked":true},{"id":"b","label":"b","expires_at":"2020-01-01T00:00:00Z"}]}"#
        await s.vm.reload()
        #expect(s.vm.readiness.usableTokens == 0)
    }

    @Test func gatewayStatusReplacesTheGuessedUrls() async throws {
        let s = make()
        s.client.onNetwork = {
            try AdminJSON.makeDecoder().decode(NetworkStatus.self, from: Data(TokenFixtures.network.utf8))
        }
        s.vm.setNetwork(host: "0.0.0.0")
        #expect(s.vm.baseURLs == ["https://mac.local:8000", "https://192.168.1.20:8000"])
        await s.vm.reload()
        #expect(s.vm.status?.tls.mode == .localCA && s.vm.baseURLs.first == "https://mac.local:8000")
    }

    @Test func guessedUrlsForAnInterfaceAndTheWildcard() {
        let provider = FakeInterfaces()
        #expect(
            NetworkHosts.baseURLs(host: "0.0.0.0", port: 8443, provider: provider) == [
                "https://mac.local:8443", "https://192.168.1.20:8443",
            ])
        #expect(
            NetworkHosts.baseURLs(host: "10.1.1.1", port: 8000, provider: provider) == [
                "https://mac.local:8000", "https://10.1.1.1:8000",
            ])
        #expect(NetworkHosts.baseURLs(host: "localhost", port: 8000, provider: provider) == ["http://127.0.0.1:8000"])
        let choices = NetworkHosts.choices(provider)
        #expect(choices.map(\.address) == ["0.0.0.0", "192.168.1.20"] && choices[1].title == "192.168.1.20 (en0)")
    }

    @Test func initializingTheCARunsTheBinaryAndParsesTheOutput() async {
        let output = """
            ca_certificate: /state/tls/ca.crt
            ca_sha256: AB:CD:EF
            dns: mac.local
            ip: 192.168.1.20
            """
        let s = make(results: [CommandResult(status: 0, stdout: output)])
        s.vm.extraNames = "nas.local, 10.0.0.5"
        await s.vm.initializeCA()
        #expect(
            s.runner.invocations.first == [
                "tls", "init", "--state-dir", "/state", "--name", "nas.local", "--ip", "10.0.0.5",
            ])
        #expect(s.vm.lastInit?.certificatePath == "/state/tls/ca.crt" && s.vm.lastInit?.fingerprint == "AB:CD:EF")
        #expect(s.vm.lastInit?.details == ["dns: mac.local", "ip: 192.168.1.20"] && s.vm.error == nil)
    }

    @Test func aFailingCommandShowsItsOwnText() async {
        let s = make(results: [CommandResult(status: 1, stderr: "state dir is not writable\n")])
        await s.vm.initializeCA()
        #expect(s.vm.error == ServerReason.describe("state dir is not writable").text)
        #expect(s.vm.error?.hasSuffix("\nstate dir is not writable") == true && s.vm.lastInit == nil && !s.vm.working)
    }

    @Test func missingBinaryIsReportedWithoutRunningAnything() async {
        let s = make(binary: "/nonexistent/silica")
        await s.vm.initializeCA()
        #expect(s.vm.error?.contains("not an executable") == true && s.runner.invocations.isEmpty)
    }

    @Test func caPEMComesFromTheCommandAndMustLookLikeACertificate() async throws {
        let pem = "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n"
        let ok = make(results: [CommandResult(status: 0, stdout: pem)])
        #expect(try await ok.vm.caPEM() == pem)
        #expect(ok.runner.invocations.first == ["tls", "ca", "--state-dir", "/state"])
        let bad = make(results: [CommandResult(status: 0, stdout: "nothing here")])
        await #expect(throws: AdminError.self) { _ = try await bad.vm.caPEM() }
    }

    @Test func statusTextIsShownAsPrinted() async {
        let s = make(results: [
            CommandResult(status: 0, stdout: "ca valid until 2036\nwarning: certificate expires soon\n")
        ])
        await s.vm.loadStatusText()
        #expect(s.vm.statusText == "ca valid until 2036\nwarning: certificate expires soon")
    }

    @Test func splittingExtraNames() {
        #expect(NetworkViewModel.split("a.local, 10.0.0.1  b\nc") == ["a.local", "10.0.0.1", "b", "c"])
        #expect(
            NetworkViewModel.isIP("10.0.0.1") && NetworkViewModel.isIP("fe80::1") && !NetworkViewModel.isIP("a.local"))
    }
}

@Suite(.english) struct ClientSnippetTests {
    @Test func secureSnippetsUseTheCAAndNeverARealToken() {
        let snippets = ClientSnippets.make(baseURL: "https://mac.local:8000", caFile: "ca.crt", model: "qwen")
        #expect(snippets.map(\.id) == ["curl", "python", "macos-trust"])
        let curl = snippets[0].text
        #expect(curl.contains("--cacert ca.crt") && curl.contains("https://mac.local:8000/v1/chat/completions"))
        #expect(curl.contains("$SILICA_TOKEN") && curl.contains("\"model\":\"qwen\""))
        let python = snippets[1].text
        #expect(python.contains("base_url=\"https://mac.local:8000/v1\"") && python.contains("SSL_CERT_FILE=ca.crt"))
        #expect(python.contains(ClientSnippets.tokenPlaceholder) && !python.contains("sk-silica-"))
        #expect(snippets[2].text.contains("add-trusted-cert") && !snippets[2].text.contains("sudo"))
    }

    @Test func plainLoopbackSnippetsNeedNoCA() {
        let snippets = ClientSnippets.make(baseURL: "http://127.0.0.1:8000")
        #expect(snippets.map(\.id) == ["curl", "python"])
        #expect(!snippets[0].text.contains("--cacert") && !snippets[1].text.contains("SSL_CERT_FILE"))
    }
}

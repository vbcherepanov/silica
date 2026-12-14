import Foundation
import Testing

@testable import SilicaKit

/// Runs against a real gateway; skipped unless SILICA_E2E_SOCKET and SILICA_E2E_PORT are set.
private let liveSocket = ProcessInfo.processInfo.environment["SILICA_E2E_SOCKET"]
private let livePort = ProcessInfo.processInfo.environment["SILICA_E2E_PORT"].flatMap(Int.init)

@Suite(.enabled(if: liveSocket != nil && livePort != nil), .serialized, .english) struct LiveGatewayTests {
    func client() throws -> any AdminClient {
        try DefaultAdminClientFactory().makeClient(for: .local(socketPath: liveSocket ?? ""))
    }

    @Test func overviewModelsAndRoutingDecode() async throws {
        let client = try client()
        let overview = try await client.overview()
        #expect(overview.memory.limitBytes > 0)
        let models = try await client.models()
        #expect(!models.isEmpty)
        let routing = try await client.routing()
        #expect(routing.minDwellMs >= 0)
        let result = try await client.testRouting(RoutingTestInput().request())
        #expect(result.path.isEmpty == false)
    }

    @Test func networkAndTokensDecode() async throws {
        let client = try client()
        let network = try await client.network()
        #expect(network.listen.port == livePort)
        if !network.listen.loopback {
            #expect(network.tls.mode != .none && network.tls.ca?.fingerprintSHA256.isEmpty == false)
        }
        _ = try await client.tokens()
    }

    @Test func serverRejectsAnInvalidRuleWithFieldPaths() async throws {
        let client = try client()
        var draft = RuleDraft(name: "e2e bad", use: ["no-such-model"])
        draft.when.textMatches = "(["
        do {
            _ = try await client.createRule(draft.body)
            Issue.record("the server accepted an invalid rule")
        } catch AdminError.invalidRule(_, let fields) {
            #expect(fields.contains { $0.path == "when.text_matches" })
        }
    }

    /// The model may think for minutes, so the test stops reading after a few chunks; leaving the loop cancels the request.
    @Test func chatStreamsChunksAndStopsOnCancel() async throws {
        let chat = try OpenAIChatClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: livePort ?? 0), key: nil)
        var chunks = 0
        let parameters = ChatParameters(
            model: "auto", messages: [ChatTurn(role: "user", content: "Say hi in three words.")], temperature: 0.2)
        for try await event in chat.stream(parameters) {
            if case .content = event { chunks += 1 }
            if case .reasoning = event { chunks += 1 }
            if chunks >= 5 { break }
        }
        #expect(chunks == 5)
    }

    @MainActor @Test func chatViewModelMeasuresFirstTokenAndStops() async throws {
        let endpoint = ChatEndpoint(secure: false, host: "127.0.0.1", port: livePort ?? 0)
        let chat = ChatViewModel(makeClient: { try OpenAIChatClient(endpoint: endpoint, key: nil) })
        chat.input = "Say hi in three words."
        chat.send()
        #expect(
            await waitUntil(timeout: 60) {
                (chat.messages.last?.content.count ?? 0) + (chat.messages.last?.reasoning.count ?? 0) > 20
            })
        #expect(chat.metrics.timeToFirstToken != nil || chat.messages.last?.reasoning.isEmpty == false)
        chat.stop()
        #expect(await waitUntil { !chat.sending })
        #expect(chat.error == nil)
    }
}

/// Touches the real login Keychain once, under a throwaway service name, and cleans up.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["SILICA_E2E_KEYCHAIN"] != nil), .english)
struct LiveKeychainTests {
    @Test func writeReadReplaceDelete() throws {
        let store = KeychainSecretStore(service: "dev.silica.admin.TEST-delete-me")
        let account = "test-\(UUID().uuidString.prefix(8))"
        defer { try? store.delete(account: account) }
        #expect(try store.read(account: account) == nil)
        try store.write(Secret("first-value"), account: account)
        #expect(try store.read(account: account)?.reveal() == "first-value")
        try store.write(Secret("second-value"), account: account)
        #expect(try store.read(account: account)?.reveal() == "second-value")
        try store.delete(account: account)
        #expect(try store.read(account: account) == nil)
        try store.delete(account: account)
    }
}

/// HTTPS to a gateway that serves a certificate from the local CA; needs SILICA_E2E_TLS_PORT and SILICA_E2E_CA.
private let tlsPort = ProcessInfo.processInfo.environment["SILICA_E2E_TLS_PORT"].flatMap(Int.init)
private let caPath = ProcessInfo.processInfo.environment["SILICA_E2E_CA"]

@Suite(.enabled(if: tlsPort != nil && caPath != nil), .serialized, .english) struct LiveTLSChatTests {
    @Test func localCAIsTrustedForLoopbackAndTheOtherNames() async throws {
        let pem = try #require(FileManager.default.contents(atPath: caPath ?? ""))
        for host in ["127.0.0.1", "localhost"] {
            let endpoint = ChatEndpoint(secure: true, host: host, port: tlsPort ?? 0, caCertificatePEM: pem)
            let client = try OpenAIChatClient(endpoint: endpoint, key: nil)
            do {
                for try await _ in client.stream(ChatParameters(model: "auto", messages: [], temperature: 0.7)) {
                    break
                }
            } catch let error as ChatError {
                // Without a token the gateway answers 401: the TLS handshake itself worked.
                #expect("\(error)".contains("401") || "\(error)".lowercased().contains("unauthor"), "\(host): \(error)")
            }
        }
    }
}

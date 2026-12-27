import Foundation
import Testing

@testable import SilicaKit

/// Runs against a real gateway that has the hub routes; skipped unless SILICA_E2E_HUB_SOCKET is set. The gateway's
/// models folder must be a scratch folder: the test installs one tiny public repository (a few MB) into it.
private let hubSocket = ProcessInfo.processInfo.environment["SILICA_E2E_HUB_SOCKET"]
private let tinyRepo =
    ProcessInfo.processInfo.environment["SILICA_E2E_HUB_REPO"] ?? "HuggingFaceM4/tiny-random-LlamaForCausalLM"

@Suite(.enabled(if: hubSocket != nil), .serialized, .english) struct LiveHubTests {
    func client() throws -> any AdminClient {
        try DefaultAdminClientFactory().makeClient(for: .local(socketPath: hubSocket ?? ""))
    }

    @Test func statusFeaturedSearchAndDetailDecode() async throws {
        let hub = try client().hub
        let status = try await hub.status()
        #expect(status.downloadsEnabled && status.modelsDir?.isEmpty == false && !status.baseURL.isEmpty)
        let featured = try await hub.featured()
        #expect(!featured.models.isEmpty && featured.models.allSatisfy { !$0.model.id.isEmpty })
        let page = try await hub.search(HubSearchQuery(text: "tiny-random-LlamaForCausalLM", limit: 5))
        #expect(page.results.contains { $0.id == tinyRepo })
        let chat = try await hub.search(HubSearchQuery(kind: .chat, format: .mlx, sort: .likes, limit: 3))
        #expect(!chat.results.isEmpty && chat.results.allSatisfy { $0.kind == .chat })
        let detail = try await hub.detail(repo: tinyRepo, revision: nil)
        #expect(detail.model.id == tinyRepo && detail.commit?.count == 40 && !detail.files.isEmpty)
        #expect(detail.files.contains { $0.path == "config.json" })
    }

    @Test func gatewayErrorsMapToHubErrors() async throws {
        let hub = try client().hub
        // Without a token the hub cannot tell a missing repository from a private one.
        do {
            _ = try await hub.detail(repo: "silica-no-such-owner/no-such-repo-x", revision: nil)
            Issue.record("expected a failure")
        } catch HubError.notFound {
        } catch HubError.notFoundOrPrivate {
        } catch HubError.authRequired {
        }
        await #expect(throws: HubError.downloadNotFound) { try await hub.pause(id: "dl_0000000000000000") }
        let token = try await hub.tokenStatus()
        #expect(token.source == .none || token.source == .file || token.source == .env)
    }

    /// The whole path of a real download: start, pause, resume, events and polling, completion, installed model.
    @Test @MainActor func tinyRepositoryDownloadsPausesResumesAndAppears() async throws {
        let admin = try client()
        let hub = admin.hub
        let catalog = CatalogViewModel(hub: { hub }, memory: { nil })
        let downloads = DownloadsViewModel(hub: { hub })
        catalog.onStarted = { downloads.merge($0) }
        var completed: [Download] = []
        downloads.onCompleted = { completed.append($0) }

        // SSE: a `downloads` event must arrive while the job is active.
        let sawEvent = LockedBox(false)
        let listener = Task {
            do {
                for try await event in admin.events() {
                    if case .downloads(let list) = event, !list.isEmpty { sawEvent.value = true }
                }
            } catch {}
        }
        defer { listener.cancel() }

        await catalog.load()
        #expect(catalog.availability == .ready && catalog.downloadsEnabled)
        catalog.text = "tiny-random-LlamaForCausalLM"
        #expect(await waitUntil(timeout: 20) { catalog.results.contains { $0.id == tinyRepo } })
        let row = try #require(catalog.results.first { $0.id == tinyRepo })

        await catalog.open(row)
        #expect(await waitUntil(timeout: 20) { catalog.detail?.loadedDetail != nil })
        // A fresh folder name keeps the test repeatable on the same scratch folder.
        let folder = "e2e-\(UUID().uuidString.prefix(8).lowercased())"
        catalog.setFolderName(folder)
        let gate = try #require(catalog.gate)
        #expect(gate.block == nil, "\(gate)")
        #expect(await catalog.startDownload())
        let id = try #require(downloads.downloads.first { $0.repo == tinyRepo }?.id)
        #expect(downloads.hasActive || downloads.downloads.first?.state == .completed)

        await downloads.pause(id)
        let afterPause = downloads.downloads.first { $0.id == id }
        if afterPause?.state == .paused {
            #expect(downloads.failures[id] == nil)
            await downloads.resume(id)
            #expect(downloads.downloads.first { $0.id == id }?.state != .paused)
        }

        #expect(await waitUntil(timeout: 90) { downloads.downloads.first { $0.id == id }?.state == .completed })
        let done = try #require(downloads.downloads.first { $0.id == id })
        #expect(done.installedAs == folder && done.doneBytes == done.totalBytes && done.totalBytes > 0)
        #expect(completed.map(\.id) == [id])
        #expect(await waitUntil(timeout: 10) { sawEvent.value })

        let models = try await admin.models()
        #expect(models.contains { $0.id == done.installedAs })
        #expect(catalog.installedNow[tinyRepo] == nil)

        await downloads.remove(id)
        #expect(downloads.failures[id] == nil && !downloads.downloads.contains { $0.id == id })
    }
}

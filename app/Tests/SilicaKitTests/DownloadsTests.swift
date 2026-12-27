import Foundation
import Testing

@testable import SilicaKit

@MainActor
private func makeDownloads(_ hub: FakeHub, sleeper: InstantSleeper = InstantSleeper()) -> DownloadsViewModel {
    DownloadsViewModel(hub: { hub }, sleep: sleeper.sleep)
}

@MainActor @Suite(.english) struct DownloadsStateTests {
    @Test func theFirstLookReadsTheServerAndAnnouncesNothing() async {
        let hub = FakeHub()
        hub.onDownloads = { [hubDownload("a", state: .completed, installedAs: "a"), hubDownload("b", state: .paused)] }
        let downloads = makeDownloads(hub)
        var completed: [String] = []
        downloads.onCompleted = { completed.append($0.id) }
        await downloads.refresh()
        #expect(downloads.loaded && downloads.availability == .ready && downloads.downloads.count == 2)
        #expect(completed.isEmpty && !downloads.hasActive && downloads.hasFinished)
        #expect(downloads.summary == nil && !downloads.isPolling)
    }

    @Test func eventsMoveADownloadThroughItsStatesAndCompletionIsAnnouncedOnce() {
        let downloads = makeDownloads(FakeHub())
        var completed: [Download] = []
        downloads.onCompleted = { completed.append($0) }
        downloads.apply([hubDownload("a", state: .queued, total: 100, done: 0)])
        #expect(downloads.downloads.first?.state == .queued && downloads.hasActive)
        downloads.apply([hubDownload("a", state: .running, total: 100, done: 40)])
        #expect(downloads.downloads.first?.doneBytes == 40)
        downloads.apply([hubDownload("a", state: .completed, total: 100, done: 100, installedAs: "model-a")])
        downloads.apply([hubDownload("a", state: .completed, total: 100, done: 100, installedAs: "model-a")])
        #expect(completed.map(\.id) == ["a"] && completed.first?.installedAs == "model-a")
        #expect(downloads.announcement == "model is installed." && !downloads.hasActive)
    }

    @Test func aDownloadThatFailsAndIsRetriedCanStillComplete() {
        let downloads = makeDownloads(FakeHub())
        var completed = 0
        downloads.onCompleted = { _ in completed += 1 }
        downloads.apply([hubDownload("a", state: .running)])
        downloads.apply([hubDownload("a", state: .failed)])
        downloads.apply([hubDownload("a", state: .queued)])
        downloads.apply([hubDownload("a", state: .completed, installedAs: "a")])
        #expect(completed == 1)
    }

    @Test func summaryAndRemainingBytesCountOnlyWhatMoves() {
        let downloads = makeDownloads(FakeHub())
        downloads.apply([
            hubDownload("a", repo: "o/alpha", state: .running, total: 1000, done: 250),
            hubDownload("b", repo: "o/beta", state: .queued, total: 500, done: 0),
            hubDownload("c", repo: "o/gamma", state: .paused, total: 9000, done: 10),
            hubDownload("d", repo: "o/delta", state: .completed, total: 100, done: 100),
        ])
        let summary = downloads.summary
        #expect(summary?.count == 2 && summary?.doneBytes == 250 && summary?.totalBytes == 1500)
        #expect(summary?.speedBps == 50 && summary?.names == ["alpha", "beta"])
        #expect(summary?.title == "2 models downloading")
        #expect(downloads.remainingBytes == 1250)
        #expect(downloads.download(forRepo: "o/gamma")?.state == .paused)
        #expect(downloads.download(forRepo: "o/delta") == nil)
    }

    @Test func oneDownloadIsNamedInTheSummary() {
        let downloads = makeDownloads(FakeHub())
        downloads.apply([hubDownload("a", repo: "o/alpha", total: 2 << 30, done: 1 << 30)])
        #expect(downloads.summary?.title == "Downloading alpha")
        #expect(downloads.summary?.detail == "1.00 GiB of 2.00 GiB · 50 B/s")
    }

    @Test func orderPutsMovingFirst() {
        let list = [
            hubDownload("1", state: .completed), hubDownload("2", state: .failed), hubDownload("3", state: .paused),
            hubDownload("4", state: .queued), hubDownload("5", state: .running), hubDownload("6", state: .running),
        ]
        #expect(DownloadText.ordered(list).map(\.id) == ["5", "6", "4", "3", "2", "1"])
    }

    @Test func oldAndUnreachableServersAreStates() async {
        let hub = FakeHub()
        hub.onDownloads = { throw HubError.unsupported }
        let downloads = makeDownloads(hub)
        await downloads.refresh()
        #expect(downloads.availability == .unsupported && downloads.downloads.isEmpty)
        hub.onDownloads = { throw HubError.admin(.transport(.connectFailed("refused"))) }
        await downloads.refresh()
        #expect(downloads.availability == .unreachable("Could not connect: refused"))
        hub.onDownloads = { throw HubError.admin(.server(status: 500, code: "http", message: "HTTP 500")) }
        await downloads.refresh()
        guard case .failed = downloads.availability else {
            Issue.record("expected failed, got \(downloads.availability)")
            return
        }
    }

    @Test func resetForgetsTheListAndTheirStates() {
        let downloads = makeDownloads(FakeHub())
        downloads.apply([hubDownload("a", state: .running)])
        downloads.reset()
        #expect(downloads.downloads.isEmpty && !downloads.loaded && downloads.availability == .unknown)
        var completed = 0
        downloads.onCompleted = { _ in completed += 1 }
        downloads.apply([hubDownload("a", state: .completed)])
        #expect(completed == 0)
    }
}

@MainActor @Suite(.english) struct DownloadsPollingTests {
    @Test func pollingTakesOverWhenTheStreamIsNotLive() async {
        let hub = FakeHub()
        let step = LockedBox(0)
        hub.onDownloads = {
            step.value += 1
            switch step.value {
            case 1: return [hubDownload("a", state: .running, total: 100, done: 10)]
            case 2: return [hubDownload("a", state: .running, total: 100, done: 60)]
            default: return [hubDownload("a", state: .completed, total: 100, done: 100, installedAs: "a")]
            }
        }
        let sleeper = InstantSleeper()
        let downloads = makeDownloads(hub, sleeper: sleeper)
        var completed: [String] = []
        downloads.onCompleted = { completed.append($0.id) }
        await downloads.refresh()
        #expect(downloads.isPolling && downloads.downloads.first?.doneBytes == 10)
        #expect(await waitUntil { completed == ["a"] })
        #expect(await waitUntil { !downloads.isPolling })
        #expect(sleeper.delays.first == DownloadsViewModel.pollSeconds)
        #expect(step.value == 3)
    }

    @Test func aLiveStreamNeedsNoPolling() async {
        let hub = FakeHub()
        let calls = LockedBox(0)
        hub.onDownloads = {
            calls.value += 1
            return [hubDownload("a", state: .running)]
        }
        let downloads = makeDownloads(hub)
        downloads.setStreamLive(true)
        await downloads.refresh()
        #expect(!downloads.isPolling)
        #expect(await waitUntil { calls.value >= 2 })
        let seen = calls.value
        try? await Task.sleep(for: .milliseconds(40))
        #expect(calls.value == seen)
    }

    @Test func whenTheStreamBecomesLiveTheListIsReadOnceAndPollingStops() async {
        let hub = FakeHub()
        let calls = LockedBox(0)
        hub.onDownloads = {
            calls.value += 1
            return [hubDownload("a", state: .running)]
        }
        let downloads = makeDownloads(hub)
        await downloads.refresh()
        #expect(downloads.isPolling)
        downloads.setStreamLive(true)
        #expect(!downloads.isPolling)
        #expect(await waitUntil { calls.value >= 2 })
        let seen = calls.value
        try? await Task.sleep(for: .milliseconds(40))
        #expect(calls.value == seen)
    }

    @Test func anAnswerOvertakenByAnEventIsDropped() async {
        let hub = FakeHub()
        let latch = Latch()
        hub.onDownloads = {
            await latch.wait()
            return [hubDownload("a", state: .running, total: 100, done: 10)]
        }
        let downloads = makeDownloads(hub)
        let read = Task { await downloads.refresh() }
        #expect(await waitUntil { hub.calls == ["downloads"] })
        downloads.apply([hubDownload("a", state: .completed, total: 100, done: 100)])
        await latch.release()
        await read.value
        #expect(downloads.downloads.first?.state == .completed && !downloads.isPolling)
    }

    @Test func aFailingPollStopsAndSaysSo() async {
        let hub = FakeHub()
        let calls = LockedBox(0)
        hub.onDownloads = {
            calls.value += 1
            if calls.value > 1 { throw HubError.admin(.transport(.timeout)) }
            return [hubDownload("a", state: .running)]
        }
        let downloads = makeDownloads(hub)
        await downloads.refresh()
        #expect(await waitUntil { !downloads.isPolling })
        guard case .failed = downloads.availability else {
            Issue.record("expected failed, got \(downloads.availability)")
            return
        }
    }
}

@MainActor @Suite(.english) struct DownloadActionTests {
    @Test func pauseAndResumeUseTheServersAnswer() async {
        let hub = FakeHub()
        hub.onAction = { id, name in hubDownload(id, state: name == "pause" ? .paused : .running) }
        let downloads = makeDownloads(hub)
        downloads.apply([hubDownload("a", state: .running)])
        await downloads.pause("a")
        #expect(downloads.downloads.first?.state == .paused && hub.calls.contains("pause a"))
        await downloads.resume("a")
        #expect(downloads.downloads.first?.state == .running && downloads.pending.isEmpty)
    }

    @Test func retryOfAFailedDownloadIsAResume() async {
        let hub = FakeHub()
        hub.onAction = { id, _ in hubDownload(id, state: .queued) }
        let downloads = makeDownloads(hub)
        downloads.apply([hubDownload("a", state: .failed)])
        await downloads.retry("a")
        #expect(hub.calls == ["resume a"] && downloads.downloads.first?.state == .queued)
    }

    @Test func cancelWaitsForConfirmation() async {
        let hub = FakeHub()
        hub.onAction = { id, _ in hubDownload(id, state: .cancelled) }
        let downloads = makeDownloads(hub)
        let download = hubDownload("a", state: .running)
        downloads.apply([download])
        downloads.requestCancel(download)
        #expect(hub.calls.isEmpty && downloads.cancelRequest == download)
        downloads.dismissCancel()
        await downloads.confirmCancel()
        #expect(hub.calls.isEmpty)
        downloads.requestCancel(download)
        await downloads.confirmCancel()
        #expect(hub.calls == ["cancel a"] && downloads.cancelRequest == nil)
        #expect(downloads.downloads.first?.state == .cancelled)
    }

    @Test func aRefusedActionShowsTheReasonAndKeepsTheRow() async {
        let hub = FakeHub()
        hub.onAction = { _, _ in throw HubError.conflict(message: "download is completed") }
        let downloads = makeDownloads(hub)
        downloads.apply([hubDownload("a", state: .running)])
        await downloads.pause("a")
        #expect(downloads.failures["a"] != nil && downloads.downloads.count == 1)
        downloads.dismissFailure("a")
        #expect(downloads.failures["a"] == nil)
    }

    @Test func aDownloadTheServerForgotRefreshesTheList() async {
        let hub = FakeHub()
        hub.onAction = { _, _ in throw HubError.downloadNotFound }
        hub.onDownloads = { [] }
        let downloads = makeDownloads(hub)
        downloads.apply([hubDownload("a", state: .paused)])
        await downloads.resume("a")
        #expect(downloads.downloads.isEmpty)
        #expect(downloads.failures["a"] == "The server no longer knows this download.")
    }

    @Test func removeAndClearForgetFinishedOnes() async {
        let hub = FakeHub()
        hub.onRemove = { _ in }
        hub.onClear = { 2 }
        let downloads = makeDownloads(hub)
        downloads.apply([
            hubDownload("a", state: .completed), hubDownload("b", state: .cancelled), hubDownload("c", state: .paused),
        ])
        await downloads.remove("a")
        #expect(downloads.downloads.map(\.id) == ["b", "c"])
        await downloads.clearFinished()
        #expect(downloads.downloads.map(\.id) == ["c"] && hub.calls == ["remove a", "clear"])
    }

    @Test func aFailedRemoveIsReported() async {
        let hub = FakeHub()
        hub.onRemove = { _ in throw HubError.conflict(message: "x") }
        let downloads = makeDownloads(hub)
        downloads.apply([hubDownload("a", state: .completed)])
        await downloads.remove("a")
        #expect(downloads.failures["a"] != nil && downloads.downloads.count == 1)
    }

    @Test func startedDownloadJoinsTheList() {
        let downloads = makeDownloads(FakeHub())
        downloads.merge(hubDownload("a", state: .queued))
        downloads.merge(hubDownload("a", state: .running))
        downloads.merge(hubDownload("b", state: .queued))
        #expect(downloads.downloads.map(\.state) == [.running, .queued])
    }
}

@Suite(.english) struct DownloadTextTests {
    @Test func statesReadInPlainWords() {
        func text(_ download: Download) -> String { DownloadText.state(download) }
        #expect(text(hubDownload("a", state: .queued)) == "Waiting in the queue")
        #expect(text(hubDownload("a", state: .running)) == "Downloading")
        #expect(text(hubDownload("a", state: .paused)) == "Paused")
        #expect(text(hubDownload("a", state: .completed)) == "Installed")
        var interrupted = hubDownload("a", state: .paused)
        interrupted.interrupted = true
        #expect(text(interrupted) == "Paused when the server stopped")
        var waiting = hubDownload("a", state: .running)
        waiting.phase = .waiting
        waiting.attempt = 2
        #expect(text(waiting) == "Waiting to retry (attempt 2)")
        waiting.phase = .verifying
        #expect(text(waiting) == "Checking files")
    }

    @Test func figuresAreOnlyShownWhenTheyMeanSomething() {
        let moving = hubDownload("a", state: .running, total: 4 << 30, done: 1 << 30)
        #expect(DownloadText.bytes(moving) == "1.00 GiB of 4.00 GiB")
        #expect(DownloadText.progress(moving) == 0.25)
        #expect(DownloadText.speed(moving) == "50 B/s" && DownloadText.eta(moving) == "2.00 s left")
        var verifying = moving
        verifying.phase = .verifying
        #expect(DownloadText.speed(verifying) == nil)
        let unknownTotal = hubDownload("a", state: .running, total: 0, done: 5 << 20)
        #expect(DownloadText.bytes(unknownTotal) == "5.00 MiB" && DownloadText.progress(unknownTotal) == nil)
        #expect(DownloadText.speed(hubDownload("a", state: .paused)) == nil)
    }

    @Test(arguments: [
        ("insufficient_disk", "Not enough free disk space."),
        ("io_error", "The server could not write the files to the models folder."),
        (
            "gated_repo",
            "This model is gated. Accept its licence on huggingface.co, then add an access token in Settings, Server."
        ),
        ("hub_unavailable", "Hugging Face cannot be reached. Check the network connection and try again."),
        (
            "target_exists",
            "A model with this folder name is already installed. Choose another folder name to install this one next to it."
        ),
    ])
    func failuresAreLocalised(code: String, text: String) {
        #expect(DownloadText.failure(DownloadError(code: code, message: "raw")) == text)
    }

    @Test func spokenRowCarriesNameStateProgressAndFailure() {
        let moving = hubDownload("a", repo: "o/alpha", state: .running, total: 100, done: 50)
        #expect(DownloadText.spoken(moving) == "alpha, Downloading, 50%, 50 B/s, 2.00 s left")
        var failed = hubDownload("b", repo: "o/beta", state: .failed)
        failed.error = DownloadError(code: "checksum_mismatch", message: "x")
        #expect(DownloadText.spoken(failed).hasPrefix("beta, Failed, "))
    }
}

@MainActor @Suite(.english) struct HubTokenTests {
    private func make(_ hub: FakeHub) -> HubTokenViewModel { HubTokenViewModel(hub: { hub }) }

    @Test func statusIsReadWithoutTheValue() async {
        let hub = FakeHub()
        hub.onTokenStatus = { HubTokenStatus(configured: true, source: .env) }
        let token = make(hub)
        await token.refresh()
        #expect(token.phase == .ready && token.status == HubTokenStatus(configured: true, source: .env))
    }

    @Test func theValueGoesToTheServerTrimmedAndNowhereElse() async {
        let hub = FakeHub()
        let secret = "hf_AbCdEf0123456789"
        hub.onSetToken = { _ in HubTokenStatus(configured: true, source: .file) }
        let token = make(hub)
        var changed = 0
        token.onChanged = { changed += 1 }
        #expect(await token.save(Secret("  \(secret)\n")))
        #expect(hub.sentTokens == [secret] && changed == 1)
        #expect(token.status == HubTokenStatus(configured: true, source: .file) && token.error == nil)
        let mirror = String(reflecting: token)
        #expect(!mirror.contains(secret) && !token.announcement.contains(secret))
    }

    @Test func emptyOrSpacedTokensNeverLeaveTheApp() async {
        let hub = FakeHub()
        let token = make(hub)
        #expect(await token.save(Secret("   ")) == false)
        #expect(token.error == "Paste a token first.")
        #expect(await token.save(Secret("hf_abc def")) == false)
        #expect(token.error == "This is not a valid Hugging Face token.")
        #expect(hub.sentTokens.isEmpty)
    }

    @Test func aRejectedTokenIsNotEchoed() async {
        let hub = FakeHub()
        let secret = "hf_Rejected9999"
        hub.onSetToken = { _ in throw HubError.invalidToken }
        let token = make(hub)
        #expect(await token.save(Secret(secret)) == false)
        #expect(token.error == "This is not a valid Hugging Face token.")
        #expect(!(token.error ?? "").contains(secret))
        #expect(token.status == nil)
    }

    @Test func removeUsesTheServer() async {
        let hub = FakeHub()
        hub.onDeleteToken = { HubTokenStatus(configured: false, source: .none) }
        let token = make(hub)
        #expect(await token.remove())
        #expect(token.status?.configured == false && hub.calls == ["deleteToken"])
    }

    @Test func statesWhenTheServerCannotHelp() async {
        let hub = FakeHub()
        hub.onTokenStatus = { throw HubError.unsupported }
        let token = make(hub)
        await token.refresh()
        #expect(token.phase == .unsupported)
        hub.onTokenStatus = { throw HubError.admin(.transport(.connectFailed("x"))) }
        await token.refresh()
        #expect(token.phase == .unreachable("Could not connect: x"))
        token.reset()
        #expect(token.phase == .unknown && token.status == nil)
    }
}

@MainActor @Suite(.english, .serialized) struct HubWiringTests {
    @Test func streamEventsFeedDownloadsAndAFinishedOneRefreshesTheLibrary() async throws {
        let client = StubClient()
        let hub = FakeHub()
        hub.onDownloads = { [hubDownload("a", repo: "acme/model", state: .running, total: 100, done: 10)] }
        client.hubClient = hub
        client.onOverview = { try makeOverview() }
        client.onModels = { [] }
        client.onTokens = { TokenList(tokens: []) }
        client.onEvents = {
            AsyncThrowingStream { continuation in
                continuation.yield(.opened)
                continuation.yield(
                    .downloads([hubDownload("a", repo: "acme/model", state: .running, total: 100, done: 60)]))
                continuation.yield(
                    .downloads([
                        hubDownload(
                            "a", repo: "acme/model", state: .completed, total: 100, done: 100, installedAs: "model-dir")
                    ]))
            }
        }
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-hub-\(UUID().uuidString.prefix(6)).sock")
        await app.connect()
        #expect(await waitUntil { app.downloads.downloads.first?.state == .completed })
        #expect(await waitUntil { app.catalog.installedNow["acme/model"] == "model-dir" })
        #expect(await waitUntil { app.library.scanned })
        app.disconnect()
    }

    @Test func aStartedDownloadAppearsInTheList() async throws {
        let client = StubClient()
        let hub = FakeHub()
        client.hubClient = hub
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-hub-\(UUID().uuidString.prefix(6)).sock")
        app.catalog.onStarted?(hubDownload("n", state: .queued))
        #expect(app.downloads.downloads.map(\.id) == ["n"])
    }

    @Test func hubTokenChangeRereadsTheCatalogStatus() async throws {
        let client = StubClient()
        let hub = try readyHub()
        client.hubClient = hub
        hub.onSetToken = { _ in HubTokenStatus(configured: true, source: .file) }
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-hub-\(UUID().uuidString.prefix(6)).sock")
        await app.connect()
        await app.catalog.load()
        let before = hub.calls.filter { $0 == "status" }.count
        #expect(await app.hubToken.save(Secret("hf_abc")))
        #expect(await waitUntil { hub.calls.filter { $0 == "status" }.count == before + 1 })
        app.disconnect()
    }

    @Test func theServersModelsFolderFeedsTheLibraryWhenTheAppHasNone() async throws {
        let client = StubClient()
        let hub = try readyHub()
        client.hubClient = hub
        let overview = try makeOverview()
        client.onOverview = { overview }
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies(),
            socketOverride: NSTemporaryDirectory() + "silica-hub-\(UUID().uuidString.prefix(6)).sock")
        #expect(!app.library.hasRoots && app.libraryFolderFromServer == nil)
        await app.connect()
        #expect(await waitUntil { app.serverModelsDir != nil })
        #expect(app.library.hasRoots)
        #expect(app.libraryFolderFromServer == app.serverModelsDir)
        app.disconnect()
        #expect(await waitUntil { app.serverModelsDir == nil })
    }
}

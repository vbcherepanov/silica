import Foundation
import Testing

@testable import SilicaKit

@MainActor
@Suite(.english) struct ServerSettingsViewModelTests {
    func make(_ settings: ServeSettings = ServeSettings(), readiness: NetworkReadiness = NetworkReadiness())
        -> (ServerSettingsViewModel, InMemoryServeStore)
    {
        let store = InMemoryServeStore(settings)
        return (ServerSettingsViewModel(store: store, readiness: { readiness }), store)
    }

    @Test func loopbackNeedsNothing() {
        let (vm, _) = make()
        #expect(ServeArguments.exposureRequirements(vm.draft, readiness: NetworkReadiness()).isEmpty)
    }

    @Test func networkNeedsACertificateSourceAndAToken() {
        var settings = ServeSettings()
        settings.host = "0.0.0.0"
        let none = ServeArguments.exposureRequirements(settings, readiness: NetworkReadiness())
        #expect(none.map(\.satisfied) == [false, false])
        let ca = ServeArguments.exposureRequirements(
            settings, readiness: NetworkReadiness(localCAReady: true, usableTokens: 0))
        #expect(ca.map(\.satisfied) == [true, false])
        let both = ServeArguments.exposureRequirements(
            settings, readiness: NetworkReadiness(localCAReady: true, usableTokens: 1))
        #expect(both.allSatisfy { $0.satisfied })
        settings.tlsCertFile = "/c.pem"
        settings.tlsKeyFile = "/k.pem"
        let own = ServeArguments.exposureRequirements(settings, readiness: NetworkReadiness(usableTokens: 2))
        #expect(own.allSatisfy { $0.satisfied })
    }

    @Test func halfACertificatePairIsRefused() {
        var settings = ServeSettings()
        settings.host = "0.0.0.0"
        settings.tlsCertFile = "/c.pem"
        let items = ServeArguments.exposureRequirements(
            settings, readiness: NetworkReadiness(localCAReady: true, usableTokens: 1))
        #expect(items.first { $0.id == "tls" }?.satisfied == false)
    }

    @Test func saveRefusesNetworkModeUntilReady() {
        let (vm, store) = make()
        vm.draft.host = "0.0.0.0"
        var saved = 0
        vm.onSaved = { saved += 1 }
        vm.save()
        #expect(vm.error?.contains("token") == true && store.load().host == "127.0.0.1" && saved == 0)

        let (ready, readyStore) = make(readiness: NetworkReadiness(localCAReady: true, usableTokens: 1))
        ready.draft.host = "0.0.0.0"
        ready.onSaved = { saved += 1 }
        ready.save()
        #expect(ready.error == nil && readyStore.load().host == "0.0.0.0" && saved == 1)
    }

    @Test func planCarriesOwnCertificateAndNetworksButNoKeys() throws {
        var settings = ServeSettings()
        settings.host = "0.0.0.0"
        settings.tlsCertFile = "/c.pem"
        settings.tlsKeyFile = "/k.pem"
        settings.allowCIDRs = ["10.0.0.0/8"]
        let plan = try ServeArguments.plan(
            settings: settings, adminSocket: "/s.sock", readiness: NetworkReadiness(usableTokens: 1))
        let args = plan.arguments
        #expect(args.contains("-tls-cert") && args.contains("-tls-key") && args.contains("-allow-cidr"))
        #expect(!args.contains("-api-key") && !args.contains("-config") && !args.contains("-tls-self-signed"))
        #expect(!args.contains("-admin-remote") && !args.contains("-admin-key"))
    }

    @Test func planForNetworkWithoutTokensThrowsWithTheFix() {
        var settings = ServeSettings()
        settings.host = "0.0.0.0"
        do {
            _ = try ServeArguments.plan(
                settings: settings, adminSocket: "", readiness: NetworkReadiness(localCAReady: true))
            Issue.record("expected an error")
        } catch let error as ServeSettingsError {
            guard case .notReady(let missing) = error else { Issue.record("\(error)"); return }
            #expect(missing.count == 1 && missing[0].contains("token"))
        } catch {
            Issue.record("\(error)")
        }
    }

    @Test func invalidPortIsNotSaved() {
        let (vm, store) = make()
        vm.draft.port = 70_000
        vm.save()
        #expect(vm.error == ServeSettingsError.invalidPort.errorDescription && store.load().port == 8000)
    }

    @Test func allowedHostsAreNormalisedAndSaved() {
        let (vm, store) = make()
        var saved = 0
        vm.onSaved = { saved += 1 }
        vm.allowedHostsText = "Host.Docker.Internal mac.local, host.docker.internal"
        vm.save()
        #expect(vm.error == nil && saved == 1)
        #expect(store.load().allowedHosts == ["host.docker.internal", "mac.local"])
        #expect(vm.allowedHostsText == "host.docker.internal, mac.local")
        #expect(vm.message == "Server settings saved. Restart the server to apply them.")
    }

    @Test func allowedHostsStartFromTheStoredList() {
        var settings = ServeSettings()
        settings.allowedHosts = ["a.test", "b.test"]
        let (vm, _) = make(settings)
        #expect(vm.allowedHostsText == "a.test, b.test")
    }

    @Test func invalidAllowedHostIsNotSaved() {
        var settings = ServeSettings()
        settings.allowedHosts = ["keep.test"]
        let (vm, store) = make(settings)
        var saved = 0
        vm.onSaved = { saved += 1 }
        vm.allowedHostsText = "ok.test http://bad.test"
        vm.save()
        #expect(vm.error == ServeSettingsError.invalidAllowedHost("http://bad.test").errorDescription)
        #expect(vm.error?.contains("http://bad.test") == true && vm.message == nil)
        #expect(store.load().allowedHosts == ["keep.test"] && saved == 0)
    }

    @Test func modelDirectoriesAreDeduplicated() {
        let (vm, _) = make()
        vm.addModelDirectory(" /m ")
        vm.addModelDirectory("/m")
        vm.addModelDirectory("  ")
        #expect(vm.draft.modelDirs == ["/m"])
        vm.removeModelDirectory("/m")
        #expect(vm.draft.modelDirs.isEmpty)
    }

    @Test func serverIsNeverStartedAtLaunchByDefault() async {
        let spy = SpyLauncher()
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: StubClient()), dependencies: testDependencies(launcher: spy),
            socketOverride: "/tmp/silica-never.sock")
        await app.launch()
        #expect(spy.launches == 0 && app.server.state == .stopped)
        app.disconnect()
    }

    @Test func launchSettingStartsTheServerAndFailureIsShown() async {
        var settings = ServeSettings()
        settings.startServerOnLaunch = true
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: StubClient()),
            dependencies: testDependencies(store: InMemoryServeStore(settings)),
            socketOverride: "/tmp/silica-never.sock")
        await app.launch()
        guard case .failed(let message) = app.server.state else { Issue.record("state \(app.server.state)"); return }
        #expect(message.contains("silica"))
        app.disconnect()
    }

    @Test func menuSummaryCarriesSwapGrowthAndServerState() throws {
        var overview = try makeOverview()
        overview.memory.engineSwappedBytes = 300
        overview.memory.swapLimitBytes = 1000
        let summary = MenuSummary(overview: overview, models: [], status: .live, server: .attached)
        #expect(summary.swapGrowthBytes == 300 && summary.swapLimitBytes == 1000 && summary.server == .attached)
    }
}

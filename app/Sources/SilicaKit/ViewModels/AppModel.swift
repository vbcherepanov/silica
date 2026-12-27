import Foundation
import os
import Observation

/// Stopping or restarting the server cancels running requests; every entry point asks under the same rule.
public enum ServerAction: Equatable, Sendable {
    case stop, restart

    public static func needsConfirmation(runningRequests: Int) -> Bool { runningRequests > 0 }
}

public struct ServerActionPrompt: Equatable, Sendable, Identifiable {
    public var action: ServerAction
    public var runningRequests: Int
    public var id: String { "\(action)" }
}

public enum AppSection: String, CaseIterable, Identifiable, Sendable {
    case overview, models, library, limits, rules, requests, tokens, network, tryOut = "try", server
    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .overview: Strings.navOverview
        case .models: Strings.navModels
        case .library: Loc.tr("Library")
        case .limits: Loc.tr("Limits")
        case .rules: Loc.tr("Rules")
        case .tokens: Loc.tr("Tokens")
        case .network: Loc.tr("Network")
        case .requests: Strings.navRequests
        case .tryOut: Loc.tr("Try")
        case .server: Loc.tr("Server")
        }
    }
}

/// The two halves of the Library screen: the folders on this Mac, and the hub catalog.
public enum LibraryTab: String, CaseIterable, Identifiable, Sendable {
    case local, catalog

    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .local: Loc.tr("On this Mac")
        case .catalog: Loc.tr("Catalog")
        }
    }
}

/// The tabs of the Settings window, so a banner can open the right one.
public enum SettingsTab: String, Sendable, Hashable {
    case general, connection, server, about
}

/// Installing an update stops the server and cancels what it is running; asked before it starts.
public struct UpdatePrompt: Equatable, Sendable {
    public var runningRequests: Int
}

/// What the quit dialog asks when the app is closed while it watches a server it did not start.
public struct QuitPrompt: Equatable, Sendable {
    /// Models that hold memory in the server (ready or loading), sorted by id.
    public var loadedModels: [String]
}

/// Client used when the settings are invalid or the client cannot be built: every call reports why.
struct UnavailableClient: AdminClient {
    let error: AdminError

    func overview() async throws -> Overview { throw error }
    func models() async throws -> [Model] { throw error }
    func requests(limit: Int) async throws -> [RequestRecord] { throw error }
    func load(modelID: String) async throws -> ModelState { throw error }
    func unload(modelID: String, force: Bool) async throws -> ModelState { throw error }
    func pin(modelID: String, pinned: Bool) async throws -> Model { throw error }
    func makeDefault(modelID: String) async throws -> Model { throw error }
    func activate(modelID: String) async throws -> ModelState { throw error }
    func rescan() async throws -> RescanResult { throw error }
    func routing() async throws -> RoutingState { throw error }
    func createRule(_ body: RuleBody) async throws -> RoutingRule { throw error }
    func replaceRule(id: String, _ body: RuleBody) async throws -> RoutingRule { throw error }
    func deleteRule(id: String) async throws { throw error }
    func setRuleOrder(_ order: [String]) async throws -> [RoutingRule] { throw error }
    func setRoutingEnabled(_ enabled: Bool) async throws -> Bool { throw error }
    func testRouting(_ request: RoutingTestRequest) async throws -> RoutingTestResult { throw error }
    func network() async throws -> NetworkStatus { throw error }
    func tokens() async throws -> TokenList { throw error }
    func createToken(_ spec: TokenSpec) async throws -> IssuedToken { throw error }
    func revokeToken(id: String) async throws -> TokenInfo { throw error }
    func rotateToken(id: String, overlap: String?) async throws -> IssuedToken { throw error }
    func limits() async throws -> LimitsSnapshot { throw error }
    func setGlobalLimits(_ patch: GlobalLimitsPatch) async throws -> GlobalLimitsChange { throw error }
    func resetGlobalLimits() async throws -> GlobalLimitsChange { throw error }
    func setModelLimits(id: String, _ patch: ModelLimitsPatch) async throws -> ModelLimitsChange { throw error }
    func resetModelLimits(id: String) async throws -> ModelLimitsChange { throw error }
    func resetCalibration() async throws -> LimitsSnapshot { throw error }
    func responseCache() async throws -> ResponseCacheStats { throw error }
    func setResponseCacheSettings(_ patch: ResponseCachePatch) async throws -> ResponseCacheSettings { throw error }
    func clearResponseCache(kind: String?, model: String?) async throws -> ResponseCacheCleared { throw error }
    func events() -> AsyncThrowingStream<AdminStreamEvent, any Error> {
        AsyncThrowingStream { $0.finish(throwing: error) }
    }
    var hub: any HubClient { UnavailableHub(error: .admin(error)) }
}

/// Everything the app needs from the outside world to manage a local server. Defaults are the real ones.
public struct ServerDependencies: Sendable {
    public var serveStore: any ServeSettingsStore
    public var launcher: any ProcessLauncher
    public var locator: BinaryLocator
    public var clipboard: any Clipboard
    public var modelFiles: any ModelFileAccess
    public var commands: any CommandRunner
    public var interfaces: any NetworkInterfaceProvider
    public var recorder: any AudioRecording
    public var player: any AudioPlayback
    public var preflight: any StartPreflight
    public var runtime: any BundledRuntimeLocating

    public init(
        serveStore: any ServeSettingsStore, clipboard: any Clipboard,
        launcher: any ProcessLauncher = SupervisedProcessLauncher(),
        locator: BinaryLocator = BinaryLocator(),
        modelFiles: any ModelFileAccess = FileSystemModelAccess(), commands: any CommandRunner = ProcessCommandRunner(),
        interfaces: any NetworkInterfaceProvider = SystemNetworkInterfaces(),
        recorder: any AudioRecording = UnavailableAudio(), player: any AudioPlayback = UnavailableAudio(),
        preflight: (any StartPreflight)? = nil, runtime: any BundledRuntimeLocating = BundleRuntimeLocator()
    ) {
        self.preflight = preflight ?? SystemPreflight(runtime: runtime)
        self.runtime = runtime
        self.recorder = recorder
        self.player = player
        self.serveStore = serveStore
        self.clipboard = clipboard
        self.launcher = launcher
        self.locator = locator
        self.modelFiles = modelFiles
        self.commands = commands
        self.interfaces = interfaces
    }
}

/// Lets view models built inside `AppModel.init` reach the model once it exists.
@MainActor
final class WeakModel {
    weak var model: AppModel?
}

/// Composition root for the UI: owns the view models and rebuilds them when the connection changes.
@MainActor
@Observable
public final class AppModel {
    public var selection: AppSection = .overview
    public var language: LanguageChoice {
        didSet {
            Loc.apply(language)
            languageRevision += 1
        }
    }
    /// Changes whenever the language does, so views that show generated text redraw.
    public private(set) var languageRevision = 0
    public private(set) var live: LiveViewModel
    public private(set) var models: ModelsViewModel
    public private(set) var requests: RequestsViewModel
    public private(set) var routing: RoutingViewModel
    public let settings: SettingsViewModel
    public let serverSettings: ServerSettingsViewModel
    public let server: ServerController
    public let library: LibraryViewModel
    public let chat: ChatViewModel
    public let tryOut: TryViewModel
    public let tokens: TokensViewModel
    public let network: NetworkViewModel
    public let catalog: CatalogViewModel
    public let downloads: DownloadsViewModel
    public let hubToken: HubTokenViewModel
    /// Nil when this copy has no version (a development run) and so cannot know what is newer.
    public let updater: Updater?
    /// Which half of the Library screen shows; the menu-bar panel sets it when it opens the downloads.
    public var libraryTab: LibraryTab = .local
    /// The models folder the connected server reports; the library reads it when the app has none of its own.
    public private(set) var serverModelsDir: String?
    public private(set) var limits: LimitsViewModel!
    public private(set) var responseCache: ResponseCacheViewModel!
    public private(set) var menuPanel: MenuPanelViewModel!
    /// Set by the SwiftUI layer: opens (or raises) the main window.
    public var windowOpener: (@MainActor () -> Void)?
    public var quitHandler: @MainActor () -> Void = {}
    /// The tab the Settings window shows; banners set it before they open the window.
    public var settingsTab: SettingsTab = .general
    /// Set while an update waits for the user to accept that running requests are cancelled.
    public var updatePrompt: UpdatePrompt?
    /// True once an update is in place and the app is quitting to start again: the quit asks nothing.
    public private(set) var isRelaunching = false

    private let settingsStore: any ConnectionSettingsStore
    private let secrets: any SecretStore
    private let factory: any AdminClientFactory
    private let dependencies: ServerDependencies
    private let socketOverride: String?
    private let holder: WeakModel
    private var client: any AdminClient = UnavailableClient(error: .configuration(Loc.tr("Not connected")))

    /// `socketOverride` (command line) replaces the saved local socket path for this run only.
    public init(
        settingsStore: any ConnectionSettingsStore, secrets: any SecretStore, factory: any AdminClientFactory,
        dependencies: ServerDependencies, socketOverride: String? = nil, language: LanguageChoice = .system,
        updater: Updater? = nil
    ) {
        self.language = language
        self.updater = updater
        self.settingsStore = settingsStore
        self.secrets = secrets
        self.factory = factory
        self.dependencies = dependencies
        self.socketOverride = socketOverride
        let placeholder = UnavailableClient(error: .configuration(Loc.tr("Not connected")))
        let models = ModelsViewModel(client: placeholder, serveStore: dependencies.serveStore)
        self.models = models
        live = LiveViewModel(client: placeholder, models: models)
        requests = RequestsViewModel(client: placeholder)
        routing = RoutingViewModel(client: placeholder, models: models)
        settings = SettingsViewModel(settingsStore: settingsStore, factory: factory)
        let store = dependencies.serveStore
        let socketPath: @MainActor () -> String = {
            Self.localSocket(settings: settingsStore.load(), override: socketOverride) ?? ""
        }
        let stateDirectory: @MainActor () -> String = {
            Self.stateDirectory(settings: settingsStore.load(), override: socketOverride)
        }
        let files = dependencies.modelFiles
        let readiness: @MainActor () -> NetworkReadiness = {
            NetworkViewModel.readiness(files: files, stateDirectory: stateDirectory(), now: Date())
        }
        serverSettings = ServerSettingsViewModel(
            store: store, readiness: readiness, runtime: dependencies.runtime)
        let probe: @Sendable () async -> Bool = { [factory] in
            guard let path = await socketPath() as String?, !path.isEmpty,
                let client = try? factory.makeClient(for: .local(socketPath: path))
            else { return false }
            return await Self.answers(within: Self.probeTimeoutSeconds) { (try? await client.overview()) != nil }
        }
        let controller = ServerController(
            launcher: dependencies.launcher, locator: dependencies.locator, readiness: readiness,
            settings: { store.load() }, adminSocket: socketPath, probe: probe, preflight: dependencies.preflight,
            modelsConfigFile: { URL(fileURLWithPath: stateDirectory()).appendingPathComponent("models.json") })
        server = controller
        let holder = WeakModel()
        self.holder = holder
        library = LibraryViewModel(
            access: dependencies.modelFiles,
            roots: {
                let own = store.load().modelDirs.filter { !$0.isEmpty }
                return own.isEmpty ? (holder.model?.serverModelsDir.map { [$0] } ?? []) : own
            })
        // The same address, CA and chat token serve the chat and the other try-out tabs.
        let endpoint: @MainActor () throws -> (ChatEndpoint, Secret?) = { [secrets] in
            let key = try secrets.read(account: TokensViewModel.chatTokenAccount)
            let serve = store.load()
            let caPEM = try? dependencies.modelFiles.read(
                (stateDirectory() as NSString).appendingPathComponent("tls/ca.crt"), maxBytes: 64 * 1024)
            return (ChatEndpoint(settings: serve, caCertificatePEM: caPEM), key)
        }
        chat = ChatViewModel(
            makeClient: {
                let (target, key) = try endpoint()
                return try OpenAIChatClient(endpoint: target, key: key)
            }, models: { holder.model?.models.models ?? [] })
        // One source of the app's token for the chat and every try-out tab: made on the first refusal, never before,
        // because a token turns an open loopback server into one that asks every client for a key.
        let recover: @MainActor () async -> String? = {
            guard let model = holder.model else { return Loc.tr("Not connected") }
            if await model.tokens.createChatToken() { return nil }
            return model.tokens.error ?? Loc.tr("Unknown error")
        }
        chat.recoverCredentials = recover
        let preferences = UserDefaults.standard
        tryOut = TryViewModel(
            context: TryContext(
                makeClient: {
                    let (target, key) = try endpoint()
                    return try OpenAIModalityClient(endpoint: target, key: key)
                }, models: { holder.model?.models.models ?? [] }, recoverCredentials: recover),
            recorder: dependencies.recorder, player: dependencies.player)
        let autoplayKey = "try.speech.autoplay"
        tryOut.speech.autoplay = preferences.object(forKey: autoplayKey) as? Bool ?? true
        tryOut.speech.onAutoplayChange = { preferences.set($0, forKey: autoplayKey) }
        let tokensVM = TokensViewModel(
            backend: {
                guard let model = holder.model else { return (OfflineTokenBackend.unavailable, .offline) }
                return model.tokenBackend(stateDirectory: stateDirectory(), socket: socketPath())
            },
            modelIDs: { holder.model?.models.models.map(\.id) ?? [] }, secrets: secrets,
            clipboard: dependencies.clipboard)
        tokens = tokensVM
        network = NetworkViewModel(
            settings: serverSettings,
            client: { holder.model?.client ?? UnavailableClient(error: .configuration(Loc.tr("Not connected"))) },
            files: files, runner: dependencies.commands, locator: dependencies.locator,
            interfaces: dependencies.interfaces, stateDirectory: stateDirectory)
        let hub: @MainActor () -> any HubClient = {
            holder.model?.client.hub ?? UnavailableHub(error: .admin(.configuration(Loc.tr("Not connected"))))
        }
        let downloadsVM = DownloadsViewModel(hub: hub)
        downloads = downloadsVM
        catalog = CatalogViewModel(
            hub: hub, memory: { holder.model?.live.overview?.memory },
            reservedBytes: { holder.model?.downloads.remainingBytes ?? 0 })
        hubToken = HubTokenViewModel(hub: hub)
        settings.onApply = { [weak self] in await self?.connect() }
        serverSettings.onSaved = { [weak self] in
            Task { await self?.library.rescan() }
        }
        if let socketOverride { settings.draft.socketPath = socketOverride }
        holder.model = self
        wireHub()
        limits = LimitsViewModel(
            client: { holder.model?.client ?? UnavailableClient(error: .configuration(Loc.tr("Not connected"))) },
            reload: { id in
                guard let model = holder.model else { return }
                _ = try await model.client.unload(modelID: id, force: false)
                _ = try await model.client.load(modelID: id)
            })
        responseCache = ResponseCacheViewModel(
            client: { holder.model?.client ?? UnavailableClient(error: .configuration(Loc.tr("Not connected"))) })
        menuPanel = MenuPanelViewModel(environment: Self.panelEnvironment(holder: holder, store: store))
        updater?.control = UpdateServerControl(
            isRunning: { [weak self] in
                guard let server = self?.server else { return false }
                return server.state.ownsProcess || server.state == .starting
            },
            activeModel: { [weak self] in
                self?.menuPanel.activeModel.flatMap { $0.state == .ready ? $0.id : nil }
            },
            stop: { [weak self] in await self?.stopServer() },
            start: { [weak self] id in await self?.startServer(thenActivate: id) })
    }

    /// Downloads feed the catalog and the library: a finished one marks its row installed and rescans the folders.
    private func wireHub() {
        catalog.onStarted = { [weak self] download in self?.downloads.merge(download) }
        downloads.onCompleted = { [weak self] download in
            guard let self else { return }
            catalog.markInstalled(repo: download.repo, as: download.installedAs ?? download.name)
            Task { await self.library.rescan() }
        }
        hubToken.onChanged = { [weak self] in
            guard let self else { return }
            Task { await self.catalog.refreshStatus() }
        }
    }

    private static func panelEnvironment(holder: WeakModel, store: any ServeSettingsStore) -> MenuPanelEnvironment {
        let defaults = UserDefaults.standard
        return MenuPanelEnvironment(
            serverState: { holder.model?.server.state ?? .stopped },
            connection: { holder.model?.live.connection ?? .idle },
            overview: { holder.model?.live.overview },
            history: { holder.model?.live.history ?? [] },
            models: { holder.model?.models.models ?? [] },
            localModelIDs: { holder.model?.library.locals.map(\.name) ?? [] },
            prepareLocalModels: {
                guard let library = holder.model?.library, !library.scanned, !library.scanning else { return }
                await library.rescan()
            },
            routingEnabled: { holder.model?.routing.enabled ?? false },
            modelFailure: { id in holder.model?.models.failures[id]?.message },
            lastError: { holder.model.flatMap { $0.panelLastError } },
            managesServer: { holder.model?.managesLocalServer ?? false },
            networkTokens: {
                guard !store.load().isLoopbackHost else { return nil }
                return holder.model?.tokens.tokens.filter { $0.state == .active }.count ?? 0
            },
            fetchRequests: {
                guard let model = holder.model else { return [] }
                return try await model.client.requests(limit: 30)
            },
            startServer: { id in await holder.model?.startServer(thenActivate: id) },
            stopServer: { await holder.model?.stopServer() },
            restartServer: { await holder.model?.restartServer() },
            activate: { id in
                guard let models = holder.model?.models else { return }
                models.requestActivate(id)
                await models.confirmPending()
            },
            setRouting: { value in await holder.model?.routing.setEnabled(value) },
            openMain: { holder.model?.windowOpener?() },
            openServerLog: {
                holder.model?.selection = .server
                holder.model?.windowOpener?()
            },
            quit: { holder.model?.quitHandler() },
            startModel: { defaults.string(forKey: "panel.startModel") },
            setStartModel: { defaults.set($0, forKey: "panel.startModel") })
    }

    /// One line for the panel: why the server is not fine, if it is not.
    var panelLastError: String? {
        switch server.state {
        case .failed(let message): return message
        case .running, .attached: return live.lastError ?? live.loadError
        case .stopped, .starting, .stopping: return nil
        }
    }

    /// The fallback button: makes the app's token and clears the errors that were waiting for it.
    public func createChatTokenByHand() async {
        guard await tokens.createChatToken() else { return }
        chat.credentialsChanged()
        tryOut.credentialsChanged()
    }

    /// The server's models folder is the library's source: shown to the user when the app has no folder of its own.
    public var libraryFolderFromServer: String? {
        dependencies.serveStore.load().modelDirs.contains { !$0.isEmpty } ? nil : serverModelsDir
    }

    /// No data and no connection: screens show "the server is not running" instead of a raw error. That includes a
    /// server that was never reached because its start failed or is under way: nothing is loading then, so a
    /// spinner would never end.
    public var serverDown: Bool {
        guard live.overview == nil, !live.initialising, !live.unauthorized else { return false }
        if live.loadError != nil { return true }
        switch server.state {
        case .stopped, .starting, .stopping, .failed: return true
        case .running, .attached: return false
        }
    }

    private func readServerModelsDir() async {
        let previous = serverModelsDir
        do {
            serverModelsDir = try await client.hub.status().modelsDir
        } catch {
            serverModelsDir = nil
            Log.models.error("hub status unavailable: \(HubMessage.code(of: error), privacy: .public)")
        }
        if serverModelsDir != previous { await library.rescan() }
    }

    /// The saved settings bind a non-loopback address, so every client (also the built-in chat) needs a token.
    public var serverIsNetworkFacing: Bool { !dependencies.serveStore.load().isLoopbackHost }

    /// The gateway when it answers, otherwise the command line and `tokens.json`.
    private func tokenBackend(stateDirectory: String, socket: String) -> (any TokenBackend, TokenSourceKind) {
        if live.overview != nil { return (OnlineTokenBackend(client: client), .gateway) }
        let locator = dependencies.locator
        let custom = dependencies.serveStore.load().binaryPath
        return (
            OfflineTokenBackend(
                files: dependencies.modelFiles, runner: dependencies.commands,
                binary: { try locator.locate(custom: custom) }, stateDirectory: stateDirectory, socketPath: socket),
            .offline
        )
    }

    public var menuSummary: MenuSummary {
        MenuSummary(overview: live.overview, models: models.models, status: live.connection, server: server.state)
    }

    /// True when the app talks to a gateway on this Mac, the only case where it manages the process.
    public var managesLocalServer: Bool {
        Self.localSocket(settings: settingsStore.load(), override: socketOverride) != nil
    }

    /// A probe must not hang the start sequence: a socket that accepts but never answers counts as "no".
    nonisolated static let probeTimeoutSeconds = 2.0

    nonisolated static func answers(within seconds: Double, _ check: @escaping @Sendable () async -> Bool) async -> Bool
    {
        // Unstructured on purpose: a check that ignores cancellation must not hold the caller back.
        let once = OSAllocatedUnfairLock(initialState: false)
        return await withCheckedContinuation { continuation in
            @Sendable func finish(_ value: Bool) {
                let first = once.withLock { done -> Bool in
                    defer { done = true }
                    return !done
                }
                if first { continuation.resume(returning: value) }
            }
            Task { finish(await check()) }
            Task {
                try? await Task.sleep(for: .seconds(seconds))
                finish(false)
            }
        }
    }

    static func stateDirectory(settings: ConnectionSettings, override: String?) -> String {
        var saved = settings
        if let override { saved.socketPath = override }
        return saved.stateDirectory
    }

    static func localSocket(settings: ConnectionSettings, override: String?) -> String? {
        var saved = settings
        if let override { saved.socketPath = override }
        guard case .local(let path)? = try? saved.validated() else { return nil }
        return path
    }

    /// Called once at launch. Starts a server only when the user turned that on; otherwise it just
    /// connects (and attaches to a server that is already running).
    public func launch() async {
        updater?.startAutomaticChecks()
        // An update stopped the server for the swap: it starts once, with the model that was active.
        if let restart = updater?.settings.consumeRestart(), managesLocalServer {
            await startServer(thenActivate: restart.model)
        } else if dependencies.serveStore.load().startServerOnLaunch, managesLocalServer {
            await startServer()
        } else {
            await connect()
        }
    }

    public func startServer() async {
        await startServer(thenActivate: nil)
    }

    /// Starts the server and, when asked, makes `modelID` the active model once the gateway answers.
    public func startServer(thenActivate modelID: String?) async {
        guard managesLocalServer else { return }
        selection = selection == .server ? .server : selection
        guard await server.start() else { return }
        await connect()
        guard let modelID, live.overview != nil else { return }
        models.requestActivate(modelID)
        await models.confirmPending()
    }

    public var runningRequests: Int { live.overview?.totals.running ?? 0 }

    public var serverPrompt: ServerActionPrompt?

    public func requestServerAction(_ action: ServerAction) {
        let running = runningRequests
        if ServerAction.needsConfirmation(runningRequests: running) {
            serverPrompt = ServerActionPrompt(action: action, runningRequests: running)
        } else {
            Task { await perform(action) }
        }
    }

    public func confirm(_ prompt: ServerActionPrompt) async {
        serverPrompt = nil
        await perform(prompt.action)
    }

    public func cancelServerPrompt() { serverPrompt = nil }

    /// Closes every sheet the app model owns; called before quitting so a sheet cannot block the quit.
    public func closeSheets() {
        catalog.closeDetail()
        serverPrompt = nil
        updatePrompt = nil
    }

    /// The button of the update: asks first when requests are running, because the server stops.
    public func requestUpdate() {
        guard let updater, updater.isAvailable || updater.needsOnlyRestart else { return }
        let running = runningRequests
        if ServerAction.needsConfirmation(runningRequests: running) {
            updatePrompt = UpdatePrompt(runningRequests: running)
        } else {
            Task { await installUpdate() }
        }
    }

    public func confirmUpdate() async {
        updatePrompt = nil
        await installUpdate()
    }

    public func cancelUpdatePrompt() { updatePrompt = nil }

    /// Downloads and installs the update, then quits so that the new copy opens. The quit asks nothing.
    public func installUpdate() async {
        guard let updater else { return }
        if !updater.needsOnlyRestart {
            guard await updater.install() else { return }
        }
        do { try updater.prepareRelaunch() } catch {
            updater.problem = Self.message(of: error)
            return
        }
        isRelaunching = true
        quitHandler()
    }

    private static func message(of error: any Error) -> String { ModelsViewModel.message(of: error) }

    private func perform(_ action: ServerAction) async {
        switch action {
        case .stop: await stopServer()
        case .restart: await restartServer()
        }
    }

    public func stopServer() async {
        live.stop()
        requests.stop()
        routing.stop()
        await server.stop()
        await connect()
    }

    public func restartServer() async {
        live.stop()
        await server.stop()
        await startServer()
    }

    /// Set when quitting would leave a server this app did not start holding models in memory. The app cannot stop
    /// such a server (the admin API has no shutdown call and the process is not its own), so the choices are to
    /// leave it as it is or to unload its models.
    public var quitPrompt: QuitPrompt? {
        guard server.state == .attached else { return nil }
        let loaded = models.models.filter { $0.state == .ready || $0.state == .loading }.map(\.id).sorted()
        return loaded.isEmpty ? nil : QuitPrompt(loadedModels: loaded)
    }

    /// Asks the attached server to unload its loaded models (without cancelling running requests: they finish first).
    /// Returns the ids that could not be unloaded.
    public func unloadModelsForQuit() async -> [String] {
        guard let prompt = quitPrompt else { return [] }
        let client = client
        return await withTaskGroup(of: String?.self) { group in
            for id in prompt.loadedModels {
                group.addTask { (try? await client.unload(modelID: id, force: false)) == nil ? id : nil }
            }
            var failed: [String] = []
            for await id in group {
                if let id { failed.append(id) }
            }
            return failed.sorted()
        }
    }

    /// Saves the interpreter chosen from a banner and clears the problem that asked for it. False when the settings
    /// as a whole are not valid (the reason is `serverSettings.error`), so the caller can open them.
    @discardableResult
    public func chooseEnginePython(_ path: String) -> Bool {
        serverSettings.draft.enginePython = path
        serverSettings.save()
        guard serverSettings.error == nil else { return false }
        server.clearProblem()
        return true
    }

    /// App is quitting: the child must be gone before the process exits.
    public func shutdown() async {
        live.stop()
        requests.stop()
        routing.stop()
        await server.shutdownForQuit()
    }

    /// (Re)builds the clients from the saved settings and starts the live connection.
    public func connect() async {
        live.stop()
        requests.stop()
        routing.stop()
        let client = makeClient()
        self.client = client
        let models = ModelsViewModel(client: client, serveStore: dependencies.serveStore)
        self.models = models
        live = LiveViewModel(client: client, models: models)
        live.onDownloads = { [downloads] in downloads.apply($0) }
        live.onConnection = { [downloads] in downloads.setStreamLive($0 == .live) }
        downloads.reset()
        catalog.reset()
        hubToken.reset()
        requests = RequestsViewModel(client: client)
        routing = RoutingViewModel(client: client, models: models, clientLabels: { [tokens] in tokens.labels })
        await live.start()
        if live.overview != nil {
            await server.attachIfRunning()
            await tokens.refresh()
            await downloads.refresh()
        }
        await readServerModelsDir()
    }

    /// Plain text for the clipboard: commands and other things that are not secrets.
    public func copyText(_ text: String) {
        dependencies.clipboard.copy(text)
    }

    public func disconnect() {
        live.stop()
        requests.stop()
        routing.stop()
        serverModelsDir = nil
    }

    private func makeClient() -> any AdminClient {
        var saved = settingsStore.load()
        if let socketOverride { saved.socketPath = socketOverride }
        do {
            let connection = try saved.validated()
            Log.connection.info("connecting to the local admin socket")
            return try factory.makeClient(for: connection)
        } catch let error as AdminError {
            return UnavailableClient(error: error)
        } catch {
            return UnavailableClient(error: .configuration(ModelsViewModel.message(of: error)))
        }
    }
}

/// What the menu-bar extra shows.
public struct MenuSummary: Equatable, Sendable {
    public var status: StreamStatus
    public var server: ServerState
    public var loadedModels: [String]
    public var tokensPerSecond: Double?
    public var reservedBytes: Int?
    public var limitBytes: Int?
    /// System swap growth since the gateway started, and its limit (0 = check off).
    public var swapGrowthBytes: Int?
    public var swapLimitBytes: Int?

    public init(overview: Overview?, models: [Model], status: StreamStatus, server: ServerState = .stopped) {
        self.status = status
        self.server = server
        swapGrowthBytes = overview?.memory.engineSwappedBytes
        swapLimitBytes = overview?.memory.swapLimitBytes
        loadedModels = models.filter { $0.state == .ready }.map(\.id).sorted()
        tokensPerSecond = overview?.totals.tokensPerSecond
        reservedBytes = overview?.memory.reservedBytes
        limitBytes = overview?.memory.limitBytes
    }

    public var isConnected: Bool {
        tokensPerSecond != nil && (status == .live || status == .polling || status == .retrying)
    }

    /// Short text next to the menu-bar icon.
    public var title: String {
        guard isConnected, let tokensPerSecond else { return "" }
        return tokensPerSecond >= 0.05 ? Fmt.rate(tokensPerSecond, unit: Strings.tokensPerSecondUnit) : ""
    }
}

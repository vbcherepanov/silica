import Foundation
import Observation

/// What the header of the menu-bar panel says about the server.
public enum PanelState: Equatable, Sendable {
    case stopped, starting, running, loadingModel, stopping, error

    public var title: String {
        switch self {
        case .stopped: Loc.tr("Stopped")
        case .starting: Loc.tr("Starting")
        case .running: Loc.tr("Server running")
        case .loadingModel: Loc.tr("Loading a model")
        case .stopping: Loc.tr("Stopping")
        case .error: Loc.tr("Error")
        }
    }
}

/// Shape of the status-item icon. Shapes differ, not only colours.
public enum StatusIcon: Equatable, Sendable {
    case stopped, idle, generating, error

    public var symbolName: String {
        switch self {
        case .stopped: "circle.dashed"
        case .idle: "circle"
        case .generating: "waveform.circle.fill"
        case .error: "exclamationmark.triangle.fill"
        }
    }

    public var accessibilityLabel: String {
        switch self {
        case .stopped: Loc.tr("silica: server stopped")
        case .idle: Loc.tr("silica: server idle")
        case .generating: Loc.tr("silica: generating")
        case .error: Loc.tr("silica: error")
        }
    }
}

/// Asked inline in the panel instead of in an alert window.
public enum PanelConfirmation: Equatable, Sendable {
    case stop(running: Int)
    case quit(running: Int)
    case activate(modelID: String)
}

public struct PanelModelChoice: Equatable, Sendable, Identifiable {
    public var id: String
    public var state: ModelState?
    public var detail: String
    /// Nil while the server is stopped and only folder names are known.
    public var kind: ModelKind?
    /// Only chat and vision models can be started or switched to from the panel; the rest are shown for information.
    public var selectable: Bool

    public init(id: String, state: ModelState?, detail: String, kind: ModelKind? = nil, selectable: Bool = true) {
        self.id = id
        self.state = state
        self.detail = detail
        self.kind = kind
        self.selectable = selectable
    }
}

/// Models of one kind in the picker.
public struct PanelModelGroup: Equatable, Sendable, Identifiable {
    /// Nil for the flat list of a stopped server.
    public var kind: ModelKind?
    public var choices: [PanelModelChoice]
    public var id: String { kind?.rawValue ?? "all" }
}

/// Everything the panel reads and does. The closures hide AppModel, so tests can script them.
@MainActor
public struct MenuPanelEnvironment {
    public var serverState: () -> ServerState
    public var connection: () -> StreamStatus
    public var overview: () -> Overview?
    public var history: () -> [HistoryPoint]
    public var models: () -> [Model]
    public var localModelIDs: () -> [String]
    /// Scans the model folders once, so a stopped server can still offer a model to start with.
    public var prepareLocalModels: () async -> Void
    public var routingEnabled: () -> Bool
    public var modelFailure: (String) -> String?
    public var lastError: () -> String?
    public var managesServer: () -> Bool
    public var networkTokens: () -> Int?
    public var fetchRequests: () async throws -> [RequestRecord]
    public var startServer: (String?) async -> Void
    public var stopServer: () async -> Void
    public var restartServer: () async -> Void
    public var activate: (String) async -> Void
    public var setRouting: (Bool) async -> Void
    public var openMain: () -> Void
    public var openServerLog: () -> Void
    public var quit: () -> Void
    public var startModel: () -> String?
    public var setStartModel: (String?) -> Void

    public init(
        serverState: @escaping () -> ServerState, connection: @escaping () -> StreamStatus,
        overview: @escaping () -> Overview?, history: @escaping () -> [HistoryPoint],
        models: @escaping () -> [Model], localModelIDs: @escaping () -> [String],
        prepareLocalModels: @escaping () async -> Void,
        routingEnabled: @escaping () -> Bool, modelFailure: @escaping (String) -> String?,
        lastError: @escaping () -> String?, managesServer: @escaping () -> Bool,
        networkTokens: @escaping () -> Int?, fetchRequests: @escaping () async throws -> [RequestRecord],
        startServer: @escaping (String?) async -> Void, stopServer: @escaping () async -> Void,
        restartServer: @escaping () async -> Void, activate: @escaping (String) async -> Void,
        setRouting: @escaping (Bool) async -> Void, openMain: @escaping () -> Void,
        openServerLog: @escaping () -> Void, quit: @escaping () -> Void, startModel: @escaping () -> String?,
        setStartModel: @escaping (String?) -> Void
    ) {
        self.serverState = serverState
        self.connection = connection
        self.overview = overview
        self.history = history
        self.models = models
        self.localModelIDs = localModelIDs
        self.prepareLocalModels = prepareLocalModels
        self.routingEnabled = routingEnabled
        self.modelFailure = modelFailure
        self.lastError = lastError
        self.managesServer = managesServer
        self.networkTokens = networkTokens
        self.fetchRequests = fetchRequests
        self.startServer = startServer
        self.stopServer = stopServer
        self.restartServer = restartServer
        self.activate = activate
        self.setRouting = setRouting
        self.openMain = openMain
        self.openServerLog = openServerLog
        self.quit = quit
        self.startModel = startModel
        self.setStartModel = setStartModel
    }
}

/// Figures of one "used of limit" row.
public struct PanelGauge: Equatable, Sendable {
    public var used: Int
    public var limit: Int
    public var text: String
    public var tone: Tone
    /// Row title when it is not a fixed word (the model's name).
    public var title: String?
}

@MainActor
@Observable
public final class MenuPanelViewModel {
    nonisolated public static let pollSeconds = 3.0
    nonisolated public static let ttftWindowSeconds = 60.0

    public private(set) var isOpen = false
    public private(set) var recent: [RequestRecord] = []
    public var pending: PanelConfirmation?

    private let env: MenuPanelEnvironment
    private let sleep: EventStreamRunner.Sleep
    private let now: @Sendable () -> Date
    private var poller: Task<Void, Never>?

    public init(
        environment: MenuPanelEnvironment,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) },
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        env = environment
        self.sleep = sleep
        self.now = now
    }

    // MARK: - Open and close (polling only while open)

    public var isPolling: Bool { poller != nil }

    public func open() {
        isOpen = true
        guard poller == nil else { return }
        poller = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.poll()
                let sleep = self.sleep
                do { try await sleep(Self.pollSeconds) } catch { return }
            }
        }
    }

    public func close() {
        isOpen = false
        poller?.cancel()
        poller = nil
        pending = nil
    }

    func poll() async {
        guard serverIsUp else {
            recent = []
            await env.prepareLocalModels()
            return
        }
        // A failed poll keeps the previous numbers: the heartbeat stream already reports connection trouble.
        if let records = try? await env.fetchRequests() { recent = records }
    }

    // MARK: - Header and icon

    private var serverIsUp: Bool {
        switch env.serverState() {
        case .running, .attached: true
        default: false
        }
    }

    public var state: PanelState {
        switch env.serverState() {
        case .stopped: .stopped
        case .starting: .starting
        case .stopping: .stopping
        case .failed: .error
        case .running, .attached:
            env.models().contains { $0.state == .loading } ? .loadingModel : .running
        }
    }

    public var icon: StatusIcon {
        switch state {
        case .error: .error
        case .stopped, .starting, .stopping: .stopped
        case .running, .loadingModel: (env.overview()?.totals.running ?? 0) > 0 ? .generating : .idle
        }
    }

    public var uptimeText: String? {
        guard serverIsUp, let uptime = env.overview()?.uptimeMs else { return nil }
        return Loc.format("Uptime %1$@", Fmt.duration(uptime))
    }

    /// True while the gateway answers, so live numbers make sense.
    public var isLive: Bool { serverIsUp }

    public var canControl: Bool { env.managesServer() }
    public var canStart: Bool { env.serverState().canStart }
    public var ownsServer: Bool { env.serverState().ownsProcess }
    public var isBusy: Bool { env.serverState().isBusy }

    // MARK: - Actions

    public func start() async { await env.startServer(env.startModel()) }

    public var runningRequests: Int { env.overview()?.totals.running ?? 0 }

    public func requestStop() {
        let running = runningRequests
        if ServerAction.needsConfirmation(runningRequests: running) {
            pending = .stop(running: running)
        } else {
            Task { await env.stopServer() }
        }
    }

    public func requestQuit() {
        let running = runningRequests
        if ServerAction.needsConfirmation(runningRequests: running) && ownsServer {
            pending = .quit(running: running)
        } else {
            env.quit()
        }
    }

    public func restart() async { await env.restartServer() }

    public func openMain() { env.openMain() }

    public func openServerLog() { env.openServerLog() }

    public func cancelPending() { pending = nil }

    public func confirmPending() async {
        guard let staged = pending else { return }
        pending = nil
        switch staged {
        case .stop: await env.stopServer()
        case .quit: env.quit()
        case .activate(let id): await env.activate(id)
        }
    }

    // MARK: - Models

    public var activeModel: Model? {
        // Embedding, speech and the other kinds never become "the" model of the panel.
        let models = env.models().filter { $0.kind.servesChat }
        let name = env.overview()?.defaultModel
        return models.first { $0.id == name && $0.state != .unloaded }
            ?? models.first { $0.state == .ready }
            ?? models.first { $0.id == name }
    }

    public var modelChoices: [PanelModelChoice] {
        if serverIsUp {
            return env.models().sorted { $0.id < $1.id }.map { model in
                PanelModelChoice(
                    id: model.id, state: model.state,
                    detail: Loc.format("%1$@ · %2$@", Strings.state(model.state), Fmt.bytes(model.weightsBytes)),
                    kind: model.kind, selectable: model.kind.servesChat && model.state != .unavailable)
            }
        }
        return env.localModelIDs().sorted().map { PanelModelChoice(id: $0, state: nil, detail: "") }
    }

    /// The picker's sections: chat and vision first, then one section per other kind.
    public var modelGroups: [PanelModelGroup] {
        let choices = modelChoices
        guard serverIsUp else { return choices.isEmpty ? [] : [PanelModelGroup(kind: nil, choices: choices)] }
        let grouped = Dictionary(grouping: choices) { ($0.kind ?? .chat).pickerGroup }
        return grouped.keys.sorted { $0.sortRank < $1.sortRank }.map {
            PanelModelGroup(kind: $0, choices: grouped[$0] ?? [])
        }
    }

    /// The id shown as selected: the running model, or the one a start will activate.
    public var selectedModelID: String? {
        if serverIsUp { return activeModel?.id }
        let choices = modelChoices.map(\.id)
        // A remembered start model that was deleted since must not stay selected.
        return env.startModel().flatMap { choices.contains($0) ? $0 : nil } ?? choices.first
    }

    public func choose(_ id: String) {
        guard modelChoices.first(where: { $0.id == id })?.selectable ?? true else { return }
        guard serverIsUp else {
            env.setStartModel(id)
            return
        }
        guard id != activeModel?.id || activeModel?.state != .ready else { return }
        pending = .activate(modelID: id)
    }

    /// Text of the model that is loading: what it needs against what is free.
    public var loadingText: String? {
        guard state == .loadingModel, let model = env.models().first(where: { $0.state == .loading }),
            let memory = env.overview()?.memory
        else { return nil }
        let available = max(memory.limitBytes - memory.reservedBytes, 0)
        return Loc.format(
            "%1$@ loads: needs %2$@, %3$@ available", model.id, Fmt.bytes(model.footprintBytes), Fmt.bytes(available))
    }

    public var modelFailure: String? {
        if let id = selectedModelID, let text = env.modelFailure(id) { return text }
        return activeModel.flatMap { $0.state == .failed ? $0.errorReason?.summary : nil }
    }

    public var routingEnabled: Bool { env.routingEnabled() }

    public func setRouting(_ value: Bool) async { await env.setRouting(value) }

    /// Rule that served the most recent request that matched one.
    public var lastRuleName: String? { recent.first { $0.rule?.isEmpty == false }?.rule }

    // MARK: - Numbers

    public var tokensPerSecond: Double? { env.overview()?.totals.tokensPerSecond }

    public var tokensPerSecondText: String {
        Fmt.compactRate(tokensPerSecond)
    }

    public var sparkline: [Double] {
        let cutoff = now().addingTimeInterval(-LiveViewModel.historyWindow)
        return env.history().filter { $0.time >= cutoff }.map(\.tokensPerSecond)
    }

    public var running: Int { env.overview()?.totals.running ?? 0 }
    public var waiting: Int { env.overview()?.totals.waiting ?? 0 }

    /// Median time to first token of requests that started in the last minute.
    public var medianTTFT: Double? {
        let cutoff = now().addingTimeInterval(-Self.ttftWindowSeconds)
        let values = recent.compactMap { record -> Double? in
            guard let started = record.startedAt, started >= cutoff else { return nil }
            return record.ttftMs
        }.sorted()
        guard !values.isEmpty else { return nil }
        let middle = values.count / 2
        return values.count % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2
    }

    public var ttftText: String { Fmt.ms(medianTTFT) }

    public var memoryGauge: PanelGauge? {
        guard let memory = env.overview()?.memory, memory.limitBytes > 0 else { return nil }
        let used = memory.engineFootprintBytes ?? memory.reservedBytes
        return PanelGauge(
            used: used, limit: memory.limitBytes, text: Usage.text(used: used, limit: memory.limitBytes),
            tone: Pressure.tone(used: used, limit: memory.limitBytes), title: nil)
    }

    /// Swap growth against its limit; nil when the gateway reports neither.
    public var swapGauge: PanelGauge? {
        guard let memory = env.overview()?.memory, let growth = memory.engineSwappedBytes else { return nil }
        let limit = memory.swapLimitBytes ?? 0
        let text =
            limit > 0
            ? Loc.format("%1$@ of limit %2$@", Fmt.bytes(growth), Fmt.bytes(limit))
            : Loc.format("%1$@, no limit", Fmt.bytes(growth))
        return PanelGauge(
            used: growth, limit: limit, text: text, tone: Pressure.tone(used: growth, limit: limit), title: nil)
    }

    public var modelCapGauge: PanelGauge? {
        guard let model = activeModel, let used = model.footprintActualBytes, let cap = model.hardLimitBytes, cap > 0
        else { return nil }
        return PanelGauge(
            used: used, limit: cap,
            text: Loc.format("%1$@ of its cap %2$@", Fmt.bytes(used), Fmt.bytes(cap)),
            tone: Pressure.tone(used: used, limit: cap), title: model.id)
    }

    public var totalsText: String? {
        guard let totals = env.overview()?.totals else { return nil }
        return Loc.format(
            "Since start — requests: %1$@, tokens out: %2$@", Fmt.int(totals.requestsTotal),
            Fmt.int(totals.generationTokensTotal))
    }

    public var networkText: String {
        guard let tokens = env.networkTokens() else { return Loc.tr("This Mac only") }
        return Loc.format("On the network · tokens: %1$@", Fmt.int(tokens))
    }

    public var lastErrorText: String? { env.lastError() }

    /// Short rate shown next to the status icon when the user turned that on.
    public var iconRateText: String? {
        guard let value = tokensPerSecond, value >= 0.5, serverIsUp else { return nil }
        return Fmt.compactRate(value)
    }
}

import Foundation

/// User-visible text. English, the same wording as the web panel (`panel/src/i18n/en.ts`).
public enum Strings {
    public static var appName: String { Loc.tr("silica") }
    public static var none: String { Loc.tr("–") }
    public static var cancel: String { Loc.tr("Cancel") }
    public static var dismiss: String { Loc.tr("Dismiss") }
    public static var retry: String { Loc.tr("Retry") }
    public static var loadFailed: String { Loc.tr("Could not load data from the gateway") }

    public static var navOverview: String { Loc.tr("Overview") }
    public static var navModels: String { Loc.tr("Models") }
    public static var navRequests: String { Loc.tr("Requests") }

    public static var connectionRetrying: String { Loc.tr("Connection lost, retrying…") }
    public static func connectionPolling(seconds: Int) -> String {
        Loc.format("Live stream unavailable, refreshing every %1$lld s.", seconds)
    }
    public static var connectionReconnecting: String { Loc.tr("Reconnecting…") }
    public static var connectionPollingShort: String { Loc.tr("Polling") }
    public static var requestsClient: String { Loc.tr("Client") }
    public static var connectionLive: String { Loc.tr("Live") }
    public static var connectionConnecting: String { Loc.tr("Connecting…") }
    public static var connectionIdle: String { Loc.tr("Not connected") }

    public static var justNow: String { Loc.tr("just now") }
    public static func secondsAgo(_ n: Int) -> String { Loc.format("%1$lld s ago", n) }
    public static func minutesAgo(_ n: Int) -> String { Loc.format("%1$lld min ago", n) }
    public static func hoursAgo(_ n: Int) -> String { Loc.format("%1$lld h ago", n) }
    public static func daysAgo(_ n: Int) -> String { Loc.format("%1$lld d ago", n) }

    public static var tokensPerSecondUnit: String { Loc.tr("tok/s") }
    public static var requestsPerSecondUnit: String { Loc.tr("req/s") }

    public static func state(_ state: ModelState) -> String {
        switch state {
        case .unloaded: Loc.tr("Unloaded")
        case .loading: Loc.tr("Loading")
        case .ready: Loc.tr("Ready")
        case .draining: Loc.tr("Draining")
        case .stopping: Loc.tr("Stopping")
        case .failed: Loc.tr("Failed")
        case .unavailable: Loc.tr("Unavailable")
        case .unknown: Loc.tr("Unknown")
        }
    }

    public static func state(_ state: RequestState) -> String {
        switch state {
        case .queued: Loc.tr("Queued")
        case .running: Loc.tr("Running")
        case .done: Loc.tr("Done")
        case .cached: Loc.tr("Cached")
        case .error: Loc.tr("Error")
        case .cancelled: Loc.tr("Cancelled")
        case .unknown: Loc.tr("Unknown")
        }
    }

    /// What the response cache did with a request, for the table; nil when it took no part.
    public static func cacheOutcome(_ outcome: RequestCacheOutcome?, state: RequestState) -> String? {
        if outcome == .hit || state == .cached { return Loc.tr("From cache") }
        switch outcome {
        case .stored: return Loc.tr("Stored")
        case .bypass: return Loc.tr("Not cached")
        case .hit, .absent, .unknown, nil: return nil
        }
    }

    public static func source(_ source: ModelSource) -> String {
        source == .unknown ? Loc.tr("unknown") : source.rawValue
    }

    public static func route(_ route: RequestRoute) -> String {
        switch route {
        case .chat: "chat"
        case .completion, .completions: "completion"
        case .embeddings: Loc.tr("embeddings")
        case .rerank: Loc.tr("rerank")
        case .transcription: Loc.tr("transcription")
        case .speech: Loc.tr("speech")
        case .separation: Loc.tr("separation")
        case .unknown: Loc.tr("unknown")
        }
    }

    public static var capChatTemplate: String { Loc.tr("chat template") }
    public static var capThinking: String { Loc.tr("thinking") }
    public static var capToolCalling: String { Loc.tr("tool calling") }

    public static var actionLoad: String { Loc.tr("Load") }
    public static var actionUnload: String { Loc.tr("Unload") }
    public static var actionPin: String { Loc.tr("Pin") }
    public static var actionUnpin: String { Loc.tr("Unpin") }
    public static var actionDefault: String { Loc.tr("Make default") }
    public static var actionActivate: String { Loc.tr("Activate") }

    public static var hintLoad: String { Loc.tr("Load this model into memory") }
    public static var hintUnload: String { Loc.tr("Unload this model (drain first, or force)") }
    public static var hintPin: String { Loc.tr("A pinned model is never chosen for automatic unloading") }
    public static var hintDefault: String { Loc.tr("Use this model when a request does not name one") }
    public static var hintActivate: String {
        Loc.tr("Switch to this model: make default, load it, unload the others once idle")
    }

    public static func confirmUnloadTitle(_ id: String) -> String { Loc.format("Unload %1$@?", id) }
    public static var confirmUnloadMessage: String {
        Loc.tr("The model stops accepting new requests, finishes the running ones and then its engine stops.")
    }
    public static var confirmForceLabel: String { Loc.tr("Force: cancel running requests now") }
    public static func confirmForceWarning(inflight: Int) -> String {
        Loc.format(
            "Forced unload cancels running requests immediately. In-flight requests that will be cancelled: %1$lld.",
            inflight)
    }
    public static func confirmActivateTitle(_ id: String) -> String { Loc.format("Activate %1$@?", id) }
    public static func confirmActivateMessage(_ id: String) -> String {
        Loc.format(
            "%1$@ becomes the default model and is loaded. Every other unpinned model is unloaded once it is idle; pinned models stay loaded.",
            id)
    }

    public static func announceRequested(action: String, id: String) -> String {
        Loc.format("%1$@ requested for %2$@.", action, id)
    }
    public static func announceFailed(action: String, id: String, message: String) -> String {
        Loc.format("%1$@ failed for %2$@: %3$@", action, id, message)
    }

    public static var modelsLoading: String { Loc.tr("Loading models…") }
    public static var modelsEmpty: String { Loc.tr("No models are configured") }
    public static var modelsEmptyHint: String {
        Loc.tr("Add a models folder to the gateway configuration, then rescan.")
    }
    public static var modelsNoMatch: String { Loc.tr("No models match the filters") }
    public static var modelsClearFilters: String { Loc.tr("Clear filters") }
    public static var modelsSearchPrompt: String { Loc.tr("Name, alias or path") }
    public static var modelsState: String { Loc.tr("State") }
    public static var modelsAllStates: String { Loc.tr("All states") }
    public static var modelsSortBy: String { Loc.tr("Sort by") }
    public static func modelsCount(shown: Int, total: Int) -> String {
        Loc.format("Showing %1$lld of %2$lld", shown, total)
    }
    public static var modelsRescan: String { Loc.tr("Rescan models folder") }
    public static var modelsRescanning: String { Loc.tr("Scanning…") }
    public static func modelsPending(action: String) -> String { Loc.format("%1$@ in progress…", action) }
    public static func modelsActionFailed(action: String) -> String { Loc.format("%1$@ failed.", action) }
    public static var modelsDefault: String { Loc.tr("default") }
    public static var modelsPinned: String { Loc.tr("pinned") }
    public static var modelsAliases: String { Loc.tr("aliases") }
    public static var modelsFailed: String { Loc.tr("Load failed:") }
    public static var modelsNoErrorText: String { Loc.tr("No error text was reported.") }
    public static var modelsWeights: String { Loc.tr("Weights") }
    public static var modelsFootprint: String { Loc.tr("Footprint") }
    public static var modelsMemoryInUse: String { Loc.tr("Memory in use") }
    public static func modelsMemoryInUseValue(used: String, limit: String, percent: String) -> String {
        Loc.format("%1$@ of %2$@ hard limit (%3$@)", used, limit, percent)
    }
    public static var modelsMemoryInUseHint: String {
        Loc.tr("Real memory of the model process. The kernel stops the process if it goes over its hard limit.")
    }
    public static var modelsSwapped: String { Loc.tr("Swapped out") }
    public static var modelsContext: String { Loc.tr("Context length") }
    public static var modelsInflight: String { Loc.tr("In flight") }
    public static var modelsWaiting: String { Loc.tr("Waiting") }
    public static var modelsTPS: String { Loc.tr("Tokens/s") }
    public static var modelsLoadTime: String { Loc.tr("Load time") }
    public static var modelsLastUsed: String { Loc.tr("Last used") }
    public static var modelsPreemptions: String { Loc.tr("Preemptions") }
    public static var modelsKVCache: String { Loc.tr("KV cache") }
    public static var modelsPrefixCache: String { Loc.tr("Prefix cache") }
    public static var modelsPrefixRAM: String { Loc.tr("RAM") }
    public static var modelsPrefixDisk: String { Loc.tr("Disk") }
    public static var modelsPrefixHitRate: String { Loc.tr("Hit rate") }
    public static var modelsCapabilities: String { Loc.tr("Capabilities") }

    public static var sortState: String { Loc.tr("State") }
    public static var sortName: String { Loc.tr("Name") }
    public static var sortLastUsed: String { Loc.tr("Last used") }

    public static var rescanTitle: String { Loc.tr("Rescan result") }
    public static var rescanAdded: String { Loc.tr("Added") }
    public static var rescanRemoved: String { Loc.tr("Removed") }
    public static var rescanNothing: String { Loc.tr("No changes: the models folder matches the registry.") }
    public static var rescanErrorTitle: String { Loc.tr("Rescan failed.") }
    public static func rescanAnnounce(added: Int, removed: Int) -> String {
        Loc.format("Rescan finished: added %1$lld, removed %2$lld.", added, removed)
    }
    public static func rescanFailed(_ message: String) -> String { Loc.format("Rescan failed: %1$@", message) }

    public static var requestsLoading: String { Loc.tr("Loading requests…") }
    public static var requestsEmpty: String { Loc.tr("No requests yet") }
    public static var requestsEmptyHint: String { Loc.tr("Requests appear here as soon as a client calls the API.") }
    public static var requestsNoMatch: String { Loc.tr("No requests match the filters") }
    public static var requestsModel: String { Loc.tr("Model") }
    public static var requestsAllModels: String { Loc.tr("All models") }
    public static var requestsState: String { Loc.tr("State") }
    public static var requestsAllStates: String { Loc.tr("All states") }
    public static var requestsPause: String { Loc.tr("Pause refresh") }
    public static var requestsResume: String { Loc.tr("Resume refresh") }
    public static var requestsPaused: String { Loc.tr("Paused") }
    public static var requestsAutoRefresh: String { Loc.tr("Refreshing every 2 s") }
    public static func requestsCount(shown: Int, total: Int) -> String { Loc.format("%1$lld of %2$lld", shown, total) }
    public static func requestsUpdated(_ when: String) -> String { Loc.format("updated %1$@", when) }
    public static var requestsNotUpdated: String { Loc.tr("not updated yet") }
    public static func requestsRefreshFailed(_ message: String) -> String {
        Loc.format("Refresh failed, showing the last data: %1$@", message)
    }
    public static var requestsID: String { Loc.tr("Request") }
    public static var requestsRoute: String { Loc.tr("Route") }
    public static var requestsQueue: String { Loc.tr("Queue") }
    public static var requestsTTFT: String { Loc.tr("TTFT") }
    public static var requestsDuration: String { Loc.tr("Duration") }
    public static var requestsPrompt: String { Loc.tr("Prompt") }
    public static var requestsCached: String { Loc.tr("Cached") }
    public static var requestsCompletion: String { Loc.tr("Output") }
    public static var requestsTPS: String { Loc.tr("Tok/s") }
    public static var requestsRequestedModel: String { Loc.tr("Requested") }
    public static var requestsRule: String { Loc.tr("Rule") }
    public static var requestsOutcome: String { Loc.tr("Finish / error") }
    public static var requestsStream: String { Loc.tr("stream") }

    public static var overviewLoading: String { Loc.tr("Loading overview…") }
    public static var overviewVersion: String { Loc.tr("Version") }
    public static var overviewUptime: String { Loc.tr("Uptime") }
    public static var overviewHost: String { Loc.tr("Host") }
    public static var overviewDefaultModel: String { Loc.tr("Default model") }
    public static var overviewRequestsTotal: String { Loc.tr("Requests served") }
    public static func overviewErrors(_ n: Int) -> String { Loc.format("%lld errors", n) }
    public static var overviewTokensTotal: String { Loc.tr("Tokens in / out") }
    public static var overviewMemory: String { Loc.tr("Memory") }
    public static var overviewMemoryLimit: String { Loc.tr("Limit") }
    public static var overviewMemoryReserved: String { Loc.tr("Reserved by models") }
    public static var overviewMemoryActive: String { Loc.tr("Active in engines") }
    public static var overviewMemoryFree: String { Loc.tr("Unreserved") }
    public static var overviewMemoryActiveHint: String {
        Loc.tr("Segments show reserved memory per model; the thin dark line shows memory actually active in engines.")
    }
    public static var overviewMemoryNoModels: String { Loc.tr("No model is holding memory.") }
    public static func overviewMemorySummary(reserved: String, limit: String, active: String) -> String {
        Loc.format("Reserved %1$@ of %2$@, active in engines %3$@", reserved, limit, active)
    }
    public static var overviewMemoryInUse: String { Loc.tr("Memory in use") }
    public static var overviewMemoryInUseHint: String {
        Loc.tr(
            "Real memory of all model processes, measured by the system. It can be higher than the memory models report as active, and it stays under the memory limit."
        )
    }
    public static func overviewValue(used: String, limit: String, percent: String) -> String {
        Loc.format("%1$@ of %2$@ (%3$@)", used, limit, percent)
    }
    public static var overviewSwap: String { Loc.tr("Swap") }
    public static var overviewSwapHint: String {
        Loc.tr(
            "Memory of models that the system keeps compressed or swapped out to disk. The limit is enforced by stopping models: when they go over it, silica stops one."
        )
    }
    public static var overviewSwapOff: String {
        Loc.tr("The swap check is off, so silica does not stop models because of swap.")
    }
    public static func overviewSwapUsed(_ used: String) -> String { Loc.format("Swapped out now: %1$@", used) }
    public static var pressureOK: String { Loc.tr("Normal") }
    public static var pressureWarn: String { Loc.tr("Near limit") }
    public static var pressureDanger: String { Loc.tr("At limit") }
    public static var overviewRunning: String { Loc.tr("Running") }
    public static var overviewWaiting: String { Loc.tr("Waiting") }
    public static var overviewTokensPerSecond: String { Loc.tr("Tokens per second") }
    public static var overviewRequestsPerSecond: String { Loc.tr("Requests per second") }
    public static var overviewWindow: String { Loc.tr("Last 2 minutes") }

    public static var signInTitle: String { Loc.tr("Connection refused") }
    public static var signInRejected: String {
        Loc.tr("The gateway refused this connection. The app must run as the same macOS user as the gateway.")
    }
    public static var signInIntro: String {
        Loc.tr(
            "The admin socket only accepts its owner. Run the app as the user who started the gateway, or check the socket path in Settings."
        )
    }
    public static var openSettings: String { Loc.tr("Open Settings") }

    public static var settingsConnection: String { Loc.tr("Connection") }
    public static var settingsSocketPath: String { Loc.tr("Socket path") }
    public static var settingsTest: String { Loc.tr("Test connection") }
    public static var settingsSave: String { Loc.tr("Save and reconnect") }
    public static func settingsTestOK(version: String) -> String { Loc.format("Connected to silica %1$@.", version) }
}

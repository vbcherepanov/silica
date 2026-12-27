import Foundation

public enum Tone: Sendable, Equatable {
    case ok, warn, danger, info, neutral
}

public enum ModelAction: String, Sendable, CaseIterable {
    case load, unload, pin, `default`, activate

    public var title: String {
        switch self {
        case .load: Strings.actionLoad
        case .unload: Strings.actionUnload
        case .pin: Strings.actionPin
        case .default: Strings.actionDefault
        case .activate: Strings.actionActivate
        }
    }
}

public struct ActionAvailability: Sendable, Equatable {
    public var load: Bool
    public var unload: Bool
    public var pin: Bool
    public var makeDefault: Bool
    public var activate: Bool

    public func allows(_ action: ModelAction) -> Bool {
        switch action {
        case .load: load
        case .unload: unload
        case .pin: pin
        case .default: makeDefault
        case .activate: activate
        }
    }
}

public enum ModelRules {
    /// Display order of states: problems first.
    public static let stateOrder: [ModelState] = [
        .failed, .unavailable, .loading, .ready, .draining, .stopping, .unloaded, .unknown,
    ]
    public static let requestStates: [RequestState] = [.queued, .running, .done, .cached, .error, .cancelled]

    public static func isResident(_ state: ModelState) -> Bool {
        state == .loading || state == .ready || state == .draining || state == .stopping
    }

    public static func isTransient(_ state: ModelState) -> Bool {
        state == .loading || state == .draining || state == .stopping
    }

    public static func tone(_ state: ModelState) -> Tone {
        switch state {
        case .unloaded, .unknown: .neutral
        case .loading: .info
        case .ready: .ok
        case .draining, .stopping, .unavailable: .warn
        case .failed: .danger
        }
    }

    public static func tone(_ state: RequestState) -> Tone {
        switch state {
        case .queued: .warn
        case .running: .info
        case .done: .ok
        case .cached: .info
        case .error: .danger
        case .cancelled, .unknown: .neutral
        }
    }

    /// Which actions make sense for a model now; `all` is needed to judge "activate".
    public static func availableActions(for model: Model, among all: [Model]) -> ActionAvailability {
        let othersResident = all.contains { $0.id != model.id && !$0.pinned && isResident($0.state) }
        let switchedAlready = model.state == .ready && model.isDefault && !othersResident
        // A model the server cannot run is never loaded, pinned or chosen; only chat and vision models can be the
        // default, and "activate" swaps the chat model, which makes no sense for an embedding or a speech model.
        let usable = model.state != .unavailable
        let chatLike = model.kind.servesChat
        return ActionAvailability(
            load: model.state == .unloaded || model.state == .failed,
            unload: model.state == .ready || model.state == .draining,
            pin: usable,
            makeDefault: usable && chatLike && !model.isDefault,
            activate: usable && chatLike && model.state != .draining && model.state != .stopping && !switchedAlready)
    }
}

public struct MemoryFigures: Sendable, Equatable {
    public var limitBytes: Int
    public var footprintBytes: Int
    public var swapLimitBytes: Int
    public var swappedBytes: Int

    /// Older gateways omit the newer fields; absent counts as 0.
    public init(_ memory: MemoryInfo) {
        limitBytes = memory.limitBytes
        footprintBytes = memory.engineFootprintBytes ?? 0
        swapLimitBytes = memory.swapLimitBytes ?? 0
        swappedBytes = memory.engineSwappedBytes ?? 0
    }
}

public struct ModelMemoryFigures: Sendable, Equatable {
    public var footprintBytes: Int
    public var swappedBytes: Int
    public var hardLimitBytes: Int

    public init(_ model: Model) {
        footprintBytes = model.footprintActualBytes ?? 0
        swappedBytes = model.swappedBytes ?? 0
        hardLimitBytes = model.hardLimitBytes ?? 0
    }

    public var hasProcess: Bool { hardLimitBytes > 0 || footprintBytes > 0 }
}

public enum Pressure {
    public static let warnRatio = 0.8
    public static let dangerRatio = 1.0

    /// Tone of `used` against `limit`; a limit of 0 (check off or unknown) has no tone.
    public static func tone(used: Int, limit: Int) -> Tone {
        guard limit > 0 else { return .neutral }
        let share = Double(used) / Double(limit)
        if share >= dangerRatio { return .danger }
        if share >= warnRatio { return .warn }
        return .ok
    }

    public static func label(_ tone: Tone) -> String? {
        switch tone {
        case .ok: Strings.pressureOK
        case .warn: Strings.pressureWarn
        case .danger: Strings.pressureDanger
        case .info, .neutral: nil
        }
    }
}

/// One slice of the reserved-memory bar.
public struct MemorySegment: Sendable, Equatable, Identifiable {
    public var id: String
    public var bytes: Int
}

public enum MemoryBreakdown {
    /// Resident models that hold a reservation, largest first.
    public static func segments(of models: [Model]) -> [MemorySegment] {
        models.filter { ModelRules.isResident($0.state) && $0.footprintBytes > 0 }
            .sorted { $0.footprintBytes > $1.footprintBytes }
            .map { MemorySegment(id: $0.id, bytes: $0.footprintBytes) }
    }
}

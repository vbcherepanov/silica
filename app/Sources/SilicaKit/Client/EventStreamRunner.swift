import Foundation

public enum StreamStatus: Sendable, Equatable {
    case idle, connecting, live, retrying, polling
}

public struct EventStreamPolicy: Sendable, Equatable {
    public var baseDelay: Double
    public var maxDelay: Double
    /// Consecutive failures after which the runner also polls so the UI keeps updating.
    public var maxFailures: Int
    public var pollInterval: Double

    public init(baseDelay: Double = 0.5, maxDelay: Double = 10, maxFailures: Int = 3, pollInterval: Double = 2) {
        self.baseDelay = baseDelay
        self.maxDelay = maxDelay
        self.maxFailures = maxFailures
        self.pollInterval = pollInterval
    }

    public func delay(afterFailures failures: Int) -> Double {
        min(baseDelay * pow(2, Double(max(failures - 1, 0))), maxDelay)
    }
}

public enum StreamUpdate: Sendable, Equatable {
    case status(StreamStatus)
    case snapshot(Snapshot)
    case model(Model)
    case downloads([Download])
    case failure(AdminError)
}

/// Keeps one event stream alive: reconnects with exponential backoff, falls back to polling
/// after repeated failures, and stops for good on 401 (retrying cannot fix a wrong key).
/// Runs until the surrounding task is cancelled.
public struct EventStreamRunner: Sendable {
    public typealias Sleep = @Sendable (Double) async throws -> Void

    private let client: any AdminClient
    private let policy: EventStreamPolicy
    private let sleep: Sleep

    public init(
        client: any AdminClient, policy: EventStreamPolicy = EventStreamPolicy(),
        sleep: @escaping Sleep = { try await Task.sleep(for: .seconds($0)) }
    ) {
        self.client = client
        self.policy = policy
        self.sleep = sleep
    }

    public func run(_ emit: @Sendable (StreamUpdate) async -> Void) async {
        var failures = 0
        await emit(.status(.connecting))
        while !Task.isCancelled {
            do {
                for try await event in client.events() {
                    switch event {
                    case .opened:
                        failures = 0
                        await emit(.status(.live))
                    case .snapshot(let snapshot): await emit(.snapshot(snapshot))
                    case .model(let model): await emit(.model(model))
                    case .downloads(let downloads): await emit(.downloads(downloads))
                    }
                }
                throw AdminError.transport(.connectionClosed)
            } catch is CancellationError {
                break
            } catch {
                if Task.isCancelled { break }
                let failure = Self.asAdminError(error)
                await emit(.failure(failure))
                if failure.isUnauthorized {
                    await emit(.status(.idle))
                    return
                }
                failures += 1
                let polling = failures >= policy.maxFailures
                await emit(.status(polling ? .polling : .retrying))
                do {
                    if try await wait(policy.delay(afterFailures: failures), polling: polling, emit: emit) { return }
                } catch {
                    break
                }
            }
        }
        await emit(.status(.idle))
    }

    /// Waits out the backoff; while polling it refreshes every `pollInterval`. True when polling hit a 401.
    private func wait(_ delay: Double, polling: Bool, emit: @Sendable (StreamUpdate) async -> Void) async throws -> Bool
    {
        guard polling else {
            try await sleep(delay)
            return false
        }
        var elapsed = 0.0
        while elapsed < delay {
            do {
                async let overview = client.overview()
                async let models = client.models()
                await emit(.snapshot(Snapshot(overview: try await overview, models: try await models)))
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                let failure = Self.asAdminError(error)
                await emit(.failure(failure))
                if failure.isUnauthorized {
                    await emit(.status(.idle))
                    return true
                }
            }
            let step = min(policy.pollInterval, delay - elapsed)
            try await sleep(step)
            elapsed += step
        }
        return false
    }

    static func asAdminError(_ error: any Error) -> AdminError {
        if let error = error as? AdminError { return error }
        if let error = error as? TransportError { return .transport(error) }
        return .transport(.io(SystemFailure.describe(error).text))
    }
}

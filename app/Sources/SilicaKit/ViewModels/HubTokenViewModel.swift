import Foundation
import Observation

/// The Hugging Face token of the server. The value is handed to the gateway and forgotten: this model never keeps it,
/// never logs it and never reads it back (the gateway does not return it either).
@MainActor
@Observable
public final class HubTokenViewModel {
    public enum Phase: Equatable, Sendable {
        case unknown, loading, ready
        case unsupported
        case unreachable(String)
        case failed(String)
    }

    public private(set) var status: HubTokenStatus?
    public private(set) var phase: Phase = .unknown
    public private(set) var saving = false
    public private(set) var error: String?
    public private(set) var announcement = ""
    /// Called after the token was set or removed, so the catalog can read the new state.
    public var onChanged: (@MainActor () -> Void)?

    private let hub: @MainActor () -> any HubClient

    public init(hub: @escaping @MainActor () -> any HubClient) {
        self.hub = hub
    }

    public func refresh() async {
        phase = .loading
        do {
            status = try await hub().tokenStatus()
            phase = .ready
            error = nil
        } catch is CancellationError {
            phase = .unknown
        } catch {
            fail(error)
        }
    }

    /// Sends `entry` to the gateway. Whitespace around a pasted token is dropped; a token with whitespace inside is not one.
    @discardableResult
    public func save(_ entry: Secret) async -> Bool {
        let value = entry.reveal().trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else {
            error = Loc.tr("Paste a token first.")
            return false
        }
        guard !value.contains(where: \.isWhitespace) else {
            error = HubError.invalidToken.errorDescription
            return false
        }
        return await run(Loc.tr("The token is saved on the server.")) { try await $0.setToken(Secret(value)) }
    }

    @discardableResult
    public func remove() async -> Bool {
        await run(Loc.tr("The token is removed from the server.")) { try await $0.deleteToken() }
    }

    public func dismissError() { error = nil }

    private func run(_ done: String, _ call: (any HubClient) async throws -> HubTokenStatus) async -> Bool {
        guard !saving else { return false }
        saving = true
        error = nil
        defer { saving = false }
        do {
            status = try await call(hub())
            phase = .ready
            announcement = done
            onChanged?()
            return true
        } catch is CancellationError {
            return false
        } catch {
            self.error = HubMessage.of(error)
            Log.settings.error("hub token change failed: \(HubMessage.code(of: error), privacy: .public)")
            return false
        }
    }

    private func fail(_ error: any Error) {
        switch error as? HubError {
        case .unsupported?: phase = .unsupported
        case let hubError? where hubError.isServerUnreachable: phase = .unreachable(HubMessage.of(error))
        default: phase = .failed(HubMessage.of(error))
        }
        Log.settings.error("hub token status failed: \(HubMessage.code(of: error), privacy: .public)")
    }

    public func reset() {
        status = nil
        phase = .unknown
        error = nil
        announcement = ""
    }
}

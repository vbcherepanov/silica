import Foundation
import Observation

public enum TokenExpiry: String, CaseIterable, Identifiable, Sendable {
    case never, week, month, quarter, year

    public var id: String { rawValue }

    /// Go-duration-or-days text the gateway accepts; nil for never.
    public var expiresIn: String? {
        switch self {
        case .never: nil
        case .week: "7d"
        case .month: "30d"
        case .quarter: "90d"
        case .year: "365d"
        }
    }

    public var title: String {
        switch self {
        case .never: Loc.tr("Never")
        case .week: Loc.tr("7 days")
        case .month: Loc.tr("30 days")
        case .quarter: Loc.tr("90 days")
        case .year: Loc.tr("1 year")
        }
    }
}

/// Editable form of a token before it is created.
public struct TokenDraft: Equatable, Sendable {
    public static let maxLabelLength = 64

    public var label = ""
    /// Empty means every model.
    public var models: Set<String> = []
    public var expiry: TokenExpiry = .quarter
    public var ratePerMin: Int?
    public var maxParallel: Int?
    /// One network per line or comma separated.
    public var cidrsText = ""

    public init() {}

    public var cidrs: [String] {
        cidrsText.split(whereSeparator: { $0 == "," || $0.isNewline }).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    public var spec: TokenSpec {
        TokenSpec(
            label: label.trimmingCharacters(in: .whitespaces), models: models.sorted(), expiresIn: expiry.expiresIn,
            ratePerMin: max(ratePerMin ?? 0, 0), maxParallel: max(maxParallel ?? 0, 0), cidrs: cidrs)
    }

    /// Local checks that mirror the gateway's; it keeps the last word.
    public func validate() -> [FieldError] {
        var errors: [FieldError] = []
        let name = label.trimmingCharacters(in: .whitespaces)
        if name.isEmpty { errors.append(FieldError(path: "label", message: Loc.tr("A label is required."))) }
        if name.count > Self.maxLabelLength {
            errors.append(
                FieldError(path: "label", message: Loc.format("At most %lld characters.", Self.maxLabelLength)))
        }
        if let rate = ratePerMin, rate < 0 {
            errors.append(FieldError(path: "rate_per_min", message: Loc.tr("Must not be negative.")))
        }
        if let parallel = maxParallel, parallel < 0 {
            errors.append(FieldError(path: "max_parallel", message: Loc.tr("Must not be negative.")))
        }
        for (index, cidr) in cidrs.enumerated() where !ServeArguments.isCIDR(cidr) {
            errors.append(
                FieldError(
                    path: "cidrs[\(index)]", message: Loc.format("%@ is not a CIDR block like 10.0.0.0/8.", cidr)))
        }
        return errors
    }
}

public struct TokenEditorState: Equatable, Sendable {
    public var draft = TokenDraft()
    public var fieldErrors: [String: String] = [:]
    public var generalError: String?
    public var saving = false
}

/// A secret that exists in memory only until the sheet that shows it is closed.
public struct IssuedSecret: Equatable, Sendable {
    public var secret: Secret
    public var label: String
    public var id: String
    public var rotated: Bool
}

public struct PendingRotation: Equatable, Sendable {
    public var token: TokenInfo
    public var overlap: RotationOverlap = .none
}

public enum RotationOverlap: String, CaseIterable, Identifiable, Sendable {
    case none, tenMinutes, oneHour, oneDay

    public var id: String { rawValue }

    public var argument: String? {
        switch self {
        case .none: nil
        case .tenMinutes: "10m"
        case .oneHour: "1h"
        case .oneDay: "24h"
        }
    }

    public var title: String {
        switch self {
        case .none: Loc.tr("Stop the old secret at once")
        case .tenMinutes: Loc.tr("Keep the old secret for 10 minutes")
        case .oneHour: Loc.tr("Keep the old secret for 1 hour")
        case .oneDay: Loc.tr("Keep the old secret for 24 hours")
        }
    }
}

public enum TokenSourceKind: Sendable, Equatable {
    case gateway
    /// The gateway is not running: `tokens.json` and the `silica token` command are used.
    case offline
}

@MainActor
@Observable
public final class TokensViewModel {
    nonisolated public static let refreshSeconds = 5.0
    nonisolated public static let chatTokenLabel = "silica-app"
    nonisolated public static let chatTokenAccount = "chat.token"

    public private(set) var tokens: [TokenInfo] = []
    public private(set) var configTokens: [ConfigTokenInfo] = []
    public private(set) var loaded = false
    public private(set) var error: String?
    public private(set) var busy = false
    public private(set) var source: TokenSourceKind = .gateway
    public var searchText = ""
    public var stateFilter: TokenState?
    public var editor: TokenEditorState?
    public private(set) var issued: IssuedSecret?
    public var pendingRevoke: TokenInfo?
    public var pendingRotation: PendingRotation?
    public private(set) var hasChatToken = false
    public private(set) var announcement = ""

    private let backend: @MainActor () -> (any TokenBackend, TokenSourceKind)
    private let modelIDs: @MainActor () -> [String]
    private let secrets: any SecretStore
    private let clipboard: any Clipboard
    private let sleep: EventStreamRunner.Sleep
    private var loop: Task<Void, Never>?

    public init(
        backend: @escaping @MainActor () -> (any TokenBackend, TokenSourceKind),
        modelIDs: @escaping @MainActor () -> [String],
        secrets: any SecretStore, clipboard: any Clipboard,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) }
    ) {
        self.backend = backend
        self.modelIDs = modelIDs
        self.secrets = secrets
        self.clipboard = clipboard
        self.sleep = sleep
        refreshChatTokenState()
    }

    public var modelChoices: [String] { modelIDs().sorted() }

    /// Labels for the rules editor's `client` picker: managed and config tokens.
    public var labels: [String] {
        Array(Set(tokens.filter { $0.state == .active }.map(\.label) + configTokens.map(\.label))).sorted()
    }

    public var usableCount: Int { tokens.filter { $0.state == .active }.count }

    public var visible: [TokenInfo] {
        let query = searchText.trimmingCharacters(in: .whitespaces).lowercased()
        return tokens.filter { token in
            if let stateFilter, token.state != stateFilter { return false }
            guard !query.isEmpty else { return true }
            return token.label.lowercased().contains(query) || token.id.lowercased().contains(query)
                || token.models.contains { $0.lowercased().contains(query) }
        }
    }

    // MARK: - Loading

    public func refresh() async {
        let (service, kind) = backend()
        source = kind
        do {
            let list = try await service.list()
            tokens = list.tokens
            configTokens = list.configTokens
            loaded = true
            error = nil
        } catch is CancellationError {
            return
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    public func start() {
        guard loop == nil else { return }
        loop = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refresh()
                let sleep = self.sleep
                do { try await sleep(Self.refreshSeconds) } catch { return }
            }
        }
    }

    public func stop() {
        loop?.cancel()
        loop = nil
    }

    // MARK: - Create

    public func beginCreate() {
        editor = TokenEditorState()
    }

    public func cancelCreate() {
        editor = nil
    }

    public func revalidate() {
        guard var state = editor else { return }
        state.fieldErrors = Self.index(state.draft.validate())
        editor = state
    }

    public func create() async {
        guard var state = editor, !state.saving else { return }
        let local = state.draft.validate()
        state.fieldErrors = Self.index(local)
        state.generalError = nil
        guard local.isEmpty else {
            editor = state
            return
        }
        state.saving = true
        editor = state
        let (service, _) = backend()
        do {
            let result = try await service.create(state.draft.spec)
            editor = nil
            issued = IssuedSecret(secret: result.token, label: result.info.label, id: result.info.id, rotated: false)
            announcement = Loc.format("Token %@ created.", result.info.label)
            Log.settings.info("token created")
            await refresh()
        } catch {
            guard var failed = editor else { return }
            failed.saving = false
            if case AdminError.invalidTokenSpec(let message, let fields) = error {
                failed.fieldErrors = Self.index(fields)
                failed.generalError = fields.isEmpty ? message : nil
            } else {
                failed.generalError = ModelsViewModel.message(of: error)
            }
            editor = failed
        }
    }

    // MARK: - The secret, shown once

    public func copyIssuedSecret() {
        guard let issued else { return }
        clipboard.copySecret(issued.secret.reveal())
        announcement = Loc.tr("Token copied.")
    }

    /// Closing the sheet drops the app's copy; a copy on the pasteboard is removed by the clipboard after a minute.
    public func dismissIssued() {
        issued = nil
    }

    // MARK: - Revoke and rotate

    public func requestRevoke(_ token: TokenInfo) {
        pendingRevoke = token
    }

    public func cancelRevoke() {
        pendingRevoke = nil
    }

    public func confirmRevoke() async {
        guard let token = pendingRevoke else { return }
        await revoke(token)
    }

    /// Takes the token explicitly: SwiftUI clears the pending state when the dialog closes, which can happen
    /// before the button's own action runs.
    public func revoke(_ token: TokenInfo) async {
        pendingRevoke = nil
        let (service, _) = backend()
        await mutate { try await service.revoke(id: token.id) }
        if error == nil { announcement = Loc.format("Token %@ revoked.", token.label) }
    }

    public func requestRotate(_ token: TokenInfo) {
        pendingRotation = PendingRotation(token: token)
    }

    public func cancelRotate() {
        pendingRotation = nil
    }

    public func confirmRotate() async {
        guard let pending = pendingRotation else { return }
        pendingRotation = nil
        let (service, _) = backend()
        busy = true
        defer { busy = false }
        do {
            let result = try await service.rotate(id: pending.token.id, overlap: pending.overlap.argument)
            issued = IssuedSecret(secret: result.token, label: pending.token.label, id: pending.token.id, rotated: true)
            error = nil
            await refresh()
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    private func mutate(_ call: () async throws -> Void) async {
        busy = true
        defer { busy = false }
        do {
            try await call()
            error = nil
            await refresh()
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    // MARK: - The app's own chat token

    public func refreshChatTokenState() {
        hasChatToken = secrets.exists(account: Self.chatTokenAccount)
    }

    /// Makes a token for the built-in chat and keeps it in the Keychain; it is never displayed.
    @discardableResult
    public func createChatToken() async -> Bool {
        let (service, _) = backend()
        let previous = activeChatTokens().map(\.id)
        busy = true
        defer { busy = false }
        do {
            let spec = TokenSpec(label: Self.chatTokenLabel)
            let result = try await service.create(spec)
            try secrets.write(result.token, account: Self.chatTokenAccount)
            // The older secrets of the chat can never be used again, so they must not stay valid.
            for id in previous { try await service.revoke(id: id) }
            refreshChatTokenState()
            error = nil
            announcement = Loc.tr("A token for the built-in chat was created and stored in the Keychain.")
            await refresh()
            return true
        } catch {
            self.error = ModelsViewModel.message(of: error)
            return false
        }
    }

    /// Removes the Keychain item and revokes the chat's token on the server, so no valid secret is left behind.
    public func forgetChatToken() async {
        let stale = activeChatTokens()
        do {
            try secrets.delete(account: Self.chatTokenAccount)
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
        refreshChatTokenState()
        guard !stale.isEmpty else { return }
        let (service, _) = backend()
        await mutate {
            for token in stale { try await service.revoke(id: token.id) }
        }
    }

    private func activeChatTokens() -> [TokenInfo] {
        tokens.filter { $0.label == Self.chatTokenLabel && $0.state == .active }
    }

    static func index(_ errors: [FieldError]) -> [String: String] {
        var map: [String: String] = [:]
        for error in errors where map[error.path] == nil { map[error.path] = error.message }
        return map
    }
}

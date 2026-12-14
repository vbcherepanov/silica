import Foundation

/// The few pasteboard operations the secret copier needs; the app backs it with `NSPasteboard`.
@MainActor
public protocol PasteboardAccess: Sendable {
    var changeCount: Int { get }
    /// Replaces the contents with `text`, marked so that clipboard managers do not record it. Returns the new change count.
    func writeConcealed(_ text: String) -> Int
    func clear()
}

/// Puts a secret on the pasteboard and removes it after `lifetime` seconds, unless something else was copied since.
@MainActor
public final class SecretPasteboard {
    public static let lifetimeSeconds = 60.0

    private let pasteboard: any PasteboardAccess
    private let lifetime: Double
    private let sleep: EventStreamRunner.Sleep
    private var cleanup: Task<Void, Never>?

    public init(
        pasteboard: any PasteboardAccess, lifetime: Double = SecretPasteboard.lifetimeSeconds,
        sleep: @escaping EventStreamRunner.Sleep = { try await Task.sleep(for: .seconds($0)) }
    ) {
        self.pasteboard = pasteboard
        self.lifetime = lifetime
        self.sleep = sleep
    }

    public func copy(_ secret: String) {
        cleanup?.cancel()
        let written = pasteboard.writeConcealed(secret)
        cleanup = Task { [pasteboard, lifetime, sleep] in
            do { try await sleep(lifetime) } catch { return }
            if pasteboard.changeCount == written { pasteboard.clear() }
        }
    }

    /// Awaitable end of the pending cleanup (tests).
    func waitForCleanup() async { await cleanup?.value }
}

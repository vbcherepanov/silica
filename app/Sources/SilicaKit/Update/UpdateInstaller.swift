import CryptoKit
import Foundation
import Security

public enum UpdateError: LocalizedError, Equatable, Sendable {
    case noAnswer, badAnswer, damaged, untrusted, wrongVersion, notReplaceable, busy
    case notReplaced(String), notOpened(String)

    public var errorDescription: String? {
        switch self {
        case .noAnswer: Loc.tr("The update server does not answer. Check your internet connection and try again.")
        case .badAnswer: Loc.tr("The update server answered in an unexpected way. Try again later.")
        case .damaged: Loc.tr("The update file did not download correctly. Try again.")
        case .untrusted:
            Loc.tr("The update is not signed by the Silica author or not notarized by Apple, so it was not installed.")
        case .wrongVersion: Loc.tr("The update file holds a different version, so it was not installed.")
        case .notReplaceable:
            Loc.tr(
                "Silica cannot replace itself in this folder. Move it to the Applications folder and open it from there."
            )
        case .busy:
            Loc.tr(
                "A program is still running from inside Silica, so the update was not installed. Stop a server that was started from this app elsewhere and try again."
            )
        case .notReplaced(let reason):
            Loc.format("The old version is still in place, it could not be replaced: %@", reason)
        case .notOpened(let reason): Loc.format("The update file could not be opened: %@", reason)
        }
    }
}

/// A copy of the new app, next to the installed one, already checked and ready to be swapped in.
struct StagedUpdate: Sendable {
    let app: URL
    /// The temporary folder that holds `app`.
    let folder: URL

    func discard() { try? FileManager.default.removeItem(at: folder) }
}

/// Puts the app from a downloaded disk image in place of the installed one.
struct UpdateInstaller: Sendable {
    private static let appName = "Silica.app"
    private static let tool = URL(filePath: "/usr/bin/hdiutil")
    private static let hashChunk = 1 << 20
    /// The app to replace.
    let target: URL
    /// The code signing requirement that the new app must meet.
    let requirement: String

    /// The same developer and the same app as the running copy, and checked by Apple.
    /// A build without a Developer ID has no such rule that a new version could meet, so it never updates itself.
    static func ownRequirement() throws -> String {
        var code: SecCode?
        var file: SecStaticCode?
        var rule: SecRequirement?
        var text: CFString?
        guard SecCodeCopySelf([], &code) == errSecSuccess, let code,
            SecCodeCopyStaticCode(code, [], &file) == errSecSuccess, let file,
            SecCodeCopyDesignatedRequirement(file, [], &rule) == errSecSuccess, let rule,
            SecRequirementCopyString(rule, [], &text) == errSecSuccess, let text
        else { throw UpdateError.untrusted }
        return "(\(text as String)) and notarized"
    }

    /// Fails early, before anything is downloaded: a copy opened from the disk image or from Downloads cannot be
    /// replaced.
    func checkTarget() throws {
        let manager = FileManager.default
        guard manager.isWritableFile(atPath: target.deletingLastPathComponent().path),
            manager.isWritableFile(atPath: target.path)
        else { throw UpdateError.notReplaceable }
    }

    /// Size and SHA-256 of the image, read in chunks so a 400 MB file never sits in memory.
    static func check(_ image: URL, against release: Release) throws {
        let handle = try FileHandle(forReadingFrom: image)
        defer { try? handle.close() }
        var hasher = SHA256()
        var total = 0
        while let chunk = try handle.read(upToCount: hashChunk), !chunk.isEmpty {
            hasher.update(data: chunk)
            total += chunk.count
        }
        let hash = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        guard total == release.size, hash == release.sha256.lowercased() else { throw UpdateError.damaged }
    }

    /// Copies the app off the image and checks that copy, not the one on the image, so nothing can change in
    /// between.
    func stage(_ image: URL, release: Release, over current: AppVersion) throws -> StagedUpdate {
        try checkTarget()
        try Self.check(image, against: release)
        let manager = FileManager.default
        let folder = try manager.url(
            for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: target, create: true)
        do {
            let fresh = folder.appending(path: Self.appName)
            try copyApp(from: image, to: fresh, mount: folder.appending(path: "image", directoryHint: .isDirectory))
            try verify(fresh)
            let info = NSDictionary(contentsOf: fresh.appending(path: "Contents/Info.plist"))
            guard let text = info?["CFBundleShortVersionString"] as? String, text == release.version,
                let version = AppVersion(text), version > current
            else { throw UpdateError.wrongVersion }
            return StagedUpdate(app: fresh, folder: folder)
        } catch {
            try? manager.removeItem(at: folder)
            throw error
        }
    }

    /// Swaps whole bundles: if it fails, the old app is still there.
    func swap(_ staged: StagedUpdate) throws {
        do { _ = try FileManager.default.replaceItemAt(target, withItemAt: staged.app) } catch {
            throw UpdateError.notReplaced(error.localizedDescription)
        }
    }

    private func copyApp(from image: URL, to fresh: URL, mount: URL) throws {
        try FileManager.default.createDirectory(at: mount, withIntermediateDirectories: false)
        try Self.run([
            "attach", image.path, "-readonly", "-nobrowse", "-noautoopen", "-mountpoint", mount.path,
        ])
        let copied = Result { try FileManager.default.copyItem(at: mount.appending(path: Self.appName), to: fresh) }
        try Self.run(["detach", mount.path, "-force"])
        do { try copied.get() } catch { throw UpdateError.notOpened(error.localizedDescription) }
    }

    func verify(_ app: URL) throws {
        var code: SecStaticCode?
        var rule: SecRequirement?
        guard SecStaticCodeCreateWithPath(app as CFURL, [], &code) == errSecSuccess, let code,
            SecRequirementCreateWithString(requirement as CFString, [], &rule) == errSecSuccess, let rule
        else { throw UpdateError.untrusted }
        let flags = SecCSFlags(
            rawValue: kSecCSStrictValidate | kSecCSCheckAllArchitectures | kSecCSCheckNestedCode)
        guard SecStaticCodeCheckValidity(code, flags, rule) == errSecSuccess else { throw UpdateError.untrusted }
    }

    private static func run(_ arguments: [String]) throws {
        let process = Process()
        let errors = Pipe()
        process.executableURL = tool
        process.arguments = arguments
        process.standardOutput = FileHandle.nullDevice
        process.standardError = errors
        try process.run()
        let text = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw UpdateError.notOpened(text.trimmingCharacters(in: .whitespacesAndNewlines))
        }
    }
}

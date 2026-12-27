import CryptoKit
import Foundation
import Testing

@testable import SilicaKit

private func run(_ tool: String, _ arguments: String...) throws {
    let process = Process()
    process.executableURL = URL(filePath: tool)
    process.arguments = arguments
    process.standardOutput = FileHandle.nullDevice
    process.standardError = FileHandle.nullDevice
    try process.run()
    process.waitUntilExit()
    try #require(process.terminationStatus == 0, "\(tool) \(arguments)")
}

/// A folder served over HTTP on this Mac, with a slow file and a redirect for the download tests.
/// Used from the main actor only for short calls; the slow ones (`app`, `pack`) run off it so other suites that
/// need the main actor are not starved.
private final class Site: @unchecked Sendable {
    let folder = FileManager.default.temporaryDirectory.appending(
        path: "silica-update-\(UUID().uuidString.prefix(8))", directoryHint: .isDirectory)
    let url: URL
    /// The only place images may come from in these tests.
    let base: String
    private let process = Process()

    private static let script = """
        import functools, http.server, sys, time
        class Handler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/slow.dmg':
                    self.send_response(200)
                    self.send_header('Content-Length', str(40 * 1024 * 1024))
                    self.end_headers()
                    try:
                        for _ in range(640):
                            self.wfile.write(b'0' * 65536)
                            self.wfile.flush()
                            time.sleep(0.02)
                    except Exception:
                        pass
                    return
                if self.path == '/redirect.dmg':
                    self.send_response(302)
                    self.send_header('Location', '/Silica.dmg')
                    self.end_headers()
                    return
                super().do_GET()
            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=sys.argv[1]))
        print(server.server_port)
        server.serve_forever()
        """

    init() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let output = Pipe()
        process.executableURL = URL(filePath: "/usr/bin/python3")
        process.arguments = ["-u", "-c", Self.script, folder.path]
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        var line = Data()
        while !line.contains(0x0A) {
            let part = output.fileHandleForReading.availableData
            try #require(!part.isEmpty, "the test server did not start")
            line += part
        }
        let port = String(decoding: line, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        base = "http://127.0.0.1:\(port)/"
        url = try #require(URL(string: base + "updates.json"))
    }

    deinit {
        process.terminate()
        try? FileManager.default.removeItem(at: folder)
    }

    /// A small signed app with nothing but its version and a program.
    @discardableResult
    func app(_ version: String, at path: String, identifier: String = "test.silica") async throws -> URL {
        try await Task.detached { try self.makeApp(version, at: path, identifier: identifier) }.value
    }

    @discardableResult
    func makeApp(_ version: String, at path: String, identifier: String = "test.silica") throws -> URL {
        let app = folder.appending(path: path, directoryHint: .isDirectory)
        let programs = app.appending(path: "Contents/MacOS")
        try FileManager.default.createDirectory(at: programs, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: URL(filePath: "/usr/bin/true"), to: programs.appending(path: "Silica"))
        let info = [
            "CFBundleIdentifier": identifier, "CFBundleExecutable": "Silica", "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": version,
        ]
        try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            .write(to: app.appending(path: "Contents/Info.plist"))
        try run("/usr/bin/codesign", "--force", "--sign", "-", app.path)
        return app
    }

    /// Packs `image/` into a disk image.
    func pack() async throws {
        try await Task.detached { try self.packSync() }.value
    }

    private func packSync() throws {
        try run(
            "/usr/bin/hdiutil", "create", "-volname", "Silica test", "-srcfolder",
            folder.appending(path: "image").path, "-ov", "-format", "UDZO", folder.appending(path: "Silica.dmg").path)
    }

    func publish(
        _ version: String, system: String = "14.0", url: String? = nil, size: Int? = nil, sha256: String? = nil
    ) throws {
        let data = (try? Data(contentsOf: folder.appending(path: "Silica.dmg"))) ?? Data()
        let hash = sha256 ?? SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let release: [String: Any] = [
            "version": version, "minimumSystem": system, "url": url ?? base + "Silica.dmg",
            "size": size ?? data.count, "sha256": hash, "notes": ["en": ["News"], "ru": ["Новости"]],
        ]
        try JSONSerialization.data(withJSONObject: release).write(to: folder.appending(path: "updates.json"))
    }

    func version(of app: URL) -> String? {
        NSDictionary(contentsOf: app.appending(path: "Contents/Info.plist"))?["CFBundleShortVersionString"] as? String
    }
}

/// Stands in for the app's server: records what the updater asked of it, and what the bundle looked like then.
@MainActor
private final class ServerSpy {
    var events: [String] = []
    var running: Bool
    var model: String?
    var versionWhenStopped: String?
    private let installed: URL

    init(running: Bool, model: String? = "m1", installed: URL) {
        self.running = running
        self.model = model
        self.installed = installed
    }

    var control: UpdateServerControl {
        UpdateServerControl(
            isRunning: { self.running }, activeModel: { self.model },
            stop: {
                self.events.append("stop")
                self.versionWhenStopped =
                    NSDictionary(
                        contentsOf: self.installed.appending(path: "Contents/Info.plist"))?[
                        "CFBundleShortVersionString"] as? String
            },
            start: { self.events.append("start \($0 ?? "-")") })
    }
}

@MainActor
@Suite(.serialized, .english, .timeLimit(.minutes(2)))
struct UpdateTests {
    private static let rule = "identifier \"test.silica\""
    private let site: Site
    private let installed: URL
    private let work: URL
    private let defaults = VolatileDefaults()

    init() throws {
        site = try Site()
        installed = try site.makeApp("1.0.0", at: "Applications/Silica.app")
        work = site.folder.appending(path: "work", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
    }

    private func updater(
        _ version: String = "1.0.0", rule: String = rule, spy: ServerSpy? = nil, prefix: String? = nil,
        foreign: @escaping @Sendable (URL) -> [Int32] = { _ in [] }
    ) throws -> Updater {
        let target = installed
        let updater = Updater(
            current: try #require(AppVersion(version)), feed: site.url, allowedPrefix: prefix ?? site.base,
            target: target, settings: UpdateSettings(defaults: defaults), directory: work, foreignProcesses: foreign
        ) { UpdateInstaller(target: target, requirement: rule) }
        if let spy { updater.control = spy.control }
        return updater
    }

    private func spy(running: Bool = true) -> ServerSpy { ServerSpy(running: running, installed: installed) }

    private func expectRefusal(_ error: UpdateError, rule: String = rule) async throws {
        let spy = spy()
        let updater = try updater(rule: rule, spy: spy)
        await updater.check()
        guard case .available = updater.state else {
            Issue.record("no update: \(updater.state) \(updater.problem ?? "")")
            return
        }
        #expect(await !updater.install())
        #expect(updater.problem == error.localizedDescription)
        // The old app is untouched, the server was never stopped and the button is there to try again.
        #expect(site.version(of: installed) == "1.0.0")
        #expect(spy.events.isEmpty)
        #expect(updater.settings.consumeRestart() == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: work.path).isEmpty)
        guard case .available = updater.state else {
            Issue.record("cannot try again")
            return
        }
    }

    private func publishNew() async throws {
        try await site.app("1.1.0", at: "image/Silica.app")
        try await site.pack()
        try site.publish("1.1.0")
    }

    @Test func versionsAreComparedByNumber() throws {
        func version(_ text: String) throws -> AppVersion { try #require(AppVersion(text)) }
        #expect(try version("1.10") > version("1.9.9"))
        #expect(try version("1.0") == version("1.0.0"))
        #expect(try version("2") > version("1.99"))
        for text in ["", "1.", "1..2", "1.0-beta", "-1", "v1", "1.²"] { #expect(AppVersion(text) == nil, "\(text)") }
    }

    @Test func newVersionReplacesTheOldOne() async throws {
        try await publishNew()
        let updater = try updater()
        await updater.check()
        guard case .available(let release) = updater.state else {
            Issue.record("no update: \(updater.state)")
            return
        }
        #expect(release.notes(in: ["ru-RS", "en"]) == ["Новости"])
        #expect(release.notes(in: ["it"]) == ["News"])
        #expect(await updater.install(), "\(updater.problem ?? "")")
        #expect(updater.state == .installed(release))
        #expect(site.version(of: installed) == "1.1.0")
        try run("/usr/bin/codesign", "--verify", "--strict", installed.path)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: installed.deletingLastPathComponent().path) == [
                "Silica.app"
            ])
        #expect(try FileManager.default.contentsOfDirectory(atPath: work.path).isEmpty)
        #expect(updater.downloaded > 0)
    }

    @Test func redirectedImageIsFollowed() async throws {
        try await publishNew()
        try site.publish("1.1.0", url: site.base + "redirect.dmg")
        let updater = try updater()
        await updater.check()
        #expect(await updater.install(), "\(updater.problem ?? "")")
        #expect(site.version(of: installed) == "1.1.0")
    }

    @Test func sameOlderOrUnsupportedVersionIsNotOffered() async throws {
        for (version, system) in [("1.0.0", "14.0"), ("0.9", "14.0"), ("1.1.0", "99.0"), ("nonsense", "14.0")] {
            try site.publish(version, system: system, size: 100)
            let updater = try updater()
            await updater.check()
            #expect(updater.state == .current, "\(version) for \(system)")
        }
    }

    @Test func damagedFileIsRefused() async throws {
        try await publishNew()
        try site.publish("1.1.0", sha256: String(repeating: "0", count: 64))
        try await expectRefusal(.damaged)
    }

    @Test func fileLargerThanPromisedIsRefused() async throws {
        try await publishNew()
        try site.publish("1.1.0", size: 1000)
        try await expectRefusal(.damaged)
    }

    @Test func foreignSignatureIsRefused() async throws {
        try await site.app("1.1.0", at: "image/Silica.app", identifier: "test.other")
        try await site.pack()
        try site.publish("1.1.0")
        try await expectRefusal(.untrusted)
    }

    @Test func changedAppIsRefused() async throws {
        let app = try await site.app("1.0.5", at: "image/Silica.app")
        let info = app.appending(path: "Contents/Info.plist")
        try String(contentsOf: info, encoding: .utf8).replacingOccurrences(of: "1.0.5", with: "1.1.0")
            .write(to: info, atomically: true, encoding: .utf8)
        try await site.pack()
        try site.publish("1.1.0")
        try await expectRefusal(.untrusted)
    }

    @Test func appWithoutNotarizationIsRefused() async throws {
        try await publishNew()
        try await expectRefusal(.untrusted, rule: "(\(Self.rule)) and notarized")
    }

    /// An old signed image under a new number must not bring old holes back.
    @Test func oldAppUnderNewNumberIsRefused() async throws {
        try await site.app("0.9.0", at: "image/Silica.app")
        try await site.pack()
        try site.publish("1.1.0")
        try await expectRefusal(.wrongVersion)
    }

    @Test func missingImageIsRefusedWithoutStoppingTheServer() async throws {
        try site.publish("1.1.0", url: site.base + "missing.dmg", size: 100)
        try await expectRefusal(.badAnswer)
    }

    @Test func imageOutsideTheAllowedPlaceIsRefused() async throws {
        let outside = [
            "https://example.com/Silica.dmg", "//example.com/Silica.dmg", "/Silica.dmg", "file:///etc/hosts",
            "http://127.0.0.1:1/Silica.dmg", site.base + "../Silica.dmg",
            site.base.replacingOccurrences(of: "http://", with: "http://user@") + "x.dmg",
        ]
        for url in outside {
            try site.publish("1.1.0", url: url, size: 100)
            let updater = try updater()
            await updater.check()
            #expect(updater.state == .idle, "\(url)")
            #expect(updater.problem == UpdateError.badAnswer.localizedDescription, "\(url)")
        }
    }

    @Test func githubReleasesAreTheDefaultPlace() async throws {
        let github = Updater.imagePrefix
        #expect(github.hasPrefix("https://github.com/vbcherepanov/silica/releases/download/"))
        let refused = [
            "http://github.com/vbcherepanov/silica/releases/download/v1.1.0/Silica.dmg",
            "https://github.com.example.com/vbcherepanov/silica/releases/download/v1.1.0/Silica.dmg",
            "https://github.com/someone/silica/releases/download/v1.1.0/Silica.dmg",
            github + "../../../../evil/Silica.dmg", "https://runsilica.com/Silica.dmg",
        ]
        for url in refused {
            try site.publish("1.1.0", url: url, size: 100)
            let updater = try updater(prefix: github)
            await updater.check()
            #expect(updater.state == .idle && updater.problem == UpdateError.badAnswer.localizedDescription, "\(url)")
        }
        try site.publish("1.1.0", url: github + "v1.1.0/Silica-1.1.0.dmg", size: 100)
        let updater = try updater(prefix: github)
        await updater.check()
        guard case .available = updater.state else {
            Issue.record("not offered: \(updater.state) \(updater.problem ?? "")")
            return
        }
    }

    @Test func lockedFolderIsExplainedBeforeDownload() async throws {
        try site.publish("1.1.0", url: site.base + "missing.dmg", size: 100)
        let folder = installed.deletingLastPathComponent().path
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder) }
        try await expectRefusal(.notReplaceable)
    }

    @Test func troubleWithTheSiteIsToldOnlyWhenAsked() async throws {
        let updater = try updater()
        await updater.check(isQuiet: true)
        #expect(updater.state == .idle && updater.problem == nil)
        await updater.check()
        #expect(updater.state == .idle && updater.problem == UpdateError.badAnswer.localizedDescription)
        try Data("<html>".utf8).write(to: site.folder.appending(path: "updates.json"))
        await updater.check()
        #expect(updater.problem == UpdateError.badAnswer.localizedDescription)
        let target = installed
        let nobody = Updater(
            current: try #require(AppVersion("1")), feed: try #require(URL(string: "http://127.0.0.1:1/updates.json")),
            target: target, settings: UpdateSettings(defaults: defaults)
        ) { throw UpdateError.untrusted }
        await nobody.check()
        #expect(nobody.problem == UpdateError.noAnswer.localizedDescription)
    }

    @Test func serverStopsOnlyAfterEverythingIsVerified() async throws {
        try await publishNew()
        let spy = spy()
        let scans = LockedBox<[String]>([])
        let target = installed
        let updater = try updater(spy: spy) { folder in
            scans.mutate { $0.append("scan \(folder.lastPathComponent)") }
            return []
        }
        await updater.check()
        #expect(await updater.install(), "\(updater.problem ?? "")")
        // Stopped once, while the old app was still in place and the new copy was already checked.
        #expect(spy.events == ["stop"])
        #expect(spy.versionWhenStopped == "1.0.0")
        #expect(scans.value == ["scan \(target.lastPathComponent)"])
        #expect(site.version(of: installed) == "1.1.0")
        // The new copy is told to start the server again, with the model that was active.
        #expect(updater.settings.consumeRestart() == UpdateSettings.Restart(model: "m1"))
    }

    @Test func serverThatWasNotRunningIsLeftAlone() async throws {
        try await publishNew()
        let spy = spy(running: false)
        let updater = try updater(spy: spy)
        await updater.check()
        #expect(await updater.install(), "\(updater.problem ?? "")")
        #expect(spy.events.isEmpty)
        #expect(updater.settings.consumeRestart() == nil)
    }

    @Test func bundleIsNotSwappedWhileAForeignProcessRunsFromIt() async throws {
        try await publishNew()
        let spy = spy()
        let updater = try updater(spy: spy) { _ in [4242] }
        await updater.check()
        #expect(await !updater.install())
        #expect(updater.problem == UpdateError.busy.localizedDescription)
        #expect(site.version(of: installed) == "1.0.0")
        // The server went down for the check, so it comes back, and nothing is left to start a second time.
        #expect(spy.events == ["stop", "start m1"])
        #expect(updater.settings.consumeRestart() == nil)
        #expect(updater.isAvailable)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: installed.deletingLastPathComponent().path) == [
                "Silica.app"
            ])
    }

    @Test func serverStartsAgainWhenTheSwapFails() async throws {
        try await publishNew()
        let spy = spy()
        let folder = installed.deletingLastPathComponent().path
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder) }
        // Runs after the server stopped and before the swap: the folder becomes read-only, so the swap fails.
        let updater = try updater(spy: spy) { _ in
            try? FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder)
            return []
        }
        await updater.check()
        #expect(await !updater.install())
        #expect(updater.problem?.hasPrefix("The old version is still in place") == true, "\(updater.problem ?? "")")
        #expect(site.version(of: installed) == "1.0.0")
        #expect(spy.events == ["stop", "start m1"])
        #expect(updater.settings.consumeRestart() == nil)
        #expect(updater.isAvailable)
    }

    @Test func downloadCanBeCancelled() async throws {
        try await publishNew()
        try site.publish("1.1.0", url: site.base + "slow.dmg", size: 40 * 1024 * 1024)
        let spy = spy()
        let updater = try updater(spy: spy)
        await updater.check()
        let job = Task { await updater.install() }
        #expect(await waitUntil(timeout: 20) { updater.downloaded > 0 && updater.isDownloading })
        #expect(updater.progress.map { $0 > 0 && $0 < 1 } == true)
        #expect(updater.progressText?.contains(" of ") == true)
        updater.cancelDownload()
        #expect(await job.value == false)
        // Nothing to report, nothing left on disk, the server was never touched and the button is back.
        #expect(updater.problem == nil)
        #expect(updater.isAvailable)
        #expect(spy.events.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: work.path).isEmpty)
        #expect(site.version(of: installed) == "1.0.0")
    }

    @Test func foreignProcessesAreFoundByTheirExecutable() async throws {
        let bundle = site.folder.appending(path: "Probe.app", directoryHint: .isDirectory)
        let programs = bundle.appending(path: "Contents/MacOS")
        try FileManager.default.createDirectory(at: programs, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: URL(filePath: "/bin/sleep"), to: programs.appending(path: "probe"))
        let child = Process()
        child.executableURL = programs.appending(path: "probe")
        child.arguments = ["30"]
        try child.run()
        defer {
            child.terminate()
            child.waitUntilExit()
        }
        let pid = child.processIdentifier
        #expect(await waitUntil { ProcessScan.pids(inside: bundle).contains(pid) })
        #expect(!ProcessScan.pids(inside: bundle, excluding: pid).contains(pid))
        #expect(ProcessScan.pids(inside: site.folder.appending(path: "Other.app")).isEmpty)
    }
}

@Suite struct UpdateSettingsTests {
    private func settings(_ defaults: UserDefaults, at date: Date = Date(timeIntervalSince1970: 1_000_000))
        -> UpdateSettings
    {
        UpdateSettings(defaults: defaults, now: { date })
    }

    @Test func automaticChecksAreOnUntilTurnedOff() {
        let defaults = VolatileDefaults()
        #expect(settings(defaults).checksAutomatically)
        settings(defaults).checksAutomatically = false
        #expect(!settings(defaults).checksAutomatically)
        settings(defaults).checksAutomatically = true
        #expect(settings(defaults).checksAutomatically)
    }

    @Test func restartNoteWorksOnce() {
        let defaults = VolatileDefaults()
        let store = settings(defaults)
        store.noteRestart(model: "qwen")
        #expect(store.consumeRestart() == UpdateSettings.Restart(model: "qwen"))
        #expect(store.consumeRestart() == nil)
        store.noteRestart(model: nil)
        #expect(store.consumeRestart() == UpdateSettings.Restart(model: nil))
        store.noteRestart(model: "a")
        store.clearRestart()
        #expect(store.consumeRestart() == nil)
    }

    @Test func staleOrMalformedNoteDoesNoHarm() {
        let defaults = VolatileDefaults()
        let now = Date(timeIntervalSince1970: 1_000_000)
        let store = settings(defaults, at: now)
        let key = UpdateSettings.restartKey
        let stale = settings(defaults, at: now.addingTimeInterval(-UpdateSettings.restartLifetime - 1))
        stale.noteRestart(model: "old")
        #expect(store.consumeRestart() == nil)
        settings(defaults, at: now.addingTimeInterval(60)).noteRestart(model: "future")
        #expect(store.consumeRestart() == nil)
        let garbage: [Any] = [
            "garbage", "", "{}", "{\"model\":1,\"at\":\"x\"}", "[1,2]", "{\"at\":null}", 42, true, ["model": "x"],
        ]
        for value in garbage {
            defaults.set(value, forKey: key)
            #expect(store.consumeRestart() == nil, "\(value)")
            #expect(defaults.object(forKey: key) == nil, "\(value)")
        }
        defaults.set("{\"model\":\"  \",\"at\":1000000}", forKey: key)
        #expect(store.consumeRestart() == UpdateSettings.Restart(model: nil))
    }
}

@MainActor
@Suite(.serialized, .english) struct UpdateLaunchTests {
    /// Counts the starts it is asked for and refuses them: no server is ever run by these tests.
    final class CountingLauncher: ProcessLauncher, @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        var launches: Int { lock.withLock { count } }

        func launch(executable: String, arguments: [String], environment: [String: String]) throws -> any RunningChild {
            lock.withLock { count += 1 }
            throw LaunchError.failed("not started in this test")
        }
    }

    private func launch(prepare: ((VolatileDefaults) -> Void)? = nil) async throws -> (launches: Int, left: Bool) {
        let defaults = VolatileDefaults()
        prepare?(defaults)
        let settings = UpdateSettings(defaults: defaults)
        let updater = Updater(
            current: try #require(AppVersion("1.0.0")), feed: try #require(URL(string: "http://127.0.0.1:1/x")),
            target: URL(filePath: "/nonexistent/Silica.app"), settings: settings
        ) { throw UpdateError.untrusted }
        updater.setChecksAutomatically(false)
        let launcher = CountingLauncher()
        var serve = ServeSettings()
        serve.binaryPath = "/usr/bin/true"
        let client = StubClient()
        client.onOverview = { throw AdminError.configuration("down") }
        client.onEvents = { AsyncThrowingStream { $0.finish(throwing: AdminError.configuration("down")) } }
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client),
            dependencies: testDependencies(store: InMemoryServeStore(serve), launcher: launcher),
            socketOverride: NSTemporaryDirectory() + "silica-upd-\(UUID().uuidString.prefix(6)).sock",
            updater: updater)
        await app.launch()
        app.disconnect()
        return (launcher.launches, defaults.object(forKey: UpdateSettings.restartKey) != nil)
    }

    @Test func noteStartsTheServerOnceEvenWhenStartOnLaunchIsOff() async throws {
        let result = try await launch { UpdateSettings(defaults: $0).noteRestart(model: "m1") }
        #expect(result.launches == 1)
        #expect(!result.left)
    }

    @Test func withoutANoteTheServerStaysDown() async throws {
        let result = try await launch()
        #expect(result.launches == 0)
    }

    @Test func staleOrMalformedNoteStartsNothingAndIsRemoved() async throws {
        for value in ["{\"model\":\"m\",\"at\":1}", "garbage", "{}"] {
            let result = try await launch { $0.set(value, forKey: UpdateSettings.restartKey) }
            #expect(result.launches == 0 && !result.left, "\(value)")
        }
    }

    @Test func aRunWithoutAVersionHasNoUpdater() {
        // A tool or a bare folder has no version in its Info.plist, so nothing is checked or installed.
        let bare = Bundle(path: NSTemporaryDirectory())
        #expect(bare != nil)
        #expect(Updater(bundle: bare ?? .main, settings: UpdateSettings(defaults: VolatileDefaults())) == nil)
    }
}

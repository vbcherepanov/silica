import Foundation
import Observation

/// What the updater needs from the app to stop and start the server around a swap of the bundle.
public struct UpdateServerControl: Sendable {
    /// True while the app's own server process runs or is starting.
    public var isRunning: @MainActor () -> Bool
    /// The model that is active now, to make it active again after the update.
    public var activeModel: @MainActor () -> String?
    public var stop: @MainActor () async -> Void
    public var start: @MainActor (_ activate: String?) async -> Void

    public init(
        isRunning: @escaping @MainActor () -> Bool, activeModel: @escaping @MainActor () -> String?,
        stop: @escaping @MainActor () async -> Void, start: @escaping @MainActor (_ activate: String?) async -> Void
    ) {
        self.isRunning = isRunning
        self.activeModel = activeModel
        self.stop = stop
        self.start = start
    }

    /// For an app that manages no server.
    public static let none = UpdateServerControl(
        isRunning: { false }, activeModel: { nil }, stop: {}, start: { _ in })
}

/// Asks the site for a newer version and installs it when the user says so.
@MainActor
@Observable
public final class Updater {
    public enum State: Equatable, Sendable {
        case idle, checking
        /// Nothing newer.
        case current
        case available(Release)
        /// The image is coming in; `downloaded` counts the bytes.
        case downloading(Release)
        /// Checking the image and the new copy, stopping the server, swapping the bundle.
        case installing(Release)
        /// The new version is in place and starts with the next launch.
        case installed(Release)
    }

    public nonisolated static let feed = URL(string: "https://runsilica.com/updates.json")!
    public nonisolated static let imagePrefix = "https://github.com/vbcherepanov/silica/releases/download/"
    private static let checkInterval: Duration = .seconds(24 * 3600)
    private static let answerLimit = 1_000_000
    private static let imageLimit = 8 << 30
    private static let timeout: TimeInterval = 30
    private static let downloadTimeout: TimeInterval = 120

    public private(set) var state: State = .idle
    /// Why the last check or update did not work.
    public internal(set) var problem: String?
    /// Bytes of the image received so far.
    public private(set) var downloaded: Int64 = 0
    /// The new version is in place and the app is about to start again.
    public private(set) var isRestarting = false
    /// Whether the app asks about new versions on its own.
    public private(set) var checksAutomatically: Bool
    @ObservationIgnored public var control: UpdateServerControl = .none
    @ObservationIgnored public let settings: UpdateSettings

    @ObservationIgnored private let current: AppVersion
    @ObservationIgnored private let feed: URL
    @ObservationIgnored private let allowedPrefix: String
    @ObservationIgnored private let target: URL
    @ObservationIgnored private let directory: URL
    @ObservationIgnored private let installer: @Sendable () throws -> UpdateInstaller
    @ObservationIgnored private let foreignProcesses: @Sendable (URL) -> [Int32]
    @ObservationIgnored private let session: URLSession
    @ObservationIgnored private let downloadConfiguration: URLSessionConfiguration
    @ObservationIgnored private var timer: Task<Void, Never>?
    @ObservationIgnored private var download: ImageDownload?

    /// `nil` when the running copy has no version, as in tests and tools.
    public convenience init?(
        feed: URL = Updater.feed, allowedPrefix: String = Updater.imagePrefix, bundle: Bundle = .main,
        settings: UpdateSettings
    ) {
        guard
            let current = (bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String).flatMap(
                AppVersion.init)
        else { return nil }
        let target = bundle.bundleURL
        self.init(current: current, feed: feed, allowedPrefix: allowedPrefix, target: target, settings: settings) {
            UpdateInstaller(target: target, requirement: try UpdateInstaller.ownRequirement())
        }
    }

    init(
        current: AppVersion, feed: URL, allowedPrefix: String = Updater.imagePrefix, target: URL,
        settings: UpdateSettings, directory: URL = FileManager.default.temporaryDirectory,
        foreignProcesses: @escaping @Sendable (URL) -> [Int32] = { ProcessScan.pids(inside: $0) },
        installer: @escaping @Sendable () throws -> UpdateInstaller
    ) {
        self.current = current
        self.feed = feed
        self.allowedPrefix = allowedPrefix
        self.target = target
        self.settings = settings
        self.directory = directory
        self.foreignProcesses = foreignProcesses
        self.installer = installer
        checksAutomatically = settings.checksAutomatically
        // No cookies, no cache, nothing about the user: the site learns only that someone asked.
        func configure(_ timeout: TimeInterval) -> URLSessionConfiguration {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.httpShouldSetCookies = false
            configuration.httpCookieAcceptPolicy = .never
            configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
            configuration.timeoutIntervalForRequest = timeout
            configuration.httpAdditionalHeaders = ["User-Agent": "Silica"]
            return configuration
        }
        session = URLSession(configuration: configure(Self.timeout))
        downloadConfiguration = configure(Self.downloadTimeout)
    }

    /// Turns the daily check on or off and remembers the choice. Turning it off leaves the button in the settings.
    public func setChecksAutomatically(_ isOn: Bool) {
        checksAutomatically = isOn
        settings.checksAutomatically = isOn
        setAutomatic(isOn)
    }

    /// Starts the daily check if the user has it on; called once at launch.
    public func startAutomaticChecks() { setAutomatic(checksAutomatically) }

    /// Checks now and then once a day.
    private func setAutomatic(_ isOn: Bool) {
        guard isOn else {
            timer?.cancel()
            timer = nil
            return
        }
        guard timer == nil else { return }
        timer = Task { [weak self] in
            while !Task.isCancelled {
                await self?.check(isQuiet: true)
                do { try await Task.sleep(for: Self.checkInterval) } catch { return }
            }
        }
    }

    /// A quiet check keeps its troubles to itself: without internet there is nothing to tell.
    public func check(isQuiet: Bool = false) async {
        switch state {
        case .checking, .downloading, .installing, .installed: return
        case .idle, .current, .available: break
        }
        let before = state
        state = .checking
        problem = nil
        do {
            let release = try await latest()
            state = isNewer(release) ? .available(release) : .current
        } catch {
            state = before
            if !isQuiet { problem = error.localizedDescription }
        }
    }

    /// Stops the download that is under way; the update stays available.
    public func cancelDownload() { download?.cancel() }

    /// Downloads, checks and puts the new version in place. The server is stopped only after everything has been
    /// checked, and started again if the swap does not happen. Returns whether the app should start again.
    public func install() async -> Bool {
        guard case .available(let release) = state else { return false }
        state = .downloading(release)
        problem = nil
        downloaded = 0
        var image: URL?
        var staged: StagedUpdate?
        defer {
            if let image { try? FileManager.default.removeItem(at: image) }
            staged?.discard()
        }
        do {
            let installer = try installer()
            try installer.checkTarget()
            let job = ImageDownload(
                configuration: downloadConfiguration, directory: directory, limit: Int64(release.size)
            ) { [weak self] bytes in
                Task { @MainActor in self?.noteProgress(bytes) }
            }
            download = job
            defer { download = nil }
            let file = try await job.run(try imageURL(of: release))
            image = file
            state = .installing(release)
            let copy = try await Self.offMain { [current] in
                try installer.stage(file, release: release, over: current)
            }
            staged = copy
            try await replace(installer, with: copy)
            state = .installed(release)
            return true
        } catch is CancellationError {
            state = .available(release)
            return false
        } catch {
            state = .available(release)
            problem = (error as? UpdateError ?? .notOpened(error.localizedDescription)).localizedDescription
            return false
        }
    }

    /// The point of no return: the server stops, nothing else runs from the bundle, the bundle is swapped.
    private func replace(_ installer: UpdateInstaller, with staged: StagedUpdate) async throws {
        let wasRunning = control.isRunning()
        let model = wasRunning ? control.activeModel() : nil
        if wasRunning { await control.stop() }
        do {
            let scan = foreignProcesses
            let folder = installer.target
            guard try await Self.offMain({ scan(folder) }).isEmpty else { throw UpdateError.busy }
            if wasRunning { settings.noteRestart(model: model) }
            try await Self.offMain { try installer.swap(staged) }
        } catch {
            settings.clearRestart()
            if wasRunning { await control.start(model) }
            throw error
        }
    }

    /// Opens the app again once this copy has quit. The caller then quits.
    public func prepareRelaunch() throws {
        guard case .installed = state else { return }
        let helper = Process()
        helper.executableURL = URL(filePath: "/bin/sh")
        helper.arguments = [
            "-c",
            "n=0; while /bin/kill -0 \"$1\" 2>/dev/null; do n=$((n+1)); [ $n -gt 600 ] && exit 1; /bin/sleep 0.1; done; exec /usr/bin/open \"$2\"",
            "relaunch", String(ProcessInfo.processInfo.processIdentifier), target.path,
        ]
        try helper.run()
        isRestarting = true
    }

    private func noteProgress(_ bytes: Int64) {
        guard case .downloading = state else { return }
        downloaded = max(downloaded, bytes)
    }

    private func isNewer(_ release: Release) -> Bool {
        guard let version = AppVersion(release.version), let needed = AppVersion(release.minimumSystem) else {
            return false
        }
        let system = ProcessInfo.processInfo.operatingSystemVersion
        guard
            let here = AppVersion("\(system.majorVersion).\(system.minorVersion).\(system.patchVersion)")
        else { return false }
        return version > current && here >= needed
    }

    private func latest() async throws -> Release {
        let (data, response) = try await answer { try await session.data(from: feed) }
        guard isGood(response), data.count <= Self.answerLimit,
            let release = try? JSONDecoder().decode(Release.self, from: data), (try? imageURL(of: release)) != nil
        else { throw UpdateError.badAnswer }
        return release
    }

    /// Only the place the app was configured to take images from, whatever the description says.
    private func imageURL(of release: Release) throws -> URL {
        guard release.url.hasPrefix(allowedPrefix), let url = URL(string: release.url),
            let base = URL(string: allowedPrefix), url.scheme == base.scheme, url.host() == base.host(),
            url.port == base.port, url.user == nil, !url.path.split(separator: "/").contains(".."),
            (1...Self.imageLimit).contains(release.size)
        else { throw UpdateError.badAnswer }
        return url
    }

    private func isGood(_ response: URLResponse) -> Bool { (response as? HTTPURLResponse)?.statusCode == 200 }

    private func answer<Value>(_ load: () async throws -> Value) async throws -> Value {
        do { return try await load() } catch is URLError { throw UpdateError.noAnswer }
    }

    private nonisolated static func offMain<Value: Sendable>(
        _ work: @escaping @Sendable () throws -> Value
    ) async throws -> Value {
        try await Task.detached(priority: .userInitiated, operation: work).value
    }
}

extension Updater {
    /// The release that is on offer or on its way in.
    public var pending: Release? {
        switch state {
        case .available(let release), .downloading(let release), .installing(let release), .installed(let release):
            release
        case .idle, .checking, .current: nil
        }
    }

    /// The release to announce in the menu-bar panel: only one that has not been started yet.
    public var availableRelease: Release? { if case .available(let release) = state { release } else { nil } }

    public var isDownloading: Bool { if case .downloading = state { true } else { false } }
    public var isBusy: Bool {
        switch state {
        case .downloading, .installing: true
        case .idle, .checking, .current, .available, .installed: isRestarting
        }
    }
    public var needsOnlyRestart: Bool { if case .installed = state { !isRestarting } else { false } }
    public var isAvailable: Bool { if case .available = state { true } else { false } }

    /// How much of the image has arrived, 0...1.
    public var progress: Double? {
        guard case .downloading(let release) = state else { return nil }
        return Fmt.ratio(Int(downloaded), release.size)
    }

    /// "12.3 MiB of 404 MiB" while the image comes in.
    public var progressText: String? {
        guard case .downloading(let release) = state else { return nil }
        return Loc.format("%1$@ of %2$@", Fmt.bytes(Int(downloaded)), Fmt.bytes(release.size))
    }

    public var status: String {
        switch state {
        case .idle: Loc.tr("New versions come from runsilica.com")
        case .checking: Loc.tr("Looking for a new version")
        case .current: Loc.tr("You have the latest version")
        case .available(let release): Loc.format("Version %@ is available", release.version)
        case .downloading(let release): Loc.format("Downloading version %@", release.version)
        case .installing: Loc.tr("Installing…")
        case .installed(let release): Loc.format("Version %@ is installed, restart to use it", release.version)
        }
    }
}

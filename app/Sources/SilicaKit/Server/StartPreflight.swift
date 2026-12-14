import Darwin
import Foundation

/// What stops the server from being started, found before any process is launched.
public enum StartProblem: Equatable, Sendable {
    case engine(EngineProblem)
    case portInUse(Int)
    /// macOS has not let the app read this folder (a removable or network volume, Documents, ...).
    case folderDenied(String)
    /// The folder does not exist, or the volume it lives on is not mounted.
    case folderMissing(String)

    /// One sentence for the banner and the server state.
    public var message: String {
        switch self {
        case .engine(let problem): problem.message
        case .portInUse(let port):
            Loc.format(
                "Port %1$@ is already used by another program. Stop that program or choose another port.", String(port))
        case .folderDenied(let path):
            Loc.format(
                "macOS has not allowed Silica to read %1$@. Allow it in System Settings › Privacy & Security › Files and Folders, then start the server again.",
                path)
        case .folderMissing(let path):
            Loc.format(
                "The folder %1$@ was not found. Check the path, or connect the disk it is on.", path)
        }
    }

    /// The system's own words, when there are some.
    public var detail: String? {
        switch self {
        case .engine(.cannotImport(_, let detail)) where !detail.isEmpty: return detail
        case .engine(.builtInUnusable(let detail)) where !detail.isEmpty: return detail
        default: return nil
        }
    }
}

public enum EngineProblem: Equatable, Sendable {
    /// Neither the setting, the app's own runtime nor `SILICA_ENGINE_PYTHON` names an interpreter.
    case notConfigured
    case missing(String)
    case notExecutable(String)
    case cannotImport(path: String, detail: String)
    case timedOut(path: String)
    /// The runtime inside the app does not start; `detail` is the system's last word on it.
    case builtInUnusable(detail: String)

    public var message: String {
        switch self {
        case .notConfigured:
            Loc.tr(
                "No Python interpreter is set for the engine, so no model can be loaded. Choose the Python that has the silica engine installed."
            )
        case .missing(let path): Loc.format("The Python interpreter %1$@ does not exist.", path)
        case .notExecutable(let path): Loc.format("%1$@ is not an executable file.", path)
        case .cannotImport(let path, _):
            Loc.format(
                "The Python interpreter %1$@ cannot import the silica engine. Install the engine into it or choose another interpreter.",
                path)
        case .timedOut(let path):
            Loc.format(
                "The Python interpreter %1$@ did not finish the check in %2$lld s.", path,
                Int(ProcessEngineVerifier.timeoutSeconds))
        case .builtInUnusable:
            Loc.tr(
                "The Python built into the app does not start. Reinstall the app, or choose another Python in the server settings."
            )
        }
    }
}

/// The interpreter the engine will run with and where the choice came from.
public struct EngineInterpreter: Equatable, Sendable {
    public enum Source: Equatable, Sendable { case setting, bundled, environment }

    public static let environmentVariable = "SILICA_ENGINE_PYTHON"

    public var path: String
    public var source: Source

    /// The setting wins (the user chose it), then the runtime inside the app, then the environment the app was started
    /// in. Nil when none of them names one.
    public static func resolve(
        setting: String, environment: [String: String], bundled: BundledRuntime? = nil
    ) -> EngineInterpreter? {
        if let chosen = trimmedPath(setting) { return EngineInterpreter(path: chosen, source: .setting) }
        if let bundled { return EngineInterpreter(path: bundled.python, source: .bundled) }
        if let inherited = trimmedPath(environment[environmentVariable] ?? "") {
            return EngineInterpreter(path: inherited, source: .environment)
        }
        return nil
    }

    private static func trimmedPath(_ value: String) -> String? {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : (trimmed as NSString).expandingTildeInPath
    }
}

/// Checks that an interpreter exists, can be run and has the engine package.
public protocol EngineVerifier: Sendable {
    func verify(interpreter: String) async -> EngineProblem?
}

public struct ProcessEngineVerifier: EngineVerifier {
    /// Importing the package is light (the heavy libraries load later), so a slow answer means a broken environment.
    public static let timeoutSeconds = 10.0
    static let module = "silica_engine"

    private let checker: any ExecutableChecker
    private let runner: any CommandRunner

    public init(
        checker: any ExecutableChecker = FileSystemExecutableChecker(),
        runner: any CommandRunner = ProcessCommandRunner(timeout: ProcessEngineVerifier.timeoutSeconds)
    ) {
        self.checker = checker
        self.runner = runner
    }

    public func verify(interpreter: String) async -> EngineProblem? {
        guard FileManager.default.fileExists(atPath: interpreter) else { return .missing(interpreter) }
        guard checker.isExecutableFile(interpreter) else { return .notExecutable(interpreter) }
        do {
            // -B: the check must never write bytecode, least of all into the sealed app bundle.
            let result = try await runner.run(
                executable: interpreter, arguments: ["-B", "-c", "import \(Self.module)"])
            guard result.succeeded else {
                return .cannotImport(path: interpreter, detail: Self.lastLine(of: result.failureText))
            }
            return nil
        } catch CommandError.timedOut {
            return .timedOut(path: interpreter)
        } catch {
            return .cannotImport(path: interpreter, detail: ModelsViewModel.message(of: error))
        }
    }

    /// A Python traceback ends with the error itself; the lines before it are noise in a banner.
    static func lastLine(of text: String) -> String {
        text.split(whereSeparator: \.isNewline).last.map { $0.trimmingCharacters(in: .whitespaces) } ?? text
    }
}

/// How a folder answered when the app tried to read it.
public enum FolderAccessResult: Equatable, Sendable {
    case readable
    /// Not there, not a folder, or on a volume that is not mounted.
    case missing
    /// Refused by the system (the privacy consent is denied) or by the file's permissions.
    case denied
}

/// Reads a folder the way the server will, so the system's consent prompt is raised (and awaited) by the app.
public protocol FolderAccess: Sendable {
    func probe(_ path: String) async -> FolderAccessResult
}

public struct SystemFolderAccess: FolderAccess {
    public init() {}

    /// Off the calling thread: the first read of a protected folder blocks until the user answers the prompt.
    public func probe(_ path: String) async -> FolderAccessResult {
        await Task.detached { Self.open(path) }.value
    }

    static func open(_ path: String) -> FolderAccessResult {
        guard let directory = opendir(path) else { return classify(errno: errno) }
        closedir(directory)
        return .readable
    }

    /// Only a refusal counts as denied; anything else that stops the read means there is no such folder to read.
    static func classify(errno code: Int32) -> FolderAccessResult {
        code == EACCES || code == EPERM ? .denied : .missing
    }
}

/// Tells whether a TCP port can be bound on a host.
public protocol PortChecker: Sendable {
    func isFree(host: String, port: Int) async -> Bool
}

public struct BindPortChecker: PortChecker {
    public init() {}

    public func isFree(host: String, port: Int) async -> Bool {
        await Task.detached { Self.canBind(host: host, port: port) }.value
    }

    /// False only when an address is taken. A name can resolve to several addresses (`localhost` is both ::1 and
    /// 127.0.0.1) and a listener on any of them blocks the gateway, so all are tried. Any other failure (a privileged
    /// port, an unknown host) is left for the gateway to report in its own words.
    static func canBind(host: String, port: Int) -> Bool {
        let bare = host.hasPrefix("[") && host.hasSuffix("]") ? String(host.dropFirst().dropLast()) : host
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        hints.ai_flags = AI_PASSIVE
        var found: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(bare, String(port), &hints, &found) == 0, let first = found else { return true }
        defer { freeaddrinfo(found) }
        var entry: UnsafeMutablePointer<addrinfo>? = first
        while let current = entry {
            if isTaken(current.pointee) { return false }
            entry = current.pointee.ai_next
        }
        return true
    }

    private static func isTaken(_ address: addrinfo) -> Bool {
        let descriptor = socket(address.ai_family, address.ai_socktype, address.ai_protocol)
        guard descriptor >= 0 else { return false }
        defer { close(descriptor) }
        // The same option Go sets on its listeners, so a socket in TIME_WAIT does not count as taken.
        var enabled: Int32 = 1
        setsockopt(descriptor, SOL_SOCKET, SO_REUSEADDR, &enabled, socklen_t(MemoryLayout<Int32>.size))
        if bind(descriptor, address.ai_addr, address.ai_addrlen) == 0 { return false }
        return errno == EADDRINUSE
    }
}

public enum PreflightOutcome: Equatable, Sendable {
    /// Start with these settings (the interpreter is the resolved one) and these extra variables for the child.
    case ready(ServeSettings, environment: [String: String] = [:])
    case blocked(StartProblem)
}

public protocol StartPreflight: Sendable {
    func check(_ settings: ServeSettings) async -> PreflightOutcome
}

/// Used where nothing should be checked (tests that start fake servers).
public struct SkippedPreflight: StartPreflight {
    public init() {}
    public func check(_ settings: ServeSettings) async -> PreflightOutcome { .ready(settings) }
}

/// The interpreter and the port, checked before the gateway is launched.
public struct SystemPreflight: StartPreflight {
    private let environment: @Sendable () -> [String: String]
    private let verifier: any EngineVerifier
    private let ports: any PortChecker
    private let runtime: any BundledRuntimeLocating
    private let folders: any FolderAccess

    public init(
        environment: @escaping @Sendable () -> [String: String] = { ProcessInfo.processInfo.environment },
        verifier: any EngineVerifier = ProcessEngineVerifier(), ports: any PortChecker = BindPortChecker(),
        runtime: any BundledRuntimeLocating = BundleRuntimeLocator(), folders: any FolderAccess = SystemFolderAccess()
    ) {
        self.environment = environment
        self.verifier = verifier
        self.ports = ports
        self.runtime = runtime
        self.folders = folders
    }

    public func check(_ settings: ServeSettings) async -> PreflightOutcome {
        // First, so that a consent prompt for a disk is answered here and not while the server's start clock runs.
        if let problem = await folderProblem(settings) { return .blocked(problem) }
        guard
            let interpreter = EngineInterpreter.resolve(
                setting: settings.enginePython, environment: environment(), bundled: runtime.locate())
        else { return .blocked(.engine(.notConfigured)) }
        if let problem = await verifier.verify(interpreter: interpreter.path) {
            return .blocked(.engine(Self.attribute(problem, to: interpreter)))
        }
        let host = settings.host.trimmingCharacters(in: .whitespaces)
        guard await ports.isFree(host: host, port: settings.port) else { return .blocked(.portInUse(settings.port)) }
        var resolved = settings
        resolved.enginePython = interpreter.path
        return .ready(resolved, environment: interpreter.source == .bundled ? BundledRuntime.launchEnvironment : [:])
    }

    /// The first folder of the settings the app may not read, or cannot find. A cache folder that does not exist yet
    /// is fine (the gateway creates it) as long as the closest existing parent can be read.
    private func folderProblem(_ settings: ServeSettings) async -> StartProblem? {
        for dir in settings.modelDirs {
            guard let path = Self.expanded(dir) else { continue }
            switch await folders.probe(path) {
            case .readable: continue
            case .denied: return .folderDenied(path)
            case .missing: return .folderMissing(path)
            }
        }
        guard var path = Self.expanded(settings.cacheDir) else { return nil }
        while true {
            switch await folders.probe(path) {
            case .readable: return nil
            case .denied: return .folderDenied(path)
            case .missing:
                let parent = (path as NSString).deletingLastPathComponent
                // Nothing above `/Volumes/<name>` can be missing but the disk itself.
                if parent == path || parent == "/" || parent == "/Volumes" { return .folderMissing(path) }
                path = parent
            }
        }
    }

    private static func expanded(_ value: String) -> String? {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : (trimmed as NSString).expandingTildeInPath
    }

    /// A problem with the runtime inside the app is not something the user can fix by editing a path.
    static func attribute(_ problem: EngineProblem, to interpreter: EngineInterpreter) -> EngineProblem {
        guard interpreter.source == .bundled else { return problem }
        switch problem {
        case .cannotImport(_, let detail): return .builtInUnusable(detail: detail)
        case .missing, .notExecutable, .timedOut: return .builtInUnusable(detail: "")
        case .notConfigured, .builtInUnusable: return problem
        }
    }
}

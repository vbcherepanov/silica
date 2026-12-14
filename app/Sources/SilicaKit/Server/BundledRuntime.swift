import Foundation

/// The Python runtime that ships inside the app bundle (`Contents/Resources/engine/python`, made by
/// `scripts/engine-runtime.sh`): an interpreter with the engine and its dependencies for chat, embeddings, rerank,
/// vision, speech to text and text to speech. Image generation is not part of it.
public struct BundledRuntime: Equatable, Sendable {
    /// Absolute path of the interpreter.
    public var python: String
    public var pythonVersion: String
    public var engineVersion: String

    public init(python: String, pythonVersion: String, engineVersion: String) {
        self.python = python
        self.pythonVersion = pythonVersion
        self.engineVersion = engineVersion
    }

    /// Where the runtime lives below the bundle's resource directory.
    public static let relativeDirectory = "engine/python"
    /// The runtime describes itself in this file, next to `bin` and `lib`.
    public static let manifestName = "runtime.json"
    /// Variables for processes that run the bundled interpreter. The bundle is sealed by its code signature: Python
    /// must not write bytecode caches into it, and a user site-packages directory must not change what it imports.
    public static let launchEnvironment: [String: String] = [
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    ]

    /// "Python 3.13.5, engine 0.1.0".
    public var summary: String {
        Loc.format("Python %1$@, engine %2$@", pythonVersion, engineVersion)
    }
}

/// What `runtime.json` says; the interpreter path is relative to the runtime directory.
struct BundledRuntimeManifest: Decodable, Equatable {
    var python: String
    var engine: String
    var interpreter: String
}

/// Finds the runtime inside the app bundle, if this build has one.
public protocol BundledRuntimeLocating: Sendable {
    func locate() -> BundledRuntime?
}

/// A build without the runtime (`bundle.sh --no-engine`, `swift run`).
public struct NoBundledRuntime: BundledRuntimeLocating {
    public init() {}
    public func locate() -> BundledRuntime? { nil }
}

public struct BundleRuntimeLocator: BundledRuntimeLocating {
    private let resourceDirectory: String?
    private let checker: any ExecutableChecker
    private let readFile: @Sendable (String) -> Data?

    public init(
        resourceDirectory: String? = Bundle.main.resourcePath,
        checker: any ExecutableChecker = FileSystemExecutableChecker(),
        readFile: @escaping @Sendable (String) -> Data? = BundleRuntimeLocator.readFromDisk
    ) {
        self.resourceDirectory = resourceDirectory
        self.checker = checker
        self.readFile = readFile
    }

    /// The runtime when its manifest reads and its interpreter is an executable file; nil otherwise, so a damaged or
    /// absent runtime never shadows the user's own Python.
    public func locate() -> BundledRuntime? {
        guard let resourceDirectory else { return nil }
        let root = (resourceDirectory as NSString).appendingPathComponent(BundledRuntime.relativeDirectory)
        let manifestPath = (root as NSString).appendingPathComponent(BundledRuntime.manifestName)
        guard let data = readFile(manifestPath) else { return nil }
        let manifest: BundledRuntimeManifest
        do {
            manifest = try JSONDecoder().decode(BundledRuntimeManifest.self, from: data)
        } catch {
            Log.settings.error("the bundled engine runtime has an unreadable manifest")
            return nil
        }
        guard !manifest.interpreter.hasPrefix("/"), !manifest.interpreter.contains("..") else {
            Log.settings.error("the manifest of the bundled engine runtime names an interpreter outside the runtime")
            return nil
        }
        let python = (root as NSString).appendingPathComponent(manifest.interpreter)
        guard checker.isExecutableFile(python) else { return nil }
        return BundledRuntime(python: python, pythonVersion: manifest.python, engineVersion: manifest.engine)
    }

    /// nil when the file does not exist, which is the normal case in a build without the runtime.
    public static func readFromDisk(_ path: String) -> Data? {
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        do {
            return try Data(contentsOf: URL(fileURLWithPath: path))
        } catch {
            Log.settings.error("cannot read the manifest of the bundled engine runtime")
            return nil
        }
    }
}

import Foundation
import Observation

public struct DirectoryEntry: Sendable, Equatable {
    public var name: String
    public var isDirectory: Bool
    public var size: Int

    public init(name: String, isDirectory: Bool, size: Int = 0) {
        self.name = name
        self.isDirectory = isDirectory
        self.size = size
    }
}

/// All file access of the model library goes through this protocol (no sandbox bookmarks needed yet).
public protocol ModelFileAccess: Sendable {
    func entries(in path: String) throws -> [DirectoryEntry]
    /// First `maxBytes` of a file; nil when it does not exist.
    func read(_ path: String, maxBytes: Int) throws -> Data?
}

public struct FileSystemModelAccess: ModelFileAccess {
    public init() {}

    public func entries(in path: String) throws -> [DirectoryEntry] {
        let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        let keys: [URLResourceKey] = [.isDirectoryKey, .fileSizeKey]
        let items = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: keys)
        return items.map { item in
            // Model folders are often symlinks: describe what they point to.
            let values = try? item.resolvingSymlinksInPath().resourceValues(forKeys: Set(keys))
            return DirectoryEntry(
                name: item.lastPathComponent, isDirectory: values?.isDirectory ?? false, size: values?.fileSize ?? 0)
        }
    }

    public func read(_ path: String, maxBytes: Int) throws -> Data? {
        guard let handle = FileHandle(forReadingAtPath: path) else { return nil }
        defer { try? handle.close() }
        return try handle.read(upToCount: maxBytes)
    }
}

public struct LocalModel: Sendable, Equatable, Identifiable {
    public var id: String { path }
    public var name: String
    public var path: String
    public var sizeOnDisk: Int
    public var weightsBytes: Int
    public var architecture: String?
    public var quantization: String
    public var contextLength: Int?
}

public enum ModelScanner {
    static let maxConfigBytes = 1024 * 1024
    static let maxDepth = 4

    /// Sub-directories of `roots` with a `config.json` and at least one `.safetensors` file.
    public static func scan(roots: [String], access: any ModelFileAccess) -> [LocalModel] {
        var found: [LocalModel] = []
        for root in roots where !root.isEmpty {
            guard let children = try? access.entries(in: root) else { continue }
            for child in children where child.isDirectory && !child.name.hasPrefix(".") {
                let path = (root as NSString).appendingPathComponent(child.name)
                if let model = inspect(path: path, name: child.name, access: access) { found.append(model) }
            }
        }
        return found.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    static func inspect(path: String, name: String, access: any ModelFileAccess) -> LocalModel? {
        guard let top = try? access.entries(in: path) else { return nil }
        let weights = top.filter { !$0.isDirectory && $0.name.hasSuffix(".safetensors") }
        guard top.contains(where: { $0.name == "config.json" && !$0.isDirectory }), !weights.isEmpty else { return nil }
        let config = readConfig((path as NSString).appendingPathComponent("config.json"), access: access)
        return LocalModel(
            name: name, path: path, sizeOnDisk: totalSize(path, depth: 0, access: access),
            weightsBytes: weights.reduce(0) { $0 + $1.size }, architecture: config.architecture,
            quantization: config.quantization, contextLength: config.contextLength)
    }

    private static func totalSize(_ path: String, depth: Int, access: any ModelFileAccess) -> Int {
        guard depth <= maxDepth, let entries = try? access.entries(in: path) else { return 0 }
        return entries.reduce(0) { sum, entry in
            if entry.isDirectory {
                return sum
                    + totalSize((path as NSString).appendingPathComponent(entry.name), depth: depth + 1, access: access)
            }
            return sum + entry.size
        }
    }

    struct Config {
        var architecture: String?
        var quantization = Loc.tr("unquantized")
        var contextLength: Int?
    }

    static func readConfig(_ path: String, access: any ModelFileAccess) -> Config {
        var config = Config()
        guard let data = try? access.read(path, maxBytes: maxConfigBytes),
            let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return config }
        config.architecture = (json["architectures"] as? [String])?.first ?? json["model_type"] as? String
        config.contextLength = json["max_position_embeddings"] as? Int
        let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any])
        if let bits = quant?["bits"] as? Int {
            let group = quant?["group_size"] as? Int
            config.quantization =
                group.map { Loc.format("%1$lld-bit, group %2$lld", bits, $0) } ?? Loc.format("%1$lld-bit", bits)
        } else if let method = quant?["quant_method"] as? String {
            config.quantization = method
        } else if let dtype = (json["torch_dtype"] ?? json["dtype"]) as? String {
            config.quantization = dtype
        }
        return config
    }
}

public enum ModelFit: Sendable, Equatable {
    /// The gateway does not know this model (server stopped, or the folder is not one of its models dirs).
    case unknown
    case loaded
    case fitsNow
    /// Fits the memory limit, but only after other models are unloaded.
    case needsUnloading(shortBy: Int)
    case tooLarge(overBy: Int)
}

public struct LibraryEntry: Identifiable, Equatable, Sendable {
    public var local: LocalModel
    public var served: Model?
    public var fit: ModelFit
    public var id: String { local.id }
}

public enum LibraryJoin {
    /// Joins local folders with the gateway's models by path and applies the gateway's own footprint estimate.
    public static func entries(locals: [LocalModel], models: [Model], memory: MemoryInfo?) -> [LibraryEntry] {
        let byPath = Dictionary(models.map { (standardize($0.path), $0) }, uniquingKeysWith: { first, _ in first })
        return locals.map { local in
            let served = byPath[standardize(local.path)]
            return LibraryEntry(local: local, served: served, fit: fit(served, memory))
        }
    }

    public static func fit(_ model: Model?, _ memory: MemoryInfo?) -> ModelFit {
        guard let model, let memory, model.footprintBytes > 0, memory.limitBytes > 0 else { return .unknown }
        if ModelRules.isResident(model.state) { return .loaded }
        let free = max(memory.limitBytes - memory.reservedBytes, 0)
        if model.footprintBytes <= free { return .fitsNow }
        if model.footprintBytes <= memory.limitBytes { return .needsUnloading(shortBy: model.footprintBytes - free) }
        return .tooLarge(overBy: model.footprintBytes - memory.limitBytes)
    }

    static func standardize(_ path: String) -> String {
        URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath().path
    }
}

@MainActor
@Observable
public final class LibraryViewModel {
    public private(set) var locals: [LocalModel] = []
    public private(set) var scanned = false
    public private(set) var scanning = false
    public var kindFilter: ModelKind?

    private let access: any ModelFileAccess
    private let roots: @MainActor () -> [String]

    public init(access: any ModelFileAccess = FileSystemModelAccess(), roots: @escaping @MainActor () -> [String]) {
        self.access = access
        self.roots = roots
    }

    public var hasRoots: Bool { !roots().filter { !$0.isEmpty }.isEmpty }

    public func rescan() async {
        guard !scanning else { return }
        scanning = true
        defer { scanning = false }
        let roots = roots()
        let access = access
        locals = await Task.detached { ModelScanner.scan(roots: roots, access: access) }.value
        scanned = true
        Log.models.info("library scanned: \(self.locals.count) folders")
    }

    public func entries(models: [Model], overview: Overview?) -> [LibraryEntry] {
        let all = LibraryJoin.entries(locals: locals, models: models, memory: overview?.memory)
        guard let kindFilter else { return all }
        return all.filter { $0.served?.kind == kindFilter }
    }

    /// Kinds of the folders the gateway serves; the filter menu offers only these.
    public func availableKinds(models: [Model]) -> [ModelKind] {
        let served = LibraryJoin.entries(locals: locals, models: models, memory: nil).compactMap(\.served)
        return Array(Set(served.map(\.kind))).sorted { $0.sortRank < $1.sortRank }
    }
}

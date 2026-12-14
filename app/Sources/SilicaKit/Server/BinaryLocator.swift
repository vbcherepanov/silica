import Foundation

public protocol ExecutableChecker: Sendable {
    func isExecutableFile(_ path: String) -> Bool
}

public struct FileSystemExecutableChecker: ExecutableChecker {
    public init() {}

    public func isExecutableFile(_ path: String) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory) && !isDirectory.boolValue
            && FileManager.default.isExecutableFile(atPath: path)
    }
}

public enum BinaryLocatorError: Error, Equatable, Sendable, LocalizedError {
    case notFound(searched: [String])
    case customPathNotExecutable(String)

    public var errorDescription: String? {
        switch self {
        case .notFound(let searched):
            Loc.format(
                "The silica binary was not found. Looked in: %1$@. Set its path in Settings.",
                searched.joined(separator: ", "))
        case .customPathNotExecutable(let path):
            Loc.format("%1$@ is not an executable file.", path)
        }
    }
}

/// Finds the `silica` binary: the configured path, then the app bundle's resources, then PATH. Never downloads.
public struct BinaryLocator: Sendable {
    public static let binaryName = "silica"

    private let checker: any ExecutableChecker
    private let resourceDirectory: String?
    private let searchPath: [String]

    public init(
        checker: any ExecutableChecker = FileSystemExecutableChecker(),
        resourceDirectory: String? = Bundle.main.resourcePath,
        searchPath: [String] = (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map(
            String.init)
    ) {
        self.checker = checker
        self.resourceDirectory = resourceDirectory
        self.searchPath = searchPath
    }

    public func locate(custom: String) throws -> String {
        let trimmed = custom.trimmingCharacters(in: .whitespaces)
        if !trimmed.isEmpty {
            let path = (trimmed as NSString).expandingTildeInPath
            guard checker.isExecutableFile(path) else { throw BinaryLocatorError.customPathNotExecutable(path) }
            return path
        }
        var candidates: [String] = []
        if let resourceDirectory {
            candidates.append((resourceDirectory as NSString).appendingPathComponent(Self.binaryName))
        }
        candidates += searchPath.filter { !$0.isEmpty }.map { ($0 as NSString).appendingPathComponent(Self.binaryName) }
        if let found = candidates.first(where: checker.isExecutableFile) { return found }
        throw BinaryLocatorError.notFound(searched: candidates)
    }
}

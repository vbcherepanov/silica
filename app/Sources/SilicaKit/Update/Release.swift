import Foundation

/// A version such as 1.2 or 1.2.10, compared number by number.
public struct AppVersion: Comparable, Sendable, CustomStringConvertible {
    private let parts: [Int]
    public let description: String

    public init?(_ text: String) {
        let pieces = text.split(separator: ".", omittingEmptySubsequences: false)
        let parts = pieces.compactMap { $0.allSatisfy { ("0"..."9").contains($0) } ? Int($0) : nil }
        guard !parts.isEmpty, parts.count == pieces.count else { return nil }
        self.parts = parts
        description = text
    }

    public static func == (left: Self, right: Self) -> Bool { !(left < right) && !(right < left) }

    public static func < (left: Self, right: Self) -> Bool {
        for index in 0..<max(left.parts.count, right.parts.count) {
            let a = index < left.parts.count ? left.parts[index] : 0
            let b = index < right.parts.count ? right.parts[index] : 0
            if a != b { return a < b }
        }
        return false
    }
}

/// The newest version, as the site describes it in `updates.json`.
public struct Release: Decodable, Equatable, Sendable {
    public let version: String
    public let minimumSystem: String
    /// Where the disk image is; the updater accepts only addresses under its allowed prefix.
    let url: String
    public let size: Int
    let sha256: String
    /// What is new, keyed by language code.
    let notes: [String: [String]]

    public init(
        version: String, minimumSystem: String, url: String, size: Int, sha256: String, notes: [String: [String]]
    ) {
        self.version = version
        self.minimumSystem = minimumSystem
        self.url = url
        self.size = size
        self.sha256 = sha256
        self.notes = notes
    }

    /// In the first preferred language the site has, otherwise in English.
    public func notes(in languages: [String]) -> [String] {
        for language in languages {
            if let match = notes.first(where: { language == $0.key || language.hasPrefix($0.key + "-") }) {
                return match.value
            }
        }
        return notes["en"] ?? []
    }
}

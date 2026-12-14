import Testing

@testable import SilicaKit

/// Runs a test or suite with the app language fixed, whatever the machine's language is.
struct LanguageTrait: SuiteTrait, TestTrait, TestScoping {
    let code: String
    var isRecursive: Bool { true }

    func provideScope(
        for test: Test, testCase: Test.Case?, performing function: @Sendable () async throws -> Void
    ) async throws {
        try await Loc.$scopedLanguage.withValue(code) { try await function() }
    }
}

extension Trait where Self == LanguageTrait {
    static var english: Self { LanguageTrait(code: "en") }
    static var russian: Self { LanguageTrait(code: "ru") }
}

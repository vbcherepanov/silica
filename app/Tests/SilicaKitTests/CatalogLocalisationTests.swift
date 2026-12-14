import Foundation
import Testing

@testable import SilicaKit

private func catalogStrings() throws -> [String: Any] {
    let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("Sources/SilicaKit/Resources/Localizable.xcstrings")
    let root = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    return try #require(root["strings"] as? [String: Any])
}

/// The texts of one catalog entry in one language: the plain value, or every plural form.
private func texts(_ entry: Any, _ language: String) -> [String] {
    guard let unit = ((entry as? [String: Any])?["localizations"] as? [String: Any])?[language] as? [String: Any]
    else { return [] }
    if let value = (unit["stringUnit"] as? [String: Any])?["value"] as? String { return [value] }
    let plural = (unit["variations"] as? [String: Any])?["plural"] as? [String: Any] ?? [:]
    return plural.values.compactMap { (($0 as? [String: Any])?["stringUnit"] as? [String: Any])?["value"] as? String }
}

private let translatedLanguages = Loc.supported.filter { $0 != "en" }

/// Every text the catalog can show exists in every language of the app, with the placeholders of the English text.
@Suite struct CatalogLocalisationTests {
    @Test(arguments: translatedLanguages) func everyKeyOfTheCatalogIsTranslated(language: String) throws {
        let strings = try catalogStrings()
        let untranslated = strings.filter { key, entry in
            let found = texts(entry, language)
            return found.isEmpty || found.contains { $0.isEmpty && !key.isEmpty }
        }.keys.sorted()
        #expect(untranslated.isEmpty, "\(language): \(untranslated)")
    }

    @Test(arguments: translatedLanguages) func formatKeysKeepTheirPlaceholders(language: String) throws {
        let strings = try catalogStrings()
        let placeholder = try NSRegularExpression(pattern: "%(\\d+\\$)?(@|lld|d)")
        func tokens(_ text: String) -> [String] {
            placeholder.matches(in: text, range: NSRange(text.startIndex..., in: text)).map {
                String(text[Range($0.range, in: text) ?? text.startIndex..<text.startIndex])
            }.sorted()
        }
        for (key, entry) in strings {
            for text in texts(entry, language) { #expect(tokens(key) == tokens(text), "\(language): \(key)") }
        }
    }
}

@Suite(.russian) struct CatalogRussianTests {
    @Test func pluralsFollowRussianRules() {
        let nbsp = "[\u{00A0}\u{2009}\u{202F}]"
        func quantizations(_ n: Int) -> String {
            Loc.format("%lld quantizations", n).replacingOccurrences(of: nbsp, with: " ", options: .regularExpression)
        }
        #expect(quantizations(1) == "1 квантизация" && quantizations(2) == "2 квантизации")
        #expect(quantizations(5) == "5 квантизаций" && quantizations(21) == "21 квантизация")
        #expect(Loc.format("%lld models downloading", 3) == "Загружаются 3 модели")
        #expect(Loc.format("%lld models downloading", 5) == "Загружается 5 моделей")
    }

    @Test func downloadWordsAreRussian() {
        var download = hubDownload("a", repo: "o/alpha", state: .running, total: 4 << 30, done: 1 << 30)
        #expect(DownloadText.state(download) == "Загрузка")
        #expect(DownloadText.bytes(download).contains("из"))
        #expect(DownloadText.speed(download) == "50 Б/с")
        #expect(DownloadText.eta(download)?.hasPrefix("осталось") == true)
        download.state = .paused
        #expect(DownloadText.state(download) == "Приостановлено")
    }

    @Test func errorsAreRussian() {
        #expect(HubError.gated.errorDescription?.hasPrefix("Модель закрыта") == true)
        #expect(
            HubError.rateLimited(retryAfter: 45).errorDescription
                == "Hugging Face ограничивает число запросов. Повторите через 45 с.")
        #expect(HubError.unsupported.errorDescription?.contains("слишком старый") == true)
        #expect(
            HubError.insufficientDisk(needBytes: 6 << 30, freeBytes: 2 << 30).errorDescription?.contains("ГиБ") == true)
    }

    @Test func gateReasonsAreRussian() {
        let gate = DownloadGate(
            block: .downloadsOff, exceedsMemory: false, needBytes: nil, freeBytes: nil, fit: .unknown)
        #expect(
            gate.reason(acknowledgedMemory: false) == "У сервера нет папки моделей. Выберите её в Настройки → Сервер.")
    }
}

import Foundation
import Testing

@testable import SilicaKit

private func catalogStrings() throws -> [String: Any] {
    let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("Sources/SilicaKit/Resources/Localizable.xcstrings")
    let root = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    return try #require(root["strings"] as? [String: Any])
}

/// Every text the catalog can show has a Russian version, and the Russian sentences are grammatical.
@Suite struct CatalogLocalisationTests {
    @Test func everyKeyOfTheCatalogHasARussianTranslation() throws {
        let strings = try catalogStrings()
        var untranslated: [String] = []
        for (key, value) in strings {
            let localizations = (value as? [String: Any])?["localizations"] as? [String: Any]
            guard let ru = localizations?["ru"] as? [String: Any] else {
                untranslated.append(key)
                continue
            }
            let unit = (ru["stringUnit"] as? [String: Any])?["value"] as? String
            let plural = (ru["variations"] as? [String: Any])?["plural"] as? [String: Any]
            if (unit ?? "").isEmpty && (plural ?? [:]).isEmpty { untranslated.append(key) }
        }
        #expect(untranslated.sorted().isEmpty, "\(untranslated.sorted())")
    }

    @Test func formatKeysKeepTheirPlaceholdersInRussian() throws {
        let strings = try catalogStrings()
        let placeholder = try NSRegularExpression(pattern: "%(\\d+\\$)?(@|lld|d)")
        for (key, value) in strings {
            guard let unit = ((value as? [String: Any])?["localizations"] as? [String: Any])?["ru"] as? [String: Any],
                let ru = (unit["stringUnit"] as? [String: Any])?["value"] as? String
            else { continue }
            func tokens(_ text: String) -> [String] {
                placeholder.matches(in: text, range: NSRange(text.startIndex..., in: text)).map {
                    String(text[Range($0.range, in: text) ?? text.startIndex..<text.startIndex])
                }.sorted()
            }
            #expect(tokens(key) == tokens(ru), "\(key)")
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
        #expect(HubError.rateLimited(retryAfter: 45).errorDescription == "Hugging Face ограничивает число запросов. Повторите через 45 с.")
        #expect(HubError.unsupported.errorDescription?.contains("слишком старый") == true)
        #expect(HubError.insufficientDisk(needBytes: 6 << 30, freeBytes: 2 << 30).errorDescription?.contains("ГиБ") == true)
    }

    @Test func gateReasonsAreRussian() {
        let gate = DownloadGate(block: .downloadsOff, exceedsMemory: false, needBytes: nil, freeBytes: nil, fit: .unknown)
        #expect(gate.reason(acknowledgedMemory: false) == "У сервера нет папки моделей. Выберите её в Настройки → Сервер.")
    }
}

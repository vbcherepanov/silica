import Foundation
import Testing

@testable import SilicaKit

@Suite(.russian) struct RussianSummaryTests {
    func body(_ edit: (inout RuleConditions) -> Void, use: [String] = ["qwen3-8b"], ifNotLoaded: IfNotLoaded = .load)
        -> RuleBody
    {
        var when = RuleConditions()
        edit(&when)
        return RuleBody(name: "x", enabled: true, when: when, use: use, ifNotLoaded: ifNotLoaded)
    }

    @Test func wholeSentenceIsGrammatical() {
        let rule = body(
            {
                $0.hasTools = true
                $0.promptChars = NumericRange(min: 20_000)
            }, ifNotLoaded: .preferLoaded)
        let text = RuleSummary.text(for: rule).replacingOccurrences(
            of: "[\u{00A0}\u{2009}\u{202F}]", with: " ", options: .regularExpression)
        #expect(
            text
                == "Если запрос содержит не менее 20 000 символов и в запросе есть инструменты → qwen3-8b, предпочитая уже загруженную модель.",
            "\(text)")
    }

    @Test func everyRequestAndSeveralModels() {
        let text = RuleSummary.text(for: body({ _ in }, use: ["a", "b"]))
        #expect(text == "Для каждого запроса → a, затем b, загружая её при необходимости.")
        #expect(
            RuleSummary.text(for: body({ _ in }, use: [], ifNotLoaded: .loadedOnly))
                == "Для каждого запроса → (модель не выбрана), только если она уже загружена.")
    }

    @Test func nounAgreesWithTheLastNumber() {
        func chars(_ min: Int?, _ max: Int?) -> String {
            RuleSummary.conditionClauses(
                body({ $0.promptChars = NumericRange(min: min, max: max) }).when
            )[0]
        }
        #expect(chars(nil, 1) == "запрос содержит не более 1 символа")
        #expect(chars(nil, 2) == "запрос содержит не более 2 символов")
        #expect(chars(nil, 5) == "запрос содержит не более 5 символов")
        #expect(chars(nil, 21) == "запрос содержит не более 21 символа")
        #expect(chars(1, 11) == "запрос содержит от 1 до 11 символов")
        #expect(chars(3, 22) == "запрос содержит от 3 до 22 символов")
        #expect(chars(31, nil) == "запрос содержит не менее 31 символа")
    }

    @Test func tokensAndOtherRanges() {
        func clause(_ edit: (inout RuleConditions) -> Void) -> String {
            RuleSummary.conditionClauses(body(edit).when)[0]
        }
        #expect(clause { $0.promptTokens = NumericRange(min: 5) } == "запрос длиной не менее 5 токенов")
        #expect(clause { $0.promptTokens = NumericRange(max: 1) } == "запрос длиной не более 1 токена")
        #expect(clause { $0.maxTokens = NumericRange(min: 1, max: 9) } == "max_tokens от 1 до 9")
        #expect(clause { $0.activeRequests = NumericRange(min: 4) } == "запросов в работе не менее 4")
        #expect(clause { $0.availableMemoryBytes = NumericRange(min: 8 * 1_073_741_824) }.contains("не менее 8,00 ГиБ"))
    }

    @Test func listsUseTheLocalConjunction() {
        let clauses = RuleSummary.conditionClauses(
            body({
                $0.requestedModel = ["a", "b", "c"]
                $0.client = ["anna"]
                $0.route = "chat"
                $0.loadedModel = ["x", "y"]
                $0.jsonOutput = false
                $0.stream = true
                $0.hasImages = false
                $0.textMatches = "(?i)hi"
            }).when)
        #expect(
            clauses == [
                "запрошена модель a, b или c", "тип запроса — chat", "клиент — anna", "в запросе нет изображений",
                "вывод в JSON не запрошен", "запрос с потоковой передачей", "последнее сообщение подходит под /(?i)hi/",
                "модель x или y загружена",
            ])
    }

    @Test func timeWindowReadsNaturally() {
        let clause = RuleSummary.conditionClauses(
            body({
                $0.time = TimeWindow(weekdays: ["mon", "tue"], from: "22:00", to: "06:00", timezone: "Europe/Berlin")
            })
            .when)[0]
        #expect(clause == "время: по дням: пн, вт с 22:00 до 06:00 (Europe/Berlin)")
        #expect(
            RuleSummary.conditionClauses(body({ $0.time = TimeWindow() }).when) == ["время не ограничено"])
    }

    @Test func validationMessagesAreRussian() {
        let errors = RuleValidator.validate(RuleDraft(name: "", use: []))
        #expect(errors.map(\.message) == ["Укажите название.", "Выберите хотя бы одну модель."])
        let long = RuleValidator.validate(RuleDraft(name: String(repeating: "x", count: 81), use: ["a"]))
        #expect(long.map(\.message) == ["Максимальная длина названия: 80."])
    }
}

@Suite(.russian) struct RussianFormattingTests {
    @Test func pluralFormsFollowRussianRules() {
        let forms = [
            0: "ошибок", 1: "ошибка", 2: "ошибки", 4: "ошибки", 5: "ошибок", 11: "ошибок", 12: "ошибок",
            14: "ошибок", 21: "ошибка", 22: "ошибки", 25: "ошибок", 101: "ошибка", 111: "ошибок",
        ]
        for (count, word) in forms {
            #expect(Strings.overviewErrors(count) == "\(count) \(word)", "\(count)")
        }
    }

    @Test func genitiveNounsForCounts() {
        #expect(Units.characters(1) == "символа" && Units.characters(2) == "символов")
        #expect(Units.characters(21) == "символа" && Units.characters(111) == "символов")
        #expect(Units.tokens(1) == "токена" && Units.tokens(5) == "токенов" && Units.tokens(31) == "токена")
    }

    @Test func numbersUnitsAndDates() {
        #expect(Fmt.rate(3.2, unit: Strings.requestsPerSecondUnit) == "3,20 запр/с")
        #expect(Fmt.bytes(8_068_792_320) == "7,51 ГиБ")
        #expect(Fmt.ms(1980) == "1,98 с")
        #expect(Fmt.duration(123_456) == "2 мин 3 с")
        #expect(Fmt.duration(90_000_000) == "1 д 1 ч")
        #expect(
            Fmt.int(9812).replacingOccurrences(of: "\u{00A0}", with: " ").replacingOccurrences(
                of: "\u{202F}", with: " ") == "9 812")
        let now = Date(timeIntervalSince1970: 10_000)
        #expect(Fmt.relative(now.addingTimeInterval(-2), now: now) == "только что")
        #expect(Fmt.relative(now.addingTimeInterval(-300), now: now) == "5 мин назад")
        #expect(Fmt.relative(now.addingTimeInterval(-7300), now: now) == "2 ч назад")
    }

    @Test func statesAndMessages() {
        #expect(Strings.state(ModelState.ready) == "Готова" && Strings.state(RequestState.cancelled) == "Отменён")
        #expect(Strings.confirmUnloadTitle("m") == "Выгрузить m?")
        #expect(Strings.modelsCount(shown: 3, total: 10) == "Показано 3 из 10")
        #expect(
            AdminError.transport(.timeout).errorDescription == "Шлюз не ответил вовремя"
                && SettingsError.invalidSocketPath.errorDescription
                    == "Путь к сокету должен быть абсолютным и короче 104 байт."
        )
        #expect(ChildExit.code(3).description == "завершился с кодом 3")
    }

    @Test func tokenFormMessagesAreRussian() {
        var draft = TokenDraft()
        draft.cidrsText = "10.0.0.1"
        let messages = draft.validate().map(\.message)
        #expect(messages == ["Укажите метку.", "10.0.0.1 — не сеть в формате CIDR, например 10.0.0.0/8."])
        #expect(RotationOverlap.tenMinutes.title == "Оставить старый секрет на 10 минут")
        #expect(TokenExpiry.quarter.title == "90 дней")
    }

    @Test func networkTextsAreRussian() {
        var settings = ServeSettings()
        settings.host = "0.0.0.0"
        let items = ServeArguments.exposureRequirements(settings, readiness: NetworkReadiness())
        #expect(items.last?.title == "Хотя бы один действующий токен (создайте его на экране «Токены»)")
        #expect(NetworkHosts.choices(FakeInterfaces()).first?.title == "Все сетевые интерфейсы")
    }
}

@Suite(.serialized, .english) struct LanguageSelectionTests {
    @Test func overrideWinsAndScopedLanguageWinsOverOverride() {
        withTemporaryDefaults { defaults in
            defer { Loc.override = nil }
            Loc.apply(.ru, to: defaults)
            #expect(defaults.string(forKey: "app.language") == "ru")
            #expect(defaults.stringArray(forKey: "AppleLanguages") == ["ru"])
            Loc.$scopedLanguage.withValue(nil) { #expect(Loc.language == "ru") }
            Loc.$scopedLanguage.withValue("en") { #expect(Loc.language == "en") }
            Loc.apply(.system, to: defaults)
            #expect(
                defaults.string(forKey: "app.language") == "system"
                    && defaults.stringArray(forKey: "AppleLanguages") != ["ru"])
            #expect(Loc.override == nil)
            #expect(Loc.restore(from: defaults) == .system)
            defaults.set("en", forKey: "app.language")
            #expect(Loc.restore(from: defaults) == .en && Loc.override == "en")
        }
    }

    @Test func aFreshInstallStartsInEnglishWhateverTheSystemLanguageIs() {
        withTemporaryDefaults { defaults in
            defer { Loc.override = nil }
            #expect(Loc.restore(from: defaults) == .en && Loc.override == "en")
        }
    }

    @Test func everyLanguageChoiceIsASupportedLanguageWithItsOwnStrings() {
        let codes = LanguageChoice.allCases.compactMap(\.code)
        #expect(codes.sorted() == Loc.supported.sorted())
        for code in codes {
            Loc.$scopedLanguage.withValue(code) {
                #expect(Loc.language == code)
                #expect(Loc.bundle.bundlePath.hasSuffix("\(code).lproj"), "no compiled strings for \(code)")
                #expect(Loc.locale.identifier.hasPrefix(code.prefix(2)))
            }
        }
    }

    @Test func unknownLanguageCodesAreIgnored() {
        defer { Loc.override = nil }
        Loc.override = "tlh"
        #expect(Loc.override == nil)
    }

    @Test func englishFallsBackToTheKeyAndKeepsTheEnglishText() {
        #expect(Loc.tr("This key is not in the catalog") == "This key is not in the catalog")
        #expect(Loc.format("%1$@ of %2$@", "a", "b") == "a of b")
        #expect(Strings.overviewErrors(1) == "1 error" && Strings.overviewErrors(2) == "2 errors")
        #expect(Units.characters(1) == "character" && Units.characters(20_000) == "characters")
    }
}

/// Every text the app can show must exist in Russian, so a new English string cannot ship untranslated.
@Suite(.serialized) struct CatalogCompletenessTests {
    /// Keys that read the same in both languages (technical names, examples).
    static let sameInBoth: Set<String> = [
        "silica", "–", "cert.pem", "key.pem", "laptop-anna", "mac.local, 192.168.1.20", "max_tokens", "chat",
        "completion",
        "any", "TTFT", "Completions", "Chat completions", "10.0.0.0/8, 192.168.1.0/24", "192.168.1.0/24, 10.0.0.0/8",
        "ssh -L /local/path.sock:/remote/admin.sock host",
    ]

    static func sources() -> [URL] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources")
        let files = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)
        return (files?.allObjects as? [URL] ?? []).filter { $0.pathExtension == "swift" }
    }

    @Test func everyLocalisedLiteralHasARussianTranslation() throws {
        let pattern = try NSRegularExpression(pattern: #"Loc\.(?:tr|format|noun)\(\s*"((?:[^"\\]|\\.)*)""#)
        var checked = 0
        var missing: [String] = []
        let ru = Loc.$scopedLanguage.withValue("ru") { Loc.bundle }
        for file in Self.sources() {
            let text = try String(contentsOf: file, encoding: .utf8)
            for match in pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
                guard let range = Range(match.range(at: 1), in: text) else { continue }
                let key = String(text[range]).replacingOccurrences(of: "\\\"", with: "\"")
                    .replacingOccurrences(of: "\\\\", with: "\\")
                let letters = key.replacingOccurrences(
                    of: #"%(?:\d+\$)?(?:lld|@)"#, with: "", options: .regularExpression)
                guard letters.range(of: "[A-Za-z]", options: .regularExpression) != nil, !key.contains("\\(") else {
                    continue
                }
                checked += 1
                let translated = ru.localizedString(forKey: key, value: "\u{1}missing", table: nil)
                if translated == "\u{1}missing" && !Self.sameInBoth.contains(key) { missing.append(key) }
            }
        }
        #expect(checked > 150)
        #expect(missing.isEmpty, "untranslated: \(Set(missing).sorted())")
    }

    @Test func translationsKeepTheSamePlaceholders() throws {
        let en = Loc.$scopedLanguage.withValue("en") { Loc.bundle }
        let ru = Loc.$scopedLanguage.withValue("ru") { Loc.bundle }
        let url = try #require(ru.url(forResource: "Localizable", withExtension: "strings"))
        let table = try #require(NSDictionary(contentsOf: url) as? [String: String])
        func placeholders(_ text: String) -> [String] {
            let regex = try? NSRegularExpression(pattern: #"%(?:\d+\$)?(?:lld|@)"#)
            let found = regex?.matches(in: text, range: NSRange(text.startIndex..., in: text)) ?? []
            return found.compactMap { Range($0.range, in: text).map { String(text[$0]) } }
                .map { $0.replacingOccurrences(of: #"\d+\$"#, with: "", options: .regularExpression) }.sorted()
        }
        var broken: [String] = []
        for (key, value) in table where placeholders(key) != placeholders(value) { broken.append(key) }
        #expect(table.count > 400 && broken.isEmpty, "placeholder mismatch: \(broken.sorted())")
        _ = en
    }
}

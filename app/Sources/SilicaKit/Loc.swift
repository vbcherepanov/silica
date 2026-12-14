import Foundation

/// Language handling. The catalog lives in the SilicaKit bundle; the app starts in English and the user picks
/// another language, or the system one, in Settings.
public enum Loc {
    public static let supported = ["en", "ru", "de", "es", "fr", "ja", "pt-BR", "zh-Hans"]
    /// Region per language, so numbers and dates use the conventions of the app language, not of the system region.
    private static let regions = [
        "en": "en_US", "ru": "ru_RU", "de": "de_DE", "es": "es_ES", "fr": "fr_FR", "ja": "ja_JP", "pt-BR": "pt_BR",
        "zh-Hans": "zh_Hans_CN",
    ]
    /// Stored choice; nil follows the system.
    nonisolated(unsafe) private static var chosen: String?
    private static let lock = NSLock()

    public static var override: String? {
        get { lock.withLock { chosen } }
        set { lock.withLock { chosen = newValue.flatMap { supported.contains($0) ? $0 : nil } } }
    }

    private static let defaultsKey = "app.language"

    /// Reads the saved choice ("system" or a language code) at launch; English until the user chooses.
    public static func restore(from defaults: UserDefaults = .standard) -> LanguageChoice {
        let choice = defaults.string(forKey: defaultsKey).flatMap(LanguageChoice.init(rawValue:)) ?? .en
        override = choice.code
        return choice
    }

    /// Saves the choice; also sets `AppleLanguages` so system-drawn text (menus, panels) follows after a restart.
    public static func apply(_ choice: LanguageChoice, to defaults: UserDefaults = .standard) {
        override = choice.code
        defaults.set(choice.rawValue, forKey: defaultsKey)
        if let code = choice.code {
            defaults.set([code], forKey: "AppleLanguages")
        } else {
            defaults.removeObject(forKey: "AppleLanguages")
        }
    }

    /// Scoped language, used by tests so suites can run in parallel in different languages.
    @TaskLocal public static var scopedLanguage: String?

    /// The language strings are produced in right now.
    public static var language: String {
        if let scoped = scopedLanguage, supported.contains(scoped) { return scoped }
        if let override { return override }
        let preferred = Bundle.preferredLocalizations(from: supported, forPreferences: Locale.preferredLanguages)
        return preferred.first ?? "en"
    }

    /// With a region, so number fields use the decimal separator of the app language, not of the system region.
    public static var locale: Locale { Locale(identifier: regions[language] ?? "en_US") }

    static var bundle: Bundle {
        guard let path = Bundle.module.path(forResource: language, ofType: "lproj"),
            let localized = Bundle(path: path)
        else { return Bundle.module }
        return localized
    }

    /// Looks up a plain string by its English text.
    public static func tr(_ key: String) -> String {
        bundle.localizedString(forKey: key, value: key, table: nil)
    }

    /// The noun that follows `count`, in the form the plural rules of the language require (1 символа, 5 символов).
    /// The catalog entry is a full "%lld noun" plural string (the string catalog requires the number to appear);
    /// only the noun is returned because the sentence templates place the number themselves.
    public static func noun(_ key: String, _ count: Int) -> String {
        let template = bundle.localizedString(forKey: key, value: key, table: nil)
        let text = String(format: template, locale: locale, count)
        // The number may contain grouping spaces, so the noun is the last word.
        return text.split(whereSeparator: \.isWhitespace).last.map(String.init) ?? text
    }

    /// Looks up a format string and fills it in; plural variations are chosen by the active language.
    public static func format(_ key: String, _ arguments: CVarArg...) -> String {
        let template = bundle.localizedString(forKey: key, value: key, table: nil)
        return String(format: template, locale: locale, arguments: arguments)
    }
}

public enum LanguageChoice: String, CaseIterable, Identifiable, Sendable {
    case system, en, ru, de, es, fr, ja
    case ptBR = "pt-BR"
    case zhHans = "zh-Hans"

    public var id: String { rawValue }

    /// Language code, nil for "follow the system".
    public var code: String? { self == .system ? nil : rawValue }

    /// Names stay in their own language so a user can always find theirs.
    public var title: String {
        switch self {
        case .system: Loc.tr("System language")
        case .en: "English"
        case .ru: "Русский"
        case .de: "Deutsch"
        case .es: "Español"
        case .fr: "Français"
        case .ja: "日本語"
        case .ptBR: "Português (Brasil)"
        case .zhHans: "简体中文"
        }
    }
}

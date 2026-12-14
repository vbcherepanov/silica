import Foundation
import NaturalLanguage

/// Language codes as models report them (`en`, `en-US`, `zh_CN`), reduced to the part the gateway compares.
public enum LanguageCode {
    /// Lower-case language part: `EN-us` becomes `en`.
    public static func base(_ code: String) -> String {
        let head = code.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? code
        return head.lowercased()
    }

    /// Unique base codes in the order of their localised names.
    public static func normalised(_ codes: [String]) -> [String] {
        var seen = Set<String>()
        let unique = codes.map(base).filter { !$0.isEmpty && seen.insert($0).inserted }
        return unique.sorted { name($0).localizedCaseInsensitiveCompare(name($1)) == .orderedAscending }
    }

    /// "Russian" in the language of the interface; the code itself when the system does not know it.
    public static func name(_ code: String) -> String {
        Loc.locale.localizedString(forLanguageCode: base(code))?.localizedCapitalized ?? code
    }

    /// "Russian (ru)" for pickers where the code helps to find the right entry.
    public static func nameWithCode(_ code: String) -> String {
        let short = base(code)
        guard let text = Loc.locale.localizedString(forLanguageCode: short) else { return code }
        return Loc.format("%1$@ (%2$@)", text.localizedCapitalized, short)
    }

    /// Names for a caption: the first few, then how many more there are.
    public static func summary(_ codes: [String], limit: Int = 10) -> String {
        let sorted = normalised(codes)
        let shown = sorted.prefix(limit).map(name).joined(separator: ", ")
        guard sorted.count > limit else { return shown }
        return Loc.format("%1$@ +%2$lld more", shown, sorted.count - limit)
    }

    /// The language a text is written in, when the recogniser is fairly sure; nil for very short or mixed text.
    public static func detect(in text: String) -> String? {
        let sample = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard sample.count >= 2 else { return nil }
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(String(sample.prefix(2000)))
        let hypotheses = recognizer.languageHypotheses(withMaximum: 3)
        guard let best = hypotheses.max(by: { $0.value < $1.value }) else { return nil }
        if best.value >= 0.6 { return base(best.key.rawValue) }
        // One short Cyrillic word is ambiguous between close languages; Russian is the likeliest reading.
        let cyrillic: Set<String> = ["ru", "uk", "bg", "kk", "be", "sr", "mk", "mn"]
        if cyrillic.contains(base(best.key.rawValue)),
            let russian = hypotheses.first(where: { base($0.key.rawValue) == "ru" }), russian.value >= 0.3
        {
            return "ru"
        }
        return nil
    }
}

/// A voice id turned into something a person can choose by.
public struct VoiceOption: Sendable, Equatable, Identifiable {
    public enum Gender: String, Sendable { case female, male }

    public var id: String
    public var name: String
    public var gender: Gender?
    /// Base language code when it can be derived; nil otherwise.
    public var language: String?

    /// "Heart, female (af_heart)"; the raw id stays visible so it can be matched with the API.
    public var title: String {
        var text = name
        if let gender { text += ", " + (gender == .female ? Loc.tr("female") : Loc.tr("male")) }
        if let language { text = Loc.format("%1$@: %2$@", LanguageCode.name(language), text) }
        return name == id ? text : "\(text) (\(id))"
    }

    /// Kokoro-style ids are `<language letter><gender letter>_<name>`.
    private static let prefixLanguages: [Character: String] = [
        "a": "en", "b": "en", "e": "es", "f": "fr", "h": "hi", "i": "it", "j": "ja", "p": "pt", "z": "zh",
    ]

    public static func parse(_ id: String, languages: [String: String] = [:], showLanguage: Bool = false)
        -> VoiceOption
    {
        let chars = Array(id)
        var name = id
        var gender: Gender?
        var derived: String?
        if chars.count > 3, chars[2] == "_", chars[1] == "f" || chars[1] == "m",
            let language = prefixLanguages[chars[0]]
        {
            name = String(chars.dropFirst(3))
            gender = chars[1] == "f" ? .female : .male
            derived = language
        }
        name = name.replacingOccurrences(of: "_", with: " ")
        if name == name.lowercased() { name = name.capitalized }
        let language = languages[id] ?? derived
        return VoiceOption(
            id: id, name: name, gender: gender, language: showLanguage ? language : nil)
    }
}

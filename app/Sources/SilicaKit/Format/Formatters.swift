import Foundation

/// Number and time formatting of the web panel (`panel/src/utils/format.ts`), in the app language.
public enum Fmt {
    private static var locale: Locale { Locale(identifier: Loc.language == "ru" ? "ru_RU" : "en_US") }
    private static let kib = 1024.0
    private static let mib = kib * 1024
    private static let gib = mib * 1024

    private static func fixed(_ value: Double, _ digits: Int) -> String {
        value.formatted(.number.precision(.fractionLength(digits)).locale(locale).grouping(.automatic))
    }

    private static func adaptive(_ value: Double) -> String {
        let magnitude = abs(value)
        if magnitude >= 100 { return fixed(value, 0) }
        if magnitude >= 10 { return fixed(value, 1) }
        return fixed(value, 2)
    }

    public static func int(_ value: Int?) -> String {
        guard let value else { return Strings.none }
        return value.formatted(.number.locale(locale).grouping(.automatic))
    }

    public static func bytes(_ value: Int?) -> String {
        guard let value, value >= 0 else { return Strings.none }
        let number = Double(value)
        if number >= gib { return Loc.format("%1$@ GiB", adaptive(number / gib)) }
        if number >= mib { return Loc.format("%1$@ MiB", adaptive(number / mib)) }
        if number >= kib { return Loc.format("%1$@ KiB", adaptive(number / kib)) }
        return Loc.format("%1$@ B", int(value))
    }

    public static func ms(_ value: Double?) -> String {
        guard let value, value.isFinite, value >= 0 else { return Strings.none }
        if value < 10 { return Loc.format("%1$@ ms", fixed(value, 1)) }
        if value < 1000 { return Loc.format("%1$@ ms", fixed(value, 0)) }
        return duration(value)
    }

    public static func duration(_ value: Double?) -> String {
        guard let raw = value, raw.isFinite, raw >= 0 else { return Strings.none }
        let value = min(raw, 1e15)  // keeps the day count inside Int
        let second = 1000.0, minute = 60 * second, hour = 60 * minute, day = 24 * hour
        if value < second { return Loc.format("%1$@ ms", fixed(value, 0)) }
        if value < 10 * second { return Loc.format("%1$@ s", fixed(value / second, 2)) }
        if value < minute { return Loc.format("%1$@ s", fixed(value / second, 1)) }
        if value < hour {
            let minutes = Int(value / minute)
            let seconds = Int(value.truncatingRemainder(dividingBy: minute) / second)
            return seconds == 0
                ? Loc.format("%1$lld min", minutes) : Loc.format("%1$lld min %2$lld s", minutes, seconds)
        }
        if value < day {
            let hours = Int(value / hour)
            let minutes = Int(value.truncatingRemainder(dividingBy: hour) / minute)
            return minutes == 0 ? Loc.format("%1$lld h", hours) : Loc.format("%1$lld h %2$lld min", hours, minutes)
        }
        let days = Int(value / day)
        let hours = Int(value.truncatingRemainder(dividingBy: day) / hour)
        return hours == 0 ? Loc.format("%1$lld d", days) : Loc.format("%1$lld d %2$lld h", days, hours)
    }

    public static func rate(_ value: Double?, unit: String) -> String {
        let number = plainRate(value)
        return number == Strings.none || unit.isEmpty ? number : "\(number) \(unit)"
    }

    public static func plainRate(_ value: Double?) -> String {
        guard let value, value.isFinite, value >= 0 else { return Strings.none }
        return adaptive(value)
    }

    /// Rate for a large readout: "0" when idle, one decimal below 10, whole numbers above.
    public static func compactRate(_ value: Double?) -> String {
        guard let value, value.isFinite, value >= 0 else { return Strings.none }
        if value < 0.05 { return fixed(0, 0) }
        return value < 10 ? fixed(value, 1) : fixed(value, 0)
    }

    public static func percent(_ ratio: Double?) -> String {
        guard let ratio, ratio.isFinite, ratio >= 0 else { return Strings.none }
        let pct = ratio * 100
        return "\(pct >= 10 ? fixed(pct, 0) : fixed(pct, 1))%"
    }

    /// `part / whole` clamped to 0...1; nil when it cannot be computed.
    public static func ratio(_ part: Int?, _ whole: Int?) -> Double? {
        guard let part, let whole, whole > 0 else { return nil }
        return min(max(Double(part) / Double(whole), 0), 1)
    }

    public static func relative(_ date: Date?, now: Date) -> String {
        guard let date else { return Strings.none }
        let delta = max(now.timeIntervalSince(date), 0)
        if delta < 5 { return Strings.justNow }
        if delta < 60 { return Strings.secondsAgo(Int(delta)) }
        if delta < 3600 { return Strings.minutesAgo(Int(delta / 60)) }
        if delta < 86400 { return Strings.hoursAgo(Int(delta / 3600)) }
        return Strings.daysAgo(Int(delta / 86400))
    }

    public static func dateTime(_ date: Date?) -> String {
        guard let date else { return Strings.none }
        return date.formatted(.dateTime.locale(locale).year().month(.abbreviated).day().hour().minute())
    }

    /// Calendar date without the time of day, for expiry columns.
    public static func date(_ date: Date?) -> String {
        guard let date else { return Strings.none }
        return date.formatted(.dateTime.locale(locale).year().month(.twoDigits).day(.twoDigits))
    }
}

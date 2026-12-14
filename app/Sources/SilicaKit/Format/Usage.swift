import Foundation

/// "X of Y (Z%)" in one place, so the menu-bar panel, Overview, model cards and the Limits screen print the same text.
public enum Usage {
    public static func text(used: Int, limit: Int) -> String {
        // Not `Fmt.ratio`: that one clamps to 100%, which would hide how far a value is over its limit.
        let share = limit > 0 && used >= 0 ? Double(used) / Double(limit) : nil
        return Strings.overviewValue(used: Fmt.bytes(used), limit: Fmt.bytes(limit), percent: Fmt.percent(share))
    }

    /// Bytes as GiB with a fixed number of fraction digits, for editable fields (always a dot-free round trip).
    public static func gib(_ bytes: Int) -> Double { Double(bytes) / Double(bytesPerGiB) }

    /// Typed values can be NaN or absurdly large; they must not trap. Anything out of range becomes a value the
    /// validation rejects (negative or far above any memory).
    public static func bytes(gib: Double) -> Int {
        guard gib.isFinite else { return gib > 0 ? maxBytes : -1 }
        let bytes = (gib * Double(bytesPerGiB)).rounded()
        return Int(min(max(bytes, -1), Double(maxBytes)))
    }

    static let maxBytes = 1 << 60

    public static let bytesPerGiB = 1_073_741_824
}

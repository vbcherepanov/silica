import Foundation

/// The real-time factor (processing time over audio time) in words a person understands.
public enum RealTime {
    public static func words(_ factor: Double) -> String {
        guard factor.isFinite, factor > 0 else { return Strings.none }
        if factor >= 0.95, factor <= 1.05 { return Loc.tr("About as fast as real time") }
        let faster = factor < 1
        let ratio = faster ? 1 / factor : factor
        let rounded = ratio.rounded()
        if rounded >= 2, abs(ratio - rounded) < 0.05 {
            let count = Int(rounded)
            return faster
                ? Loc.format("%lld times faster than real time", count)
                : Loc.format("%lld times slower than real time", count)
        }
        let text = ratio.formatted(.number.precision(.fractionLength(1)).locale(Loc.locale))
        return faster
            ? Loc.format("%1$@ times faster than real time", text)
            : Loc.format("%1$@ times slower than real time", text)
    }
}

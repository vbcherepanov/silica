import Foundation

/// The y-domain of a sparkline always starts at zero and spans at least `minimumSpan`, so an all-zero or constant
/// series draws a flat line on the baseline instead of a filled plateau.
public enum SparklineScale {
    public static let minimumSpan = 1.0
    public static let headroom = 1.1

    public static func upperBound(_ values: [Double]) -> Double {
        let peak = values.filter(\.isFinite).max() ?? 0
        return max(peak * headroom, minimumSpan)
    }
}

/// Axis ticks of the memory bar: evenly spaced and always ending at the limit, so the axis reaches it.
public enum MemoryAxis {
    public static let divisions = 4

    public static func ticks(limit: Int) -> [Int] {
        guard limit > 0 else { return [0] }
        return (0...divisions).map { limit * $0 / divisions }
    }
}

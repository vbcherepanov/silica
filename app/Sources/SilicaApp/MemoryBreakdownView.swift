import SilicaKit
import SwiftUI

/// The parts of a model's memory reservation: one short line in lists, the full sentence with a pointer to Limits
/// where there is room for it.
struct MemoryBreakdownView: View {
    @Environment(AppModel.self) private var app
    let breakdown: ReserveBreakdown
    var detailed = false
    /// Runs before the Limits section opens (a sheet closes itself here).
    var beforeOpeningLimits: () -> Void = {}

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(detailed ? breakdown.sentence : breakdown.compact)
                .font(.caption).foregroundStyle(.secondary)
                .lineLimit(detailed ? nil : 2).fixedSize(horizontal: false, vertical: true)
            if detailed, breakdown.contextIsLowerable {
                HStack(spacing: 8) {
                    Text(ReserveBreakdown.limitsHint).font(.caption).foregroundStyle(.secondary)
                    Button(Loc.tr("Open Limits")) {
                        beforeOpeningLimits()
                        app.selection = .limits
                    }
                    .controlSize(.small).buttonStyle(.link)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }
}

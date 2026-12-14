import Charts
import SilicaKit
import SwiftUI

extension Tone {
    var color: Color {
        switch self {
        case .ok: .green
        case .warn: .orange
        case .danger: .red
        case .info: .blue
        case .neutral: .secondary
        }
    }
}

struct StateBadge: View {
    let label: String
    let tone: Tone

    var body: some View {
        Text(label)
            .font(.caption.weight(.medium))
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(tone.color.opacity(0.15), in: Capsule())
            .foregroundStyle(tone == .neutral ? Color.secondary : tone.color)
            .accessibilityLabel(label)
    }
}

struct Tag: View {
    let text: String
    var systemImage: String?

    var body: some View {
        Label {
            Text(text)
        } icon: {
            if let systemImage { Image(systemName: systemImage) }
        }
        .labelStyle(TagLabelStyle(hasIcon: systemImage != nil))
        .font(.caption)
        .padding(.horizontal, 6)
        .padding(.vertical, 1)
        .overlay(RoundedRectangle(cornerRadius: 4).stroke(.separator))
    }
}

private struct TagLabelStyle: LabelStyle {
    let hasIcon: Bool

    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 3) {
            if hasIcon { configuration.icon }
            configuration.title
        }
    }
}

/// Used-versus-limit bar with a status badge; shows `offText` when there is no limit.
struct PressureGauge: View {
    let label: String
    let used: Int
    let limit: Int
    let valueText: String
    var hint: String?
    let offText: String

    var body: some View {
        let tone = Pressure.tone(used: used, limit: limit)
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label).font(.caption).foregroundStyle(.secondary)
                Spacer()
                if let status = Pressure.label(tone) { StateBadge(label: status, tone: tone) }
            }
            if limit > 0 {
                Text(valueText).font(.body.monospacedDigit().weight(.semibold))
                ProgressView(value: Fmt.ratio(used, limit) ?? 0)
                    .tint(tone.color)
                    .accessibilityLabel(Loc.format("%1$@: %2$@", label, valueText))
            } else {
                Text(offText).font(.callout).foregroundStyle(.secondary)
            }
            if let hint { Text(hint).font(.caption).foregroundStyle(.secondary) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct FactRow: View {
    let title: String
    let value: String
    var monospaced = false

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(monospaced ? .body.monospaced() : .body).textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct Panel<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        content
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(.separator))
    }
}

struct StatTile: View {
    let title: String
    let value: String
    var unit: String?
    let points: [HistoryPoint]
    let pick: (HistoryPoint) -> Double

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 6) {
                Text(title).font(.caption).foregroundStyle(.secondary)
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(value).font(.title.monospacedDigit().weight(.semibold))
                    if let unit { Text(unit).font(.caption).foregroundStyle(.secondary) }
                }
                Chart(points, id: \.time) { point in
                    AreaMark(
                        x: .value("Time", point.time), yStart: .value("Baseline", 0), yEnd: .value(title, pick(point))
                    )
                    .foregroundStyle(Color.accentColor.opacity(0.18))
                    LineMark(x: .value("Time", point.time), y: .value(title, pick(point)))
                        .foregroundStyle(Color.accentColor)
                        .interpolationMethod(.monotone)
                }
                .chartYScale(domain: 0...SparklineScale.upperBound(points.map(pick)))
                .chartXAxis(.hidden)
                .chartYAxis(.hidden)
                .frame(height: 44)
                .accessibilityLabel(
                    Loc.format("%1$@: now %2$@, %3$@", title, value, Strings.overviewWindow.lowercased()))
            }
        }
    }
}

struct StateMessage: View {
    enum Kind { case loading, error, empty }

    let kind: Kind
    let title: String
    var detail: String?
    var actions: [(title: String, run: () -> Void)] = []
    /// Shown instead of the actions while something is under way: a disabled button with a spinner.
    var progressTitle: String?

    var body: some View {
        VStack(spacing: 10) {
            switch kind {
            case .loading: ProgressView()
            case .error: Image(systemName: "exclamationmark.triangle").font(.largeTitle).foregroundStyle(.red)
            case .empty: Image(systemName: "tray").font(.largeTitle).foregroundStyle(.secondary)
            }
            Text(title).font(.headline)
            if let detail { Text(detail).font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center) }
            if let progressTitle {
                Button {
                } label: {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text(progressTitle)
                    }
                }
                .disabled(true)
            } else {
                HStack {
                    ForEach(actions.indices, id: \.self) { index in
                        Button(actions[index].title, action: actions[index].run)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, minHeight: 200)
        .padding()
        .accessibilityElement(children: .combine)
    }
}

struct Banner: View {
    let text: String
    var tone: Tone = .warn
    var action: (title: String, run: () -> Void)?

    var body: some View {
        let parts = LocalizedReason.split(text)
        HStack(alignment: .top) {
            Image(systemName: tone == .danger ? "xmark.octagon" : "exclamationmark.triangle")
            VStack(alignment: .leading, spacing: 4) {
                Text(parts.summary).textSelection(.enabled)
                if let detail = parts.detail {
                    // The server's or the system's own words: nothing is hidden, it is only one click away.
                    DisclosureGroup(Loc.tr("Details")) {
                        Text(detail).font(.caption.monospaced()).foregroundStyle(.secondary)
                            .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .font(.caption)
                }
            }
            Spacer()
            if let action { Button(action.title, action: action.run) }
        }
        .padding(10)
        .background(tone.color.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: action == nil && parts.detail == nil ? .combine : .contain)
    }
}

extension View {
    /// Sheets and dialogs are separate windows and do not pick up the locale of the main window by themselves.
    func appLocale() -> some View { environment(\.locale, Loc.locale) }
}

/// Icon and word of a model kind.
struct KindBadge: View {
    let kind: ModelKind

    var body: some View {
        Label(kind.title, systemImage: kind.symbolName)
            .font(.caption.weight(.medium))
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(Color.accentColor.opacity(0.12), in: Capsule())
            .accessibilityLabel(kind.title)
    }
}

/// Why the server will not run a model, with a copy button when the reason names an install command.
struct UnavailableNotice: View {
    @Environment(AppModel.self) private var app
    let model: Model

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Banner(
                text: Loc.format(
                    "%1$@ %2$@", Loc.tr("Not available:"), model.errorReason?.text ?? Strings.modelsNoErrorText),
                tone: .warn)
            if let command = model.installCommand {
                HStack(spacing: 8) {
                    Text(command).font(.callout.monospaced()).textSelection(.enabled).lineLimit(2)
                    Button {
                        app.copyText(command)
                    } label: {
                        Label(Loc.tr("Copy command"), systemImage: "doc.on.doc")
                    }
                    .controlSize(.small)
                    .help(Loc.tr("Copy the install command"))
                }
            }
        }
    }
}

import AppKit
import Charts
import SilicaKit
import SwiftUI

enum MenuBarDefaults {
    static let showRateKey = "menubar.showRate"
}

/// Status-item label: the wafer mark as a template image whose shape follows the state, plus an optional live rate.
struct MenuBarLabel: View {
    let panel: MenuPanelViewModel
    @AppStorage(MenuBarDefaults.showRateKey) private var showRate = false

    var body: some View {
        let icon = panel.icon
        HStack(spacing: 4) {
            Image(nsImage: MenuBarGlyph.image(MenuBarGlyph.Style(icon))).renderingMode(.template)
            if showRate, let rate = panel.iconRateText { Text(rate).monospacedDigit() }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(icon.accessibilityLabel)
    }
}

extension MenuBarGlyph.Style {
    init(_ icon: StatusIcon) {
        switch icon {
        case .stopped: self = .stopped
        case .idle: self = .idle
        case .generating: self = .generating
        case .error: self = .error
        }
    }
}

/// Reports when the panel window becomes visible or hidden, so polling runs only while it is open.
private struct VisibilityObserver: NSViewRepresentable {
    let height: CGFloat
    let onChange: (Bool) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = ObservedView()
        view.onChange = onChange
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        guard let view = view as? ObservedView else { return }
        view.onChange = onChange
        view.fit(height: height)
    }

    final class ObservedView: NSView {
        var onChange: (Bool) -> Void = { _ in }
        nonisolated(unsafe) private var tokens: [any NSObjectProtocol] = []

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            tokens.forEach(NotificationCenter.default.removeObserver)
            tokens = []
            guard let window else { return }
            let center = NotificationCenter.default
            let report: @Sendable (Notification) -> Void = { [weak self, weak window] _ in
                MainActor.assumeIsolated {
                    guard let window else { return }
                    self?.onChange(window.occlusionState.contains(.visible))
                }
            }
            tokens.append(
                center.addObserver(
                    forName: NSWindow.didChangeOcclusionStateNotification, object: window, queue: .main, using: report))
            tokens.append(
                center.addObserver(
                    forName: NSWindow.didBecomeKeyNotification, object: window, queue: .main, using: report))
            report(Notification(name: NSWindow.didChangeOcclusionStateNotification))
        }

        /// A menu-bar panel grows with its content but does not shrink back; keep the top edge and follow the content.
        func fit(height: CGFloat) {
            guard let window, height > 1 else { return }
            let target = window.frameRect(forContentRect: NSRect(x: 0, y: 0, width: window.frame.width, height: height))
            guard abs(window.frame.height - target.height) > 0.5 else { return }
            var frame = window.frame
            frame.origin.y += frame.height - target.height
            frame.size.height = target.height
            window.setFrame(frame, display: true)
        }

        deinit { tokens.forEach(NotificationCenter.default.removeObserver) }
    }
}

struct MenuBarContent: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openWindow) private var openWindow
    @Environment(\.openSettings) private var openSettings
    @State private var contentHeight: CGFloat = 0

    var body: some View {
        if let panel = app.menuPanel { content(panel) }
    }

    @ViewBuilder private func content(_ panel: MenuPanelViewModel) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            PanelHeader(panel: panel, showSettings: showSettings, showMain: show)
            if let pending = panel.pending { PanelConfirm(panel: panel, pending: pending) }
            if let release = app.updater?.availableRelease {
                PanelUpdateLine(version: release.version, open: showAbout)
            }
            Divider()
            PanelModelBlock(panel: panel)
            if let summary = app.downloads.summary {
                Divider()
                PanelDownloads(summary: summary, open: showDownloads)
            }
            if panel.isLive {
                Divider()
                PanelNumbers(panel: panel)
                Divider()
                PanelFooter(panel: panel)
            } else if let reason = panel.lastErrorText {
                Divider()
                PanelErrorLine(text: reason) { panel.openServerLog() }
            }
            Divider()
            Link(destination: AppLink.source) { Label("Star on GitHub", systemImage: "star") }
                .buttonStyle(.plain).font(.callout).help("Open the repository on GitHub")
        }
        .padding(14)
        .frame(width: 340)
        .onGeometryChange(for: CGFloat.self) {
            $0.size.height
        } action: {
            contentHeight = $0
        }
        .background(
            VisibilityObserver(height: contentHeight) { visible in if visible { panel.open() } else { panel.close() } }
        )
        .onAppear { app.windowOpener = show }
        .onDisappear { panel.close() }
    }

    private func show() {
        openWindow(id: "main")
        NSApplication.shared.activate()
    }

    private func showDownloads() {
        app.selection = .library
        app.libraryTab = .catalog
        show()
    }

    private func showAbout() {
        app.settingsTab = .about
        showSettings()
    }

    private func showSettings() {
        openSettings()
        NSApplication.shared.activate()
    }
}

private struct IconButton: View {
    let title: LocalizedStringKey
    let symbol: String
    var disabled = false
    let action: () -> Void

    var body: some View {
        Button(action: action) { Image(systemName: symbol).frame(width: 22, height: 22) }
            .buttonStyle(.borderless)
            .disabled(disabled)
            .help(title)
            .accessibilityLabel(title)
    }
}

private struct PanelHeader: View {
    let panel: MenuPanelViewModel
    let showSettings: () -> Void
    let showMain: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 9, height: 9).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 4) {
                    Text("silica").font(.headline)
                    Text(panel.state.title).font(.subheadline).foregroundStyle(.secondary)
                }
                if let uptime = panel.uptimeText {
                    Text(uptime).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .accessibilityElement(children: .combine)
            Spacer(minLength: 4)
            if panel.canControl {
                if panel.canStart {
                    IconButton(title: "Start server", symbol: "play.fill") { Task { await panel.start() } }
                } else {
                    IconButton(title: "Stop server", symbol: "stop.fill", disabled: !panel.ownsServer || panel.isBusy) {
                        panel.requestStop()
                    }
                }
                IconButton(
                    title: "Restart server", symbol: "arrow.clockwise", disabled: !panel.ownsServer || panel.isBusy
                ) {
                    Task { await panel.restart() }
                }
            }
            IconButton(title: "Open silica", symbol: "macwindow", action: showMain)
            IconButton(title: "Settings…", symbol: "gearshape", action: showSettings)
            IconButton(title: "Quit silica", symbol: "power") { panel.requestQuit() }
        }
    }

    private var color: Color {
        switch panel.state {
        case .running: .green
        case .starting, .loadingModel, .stopping: .orange
        case .error: .red
        case .stopped: .secondary
        }
    }
}

/// One line, shown only while an update waits: it opens the About tab, where the update is installed.
private struct PanelUpdateLine: View {
    let version: String
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            Label(Loc.format("Update %@ is available", version), systemImage: "arrow.down.circle")
                .font(.callout).frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Open About to install the update")
    }
}

private struct PanelConfirm: View {
    let panel: MenuPanelViewModel
    let pending: PanelConfirmation

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(question).font(.callout).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button(Strings.cancel) { panel.cancelPending() }.keyboardShortcut(.cancelAction)
                Button(action, role: .destructive) { Task { await panel.confirmPending() } }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.orange.opacity(0.14), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .contain)
    }

    private var question: String {
        switch pending {
        case .stop(let running):
            Loc.format("%lld requests are running. Stop the server and cancel them?", running)
        case .quit(let running):
            Loc.format("%lld requests are running. Quit and cancel them?", running)
        case .activate(let id):
            Loc.format("Switch to %1$@? The other loaded models are unloaded.", id)
        }
    }

    private var action: String {
        switch pending {
        case .stop: Loc.tr("Stop server")
        case .quit: Loc.tr("Quit silica")
        case .activate: Loc.tr("Switch")
        }
    }
}

private struct PanelModelBlock: View {
    let panel: MenuPanelViewModel

    private var pickerTitle: some View {
        let name = panel.selectedModelID ?? Loc.tr("Choose a model")
        let detail = panel.activeModel.flatMap { active -> String? in
            guard panel.isLive else { return nil }
            return " · " + Loc.format("%1$@ · %2$@", Strings.state(active.state), Fmt.bytes(active.weightsBytes))
        }
        return (Text(name) + Text(detail ?? "").foregroundStyle(.secondary)).lineLimit(1).truncationMode(.middle)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            let groups = panel.modelGroups
            if groups.isEmpty {
                Text("No models found").font(.callout).foregroundStyle(.secondary)
            } else {
                Menu {
                    ForEach(groups) { group in
                        Section {
                            ForEach(group.choices) { choice in
                                Button {
                                    panel.choose(choice.id)
                                } label: {
                                    Text(choice.detail.isEmpty ? choice.id : "\(choice.id) — \(choice.detail)")
                                }
                                .disabled(!choice.selectable)
                            }
                        } header: {
                            if let kind = group.kind, groups.count > 1 { Text(kind.title) }
                        }
                    }
                } label: {
                    pickerTitle
                }
                .menuStyle(.borderlessButton)
                .accessibilityLabel(panel.canStart ? Loc.tr("Model to start with") : Loc.tr("Active model"))
                .help(panel.canStart ? Loc.tr("Model to start with") : Loc.tr("Switch model"))
            }
            if let loading = panel.loadingText {
                ProgressView().progressViewStyle(.linear)
                Text(loading).font(.caption).foregroundStyle(.secondary)
            }
            if let failure = panel.modelFailure {
                Label(failure, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            if panel.isLive {
                Toggle(
                    isOn: Binding(
                        get: { panel.routingEnabled }, set: { value in Task { await panel.setRouting(value) } })
                ) {
                    VStack(alignment: .leading, spacing: 0) {
                        Text("Auto-select by rules")
                        if let rule = panel.lastRuleName {
                            Text(Loc.format("Last request: %1$@", rule)).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .toggleStyle(.switch).controlSize(.small)
            }
        }
    }
}

/// Compact download activity: what is coming, how far, and a way to the list.
private struct PanelDownloads: View {
    let summary: DownloadSummary
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Label(summary.title, systemImage: "arrow.down.circle").font(.callout).lineLimit(1)
                    Spacer()
                    Image(systemName: "chevron.right").font(.caption).foregroundStyle(.secondary)
                }
                if let ratio = summary.ratio {
                    ProgressView(value: ratio)
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
                if !summary.detail.isEmpty {
                    Text(summary.detail).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(
            [summary.title, summary.ratio.map { Fmt.percent($0) }, summary.detail.isEmpty ? nil : summary.detail]
                .compactMap { $0 }.joined(separator: ", ")
        )
        .accessibilityHint(Loc.tr("Opens the downloads"))
    }
}

private struct PanelNumbers: View {
    let panel: MenuPanelViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .bottom, spacing: 12) {
                VStack(alignment: .leading, spacing: 0) {
                    HStack(alignment: .firstTextBaseline, spacing: 3) {
                        Text(panel.tokensPerSecondText).font(.system(size: 30, weight: .semibold).monospacedDigit())
                        Text(Strings.tokensPerSecondUnit).font(.caption).foregroundStyle(.secondary)
                    }
                    Text("now").font(.caption).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                Sparkline(values: panel.sparkline).frame(height: 36)
                    .accessibilityLabel("Tokens per second, last 2 minutes")
            }
            HStack {
                stat("Running", Fmt.int(panel.running))
                stat("Waiting", Fmt.int(panel.waiting))
                stat("Time to first token", panel.ttftText)
            }
            if let gauge = panel.memoryGauge {
                GaugeLine(title: Loc.tr("Memory"), gauge: gauge)
            }
            if let gauge = panel.swapGauge { GaugeLine(title: Loc.tr("Swap growth"), gauge: gauge) }
            if let gauge = panel.modelCapGauge { GaugeLine(title: gauge.title ?? Loc.tr("Active model"), gauge: gauge) }
        }
    }

    private func stat(_ title: LocalizedStringKey, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(value).font(.callout.monospacedDigit().weight(.medium))
            Text(title).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}

private struct Sparkline: View {
    let values: [Double]

    var body: some View {
        Chart(Array(values.enumerated()), id: \.offset) { item in
            AreaMark(x: .value("t", item.offset), yStart: .value("zero", 0), yEnd: .value("v", item.element))
                .foregroundStyle(Color.accentColor.opacity(0.2))
            LineMark(x: .value("t", item.offset), y: .value("v", item.element))
                .foregroundStyle(Color.accentColor).interpolationMethod(.monotone)
        }
        .chartYScale(domain: 0...SparklineScale.upperBound(values))
        .chartXAxis(.hidden)
        .chartYAxis(.hidden)
    }
}

/// One "used of limit" row; the bar turns colour only near the limit.
struct GaugeLine: View {
    let title: String
    let gauge: PanelGauge

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Text(gauge.text).font(.caption.monospacedDigit()).foregroundStyle(
                    gauge.tone == .ok ? Color.primary : gauge.tone.color
                )
                .lineLimit(2).multilineTextAlignment(.trailing)
            }
            if gauge.limit > 0 {
                ProgressView(value: min(Fmt.ratio(gauge.used, gauge.limit) ?? 0, 1))
                    .tint(gauge.tone == .ok ? Color.accentColor : gauge.tone.color)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Loc.format("%1$@: %2$@", title, gauge.text))
    }
}

private struct PanelFooter: View {
    let panel: MenuPanelViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let totals = panel.totalsText { Text(totals).font(.caption).foregroundStyle(.secondary) }
            Text(panel.networkText).font(.caption).foregroundStyle(.secondary)
            if let error = panel.lastErrorText { PanelErrorLine(text: error) { panel.openServerLog() } }
        }
    }
}

private struct PanelErrorLine: View {
    let text: String
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            Label(text, systemImage: "exclamationmark.triangle.fill").lineLimit(1).truncationMode(.tail)
                .font(.caption).foregroundStyle(.red)
        }
        .buttonStyle(.plain)
        .help(text)
        .accessibilityHint("Opens the server log")
    }
}

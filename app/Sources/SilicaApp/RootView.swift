import SilicaKit
import SwiftUI

struct RootView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var app = app
        NavigationSplitView {
            List(AppSection.allCases, selection: $app.selection) { section in
                Label(section.title, systemImage: icon(section)).tag(section)
            }
            .navigationSplitViewColumnWidth(min: 160, ideal: 180)
            .safeAreaInset(edge: .bottom) { ConnectionIndicator().padding(10) }
        } detail: {
            VStack(spacing: 0) {
                ConnectionBanner()
                ServerProblemBanner()
                if app.serverDown && ![.server, .library].contains(app.selection) {
                    ServerDownView()
                } else {
                    screen
                }
            }
            .navigationTitle(app.selection.title)
        }
        .confirmationDialog(
            Text(app.serverPrompt.map(Self.question) ?? ""),
            isPresented: Binding(get: { app.serverPrompt != nil }, set: { if !$0 { app.cancelServerPrompt() } }),
            presenting: app.serverPrompt
        ) { prompt in
            Button(prompt.action == .stop ? Loc.tr("Stop server") : Loc.tr("Restart server"), role: .destructive) {
                Task { await app.confirm(prompt) }
            }
            Button(Strings.cancel, role: .cancel) { app.cancelServerPrompt() }
        }
    }

    @ViewBuilder private var screen: some View {
        switch app.selection {
                case .overview: OverviewView()
                case .models: ModelsView()
                case .library: LibraryView()
                case .limits: LimitsView()
                case .rules: RulesView()
                case .requests: RequestsView()
                case .tokens: TokensView()
                case .network: NetworkView()
                case .tryOut: TryView()
                case .server: ServerView()
        }
    }

    private static func question(_ prompt: ServerActionPrompt) -> String {
        let count = prompt.runningRequests
        return prompt.action == .stop
            ? Loc.format("%lld requests are running. Stop the server and cancel them?", count)
            : Loc.format("%lld requests are running. Restart the server and cancel them?", count)
    }

    private func icon(_ section: AppSection) -> String {
        switch section {
        case .overview: "gauge.with.dots.needle.33percent"
        case .models: "cpu"
        case .library: "books.vertical"
        case .limits: "gauge.with.needle"
        case .rules: "arrow.triangle.branch"
        case .requests: "list.bullet.rectangle"
        case .tokens: "key"
        case .network: "network"
        case .tryOut: "testtube.2"
        case .server: "server.rack"
        }
    }
}

struct ConnectionIndicator: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let (text, tone) = describe(app.live.connection)
        HStack(spacing: 6) {
            Circle().fill(tone.color).frame(width: 8, height: 8)
            Text(text).font(.caption).foregroundStyle(.secondary)
            Spacer()
        }
        .accessibilityElement(children: .combine)
    }

    private func describe(_ status: StreamStatus) -> (String, Tone) {
        switch status {
        case .live: (Strings.connectionLive, .ok)
        case .connecting: (Strings.connectionConnecting, .info)
        case .retrying: (Strings.connectionReconnecting, .warn)
        case .polling: (Strings.connectionPollingShort, .warn)
        case .idle: (Strings.connectionIdle, .neutral)
        }
    }
}

struct ConnectionBanner: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        VStack(spacing: 6) {
            if app.live.unauthorized {
                Banner(text: Strings.signInRejected, tone: .danger)
                    .overlay(alignment: .trailing) {
                        SettingsLink { Text(Strings.openSettings) }.padding(.trailing, 10)
                    }
            } else if app.serverDown {
                EmptyView()
            } else if app.live.connection == .retrying {
                Banner(text: Strings.connectionRetrying)
            } else if app.live.connection == .polling {
                Banner(text: Strings.connectionPolling(seconds: app.live.pollIntervalSeconds))
            }
        }
        .padding(.horizontal, 16)
        .padding(
            .top,
            app.live.unauthorized || (!app.serverDown && (app.live.connection == .retrying || app.live.connection == .polling))
                ? 10 : 0)
    }
}

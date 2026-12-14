import AppKit
import SilicaKit
import SwiftUI

struct GeneralPasteboard: PasteboardAccess {
    static let concealed = NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType")
    static let transient = NSPasteboard.PasteboardType("org.nspasteboard.TransientType")

    var changeCount: Int { NSPasteboard.general.changeCount }

    func writeConcealed(_ text: String) -> Int {
        let board = NSPasteboard.general
        board.clearContents()
        board.setString(text, forType: .string)
        board.setData(Data(), forType: Self.concealed)
        board.setData(Data(), forType: Self.transient)
        return board.changeCount
    }

    func clear() { NSPasteboard.general.clearContents() }
}

struct SystemClipboard: Clipboard {
    @MainActor private static let secrets = SecretPasteboard(pasteboard: GeneralPasteboard())

    @MainActor func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    @MainActor func copySecret(_ text: String) { Self.secrets.copy(text) }
}

extension ServerState {
    var headline: String {
        switch self {
        case .stopped: Loc.tr("Server stopped")
        case .starting: Loc.tr("Server starting…")
        case .running(let pid): Loc.format("Server running (pid %1$@)", String(pid))
        case .attached: Loc.tr("Attached to a running server")
        case .stopping: Loc.tr("Server stopping…")
        case .failed(let message): Loc.format("Server failed: %1$@", message)
        }
    }

    var tone: Tone {
        switch self {
        case .running, .attached: .ok
        case .starting, .stopping: .info
        case .stopped: .neutral
        case .failed: .danger
        }
    }
}

struct ServerView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let server = app.server
        @Bindable var log = server.log
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Circle().fill(server.state.tone.color).frame(width: 10, height: 10)
                Text(server.state.headline).font(.headline).lineLimit(2)
                Spacer()
                if server.state.isBusy { ProgressView().controlSize(.small) }
                ServerButtons()
            }
            .padding(14)
            if !app.managesLocalServer {
                Banner(
                    text: Loc.tr("The admin socket path in Settings is not valid, so the app cannot start a server."),
                    tone: .info
                )
                .padding(.horizontal, 14).padding(.bottom, 8)
            }
            if case .attached = server.state {
                Banner(
                    text: Loc.tr("This server was started elsewhere. The app only watches it and never stops it."),
                    tone: .info
                )
                .padding(.horizontal, 14).padding(.bottom, 8)
            }
            if case .failed(let message) = server.state, let detail = server.failureDetail {
                Banner(text: LocalizedReason(summary: message, detail: detail).text, tone: .danger)
                    .padding(.horizontal, 14).padding(.bottom, 8)
            }
            Divider()
            HStack {
                Picker("Level", selection: $log.minimumLevel) {
                    ForEach(ServeSettings.LogLevel.allCases) { Text($0.rawValue.capitalized).tag($0) }
                }
                .frame(maxWidth: 180)
                TextField("Filter", text: $log.searchText).frame(maxWidth: 240)
                Spacer()
                Text(Loc.format("Lines: %1$lld of %2$lld", log.visible.count, log.lines.count)).font(.caption)
                    .foregroundStyle(.secondary)
                Button("Copy") { SystemClipboard().copy(log.plainText) }.disabled(log.lines.isEmpty)
                Button("Clear") { log.clear() }.disabled(log.lines.isEmpty)
            }
            .padding(10)
            LogList(log: server.log)
        }
    }
}

struct ServerButtons: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let server = app.server
        HStack {
            Button("Start") { Task { await app.startServer() } }
                .disabled(!server.state.canStart || !app.managesLocalServer)
            Button("Stop") { app.requestServerAction(.stop) }
                .disabled(!server.state.ownsProcess)
            Button("Restart") { app.requestServerAction(.restart) }
                .disabled(!server.state.ownsProcess)
        }
    }
}

private struct LogList: View {
    let log: ServerLog

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(log.visible) { line in
                        Text(line.display)
                            .font(.caption.monospaced())
                            .foregroundStyle(color(line))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .id(line.id)
                    }
                }
                .padding(10)
            }
            .background(.background.secondary)
            .onChange(of: log.visible.last?.id) { _, id in
                if let id { proxy.scrollTo(id, anchor: .bottom) }
            }
        }
    }

    private func color(_ line: LogLine) -> Color {
        switch line.level {
        case .error: .red
        case .warn: .orange
        case .debug: .secondary
        case .info: .primary
        }
    }
}

/// Says what stops the server from starting and offers the fix: the interpreter picker or the port setting.
struct ServerProblemBanner: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        if let problem = app.server.problem {
            VStack(alignment: .leading, spacing: 8) {
                Banner(text: LocalizedReason(summary: problem.message, detail: problem.detail).text, tone: .danger)
                HStack {
                    switch problem {
                    case .engine:
                        Button(Loc.tr("Choose Python…")) { chooseInterpreter() }
                        Button(Loc.tr("Open the Python setting")) { openServerSettings() }
                    case .portInUse:
                        Button(Loc.tr("Open the port setting")) { openServerSettings() }
                    case .folderDenied:
                        Button(Loc.tr("Open Privacy settings")) { openPrivacySettings() }
                        Button(Loc.tr("Open the model folders setting")) { openServerSettings() }
                        Button(Strings.retry) { Task { await app.startServer() } }
                    case .folderMissing:
                        Button(Loc.tr("Open the model folders setting")) { openServerSettings() }
                        Button(Strings.retry) { Task { await app.startServer() } }
                    }
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 10)
        }
    }

    private func openServerSettings() {
        app.settingsTab = .server
        openSettings()
    }

    private func openPrivacySettings() {
        let pane = "x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders"
        if let url = URL(string: pane) { NSWorkspace.shared.open(url) }
    }

    private func chooseInterpreter() {
        guard let path = FolderPicker.chooseFile() else { return }
        guard app.chooseEnginePython(path) else {
            openServerSettings()
            return
        }
        Task { await app.startServer() }
    }
}

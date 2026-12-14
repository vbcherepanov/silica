import SilicaKit
import SwiftUI

/// What a screen shows when the server cannot be reached: the standard state, a way forward, and the raw error one
/// click away.
struct ServerDownView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings
    @State private var detailsOpen = false

    var body: some View {
        ScrollView {
            VStack(spacing: 12) {
                StateMessage(
                    kind: .error, title: Loc.tr("The server is not running"),
                    detail: Loc.tr("Start the server to use this screen."), actions: actions,
                    progressTitle: app.server.state == .starting ? Loc.tr("Starting…") : nil)
                if let error = app.live.loadError {
                    details(error)
                }
            }
            .frame(maxWidth: .infinity)
        }
    }

    /// Centred with the rest of the block (a disclosure group would pin its label to the left edge).
    private func details(_ error: String) -> some View {
        VStack(spacing: 6) {
            Button {
                detailsOpen.toggle()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: detailsOpen ? "chevron.down" : "chevron.right").imageScale(.small)
                    Text(Loc.tr("Details"))
                }
            }
            .buttonStyle(.plain).foregroundStyle(.secondary)
            .accessibilityValue(detailsOpen ? Loc.tr("Expanded") : Loc.tr("Collapsed"))
            if detailsOpen {
                Text(error).font(.caption.monospaced()).foregroundStyle(.secondary)
                    .textSelection(.enabled).multilineTextAlignment(.center)
            }
        }
        .font(.caption).frame(maxWidth: 420)
    }

    private var actions: [(title: String, run: () -> Void)] {
        var result: [(title: String, run: () -> Void)] = []
        if app.managesLocalServer, app.server.state.canStart {
            result.append((Loc.tr("Start server"), { Task { await app.startServer() } }))
        } else {
            result.append(
                (
                    Loc.tr("Open Server settings"),
                    {
                        app.settingsTab = .server
                        openSettings()
                    }
                ))
        }
        result.append((Strings.retry, { Task { await app.connect() } }))
        return result
    }
}

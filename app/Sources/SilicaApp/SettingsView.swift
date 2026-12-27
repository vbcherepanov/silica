import SilicaKit
import SwiftUI

struct SettingsTabs: View {
    @Bindable var app: AppModel

    var body: some View {
        TabView(selection: $app.settingsTab) {
            GeneralSettingsView(app: app).tabItem { Label("General", systemImage: "gearshape") }
                .tag(SettingsTab.general)
            SettingsView(model: app.settings).tabItem { Label("Connection", systemImage: "network") }
                .tag(SettingsTab.connection)
            ServerSettingsView(model: app.serverSettings, hubToken: app.hubToken).tabItem {
                Label("Server", systemImage: "server.rack")
            }
            .tag(SettingsTab.server)
            AboutView(app: app).tabItem { Label("About", systemImage: "info.circle") }
                .tag(SettingsTab.about)
        }
        .frame(width: 640, height: 700)
        .environment(\.locale, Loc.locale)
    }
}

struct GeneralSettingsView: View {
    @Bindable var app: AppModel
    @AppStorage(MenuBarDefaults.showRateKey) private var showRate = false

    var body: some View {
        Form {
            Section("Menu bar") {
                Toggle("Show tokens per second next to the icon", isOn: $showRate)
                Text("The icon always shows the server state; the number appears only while the server generates.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Language") {
                Picker("Language", selection: $app.language) {
                    ForEach(LanguageChoice.allCases) { Text($0.title).tag($0) }
                }
                Text("Menus and system dialogs follow the choice after the app is restarted.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
    }
}

struct SettingsView: View {
    @Bindable var model: SettingsViewModel

    var body: some View {
        Form {
            Section("Admin connection") {
                TextField(
                    "Admin socket path", text: $model.draft.socketPath,
                    prompt: Text(ConnectionSettings.defaultSocketPath)
                )
                .font(.body.monospaced())
                Text(
                    "The app manages the gateway through a local Unix socket only. There is no remote admin access and no admin key."
                )
                .font(.caption).foregroundStyle(.secondary)
            }
            Section("Managing another Mac") {
                Text(
                    "Forward the other Mac's admin socket over SSH, then point the path above at the local copy. The app does not run ssh itself."
                )
                .font(.caption).foregroundStyle(.secondary)
                Text("ssh -L /local/path.sock:/remote/admin.sock host")
                    .font(.caption.monospaced()).textSelection(.enabled)
            }

            if let message = model.validationError {
                Text(message).foregroundStyle(.red)
            }
            if let result = model.testResult {
                switch result {
                case .success(let text): Label(text, systemImage: "checkmark.circle").foregroundStyle(.green)
                case .failure(let text): Label(text, systemImage: "xmark.octagon").foregroundStyle(.red)
                }
            }
            HStack {
                Button("Test connection") { Task { await model.testConnection() } }
                    .disabled(model.testing)
                if model.testing { ProgressView().controlSize(.small) }
                Spacer()
                Button("Save") { Task { await model.save() } }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .formStyle(.grouped)
        .padding(.vertical, 8)
    }
}

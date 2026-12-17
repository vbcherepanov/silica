import SilicaKit
import SwiftUI

/// Holds the child server until it is gone: quitting waits for SIGTERM/SIGKILL handling before the process exits.
@MainActor
final class QuitCoordinator: NSObject, NSApplicationDelegate {
    /// Set in `SilicaApp.init`, so it is in place even if no window was ever opened.
    static var model: AppModel?

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let model = Self.model else { return .terminateNow }
        // An open sheet must not swallow the quit: close it first, then run the normal flow.
        model.closeSheets()
        for window in sender.windows {
            for sheet in window.sheets { window.endSheet(sheet) }
        }
        Task {
            guard await Self.confirmQuit(model) else {
                sender.reply(toApplicationShouldTerminate: false)
                return
            }
            await model.shutdown()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    /// A server the app only watches keeps its models in memory after the app is gone. Asks what to do with them;
    /// false when the user cancels the quit.
    private static func confirmQuit(_ model: AppModel) async -> Bool {
        // After an update the app quits to start again; the server it watched is not its to ask about.
        guard !model.isRelaunching, let prompt = model.quitPrompt else { return true }
        NSApplication.shared.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = Loc.tr("Quit while the server keeps running?")
        alert.informativeText = Loc.format(
            "This server was started elsewhere, so the app cannot stop it. It holds these models in memory: %1$@. They stay loaded after the app quits unless you unload them now.",
            names(prompt.loadedModels))
        alert.addButton(withTitle: Loc.tr("Leave running"))
        alert.addButton(withTitle: Loc.tr("Unload models and quit"))
        alert.addButton(withTitle: Strings.cancel)
        switch alert.runModal() {
        case .alertFirstButtonReturn: return true
        case .alertSecondButtonReturn:
            let failed = await model.unloadModelsForQuit()
            guard !failed.isEmpty else { return true }
            let retry = NSAlert()
            retry.alertStyle = .warning
            retry.messageText = Loc.tr("Some models could not be unloaded")
            retry.informativeText = Loc.format(
                "These models are still loaded: %1$@. Quit anyway and leave them in memory?", names(failed))
            retry.addButton(withTitle: Loc.tr("Quit anyway"))
            retry.addButton(withTitle: Strings.cancel)
            return retry.runModal() == .alertFirstButtonReturn
        default: return false
        }
    }

    private static func names(_ ids: [String]) -> String {
        let shown = 5
        guard ids.count > shown else { return ids.joined(separator: ", ") }
        return Loc.format("%1$@ +%2$lld more", ids.prefix(shown).joined(separator: ", "), ids.count - shown)
    }
}

@main
struct SilicaApp: App {
    @NSApplicationDelegateAdaptor(QuitCoordinator.self) private var quitCoordinator
    @State private var model: AppModel

    init() {
        // `--instance NAME` keeps this run's settings and Keychain item apart from the normal ones (used to test next
        // to a running copy without touching it).
        let instance = Self.instanceArgument()
        let suffix = instance.map { ".\($0)" } ?? ""
        let defaults =
            instance == nil
            ? UserDefaults.standard : (UserDefaults(suiteName: "dev.silica.admin\(suffix)") ?? .standard)
        let model = AppModel(
            settingsStore: UserDefaultsSettingsStore(defaults: defaults),
            secrets: KeychainSecretStore(service: "dev.silica.admin\(suffix)"),
            factory: DefaultAdminClientFactory(),
            dependencies: ServerDependencies(
                serveStore: UserDefaultsServeSettingsStore(defaults: defaults), clipboard: SystemClipboard(),
                recorder: MicrophoneRecorder(), player: WAVPlayer()),
            socketOverride: Self.socketArgument()
                ?? instance.map { ConnectionSettings.defaultSocketPath(instance: $0) },
            language: Loc.restore(), updater: Self.makeUpdater(defaults: defaults))
        if let code = Self.languageArgument() { Loc.override = code }
        if let name = Self.appearanceArgument() {
            NSApplication.shared.appearance = NSAppearance(named: name == "light" ? .aqua : .darkAqua)
        }
        _model = State(initialValue: model)
        QuitCoordinator.model = model
        // From the run loop, never from inside a task: `terminate` waits for `applicationShouldTerminate` to answer, and
        // that answer is a task which cannot start while another one holds the main queue.
        model.quitHandler = {
            RunLoop.main.perform { MainActor.assumeIsolated { NSApplication.shared.terminate(nil) } }
        }
        if let section = Self.sectionArgument() { model.selection = section }
        if let kind = Self.tryKindArgument() { model.tryOut.kind = kind }
        Task { await model.launch() }
    }

    /// `--section NAME` opens the window on that screen (used to capture screenshots).
    private static func sectionArgument() -> AppSection? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--section"), arguments.indices.contains(index + 1) else {
            return nil
        }
        // "chat" is the name this screen had before it became "Try".
        return arguments[index + 1] == "chat" ? .tryOut : AppSection(rawValue: arguments[index + 1])
    }

    /// `--try-kind chat|embedding|rerank|asr|tts` opens that tab of the Try screen (used to capture screenshots).
    private static func tryKindArgument() -> ModelKind? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--try-kind"), arguments.indices.contains(index + 1) else {
            return nil
        }
        return ModelKind(rawValue: arguments[index + 1])
    }

    /// `--appearance light|dark` forces the theme for this run (used for screenshots).
    private static func appearanceArgument() -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--appearance"), arguments.indices.contains(index + 1) else {
            return nil
        }
        return arguments[index + 1]
    }

    /// `--language en|ru` shows this run in that language without changing the saved choice (used for screenshots).
    private static func languageArgument() -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--language"), arguments.indices.contains(index + 1) else {
            return nil
        }
        return arguments[index + 1]
    }

    /// `--update-feed URL` reads the update from another feed, with its image next to it, to try a release before it
    /// is published. The signature rules stay as they are.
    private static func makeUpdater(defaults: UserDefaults) -> Updater? {
        let settings = UpdateSettings(defaults: defaults)
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--update-feed"), arguments.indices.contains(index + 1),
            let feed = URL(string: arguments[index + 1]), feed.scheme == "https" || feed.scheme == "http",
            feed.host() != nil
        else { return Updater(settings: settings) }
        let folder = feed.deletingLastPathComponent().absoluteString
        return Updater(feed: feed, allowedPrefix: folder, settings: settings)
    }

    private static func instanceArgument() -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--instance"), arguments.indices.contains(index + 1) else {
            return nil
        }
        let name = arguments[index + 1]
        return name.range(of: #"^[A-Za-z0-9_-]{1,32}$"#, options: .regularExpression) == nil ? nil : name
    }

    /// `--socket PATH` points this run at another admin socket (used for development and the launch check).
    private static func socketArgument() -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: "--socket"), arguments.indices.contains(index + 1) else {
            return nil
        }
        return arguments[index + 1]
    }

    var body: some Scene {
        Window("silica", id: "main") {
            RootView()
                .environment(model)
                .environment(\.locale, Loc.locale)
                .id(model.languageRevision)
                .frame(minWidth: 860, minHeight: 560)
        }
        .defaultSize(width: 1100, height: 760)
        .commands { AppCommands(model: model) }

        MenuBarExtra {
            MenuBarContent().environment(model).environment(\.locale, Loc.locale)
        } label: {
            MenuBarLabel(panel: model.menuPanel)
        }
        .menuBarExtraStyle(.window)

        Settings {
            SettingsTabs(app: model)
                .environment(model)
                .environment(\.locale, Loc.locale)
                .id(model.languageRevision)
        }
    }
}

struct AppCommands: Commands {
    let model: AppModel
    @Environment(\.openSettings) private var openSettings

    var body: some Commands {
        CommandMenu("Server") {
            Button("Start server") { Task { await model.startServer() } }
                .disabled(!model.server.state.canStart || !model.managesLocalServer)
            Button("Stop server") { model.requestServerAction(.stop) }
                .disabled(!model.server.state.ownsProcess)
            Button("Restart server") { model.requestServerAction(.restart) }
                .disabled(!model.server.state.ownsProcess)
        }
        CommandGroup(after: .appInfo) {
            Button("Check for Updates…") {
                showAbout()
                Task { await model.updater?.check() }
            }
            .disabled(model.updater == nil || model.updater?.isBusy == true)
        }
        CommandGroup(after: .help) {
            Button("Support Silica…") { showAbout() }
        }
        CommandGroup(after: .sidebar) {
            ForEach(Array(AppSection.allCases.enumerated()), id: \.element) { index, section in
                Button(section.title) { model.selection = section }
                    .keyboardShortcut(KeyEquivalent(Character("\(index + 1)")), modifiers: .command)
            }
            Divider()
            Button("Reconnect") { Task { await model.connect() } }
                .keyboardShortcut("r", modifiers: .command)
            Button(Strings.modelsRescan) {
                model.selection = .models
                Task { await model.models.rescanFolder() }
            }
            .keyboardShortcut("r", modifiers: [.command, .shift])
        }
    }

    private func showAbout() {
        model.settingsTab = .about
        openSettings()
        NSApplication.shared.activate()
    }
}

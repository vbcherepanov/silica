import AppKit
import SilicaKit
import SwiftUI

/// The About tab of the Settings window: the version, updates, ways to support the project, and links.
struct AboutView: View {
    @Bindable var app: AppModel

    private var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""
    }

    var body: some View {
        Form {
            Section {
                HStack(spacing: 16) {
                    Image(nsImage: NSApplication.shared.applicationIconImage)
                        .resizable().frame(width: 64, height: 64).accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(verbatim: "Silica").font(.title2.bold())
                        if !version.isEmpty {
                            Text(Loc.format("Version %@", version)).foregroundStyle(.secondary).textSelection(.enabled)
                        }
                    }
                }
                .padding(.vertical, 6)
            }
            if let updater = app.updater { UpdateSection(app: app, updater: updater) }
            Section("Support the project") {
                VStack(alignment: .leading, spacing: 12) {
                    Text(
                        "Silica is free and open source, with no ads and no subscription. If it is useful to you, support its development with any amount."
                    )
                    .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 10) {
                        Link(destination: AppLink.payPal) { Label("Support with PayPal", systemImage: "heart.fill") }
                            .buttonStyle(.borderedProminent).controlSize(.large).help("Open PayPal in the browser")
                        Link(destination: AppLink.sponsors) { Text("GitHub Sponsors") }
                            .buttonStyle(.bordered).controlSize(.large).help("Open GitHub Sponsors in the browser")
                    }
                }
                .padding(.vertical, 4)
            }
            Section("Links") {
                Link("Website", destination: AppLink.site).help("Open runsilica.com")
                Link("Documentation", destination: AppLink.docs).help("Open the documentation in the browser")
                Link("Source code", destination: AppLink.source).help("Open the repository on GitHub")
            }
        }
        .formStyle(.grouped)
        .confirmationDialog(
            Text(app.updatePrompt.map(Self.question) ?? ""),
            isPresented: Binding(get: { app.updatePrompt != nil }, set: { if !$0 { app.cancelUpdatePrompt() } }),
            presenting: app.updatePrompt
        ) { _ in
            Button("Install the update", role: .destructive) { Task { await app.confirmUpdate() } }
            Button(Strings.cancel, role: .cancel) { app.cancelUpdatePrompt() }
        }
    }

    private static func question(_ prompt: UpdatePrompt) -> String {
        Loc.format(
            "Requests are running: %lld. Installing the update stops the server and cancels them. Install anyway?",
            prompt.runningRequests)
    }
}

private struct UpdateSection: View {
    @Bindable var app: AppModel
    let updater: Updater

    var body: some View {
        Section("Updates") {
            LabeledContent {
                button
            } label: {
                HStack(spacing: 8) {
                    if updater.state == .checking { ProgressView().controlSize(.small) }
                    Text(updater.status)
                }
            }
            if updater.isDownloading {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 10) {
                        if let progress = updater.progress {
                            ProgressView(value: progress)
                        } else {
                            ProgressView().progressViewStyle(.linear)
                        }
                        Button("Cancel") { updater.cancelDownload() }.help("Stop the download")
                    }
                    if let text = updater.progressText {
                        Text(text).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                    }
                }
            } else if updater.isBusy {
                ProgressView().progressViewStyle(.linear)
            }
            if let release = updater.pending {
                let notes = release.notes(in: [Loc.language] + Locale.preferredLanguages)
                if !notes.isEmpty {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("What's new").font(.callout.weight(.semibold))
                        ForEach(notes, id: \.self) {
                            Text(verbatim: "• " + $0).font(.callout).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }
            if let problem = updater.problem {
                Text(problem).font(.callout).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            Toggle(
                isOn: Binding(get: { updater.checksAutomatically }, set: { updater.setChecksAutomatically($0) })
            ) {
                Text("Check for updates automatically")
                Text(
                    "Silica asks runsilica.com for the number of the latest version and tells it nothing about you. Nothing is installed without your click."
                )
            }
        }
    }

    @ViewBuilder private var button: some View {
        if updater.pending != nil {
            Button(updater.needsOnlyRestart ? "Restart" : "Update") { app.requestUpdate() }
                .buttonStyle(.borderedProminent).disabled(updater.isBusy)
                .help("Download, install and restart Silica")
        } else {
            Button("Check for updates") { Task { await updater.check() } }
                .disabled(updater.state == .checking).help("Ask runsilica.com whether there is a newer version")
        }
    }
}

import AppKit
import SilicaKit
import SwiftUI
import UniformTypeIdentifiers

struct NetworkView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let model = app.network
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                AccessPanel(model: model, serverSettings: app.serverSettings)
                TLSPanel(model: model)
                ClientSetupPanel(model: model)
            }
            .padding(16)
        }
        .task { await model.reload() }
        .onChange(of: app.live.overview?.version) { _, _ in Task { await model.reload() } }
    }
}

private struct AccessPanel: View {
    @Bindable var model: NetworkViewModel
    let serverSettings: ServerSettingsViewModel
    @Environment(AppModel.self) private var app

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                Text("Who can reach this server").font(.headline)
                Picker(
                    "Access",
                    selection: Binding(
                        get: { model.isNetworkMode },
                        set: { network in
                            if network {
                                model.setNetwork(host: NetworkHosts.allInterfaces)
                            } else {
                                model.setThisMacOnly()
                            }
                        })
                ) {
                    Text("This Mac only").tag(false)
                    Text("Available on the network").tag(true)
                }
                .pickerStyle(.radioGroup)
                if model.isNetworkMode {
                    Picker(
                        "Listen on",
                        selection: Binding(get: { model.host }, set: { model.setNetwork(host: $0) })
                    ) {
                        ForEach(model.hostChoices) { Text($0.title).tag($0.address) }
                        if !model.hostChoices.contains(where: { $0.address == model.host }) {
                            Text(model.host).tag(model.host)
                        }
                    }
                    Text("Clients must use HTTPS and a token. The gateway refuses to start without both.")
                        .font(.caption).foregroundStyle(.secondary)
                    ForEach(model.requirements) { requirement in
                        Label(
                            requirement.title,
                            systemImage: requirement.satisfied ? "checkmark.circle.fill" : "xmark.circle"
                        )
                        .foregroundStyle(requirement.satisfied ? .green : .red)
                    }
                    if !model.canEnableNetwork {
                        Button("Open Tokens") { app.selection = .tokens }
                    }
                } else {
                    Text("Only programs on this Mac can use the model API (plain HTTP on 127.0.0.1).")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let error = serverSettings.error { Text(error).foregroundStyle(.red) }
                if let message = serverSettings.message { Text(message).foregroundStyle(.secondary) }
                HStack {
                    Button("Save") { serverSettings.save() }
                        .disabled(model.isNetworkMode && !model.canEnableNetwork)
                    if app.server.state.ownsProcess {
                        Button("Save and restart server") {
                            serverSettings.save()
                            if serverSettings.error == nil {
                                serverSettings.clearMessage()
                                Task { await app.restartServer() }
                            }
                        }
                        .disabled(model.isNetworkMode && !model.canEnableNetwork)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct TLSPanel: View {
    @Bindable var model: NetworkViewModel

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                Text("Encryption (TLS)").font(.headline)
                if let tls = model.status?.tls, tls.mode != .none {
                    FactRow(title: Loc.tr("Certificate source"), value: modeName(tls.mode))
                    if let version = tls.minVersion { FactRow(title: Loc.tr("Minimum TLS version"), value: version) }
                    if let ca = tls.ca {
                        FactRow(title: Loc.tr("CA fingerprint (SHA-256)"), value: ca.fingerprintSHA256)
                        FactRow(title: Loc.tr("CA valid until"), value: Fmt.dateTime(ca.notAfter))
                    }
                    if let cert = tls.certificate {
                        FactRow(title: Loc.tr("Server certificate valid until"), value: Fmt.dateTime(cert.notAfter))
                        FactRow(
                            title: Loc.tr("Names and addresses"),
                            value: (cert.dnsNames + cert.ipAddresses).joined(separator: ", "))
                    }
                } else if model.readiness.localCAReady {
                    Label("The local CA is ready.", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                    ForEach(model.facts) { fact in
                        if let title = fact.title { FactRow(title: title, value: fact.displayValue) }
                    }
                } else {
                    Label("No local CA yet.", systemImage: "xmark.circle").foregroundStyle(.secondary)
                }
                TextField(
                    "Extra names or IP addresses for the certificate", text: $model.extraNames,
                    prompt: Text("mac.local, 192.168.1.20")
                )
                .help("Extra names or IP addresses for the certificate")
                HStack {
                    Button(
                        model.readiness.localCAReady
                            ? Loc.tr("Renew the server certificate") : Loc.tr("Set up the local CA")
                    ) {
                        Task { await model.initializeCA() }
                    }
                    .disabled(model.working)
                    if model.working { ProgressView().controlSize(.small) }
                }
                if let error = model.error { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                Text("The app never changes trust settings on this or any other Mac.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func modeName(_ mode: TLSMode) -> String {
        switch mode {
        case .none: Loc.tr("None")
        case .operator: Loc.tr("Your own certificate files")
        case .localCA: Loc.tr("Local CA")
        case .unknown: Loc.tr("Unknown")
        }
    }
}

private struct ClientSetupPanel: View {
    @Bindable var model: NetworkViewModel
    @Environment(AppModel.self) private var app
    @State private var exportError: String?
    @State private var selectedURL: String?

    var body: some View {
        let urls = model.baseURLs
        let current = selectedURL.flatMap { urls.contains($0) ? $0 : nil } ?? urls.first
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                Text("Set up a client").font(.headline)
                if !model.isNetworkMode {
                    Text("Other machines can connect after you choose Available on the network.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if urls.count > 1 {
                    Picker("Base URL", selection: Binding(get: { current ?? "" }, set: { selectedURL = $0 })) {
                        ForEach(urls, id: \.self) { Text($0).tag($0) }
                    }
                } else if let only = urls.first {
                    FactRow(title: Loc.tr("Base URL"), value: only)
                }
                if let current {
                    HStack {
                        Button("Copy base URL") { SystemClipboard().copy(current + "/v1") }
                        if current.hasPrefix("https://") {
                            Button("Export CA certificate…") { Task { await exportCA() } }
                                .disabled(!model.readiness.localCAReady)
                        }
                    }
                    if let exportError { Banner(text: exportError, tone: .danger) }
                    ForEach(model.snippets(for: current)) { snippet in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(snippet.title).font(.subheadline.weight(.medium))
                                Spacer()
                                Button("Copy") { SystemClipboard().copy(snippet.text) }
                            }
                            Text(snippet.text)
                                .font(.caption.monospaced()).textSelection(.enabled)
                                .padding(8).frame(maxWidth: .infinity, alignment: .leading)
                                .background(.quaternary, in: RoundedRectangle(cornerRadius: 6))
                        }
                    }
                    Text(
                        "Copy the token from the Tokens screen when you create it; snippets only hold a placeholder. To trust the CA on a Mac client, run the command above there: it changes only that user's login keychain."
                    )
                    .font(.caption).foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func exportCA() async {
        exportError = nil
        do {
            let pem = try await model.caPEM()
            let panel = NSSavePanel()
            panel.nameFieldStringValue = "silica-ca.crt"
            panel.allowedContentTypes = [UTType(filenameExtension: "crt") ?? .data]
            guard panel.runModal() == .OK, let url = panel.url else { return }
            try pem.write(to: url, atomically: true, encoding: .utf8)
        } catch {
            exportError = SystemFailure.describe(error).text
        }
    }
}

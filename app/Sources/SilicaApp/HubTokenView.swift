import SilicaKit
import SwiftUI

/// The Hugging Face token of the server: its state, a secure field to set it, a button to remove it. The app keeps
/// nothing: the value goes to the server and the field is emptied.
struct HubTokenSection: View {
    @Bindable var model: HubTokenViewModel
    @State private var entry = ""

    var body: some View {
        Section(Loc.tr("Hugging Face token")) {
            Text(
                Loc.tr(
                    "A token lets the server download gated models and avoids the hub's request limits. The server keeps it in its own state folder on this Mac and sends it only to Hugging Face. This app never stores or shows it."
                )
            )
            .font(.caption).foregroundStyle(.secondary)
            switch model.phase {
            case .unknown, .loading:
                HStack {
                    ProgressView().controlSize(.small); Text(Loc.tr("Reading the token state…"))
                }
            case .unsupported:
                Text(HubError.unsupported.errorDescription ?? "").foregroundStyle(.secondary)
            case .unreachable:
                Label(
                    Loc.tr("Start the server to manage the token."), systemImage: "server.rack"
                )
                .foregroundStyle(.secondary)
                Button(Strings.retry) { Task { await model.refresh() } }
            case .failed(let reason):
                Text(reason).foregroundStyle(.red)
                Button(Strings.retry) { Task { await model.refresh() } }
            case .ready:
                LabeledContent(Loc.tr("Status")) { Text(statusText).foregroundStyle(statusTone.color) }
                    .accessibilityElement(children: .combine)
                SecureField(Loc.tr("Token"), text: $entry, prompt: Text(Loc.tr("Paste a token (hf_…)")))
                    .textContentType(.password)
                    .disableAutocorrection(true)
                    .onSubmit(save)
                    .accessibilityLabel(Loc.tr("Hugging Face token"))
                HStack {
                    Button(Loc.tr("Save token"), action: save)
                        .disabled(entry.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.saving)
                    if model.status?.source == .file {
                        Button(Loc.tr("Remove token"), role: .destructive) { Task { await model.remove() } }
                            .disabled(model.saving)
                    }
                    if model.saving { ProgressView().controlSize(.small) }
                }
                if model.status?.source == .env {
                    Text(
                        Loc.tr(
                            "The server got a token from the SILICA_HUB_TOKEN variable. A token saved here takes priority over it."
                        )
                    )
                    .font(.caption).foregroundStyle(.secondary)
                }
                if let error = model.error { Text(error).foregroundStyle(.red).font(.callout) }
            }
        }
        .task { if model.phase == .unknown { await model.refresh() } }
        .onChange(of: model.phase) { _, phase in
            if phase == .unknown { Task { await model.refresh() } }
        }
        .onDisappear { entry = "" }
    }

    private var statusText: String {
        guard let status = model.status, status.configured else { return Loc.tr("Not set") }
        switch status.source {
        case .env: return Loc.tr("Set by the server's environment")
        case .file, .none, .unknown: return Loc.tr("Set on the server")
        }
    }

    private var statusTone: Tone { model.status?.configured == true ? .ok : .neutral }

    private func save() {
        let secret = Secret(entry)
        Task {
            if await model.save(secret) { entry = "" }
        }
    }
}

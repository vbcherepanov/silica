import SilicaKit
import SwiftUI

struct ServerSettingsView: View {
    @Bindable var model: ServerSettingsViewModel
    let hubToken: HubTokenViewModel

    var body: some View {
        Form {
            Section("Program") {
                PathField(
                    title: "silica binary", text: $model.draft.binaryPath, prompt: "Bundled copy, then PATH",
                    pickFile: true)
                RuntimeRow(model: model)
                PathField(
                    title: "Python for the engine", text: $model.draft.enginePython, prompt: "Default", pickFile: true)
                Text(
                    model.hasBuiltInRuntime
                        ? Loc.tr(
                            "Left empty, the app uses the Python built into it. Choose your own only to generate images or to add packages; it must have the silica engine installed."
                        )
                        : Loc.tr(
                            "Needed to load models: the Python that has the silica engine installed. Left empty, the app uses the SILICA_ENGINE_PYTHON variable if it was started with one."
                        )
                )
                .font(.caption).foregroundStyle(.secondary)
                Toggle("Start the server when the app opens", isOn: $model.draft.startServerOnLaunch)
                Text("Off by default. The app never starts at login and never downloads a binary.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Model folders") {
                ForEach(model.draft.modelDirs, id: \.self) { path in
                    HStack {
                        Text(path).font(.body.monospaced()).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button {
                            model.removeModelDirectory(path)
                        } label: {
                            Image(systemName: "minus.circle")
                        }
                        .buttonStyle(.borderless).accessibilityLabel(Loc.format("Remove %1$@", path))
                    }
                }
                Button("Add folder…") { if let path = FolderPicker.choose() { model.addModelDirectory(path) } }
            }
            HubTokenSection(model: hubToken)
            Section("Network") {
                LabeledContent("Listening on") {
                    Text(model.draft.isLoopbackHost ? Loc.tr("This Mac only") : Loc.tr("The network"))
                }
                TextField("Port", value: $model.draft.port, format: .number.grouping(.never))
                Text("Choose This Mac only or Available on the network on the Network screen.")
                    .font(.caption).foregroundStyle(.secondary)
                PathField(
                    title: "Own certificate (optional)", text: $model.draft.tlsCertFile, prompt: "cert.pem",
                    pickFile: true)
                PathField(
                    title: "Own private key (optional)", text: $model.draft.tlsKeyFile, prompt: "key.pem",
                    pickFile: true)
                Text("Leave both empty to use the local CA made on the Network screen.")
                    .font(.caption).foregroundStyle(.secondary)
                CIDRField(title: "Allowed client networks", values: $model.draft.allowCIDRs)
                TextField("Allowed host names", text: $model.allowedHostsText, prompt: Text("host.docker.internal"))
                Text(
                    "Extra names the server answers to, for example host.docker.internal for containers. Requests under these names always need an API token."
                )
                .font(.caption).foregroundStyle(.secondary)
            }
            Section("Memory and load") {
                NumberRow(
                    title: "Memory utilization", value: $model.draft.memoryUtilization, unit: "of RAM (0.1 to 0.95)")
                OptionalNumberRow(
                    title: "Memory limit", value: $model.draft.memoryLimitGiB, unit: "GiB, overrides utilization")
                OptionalNumberRow(
                    title: "Swap growth limit", value: $model.draft.swapLimitGiB,
                    unit: "GiB, 0 turns the check off")
                Stepper(
                    Loc.format("Parallel sequences: %1$lld", model.draft.maxNumSeqs), value: $model.draft.maxNumSeqs,
                    in: 1...1024)
                OptionalNumberRow(title: "KV budget", value: $model.draft.kvBudgetGiB, unit: "GiB per model")
                TextField(
                    "Context length", value: $model.draft.maxModelLen, format: .number.grouping(.never),
                    prompt: Text("model default"))
                Stepper(
                    Loc.format("Queue length: %1$lld", model.draft.maxQueue), value: $model.draft.maxQueue,
                    in: 1...100_000, step: 16)
                Stepper(
                    Loc.format("Unload after idle: %1$lld min (0 = never)", model.draft.idleTTLMinutes),
                    value: $model.draft.idleTTLMinutes, in: 0...10_080)
                Toggle("Refuse loads that do not fit available memory", isOn: $model.draft.requireAvailableMemory)
                PathField(title: "Cache folder", text: $model.draft.cacheDir, prompt: "Default", pickFile: false)
                Picker("Log level", selection: $model.draft.logLevel) {
                    ForEach(ServeSettings.LogLevel.allCases) { Text($0.rawValue.capitalized).tag($0) }
                }
            }
            if let error = model.error { Text(error).foregroundStyle(.red) }
            if let message = model.message { Text(message).foregroundStyle(.secondary) }
            HStack {
                Spacer()
                Button("Save") { model.save() }.keyboardShortcut(.defaultAction)
            }
        }
        .formStyle(.grouped)
    }
}

/// Says which Python the server will use and, when it is not the built-in one, offers the way back.
private struct RuntimeRow: View {
    let model: ServerSettingsViewModel

    var body: some View {
        let summary = model.runtimeSummary
        LabeledContent(Loc.tr("Python in use")) {
            VStack(alignment: .trailing, spacing: 2) {
                Text(summary.title)
                if let detail = summary.detail {
                    Text(detail).font(.caption.monospaced()).foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                }
            }
        }
        .accessibilityElement(children: .combine)
        if summary.canSwitchToBuiltIn {
            Button(Loc.tr("Use the built-in Python")) { model.useBuiltInRuntime() }
        }
    }
}

private struct PathField: View {
    let title: LocalizedStringKey
    @Binding var text: String
    let prompt: LocalizedStringKey
    let pickFile: Bool

    var body: some View {
        HStack {
            TextField(title, text: $text, prompt: Text(prompt)).font(.body.monospaced())
            Button("Choose…") {
                if let path = pickFile ? FolderPicker.chooseFile() : FolderPicker.choose() { text = path }
            }
        }
    }
}

private struct CIDRField: View {
    let title: LocalizedStringKey
    @Binding var values: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            TextField(
                title,
                text: Binding(
                    get: { values.joined(separator: ", ") },
                    set: {
                        values = $0.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter {
                            !$0.isEmpty
                        }
                    }),
                prompt: Text("10.0.0.0/8, 192.168.1.0/24"))
            if let bad = values.first(where: { !ServeArguments.isCIDR($0) }) {
                Text(Loc.format("%1$@ is not a CIDR block like 10.0.0.0/8.", bad)).font(.caption).foregroundStyle(.red)
            }
        }
    }
}

private struct NumberRow: View {
    let title: LocalizedStringKey
    @Binding var value: Double
    let unit: LocalizedStringKey

    var body: some View {
        HStack {
            TextField(title, value: $value, format: .number)
            Text(unit).font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct OptionalNumberRow: View {
    let title: LocalizedStringKey
    @Binding var value: Double?
    let unit: LocalizedStringKey

    var body: some View {
        HStack {
            TextField(title, value: $value, format: .number, prompt: Text("automatic"))
            Text(unit).font(.caption).foregroundStyle(.secondary)
        }
    }
}

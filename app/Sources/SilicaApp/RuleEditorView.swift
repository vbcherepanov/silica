import SilicaKit
import SwiftUI

struct RuleEditorSheet: View {
    @Bindable var routing: RoutingViewModel
    @Environment(\.dismiss) private var dismiss

    private var draft: Binding<RuleDraft> {
        Binding(
            get: { routing.editor?.draft ?? RuleDraft() },
            set: {
                routing.editor?.draft = $0
                routing.revalidate()
            })
    }

    private var errors: [String: String] { routing.editor?.fieldErrors ?? [:] }

    var body: some View {
        let isNew = draft.wrappedValue.editingID == nil
        VStack(spacing: 0) {
            Text(isNew ? Loc.tr("New rule") : Loc.tr("Edit rule")).font(.title3.bold()).padding(16)
            Form {
                Section {
                    TextField("Name", text: draft.name)
                    ErrorLine(errors["name"])
                    Toggle("Enabled", isOn: draft.enabled)
                }
                Section("Summary") {
                    Text(RuleSummary.text(for: draft.wrappedValue.body)).textSelection(.enabled)
                }
                Section("When") {
                    ForEach(RuleConditionKind.allCases.filter { $0.isSet(in: draft.wrappedValue.when) }) { kind in
                        ConditionRow(
                            kind: kind, draft: draft, models: routing.modelChoices, clients: routing.clientChoices,
                            errors: errors)
                    }
                    Menu("Add condition") {
                        ForEach(RuleConditionKind.allCases.filter { !$0.isSet(in: draft.wrappedValue.when) }) { kind in
                            Button(kind.title) { kind.add(to: &draft.when.wrappedValue) }
                        }
                    }
                    .menuStyle(.borderlessButton).fixedSize()
                    Text("A rule with no conditions matches every request.").font(.caption).foregroundStyle(.secondary)
                }
                Section("Use") {
                    let need: RequiredKind = draft.wrappedValue.when.hasImages == true ? .vision : .chatOrVision
                    UseModelsEditor(
                        use: draft.use, models: routing.modelChoices(requiring: need),
                        note: { routing.kindNote(for: $0, requiring: need) })
                    if need == .vision {
                        Text("The rule needs pictures, so only vision models are offered.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    ErrorLine(errors.filter { $0.key == "use" || $0.key.hasPrefix("use[") }.values.sorted().first)
                    Picker("If the model is not loaded", selection: draft.ifNotLoaded) {
                        Text("Load it").tag(IfNotLoaded.load)
                        Text("Prefer a loaded one").tag(IfNotLoaded.preferLoaded)
                        Text("Only loaded models").tag(IfNotLoaded.loadedOnly)
                    }
                }
                if let general = routing.editor?.generalError { Banner(text: general, tone: .danger) }
            }
            .formStyle(.grouped)
            HStack {
                if routing.editor?.saving == true { ProgressView().controlSize(.small) }
                Spacer()
                Button(Strings.cancel, role: .cancel) {
                    routing.cancelEditor()
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)
                Button("Save") { Task { await routing.save() } }
                    .keyboardShortcut(.defaultAction)
                    .disabled(routing.editor?.saving == true)
            }
            .padding(16)
        }
        .frame(width: 620, height: 700)
        .onAppear { routing.revalidate() }
    }
}

struct ErrorLine: View {
    let message: String?

    init(_ message: String?) {
        self.message = message
    }

    var body: some View {
        if let message { Text(message).font(.caption).foregroundStyle(.red) }
    }
}

private struct ConditionRow: View {
    let kind: RuleConditionKind
    @Binding var draft: RuleDraft
    let models: [String]
    let clients: [String]
    let errors: [String: String]

    private var message: String? {
        errors.filter { $0.key == kind.path || $0.key.hasPrefix(kind.path + ".") || $0.key.hasPrefix(kind.path + "[") }
            .values.sorted().first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text(kind.title).font(.subheadline.weight(.medium))
                Spacer()
                Button {
                    kind.remove(from: &draft.when)
                } label: {
                    Image(systemName: "minus.circle")
                }
                .buttonStyle(.borderless).accessibilityLabel(Loc.format("Remove %1$@", kind.title))
            }
            control
            ErrorLine(message)
        }
    }

    @ViewBuilder private var control: some View {
        switch kind {
        case .requestedModel:
            StringList(
                values: $draft.when.requestedModel, suggestions: ["auto"] + models, placeholder: Loc.tr("model id"))
        case .loadedModel:
            StringList(values: $draft.when.loadedModel, suggestions: models, placeholder: Loc.tr("model id"))
        case .client:
            StringList(values: $draft.when.client, suggestions: clients, placeholder: Loc.tr("token label"))
        case .route:
            Picker("Endpoint", selection: Binding(get: { draft.when.route ?? "chat" }, set: { draft.when.route = $0 }))
            {
                Text("Chat completions").tag("chat")
                Text("Completions").tag("completion")
            }
            .pickerStyle(.segmented).labelsHidden()
        case .promptChars: RangeFields(range: $draft.when.promptChars, unit: Loc.tr("characters"))
        case .promptTokens: RangeFields(range: $draft.when.promptTokens, unit: Loc.tr("tokens"))
        case .maxTokens: RangeFields(range: $draft.when.maxTokens, unit: Loc.tr("tokens"))
        case .activeRequests: RangeFields(range: $draft.when.activeRequests, unit: Loc.tr("requests"))
        case .availableMemory:
            RangeFields(range: $draft.when.availableMemoryBytes, unit: Loc.tr("GiB"), scale: 1_073_741_824)
        case .hasTools:
            BoolChoice(
                value: $draft.when.hasTools, yes: Loc.tr("Request has tools"), no: Loc.tr("Request has no tools"))
        case .hasImages:
            BoolChoice(value: $draft.when.hasImages, yes: Loc.tr("Request has images"), no: Loc.tr("No images"))
        case .jsonOutput:
            BoolChoice(
                value: $draft.when.jsonOutput, yes: Loc.tr("JSON output requested"), no: Loc.tr("No JSON output"))
        case .stream: BoolChoice(value: $draft.when.stream, yes: Loc.tr("Streaming"), no: Loc.tr("Not streaming"))
        case .textMatches:
            VStack(alignment: .leading, spacing: 2) {
                TextField(
                    "Regular expression",
                    text: Binding(get: { draft.when.textMatches ?? "" }, set: { draft.when.textMatches = $0 })
                )
                .font(.body.monospaced())
                Text("Checked here with a similar engine; the server uses RE2 and has the final say.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        case .time:
            TimeWindowFields(window: Binding(get: { draft.when.time ?? TimeWindow() }, set: { draft.when.time = $0 }))
        }
    }
}

private struct BoolChoice: View {
    @Binding var value: Bool?
    let yes: String
    let no: String

    var body: some View {
        Picker("", selection: Binding(get: { value ?? true }, set: { value = $0 })) {
            Text(yes).tag(true)
            Text(no).tag(false)
        }
        .pickerStyle(.segmented).labelsHidden()
    }
}

private struct RangeFields: View {
    @Binding var range: NumericRange<Int>?
    let unit: String
    var scale = 1

    var body: some View {
        HStack {
            Text("from")
            field(\.min)
            Text("to")
            field(\.max)
            Text(unit).foregroundStyle(.secondary)
        }
    }

    private func field(_ path: WritableKeyPath<NumericRange<Int>, Int?>) -> some View {
        TextField(
            "",
            value: Binding<Int?>(
                get: { range?[keyPath: path].map { $0 / scale } },
                set: { value in
                    var current = range ?? NumericRange<Int>()
                    current[keyPath: path] = value.map { $0 * scale }
                    range = current
                }), format: .number.grouping(.never), prompt: Text("any")
        )
        .frame(width: 100).multilineTextAlignment(.trailing)
    }
}

private struct StringList: View {
    @Binding var values: [String]?
    let suggestions: [String]
    let placeholder: String

    var body: some View {
        HStack {
            TextField(
                placeholder,
                text: Binding(
                    get: { (values ?? []).joined(separator: ", ") },
                    set: { text in
                        values = text.split(separator: ",", omittingEmptySubsequences: false)
                            .map { $0.trimmingCharacters(in: .whitespaces) }
                    }), prompt: Text("comma separated"))
            if !suggestions.isEmpty {
                Menu("Pick") {
                    ForEach(suggestions, id: \.self) { item in
                        Button(item) {
                            var current = (values ?? []).filter { !$0.isEmpty }
                            if !current.contains(item) { current.append(item) }
                            values = current
                        }
                    }
                }
                .menuStyle(.borderlessButton).fixedSize()
            }
        }
    }
}

private struct UseModelsEditor: View {
    @Binding var use: [String]
    let models: [String]
    let note: (String) -> String?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Models, in order of preference").font(.caption).foregroundStyle(.secondary)
            ForEach(use.indices, id: \.self) { index in
                HStack {
                    Picker(Loc.format("Model %1$lld", index + 1), selection: $use[index]) {
                        if !models.contains(use[index]) {
                            Text(use[index].isEmpty ? Loc.tr("Choose…") : use[index]).tag(use[index])
                        }
                        ForEach(models, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    Button {
                        use.remove(at: index)
                    } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.borderless).accessibilityLabel(Loc.format("Remove model %1$lld", index + 1))
                }
                if let text = note(use[index]) {
                    Label(text, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                }
            }
            Button("Add model") { use.append(models.first(where: { !use.contains($0) }) ?? "") }
        }
    }
}

private struct TimeWindowFields: View {
    @Binding var window: TimeWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 4) {
                ForEach(RuleDraft.weekdays, id: \.self) { day in
                    Toggle(
                        day.capitalized,
                        isOn: Binding(
                            get: { window.weekdays?.contains(day) ?? false },
                            set: { on in
                                var days = Set(window.weekdays ?? [])
                                if on { days.insert(day) } else { days.remove(day) }
                                window.weekdays = days.isEmpty ? nil : RuleDraft.weekdays.filter(days.contains)
                            })
                    )
                    .toggleStyle(.button)
                }
            }
            Text(window.weekdays == nil ? Loc.tr("Every day") : Loc.tr("Only on the selected days")).font(.caption)
                .foregroundStyle(
                    .secondary)
            HStack {
                DatePicker("From", selection: time(\.from), displayedComponents: .hourAndMinute)
                DatePicker("To", selection: time(\.to), displayedComponents: .hourAndMinute)
            }
            Picker(
                "Time zone",
                selection: Binding(
                    get: { window.timezone ?? TimeZone.current.identifier }, set: { window.timezone = $0 })
            ) {
                ForEach(zones, id: \.self) { Text($0).tag($0) }
            }
        }
    }

    private var zones: [String] {
        var all = TimeZone.knownTimeZoneIdentifiers
        if let current = window.timezone, !all.contains(current) { all.append(current) }
        return all
    }

    private func time(_ path: WritableKeyPath<TimeWindow, String?>) -> Binding<Date> {
        Binding(
            get: {
                let parts = (window[keyPath: path] ?? "00:00").split(separator: ":").compactMap { Int($0) }
                let hour = parts.first ?? 0
                let minute = parts.count > 1 ? parts[1] : 0
                return Calendar.current.date(bySettingHour: hour, minute: minute, second: 0, of: Date()) ?? Date()
            },
            set: { date in
                let parts = Calendar.current.dateComponents([.hour, .minute], from: date)
                window[keyPath: path] = String(format: "%02d:%02d", parts.hour ?? 0, parts.minute ?? 0)
            })
    }
}

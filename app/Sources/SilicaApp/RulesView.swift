import SilicaKit
import SwiftUI

struct RulesView: View {
    @Environment(AppModel.self) private var app
    @State private var showTest = false

    var body: some View {
        let routing = app.routing
        VStack(spacing: 0) {
            if !routing.loaded, let error = routing.error {
                StateMessage(
                    kind: .error, title: Strings.loadFailed, detail: error,
                    actions: [(Strings.retry, { Task { await routing.refresh() } })])
            } else if !routing.loaded {
                StateMessage(kind: .loading, title: Loc.tr("Loading rules…"))
            } else {
                header(routing)
                if let error = routing.error { Banner(text: error).padding(.horizontal, 16).padding(.bottom, 8) }
                if routing.rules.isEmpty {
                    StateMessage(
                        kind: .empty, title: Loc.tr("No rules yet"),
                        detail:
                            Loc.tr(
                                "Rules pick the model of a request automatically. Start from a template or a blank rule."
                            ))
                } else {
                    List {
                        ForEach(routing.rules) { rule in RuleRow(rule: rule, routing: routing) }
                            .onMove { source, destination in Task { await routing.move(from: source, to: destination) }
                            }
                    }
                }
            }
        }
        .toolbar {
            ToolbarItemGroup {
                Menu {
                    Button("Blank rule") { routing.beginNew() }
                    Divider()
                    ForEach(RuleTemplate.all) { template in
                        Button(template.title) { routing.beginNew(from: template) }.help(template.detail)
                    }
                } label: {
                    Label("New rule", systemImage: "plus")
                }
                .help("New rule")
                .accessibilityLabel("New rule")
                Button {
                    showTest = true
                } label: {
                    Label("Test", systemImage: "play.circle")
                }
                .help("Test routing")
                .accessibilityLabel("Test routing")
            }
        }
        .sheet(isPresented: $showTest) { RoutingTestPanel(routing: routing).appLocale() }
        .sheet(
            isPresented: Binding(get: { routing.editor != nil }, set: { if !$0 { routing.cancelEditor() } })
        ) { RuleEditorSheet(routing: routing).appLocale() }
        .confirmationDialog(
            Text(Loc.tr("Delete this rule?")),
            isPresented: Binding(get: { routing.pendingDelete != nil }, set: { if !$0 { routing.cancelDelete() } }),
            presenting: routing.pendingDelete
        ) { rule in
            Button(Loc.format("Delete %1$@", rule.name), role: .destructive) { Task { await routing.delete(rule) } }
            Button(Strings.cancel, role: .cancel) { routing.cancelDelete() }
        } message: { _ in
            Text(Loc.tr("The rule stops routing requests at once. This cannot be undone."))
        }
        .onAppear { routing.start() }
        .onDisappear { routing.stop() }
        .onChange(of: ObjectIdentifier(routing)) { _, _ in app.routing.start() }
    }

    private func header(_ routing: RoutingViewModel) -> some View {
        HStack {
            Toggle(
                "Automatic routing",
                isOn: Binding(get: { routing.enabled }, set: { value in Task { await routing.setEnabled(value) } })
            )
            .toggleStyle(.switch)
            .disabled(routing.busy)
            Spacer()
            Text(Loc.format("First matching rule wins. Anti-thrash dwell: %1$@.", Fmt.ms(Double(routing.minDwellMs))))
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(16)
    }
}

struct RuleRow: View {
    let rule: RoutingRule
    let routing: RoutingViewModel

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Toggle(
                "Enabled",
                isOn: Binding(
                    get: { rule.enabled }, set: { value in Task { await routing.setRuleEnabled(rule, value) } })
            )
            .labelsHidden()
            .disabled(!rule.isEditable || routing.busy)
            .help(rule.isEditable ? Loc.tr("Enable or disable this rule") : Loc.tr("Config rules are read-only"))
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("\(rule.priority)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    Text(rule.name).font(.headline)
                    Tag(text: rule.source == .config ? Loc.tr("config") : Loc.tr("api"))
                    if !rule.enabled { Tag(text: Loc.tr("disabled")) }
                }
                Text(RuleSummary.text(for: RuleBody(rule))).font(.callout).foregroundStyle(.secondary)
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    Text(
                        Loc.format(
                            "%1$@ matches · last %2$@", Fmt.int(rule.matches),
                            rule.lastMatchedAt.map { Fmt.relative($0, now: context.date) } ?? Loc.tr("never"))
                    )
                    .font(.caption).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if rule.isEditable {
                Button("Edit") { routing.beginEdit(rule) }
                Button(role: .destructive) {
                    routing.requestDelete(rule)
                } label: {
                    Image(systemName: "trash")
                }
                .accessibilityLabel(Loc.format("Delete %1$@", rule.name))
            } else {
                Button("Duplicate to edit") { routing.beginDuplicate(rule) }
            }
        }
        .padding(.vertical, 4)
        .accessibilityElement(children: .contain)
    }
}

struct RoutingTestPanel: View {
    @Bindable var routing: RoutingViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Test routing").font(.title3.bold())
            Text("A dry run: nothing is loaded and no counter changes.").font(.callout).foregroundStyle(.secondary)
            Form {
                TextField("Sample prompt", text: $routing.testInput.prompt, axis: .vertical).lineLimit(1...4)
                Picker("Endpoint", selection: $routing.testInput.route) {
                    Text("chat").tag("chat")
                    Text("completion").tag("completion")
                }
                .pickerStyle(.segmented)
                TextField("Requested model", text: $routing.testInput.model)
                TextField("Client label", text: $routing.testInput.client)
                Toggle("Request has tools", isOn: $routing.testInput.hasTools)
                Toggle("Request has pictures", isOn: $routing.testInput.hasImages)
                Toggle("Streaming", isOn: $routing.testInput.stream)
                TextField(
                    "max_tokens", value: $routing.testInput.maxTokens, format: .number.grouping(.never),
                    prompt: Text("not set"))
                TextField(
                    "Active requests (override)", value: $routing.testInput.overrides.activeRequests, format: .number)
            }
            .formStyle(.grouped)
            .scrollDisabled(true)
            .frame(height: 436)
            HStack {
                Button("Run test") { Task { await routing.runTest() } }.disabled(routing.testing)
                if routing.testing { ProgressView().controlSize(.small) }
                Spacer()
                Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if let error = routing.testError { Banner(text: error, tone: .danger) }
            if let result = routing.testResult { RoutingTestResultView(result: result) }
        }
        .padding(20)
        .frame(width: 640, height: 720)
    }
}

struct RoutingTestResultView: View {
    @Environment(AppModel.self) private var app
    let result: RoutingTestResult

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                if !result.enabled { Text("Routing is switched off: every rule is skipped.").foregroundStyle(.orange) }
                Text(outcome).font(.headline)
                Label(
                    Loc.format("The request needs %1$@", need.title),
                    systemImage: need == .vision ? "eye" : "bubble.left"
                )
                .font(.caption).foregroundStyle(.secondary)
                if let served = result.model, let wrong = app.routing.kindNote(for: served, requiring: need) {
                    Label(wrong, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                }
                ForEach(result.rules) { verdict in
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Image(systemName: verdict.matched ? "checkmark.circle.fill" : "xmark.circle")
                                .foregroundStyle(verdict.matched ? .green : .secondary)
                            Text(verdict.name).font(.body.weight(.medium))
                        }
                        if !verdict.matched, let failed = verdict.failedCondition {
                            Text(Loc.format("Did not match: %1$@%2$@", failed, verdict.detail.map { " (\($0))" } ?? ""))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        ForEach(verdict.candidates.indices, id: \.self) { index in
                            let candidate = verdict.candidates[index]
                            Text(
                                Loc.format(
                                    "• %1$@: %2$@%3$@", candidate.model, candidate.status,
                                    candidate.detail.map { " – \($0)" } ?? "")
                            )
                            .font(.caption).foregroundStyle(.secondary)
                            if let wrong = app.routing.kindNote(for: candidate.model, requiring: need) {
                                Text(wrong).font(.caption).foregroundStyle(.orange)
                            }
                        }
                    }
                }
                DisclosureGroup("Facts the rules saw") {
                    ForEach(result.facts.keys.sorted(), id: \.self) { key in
                        Text(Loc.format("%1$@: %2$@", key, result.facts[key]?.display ?? "")).font(
                            .caption.monospaced()
                        )
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var need: RequiredKind { app.routing.requiredKind(of: result) }

    private var outcome: String {
        switch (result.matchedRule, result.model) {
        case (let rule?, let model?): Loc.format("Rule %1$@ serves this request with %2$@.", rule, model)
        case (nil, let model?): Loc.format("No rule matched: the %1$@ path uses %2$@.", result.path, model)
        default: Loc.tr("No rule matched and the normal path would fail (unknown model).")
        }
    }
}

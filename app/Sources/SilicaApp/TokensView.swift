import SilicaKit
import SwiftUI

struct TokensView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let model = app.tokens
        @Bindable var bindable = model
        VStack(spacing: 0) {
            if model.source == .offline {
                Banner(text: Loc.tr("The server is not running. Tokens are read from and written to the state folder."))
                    .padding(
                        [.horizontal, .top], 16)
            }
            if let error = model.error { Banner(text: error, tone: .danger).padding([.horizontal, .top], 16) }
            if !model.loaded && model.error == nil {
                StateMessage(kind: .loading, title: Loc.tr("Loading tokens…"))
            } else if model.tokens.isEmpty && model.configTokens.isEmpty {
                StateMessage(
                    kind: .empty, title: Loc.tr("No tokens yet"),
                    detail: Loc.tr("Other machines need a token to use this server over the network."),
                    actions: [(Loc.tr("New token…"), { model.beginCreate() })])
            } else {
                TokenTable(model: model)
                if !model.configTokens.isEmpty { ConfigTokensList(tokens: model.configTokens) }
            }
        }
        .searchable(text: $bindable.searchText, prompt: Text("Search label, id or model"))
        .toolbar {
            ToolbarItemGroup {
                Picker("State", selection: $bindable.stateFilter) {
                    Text("All states").tag(TokenState?.none)
                    Text("Active").tag(TokenState?.some(.active))
                    Text("Expired").tag(TokenState?.some(.expired))
                    Text("Revoked").tag(TokenState?.some(.revoked))
                }
                .pickerStyle(.menu)
                .help("Filter by state")
                .accessibilityLabel("Filter by state")
                Button {
                    model.beginCreate()
                } label: {
                    Label("New token…", systemImage: "plus")
                }
                .help("New token")
                .accessibilityLabel("New token")
            }
        }
        .onAppear { model.start() }
        .onDisappear { model.stop() }
        .sheet(
            isPresented: Binding(get: { model.editor != nil }, set: { if !$0 { model.cancelCreate() } })
        ) { TokenEditorSheet(model: model).appLocale() }
        .sheet(
            isPresented: Binding(get: { model.issued != nil }, set: { if !$0 { model.dismissIssued() } })
        ) { IssuedTokenSheet(model: model).appLocale() }
        .confirmationDialog(
            Text(Loc.tr("Revoke this token?")),
            isPresented: Binding(get: { model.pendingRevoke != nil }, set: { if !$0 { model.cancelRevoke() } }),
            presenting: model.pendingRevoke
        ) { token in
            Button(Loc.tr("Revoke"), role: .destructive) { Task { await model.revoke(token) } }
            Button(Strings.cancel, role: .cancel) { model.cancelRevoke() }
        } message: { token in
            Text(Loc.format("Clients using %1$@ stop working at once. This cannot be undone.", token.label))
        }
        .sheet(
            isPresented: Binding(get: { model.pendingRotation != nil }, set: { if !$0 { model.cancelRotate() } })
        ) { RotateSheet(model: model).appLocale() }
        .accessibilityElement(children: .contain)
    }
}

private struct TokenTable: View {
    let model: TokensViewModel
    @State private var selection: TokenInfo.ID?

    private var selected: TokenInfo? { model.visible.first { $0.id == selection } }

    var body: some View {
        Table(model.visible, selection: $selection) {
            TableColumn("Label") { (token: TokenInfo) in
                Text(token.label).lineLimit(1).help(token.label)
            }
            .width(min: 70, ideal: 140)
            TableColumn("Models") { (token: TokenInfo) in
                let text = Self.models(token)
                Text(text).lineLimit(1).help(text)
            }
            .width(min: 60, ideal: 120)
            TableColumn("Limits") { (token: TokenInfo) in
                let text = Self.limits(token)
                Text(text).lineLimit(1).help(text)
            }
            .width(min: 70, ideal: 150)
            TableColumn("Expires") { (token: TokenInfo) in
                let text = token.expiresAt.map { Fmt.date($0) } ?? Loc.tr("Never")
                Text(text).lineLimit(1).help(token.expiresAt.map { Fmt.dateTime($0) } ?? text)
            }
            .width(min: 76, ideal: 90)
            TableColumn("Last used") { (token: TokenInfo) in
                let text = token.lastUsedAt.map { Fmt.relative($0, now: Date()) } ?? Loc.tr("Never")
                Text(text).lineLimit(1).help(token.lastUsedAt.map { Fmt.dateTime($0) } ?? text)
            }
            .width(min: 64, ideal: 90)
            TableColumn("State") { (token: TokenInfo) in
                StateBadge(label: Self.stateName(token.state), tone: Self.tone(token.state))
            }
            .width(min: 66, ideal: 76)
            TableColumn("") { (token: TokenInfo) in
                HStack(spacing: 4) {
                    Button {
                        model.requestRotate(token)
                    } label: {
                        Label("Rotate…", systemImage: "arrow.triangle.2.circlepath")
                    }
                    .help("Rotate…")
                    .accessibilityLabel("Rotate…")
                    .disabled(token.state == .revoked || model.busy)
                    Button(role: .destructive) {
                        model.requestRevoke(token)
                    } label: {
                        Label("Revoke…", systemImage: "xmark.octagon")
                    }
                    .help("Revoke…")
                    .accessibilityLabel("Revoke…")
                    .disabled(token.state == .revoked || model.busy)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
            }
            .width(min: 56, ideal: 60, max: 70)
        }
        .accessibilityLabel("Tokens")
        .inspector(isPresented: Binding(get: { selected != nil }, set: { if !$0 { selection = nil } })) {
            if let token = selected { TokenDetail(token: token).appLocale() }
        }
        .inspectorColumnWidth(min: 220, ideal: 250, max: 340)
    }

    static func models(_ token: TokenInfo) -> String {
        token.models.isEmpty ? Loc.tr("All models") : token.models.joined(separator: ", ")
    }

    static func limits(_ token: TokenInfo) -> String {
        var parts: [String] = []
        if token.ratePerMin > 0 { parts.append(Loc.format("%lld per minute", token.ratePerMin)) }
        if token.maxParallel > 0 { parts.append(Loc.format("%lld parallel", token.maxParallel)) }
        return parts.isEmpty ? Loc.tr("No limits") : parts.joined(separator: ", ")
    }

    static func stateName(_ state: TokenState) -> String {
        switch state {
        case .active: Loc.tr("Active")
        case .expired: Loc.tr("Expired")
        case .revoked: Loc.tr("Revoked")
        case .unknown: Loc.tr("Unknown")
        }
    }

    static func tone(_ state: TokenState) -> Tone {
        switch state {
        case .active: .ok
        case .expired: .warn
        case .revoked: .danger
        case .unknown: .neutral
        }
    }
}

private struct ConfigTokensList: View {
    let tokens: [ConfigTokenInfo]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("From the config file or --api-key (read-only)").font(.caption).foregroundStyle(.secondary)
            ForEach(tokens) { token in
                HStack {
                    Text(token.label)
                    Text(token.id).font(.caption.monospaced()).foregroundStyle(.secondary)
                }
            }
        }
        .padding(16).frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct TokenEditorSheet: View {
    let model: TokensViewModel

    private var draft: Binding<TokenDraft> {
        Binding(
            get: { model.editor?.draft ?? TokenDraft() },
            set: {
                model.editor?.draft = $0
                model.revalidate()
            })
    }

    private var errors: [String: String] { model.editor?.fieldErrors ?? [:] }

    var body: some View {
        VStack(spacing: 0) {
            Text("New token").font(.title3.bold()).padding(16)
            Form {
                Section {
                    TextField("Label", text: draft.label, prompt: Text("laptop-anna"))
                    FieldError(errors["label"])
                    Picker("Expires", selection: draft.expiry) {
                        ForEach(TokenExpiry.allCases) { Text($0.title).tag($0) }
                    }
                }
                Section("Models") {
                    Text("Leave all unchecked to allow every model.").font(.caption).foregroundStyle(.secondary)
                    ForEach(model.modelChoices, id: \.self) { id in
                        Toggle(
                            id,
                            isOn: Binding(
                                get: { draft.wrappedValue.models.contains(id) },
                                set: { on in
                                    if on {
                                        draft.wrappedValue.models.insert(id)
                                    } else {
                                        draft.wrappedValue.models.remove(id)
                                    }
                                }))
                    }
                    FieldError(errors.first { $0.key.hasPrefix("models") }?.value)
                }
                Section("Limits") {
                    TextField(
                        "Requests per minute", value: draft.ratePerMin, format: .number.grouping(.never),
                        prompt: Text("no limit"))
                    FieldError(errors["rate_per_min"])
                    TextField(
                        "Parallel requests", value: draft.maxParallel, format: .number.grouping(.never),
                        prompt: Text("no limit"))
                    FieldError(errors["max_parallel"])
                }
                Section("Source networks") {
                    TextField("CIDR blocks", text: draft.cidrsText, prompt: Text("192.168.1.0/24, 10.0.0.0/8"))
                    Text("Leave empty to accept the token from any address.").font(.caption).foregroundStyle(.secondary)
                    FieldError(errors.sorted { $0.key < $1.key }.first { $0.key.hasPrefix("cidrs") }?.value)
                }
                if let general = model.editor?.generalError { Text(general).foregroundStyle(.red) }
            }
            .formStyle(.grouped)
            HStack {
                Button("Cancel") { model.cancelCreate() }.keyboardShortcut(.cancelAction)
                Spacer()
                if model.editor?.saving == true { ProgressView().controlSize(.small) }
                Button("Create") { Task { await model.create() } }
                    .keyboardShortcut(.defaultAction).disabled(model.editor?.saving == true)
            }
            .padding(16)
        }
        .frame(width: 520, height: 640)
    }
}

private struct FieldError: View {
    let message: String?

    init(_ message: String?) { self.message = message }

    var body: some View {
        if let message { Text(message).font(.caption).foregroundStyle(.red) }
    }
}

private struct IssuedTokenSheet: View {
    let model: TokensViewModel
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let issued = model.issued {
                Text(
                    issued.rotated
                        ? Loc.format("New secret for %1$@", issued.label)
                        : Loc.format("Token %1$@ created", issued.label)
                ).font(.title3.bold())
                Label("This secret will not be shown again. Copy it now.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
                Text(issued.secret.reveal())
                    .font(.body.monospaced()).textSelection(.enabled)
                    .lineLimit(nil).fixedSize(horizontal: false, vertical: true)
                    .padding(10).frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary, in: RoundedRectangle(cornerRadius: 6))
                Text("The app does not store it. Put it in the client's configuration as the API key.")
                    .font(.caption).foregroundStyle(.secondary)
                HStack {
                    Button(copied ? Loc.tr("Copied") : Loc.tr("Copy")) {
                        model.copyIssuedSecret()
                        copied = true
                    }
                    Spacer()
                    Button("Done") { model.dismissIssued() }.keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(20).frame(width: 520)
    }
}

private struct RotateSheet: View {
    let model: TokensViewModel

    var body: some View {
        @Bindable var bindable = model
        VStack(alignment: .leading, spacing: 12) {
            if let pending = model.pendingRotation {
                Text(Loc.format("Rotate %1$@?", pending.token.label)).font(.title3.bold())
                Text("A new secret replaces the old one. Clients must be updated.")
                    .font(.callout).foregroundStyle(.secondary)
                Picker(
                    "Old secret",
                    selection: Binding(
                        get: { model.pendingRotation?.overlap ?? .none },
                        set: { model.pendingRotation?.overlap = $0 })
                ) {
                    ForEach(RotationOverlap.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.radioGroup)
                HStack {
                    Button("Cancel") { model.cancelRotate() }.keyboardShortcut(.cancelAction)
                    Spacer()
                    Button("Rotate") { Task { await model.confirmRotate() } }.keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(20).frame(width: 440)
    }
}

private struct TokenDetail: View {
    let token: TokenInfo

    var body: some View {
        Form {
            row("Label", token.label)
            row("Id", token.id, monospaced: true)
            row("State", TokenTable.stateName(token.state))
            row("Models", TokenTable.models(token))
            row("Limits", TokenTable.limits(token))
            row("Networks", token.cidrs.isEmpty ? Loc.tr("Any") : token.cidrs.joined(separator: "\n"))
            row("Created", Fmt.dateTime(token.createdAt))
            row("Expires", token.expiresAt.map { Fmt.dateTime($0) } ?? Loc.tr("Never"))
            row("Last used", token.lastUsedAt.map { Fmt.dateTime($0) } ?? Loc.tr("Never"))
        }
        .formStyle(.grouped)
    }

    private func row(_ title: LocalizedStringKey, _ value: String, monospaced: Bool = false) -> some View {
        LabeledContent(title) {
            Text(value).font(monospaced ? .body.monospaced() : .body).textSelection(.enabled)
                .multilineTextAlignment(.trailing)
        }
    }
}

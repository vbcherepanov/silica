import SilicaKit
import SwiftUI

struct ModelsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let store = app.models
        @Bindable var bindable = store
        Group {
            if !store.loaded, let error = app.live.loadError {
                StateMessage(
                    kind: .error, title: Strings.loadFailed, detail: error,
                    actions: [(Strings.retry, { Task { await app.live.restart() } })])
            } else if !store.loaded {
                StateMessage(kind: .loading, title: Strings.modelsLoading)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        RescanNotice(rescan: store.rescan, dismiss: store.dismissRescan)
                        if store.models.isEmpty {
                            StateMessage(kind: .empty, title: Strings.modelsEmpty, detail: Strings.modelsEmptyHint)
                        } else if store.visible.isEmpty {
                            StateMessage(
                                kind: .empty, title: Strings.modelsNoMatch,
                                actions: [(Strings.modelsClearFilters, store.clearFilters)])
                        } else {
                            ForEach(store.visible) { model in
                                ModelCardView(model: model, store: store)
                            }
                        }
                    }
                    .padding(16)
                }
            }
        }
        .searchable(text: $bindable.searchText, prompt: Strings.modelsSearchPrompt)
        .toolbar {
            ToolbarItemGroup {
                Menu {
                    Picker(Strings.modelsState, selection: $bindable.stateFilter) {
                        Text(Strings.modelsAllStates).tag(ModelState?.none)
                        ForEach(ModelRules.stateOrder.filter { $0 != .unknown }, id: \.self) { state in
                            Text(Strings.state(state)).tag(ModelState?.some(state))
                        }
                    }
                    .pickerStyle(.inline)
                } label: {
                    Text(store.stateFilter.map(Strings.state) ?? Strings.modelsAllStates)
                }
                if store.availableKinds.count > 1 || store.kindFilter != nil {
                    Menu {
                        Picker(Loc.tr("Kind"), selection: $bindable.kindFilter) {
                            Text(Loc.tr("All kinds")).tag(ModelKind?.none)
                            ForEach(store.availableKinds, id: \.self) { kind in
                                Label(kind.title, systemImage: kind.symbolName).tag(ModelKind?.some(kind))
                            }
                        }
                        .pickerStyle(.inline)
                    } label: {
                        Text(store.kindFilter?.title ?? Loc.tr("All kinds"))
                    }
                    .help(Loc.tr("Show models of one kind"))
                }
                Menu {
                    Picker(Strings.modelsSortBy, selection: $bindable.sort) {
                        ForEach(ModelSort.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.inline)
                } label: {
                    Text(Loc.format("%1$@: %2$@", Strings.modelsSortBy, store.sort.title))
                }
                Button {
                    Task { await store.rescanFolder() }
                } label: {
                    Label(
                        store.rescan.pending ? Strings.modelsRescanning : Strings.modelsRescan,
                        systemImage: "arrow.clockwise")
                }
                .disabled(store.rescan.pending)
                .help(Strings.modelsRescan)
                .accessibilityLabel(Strings.modelsRescan)
                Text(Strings.modelsCount(shown: store.visible.count, total: store.models.count))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .sheet(
            isPresented: Binding(
                get: { store.confirmation != nil },
                set: { if !$0 { store.cancelConfirmation() } })
        ) {
            if let staged = store.confirmation { ConfirmationSheet(store: store, staged: staged).appLocale() }
        }
        .accessibilityElement(children: .contain)
    }
}

struct RescanNotice: View {
    let rescan: RescanState
    let dismiss: () -> Void

    var body: some View {
        if let error = rescan.error {
            Banner(
                text: Loc.format("%1$@ %2$@", Strings.rescanErrorTitle, error), tone: .danger,
                action: (Strings.dismiss, dismiss))
        } else if let result = rescan.result {
            Panel {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(Strings.rescanTitle).font(.headline)
                        if result.added.isEmpty && result.removed.isEmpty {
                            Text(Strings.rescanNothing)
                        } else {
                            if !result.added.isEmpty {
                                Text(
                                    Loc.format("%1$@: %2$@", Strings.rescanAdded, result.added.joined(separator: ", ")))
                            }
                            if !result.removed.isEmpty {
                                Text(
                                    Loc.format(
                                        "%1$@: %2$@", Strings.rescanRemoved, result.removed.joined(separator: ", ")))
                            }
                        }
                    }
                    Spacer()
                    Button(Strings.dismiss, action: dismiss)
                }
            }
        }
    }
}

struct ConfirmationSheet: View {
    let store: ModelsViewModel
    let staged: PendingConfirmation
    @State private var force = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            switch staged {
            case .unload(let id, let inflight):
                Text(Strings.confirmUnloadTitle(id)).font(.title3.bold())
                Text(Strings.confirmUnloadMessage)
                Toggle(Strings.confirmForceLabel, isOn: $force)
                if force { Text(Strings.confirmForceWarning(inflight: inflight)).foregroundStyle(.red).font(.callout) }
            case .activate(let id):
                Text(Strings.confirmActivateTitle(id)).font(.title3.bold())
                Text(Strings.confirmActivateMessage(id))
            }
            HStack {
                Spacer()
                Button(Strings.cancel, role: .cancel) { store.cancelConfirmation() }
                    .keyboardShortcut(.cancelAction)
                switch staged {
                case .unload:
                    Button(Strings.actionUnload, role: .destructive) {
                        Task { await store.confirmPending(force: force) }
                    }
                case .activate:
                    Button(Strings.actionActivate) { Task { await store.confirmPending() } }
                }
            }
        }
        .padding(20)
        .frame(width: 440)
    }
}

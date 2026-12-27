import SilicaKit
import SwiftUI

struct RequestsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let store = app.requests
        @Bindable var bindable = store
        Group {
            if !store.loaded, let error = store.error {
                StateMessage(
                    kind: .error, title: Strings.loadFailed, detail: error,
                    actions: [(Strings.retry, { Task { await store.refresh() } })])
            } else if !store.loaded {
                StateMessage(kind: .loading, title: Strings.requestsLoading)
            } else if store.items.isEmpty {
                StateMessage(kind: .empty, title: Strings.requestsEmpty, detail: Strings.requestsEmptyHint)
            } else {
                VStack(spacing: 8) {
                    if let error = store.error {
                        Banner(text: Strings.requestsRefreshFailed(error)).padding(.horizontal, 16)
                    }
                    if store.filtered.isEmpty {
                        StateMessage(kind: .empty, title: Strings.requestsNoMatch)
                    } else {
                        RequestsTable(rows: store.filtered)
                    }
                }
            }
        }
        .toolbar {
            ToolbarItemGroup {
                Picker(Strings.requestsModel, selection: $bindable.modelFilter) {
                    Text(Strings.requestsAllModels).tag(String?.none)
                    ForEach(store.modelNames, id: \.self) { Text($0).tag(String?.some($0)) }
                }
                .help(Strings.requestsModel)
                .accessibilityLabel(Strings.requestsModel)
                Picker(Loc.tr("Kind"), selection: $bindable.kindFilter) {
                    Text(Loc.tr("All kinds")).tag(ModelKind?.none)
                    ForEach(store.kinds, id: \.self) { Text($0.title).tag(ModelKind?.some($0)) }
                }
                .help(Loc.tr("Kind"))
                .accessibilityLabel(Loc.tr("Kind"))
                Picker(Strings.requestsState, selection: $bindable.stateFilter) {
                    Text(Strings.requestsAllStates).tag(RequestState?.none)
                    ForEach(ModelRules.requestStates, id: \.self) {
                        Text(Strings.state($0)).tag(RequestState?.some($0))
                    }
                }
                .help(Strings.requestsState)
                .accessibilityLabel(Strings.requestsState)
                Button {
                    store.setPaused(!store.paused)
                } label: {
                    Label(
                        store.paused ? Strings.requestsResume : Strings.requestsPause,
                        systemImage: store.paused ? "play.fill" : "pause.fill")
                }
                .help(store.paused ? Strings.requestsResume : Strings.requestsPause)
                .accessibilityLabel(store.paused ? Strings.requestsResume : Strings.requestsPause)
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    Text(status(store, now: context.date)).font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .onAppear { store.start() }
        .onDisappear { store.stop() }
        .onChange(of: ObjectIdentifier(store)) { _, _ in app.requests.start() }
    }

    private func status(_ store: RequestsViewModel, now: Date) -> String {
        let updated =
            store.updatedAt.map { Strings.requestsUpdated(Fmt.relative($0, now: now)) } ?? Strings.requestsNotUpdated
        let count = Strings.requestsCount(shown: store.filtered.count, total: store.items.count)
        return Loc.format(
            "%1$@ · %2$@ · %3$@", count, store.paused ? Strings.requestsPaused : Strings.requestsAutoRefresh, updated)
    }
}

struct RequestsTable: View {
    let rows: [RequestRecord]

    var body: some View {
        Table(rows) {
            Group {
                TableColumn(Strings.requestsID) { (row: RequestRecord) in
                    Text(row.id).font(.body.monospaced()).help(
                        Loc.format("%1$@ · %2$@", row.id, Fmt.dateTime(row.startedAt)))
                }
                .width(min: 120, ideal: 180)
                TableColumn(Strings.requestsModel) { (row: RequestRecord) in Text(row.model).font(.body.monospaced()) }
                    .width(min: 90, ideal: 130)
                TableColumn(Strings.requestsRoute) { (row: RequestRecord) in
                    Label(
                        Strings.route(row.route) + (row.stream ? Loc.format(" · %1$@", Strings.requestsStream) : ""),
                        systemImage: row.kind.symbolName
                    )
                    .help(row.kind.title)
                }
                .width(min: 100, ideal: 150)
                TableColumn(Loc.tr("Work")) { (row: RequestRecord) in
                    Text(row.workText ?? Strings.none).lineLimit(1).help(row.workText ?? "")
                }
                .width(min: 90, ideal: 230)
                TableColumn(Strings.requestsState) { (row: RequestRecord) in
                    StateBadge(label: Strings.state(row.state), tone: ModelRules.tone(row.state))
                }
                .width(min: 80, ideal: 90)
                TableColumn(Loc.tr("Cache")) { (row: RequestRecord) in
                    if let text = Strings.cacheOutcome(row.cache, state: row.state) {
                        Label(text, systemImage: row.isCacheHit ? "internaldrive.fill" : "internaldrive")
                            .foregroundStyle(row.isCacheHit ? Color.accentColor : Color.secondary)
                    }
                }
                .width(min: 80, ideal: 100)
                TableColumn(Strings.requestsQueue) { (row: RequestRecord) in numeric(Fmt.ms(row.queueMs)) }
                    .width(min: 60, ideal: 70).alignment(.numeric)
                TableColumn(Strings.requestsTTFT) { (row: RequestRecord) in numeric(Fmt.ms(row.ttftMs)) }
                    .width(min: 60, ideal: 70).alignment(.numeric)
                TableColumn(Strings.requestsDuration) { (row: RequestRecord) in numeric(Fmt.ms(row.durationMs)) }
                    .width(min: 70, ideal: 80).alignment(.numeric)
            }
            Group {
                TableColumn(Strings.requestsPrompt) { (row: RequestRecord) in numeric(Fmt.int(row.promptTokens)) }
                    .width(min: 60, ideal: 70).alignment(.numeric)
                TableColumn(Strings.requestsCached) { (row: RequestRecord) in numeric(Fmt.int(row.cachedTokens)) }
                    .width(min: 60, ideal: 70).alignment(.numeric)
                TableColumn(Strings.requestsCompletion) { (row: RequestRecord) in numeric(Fmt.int(row.completionTokens))
                }
                .width(min: 60, ideal: 70).alignment(.numeric)
                TableColumn(Strings.requestsTPS) { (row: RequestRecord) in
                    numeric(Fmt.rate(row.tokensPerSecond, unit: Strings.tokensPerSecondUnit))
                }
                .width(min: 80, ideal: 100).alignment(.numeric)
                TableColumn(Strings.requestsOutcome) { (row: RequestRecord) in
                    Text(row.error.map { ServerReason.describe($0).summary } ?? row.finishReason ?? Strings.none)
                        .foregroundStyle(row.error == nil ? Color.primary : Color.red)
                        .help(row.error ?? "")
                }
                .width(min: 90, ideal: 140)
            }
            Group {
                TableColumn(Strings.requestsRequestedModel) { (row: RequestRecord) in
                    Text(row.requestedModel ?? Strings.none).font(.body.monospaced())
                }
                .width(min: 80, ideal: 110)
                TableColumn(Strings.requestsRule) { (row: RequestRecord) in
                    Text(row.rule ?? Strings.none).font(.body.monospaced())
                }
                .width(min: 80, ideal: 160)
                TableColumn(Strings.requestsClient) { (row: RequestRecord) in
                    Text(row.client ?? Strings.none).help(row.tokenID ?? "")
                }
                .width(min: 80, ideal: 120)
            }
        }
        .accessibilityLabel("Requests")
    }

    private func numeric(_ text: String) -> some View {
        Text(text).monospacedDigit()
    }
}

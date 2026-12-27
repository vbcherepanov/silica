import SilicaKit
import SwiftUI

/// The response cache: its switches, limits and live figures. Everything here is changed on the running server.
struct ResponseCacheCard: View {
    @Bindable var cache: ResponseCacheViewModel

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 14) {
                Text("Response cache").font(.title3.bold())
                Text(
                    "Answers are stored on this Mac's disk, not sent anywhere. Off by default. An exact repeat of a request is answered from the cache without loading the model."
                )
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if let error = cache.error { Banner(text: error, tone: .danger) }
                if let message = cache.message { MessageRow(text: message) { cache.dismissMessage() } }
                if cache.draft != nil {
                    ResponseCacheSettingsForm(cache: cache)
                    Divider()
                }
                if let stats = cache.stats {
                    ResponseCacheStatsView(cache: cache, stats: stats)
                } else if cache.error == nil {
                    ProgressView().controlSize(.small)
                }
            }
        }
        .confirmationDialog(
            Text(title(for: cache.pendingClear)),
            isPresented: Binding(get: { cache.pendingClear != nil }, set: { if !$0 { cache.cancelClear() } })
        ) {
            Button(Loc.tr("Clear"), role: .destructive) { Task { await cache.confirmClear() } }
            Button(Strings.cancel, role: .cancel) { cache.cancelClear() }
        } message: {
            Text("The stored answers are deleted from the disk of this Mac. Requests are answered by the models again.")
        }
        .accessibilityElement(children: .contain)
    }

    private func title(for scope: ResponseCacheClearScope?) -> String {
        switch scope {
        case .kind(let kind):
            Loc.format("Clear %1$@ from the response cache?", ResponseCacheViewModel.kindTitle(kind))
        case .all, nil: Loc.tr("Clear the response cache?")
        }
    }
}

private struct MessageRow: View {
    let text: String
    let dismiss: () -> Void

    var body: some View {
        HStack {
            Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
            Text(text).font(.callout)
            Spacer()
            Button(action: dismiss) { Label("Dismiss", systemImage: "xmark") }
                .labelStyle(.iconOnly).buttonStyle(.borderless).help("Dismiss").accessibilityLabel("Dismiss")
        }
    }
}

private struct ResponseCacheSettingsForm: View {
    @Bindable var cache: ResponseCacheViewModel

    var body: some View {
        let problems = cache.problems()
        VStack(alignment: .leading, spacing: 12) {
            Toggle("Use the response cache", isOn: draft(\.enabled))
            Picker("Who shares the answers", selection: draft(\.scope)) {
                ForEach([ResponseCacheScope.shared, .token], id: \.self) {
                    Text(ResponseCacheViewModel.scopeTitle($0)).tag($0)
                }
            }
            .pickerStyle(.menu).frame(maxWidth: 380)
            Text("With one cache per token, a repeat is answered only for the token that asked first.")
                .font(.caption).foregroundStyle(.secondary)
            Toggle("Also cache sampled text answers", isOn: draft(\.allowSampled))
            Text(
                "A text request with a temperature above 0 and no seed gives a different answer each time. With this on, one of those answers is repeated."
            )
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            sizeRow(problem: problems["size"])
            numberRow(
                title: "Keep answers for", value: draft(\.ttlHours), unit: "hours", problem: problems["ttl"])
            numberRow(
                title: "Largest single answer", value: draft(\.maxEntryMiB), unit: "MiB, 0 = only the size limit",
                problem: problems["entry"])
            VStack(alignment: .leading, spacing: 4) {
                Text("Cache these answers").font(.headline)
                ForEach(ResponseCacheKinds.all, id: \.self) { kind in
                    Toggle(ResponseCacheViewModel.kindTitle(kind), isOn: kindBinding(kind))
                }
            }
            HStack {
                Button("Apply") { Task { await cache.save() } }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!cache.isDirty || cache.busy || !problems.isEmpty)
                Button("Revert") { cache.revert() }.disabled(!cache.isDirty)
            }
        }
    }

    @ViewBuilder private func sizeRow(problem: String?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Size limit").font(.headline)
            Toggle("Automatic", isOn: draft(\.sizeIsAutomatic))
            HStack {
                TextField(
                    "GiB", value: draft(\.sizeGiB), format: .number.precision(.fractionLength(0...2)).locale(Loc.locale)
                )
                .frame(width: 80).multilineTextAlignment(.trailing)
                .disabled(cache.draft?.sizeIsAutomatic ?? true)
                Text("GiB")
            }
            Text("Automatic leaves a tenth of the disk free. When the limit is reached, the oldest answers go first.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let problem { Text(problem).font(.caption).foregroundStyle(.red) }
        }
    }

    @ViewBuilder private func numberRow(
        title: LocalizedStringKey, value: Binding<Double>, unit: LocalizedStringKey, problem: String?
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.headline)
                TextField(
                    title, value: value, format: .number.precision(.fractionLength(0...2)).locale(Loc.locale)
                )
                .labelsHidden().frame(width: 80).multilineTextAlignment(.trailing)
                Text(unit).font(.caption).foregroundStyle(.secondary)
            }
            if let problem { Text(problem).font(.caption).foregroundStyle(.red) }
        }
    }

    private func draft<Value>(_ path: WritableKeyPath<ResponseCacheDraft, Value>) -> Binding<Value>
    where Value: Sendable {
        Binding(
            get: { cache.draft![keyPath: path] },
            set: { cache.draft?[keyPath: path] = $0 })
    }

    private func kindBinding(_ kind: String) -> Binding<Bool> {
        Binding(
            get: { cache.draft?.kinds[kind] ?? false },
            set: { cache.draft?.kinds[kind] = $0 })
    }
}

private struct ResponseCacheStatsView: View {
    let cache: ResponseCacheViewModel
    let stats: ResponseCacheStats

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text("Now in the cache").font(.headline)
                Spacer()
                Menu("Clear…") {
                    Button("All answers") { cache.requestClear(.all) }
                    Divider()
                    ForEach(ResponseCacheKinds.all, id: \.self) { kind in
                        Button(ResponseCacheViewModel.kindTitle(kind)) { cache.requestClear(.kind(kind)) }
                    }
                }
                .menuStyle(.button).fixedSize().disabled(cache.busy || stats.entries == 0)
            }
            HStack(alignment: .top, spacing: 24) {
                figure("Answers", Fmt.int(stats.entries))
                figure("Size", sizeText)
                figure("Hit rate", stats.hitRate.map { Fmt.percent($0) } ?? Strings.none)
                figure("Hits", Fmt.int(stats.totalHits))
                figure("Misses", Fmt.int(stats.totalMisses))
            }
            Table(rows) {
                TableColumn("Kind") { (row: Row) in Text(ResponseCacheViewModel.kindTitle(row.kind)) }
                    .width(min: 110, ideal: 150)
                TableColumn("Answers") { (row: Row) in numeric(row.stats.entries) }.alignment(.numeric)
                TableColumn("Hits") { (row: Row) in numeric(row.stats.hits) }.alignment(.numeric)
                TableColumn("Misses") { (row: Row) in numeric(row.stats.misses) }.alignment(.numeric)
                TableColumn("Stored") { (row: Row) in numeric(row.stats.stores) }.alignment(.numeric)
                TableColumn("Skipped") { (row: Row) in numeric(row.stats.bypasses) }.alignment(.numeric)
            }
            .frame(height: 30 + 24 * CGFloat(rows.count))
            Text(
                "Counters count from the start of the server. Skipped: requests the cache does not take, such as sampled text."
            )
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if stats.corruptEntriesDropped > 0 {
                Text(Loc.format("Damaged answers removed: %1$@.", Fmt.int(stats.corruptEntriesDropped)))
                    .font(.caption).foregroundStyle(.orange)
            }
        }
    }

    private struct Row: Identifiable {
        let kind: String
        let stats: ResponseCacheKindStats
        var id: String { kind }
    }

    private var rows: [Row] {
        ResponseCacheKinds.all.map { Row(kind: $0, stats: stats.kinds[$0] ?? ResponseCacheKindStats()) }
    }

    private var sizeText: String {
        stats.maxBytes > 0
            ? Loc.format("%1$@ of %2$@", Fmt.bytes(stats.bytes), Fmt.bytes(stats.maxBytes)) : Fmt.bytes(stats.bytes)
    }

    private func figure(_ title: LocalizedStringKey, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.monospacedDigit().weight(.semibold))
        }
        .accessibilityElement(children: .combine)
    }

    private func numeric(_ value: Int) -> some View {
        Text(Fmt.int(value)).monospacedDigit()
    }
}

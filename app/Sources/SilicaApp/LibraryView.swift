import AppKit
import SilicaKit
import SwiftUI

/// Memory the model needs (the gateway's own estimate) against what is free, with the verdict.
struct FitLine: View {
    @Environment(AppModel.self) private var app
    let model: Model

    var body: some View {
        let memory = app.live.overview?.memory
        let fit = LibraryJoin.fit(model, memory)
        if let memory, model.footprintBytes > 0 {
            let free = max(memory.limitBytes - memory.reservedBytes, 0)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Image(systemName: fit.symbolName).foregroundStyle(fit.tone.color)
                    Text(fit.sentence(need: model.footprintBytes, free: free, limit: memory.limitBytes))
                        .font(.caption).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                if let breakdown = ReserveBreakdown(model) { MemoryBreakdownView(breakdown: breakdown, detailed: true) }
            }
        }
    }
}

struct LocalLibraryView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let library = app.library
        @Bindable var bindableLibrary = library
        let entries = library.entries(models: app.models.models, overview: app.live.overview)
        Group {
            if !library.hasRoots {
                StateMessage(
                    kind: .empty, title: Loc.tr("No model folder chosen"),
                    detail:
                        Loc.tr(
                            "Add the folders that hold your models in Settings, Server, or download a model from the Catalog."
                        ),
                    actions: [(Loc.tr("Choose folder…"), chooseFolder)])
            } else if !library.scanned {
                StateMessage(kind: .loading, title: Loc.tr("Scanning model folders…"))
            } else if entries.isEmpty {
                StateMessage(
                    kind: .empty, title: Loc.tr("No models found"),
                    detail: Loc.tr("A model folder needs a config.json and at least one .safetensors file."))
            } else {
                Table(entries) {
                    TableColumn("Model") { (row: LibraryEntry) in
                        VStack(alignment: .leading) {
                            Text(row.local.name).font(.body.weight(.medium))
                            Text(row.local.path).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(
                                .middle)
                        }
                    }.width(min: 140, ideal: 200)
                    TableColumn("Kind") { (row: LibraryEntry) in
                        if let served = row.served {
                            VStack(alignment: .leading) {
                                Label(served.kind.title, systemImage: served.kind.symbolName).lineLimit(1)
                                Text(served.backendText ?? Strings.none).font(.caption).foregroundStyle(.secondary)
                            }
                            .help(served.capabilitySummary.joined(separator: " · "))
                        } else {
                            Text("–").foregroundStyle(.secondary)
                        }
                    }.width(min: 110, ideal: 130)
                    TableColumn("Architecture") { (row: LibraryEntry) in
                        VStack(alignment: .leading) {
                            Text(row.local.architecture ?? Loc.tr("unknown"))
                            Text(secondLine(row))
                                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                        }
                    }.width(min: 110, ideal: 150)
                    TableColumn("Quantization") { (row: LibraryEntry) in Text(row.local.quantization) }.width(
                        min: 80, ideal: 100)
                    TableColumn("On disk") { (row: LibraryEntry) in
                        Text(Fmt.bytes(row.local.sizeOnDisk)).monospacedDigit()
                    }.width(min: 56, ideal: 64, max: 80)
                    TableColumn("Memory") { (row: LibraryEntry) in
                        if let served = row.served, served.state == .unavailable {
                            Text("–").foregroundStyle(.secondary)
                        } else if let served = row.served {
                            FitSummary(fit: row.fit, footprint: served.footprintBytes)
                                .help(ReserveBreakdown(served)?.sentence ?? "")
                        } else {
                            Text("not served").foregroundStyle(.secondary)
                        }
                    }.width(min: 90, ideal: 120)
                    TableColumn("State") { (row: LibraryEntry) in
                        if let served = row.served {
                            StateBadge(label: Strings.state(served.state), tone: ModelRules.tone(served.state))
                                .help(served.state == .unavailable ? served.errorReason?.text ?? "" : "")
                        } else {
                            Text("–").foregroundStyle(.secondary)
                        }
                    }.width(min: 64, ideal: 72, max: 90)
                    TableColumn("") { (row: LibraryEntry) in
                        if let served = row.served { LibraryActions(model: served, store: app.models) }
                    }.width(min: 100, ideal: 110, max: 130)
                }
            }
        }
        .toolbar {
            ToolbarItemGroup {
                let kinds = library.availableKinds(models: app.models.models)
                if kinds.count > 1 || library.kindFilter != nil {
                    Menu {
                        Picker(Loc.tr("Kind"), selection: $bindableLibrary.kindFilter) {
                            Text(Loc.tr("All kinds")).tag(ModelKind?.none)
                            ForEach(kinds, id: \.self) { kind in
                                Label(kind.title, systemImage: kind.symbolName).tag(ModelKind?.some(kind))
                            }
                        }
                        .pickerStyle(.inline)
                    } label: {
                        Text(library.kindFilter?.title ?? Loc.tr("All kinds"))
                    }
                    .help(Loc.tr("Show models of one kind"))
                }
                Button {
                    Task { await library.rescan() }
                } label: {
                    Label("Rescan folders", systemImage: "arrow.clockwise")
                }
                .help("Rescan folders")
                .accessibilityLabel("Rescan folders")
                .disabled(library.scanning || !library.hasRoots)
                Button {
                    Task { await app.models.rescanFolder() }
                } label: {
                    Label("Ask the server to rescan", systemImage: "externaldrive.badge.checkmark")
                }
                .help("Make the gateway pick up new folders")
                .accessibilityLabel("Ask the server to rescan")
            }
        }
        .safeAreaInset(edge: .top, spacing: 0) {
            if let folder = app.libraryFolderFromServer {
                Label(Loc.format("Showing the server's models folder: %1$@", folder), systemImage: "folder")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 16).padding(.vertical, 6)
            }
        }
        .task { if !library.scanned { await library.rescan() } }
    }

    /// Context length of a chat model; what a model of another kind can do otherwise.
    private func secondLine(_ row: LibraryEntry) -> String {
        if let served = row.served, !served.kind.servesChat || served.kind == .vision {
            let summary = served.capabilitySummary.first
            if let summary { return summary }
        }
        return row.local.contextLength.map { Loc.format("%1$@ context", Fmt.int($0)) } ?? Loc.tr("context unknown")
    }

    private func chooseFolder() {
        if let path = FolderPicker.choose() {
            app.serverSettings.addModelDirectory(path)
            app.serverSettings.save()
            Task { await app.library.rescan() }
        }
    }
}

/// The two halves of the Library screen under one switch.
struct LibraryView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var app = app
        Group {
            switch app.libraryTab {
            case .local: LocalLibraryView()
            case .catalog: CatalogView()
            }
        }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker(Loc.tr("Library section"), selection: $app.libraryTab) {
                    ForEach(LibraryTab.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .accessibilityLabel(Loc.tr("Library section"))
                .help(Loc.tr("Switch between the models on this Mac and the catalog"))
            }
        }
    }
}

struct FitSummary: View {
    let fit: ModelFit
    let footprint: Int

    var body: some View {
        switch fit {
        case .loaded: Text(Loc.format("%1$@ in use", Fmt.bytes(footprint)))
        case .fitsNow: Text(Loc.format("%1$@ · fits", Fmt.bytes(footprint))).foregroundStyle(.green)
        case .needsUnloading(let short):
            Text(Loc.format("%1$@ · short %2$@", Fmt.bytes(footprint), Fmt.bytes(short))).foregroundStyle(.orange)
        case .tooLarge(let over):
            Text(Loc.format("%1$@ · %2$@ too large", Fmt.bytes(footprint), Fmt.bytes(over))).foregroundStyle(.red)
        case .unknown: Text(Fmt.bytes(footprint))
        }
    }
}

struct LibraryActions: View {
    let model: Model
    let store: ModelsViewModel

    var body: some View {
        let availability = store.actions(for: model)
        let busy = store.pending[model.id] != nil
        HStack {
            Button("Load") { Task { await store.load(model.id) } }.disabled(!availability.allows(.load) || busy)
            Button("Unload") { store.requestUnload(model.id) }.disabled(!availability.allows(.unload) || busy)
        }
        .controlSize(.small)
    }
}

enum FolderPicker {
    @MainActor static func choose() -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = Loc.tr("Choose")
        return panel.runModal() == .OK ? panel.url?.path : nil
    }

    @MainActor static func chooseFile() -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.prompt = Loc.tr("Choose")
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}

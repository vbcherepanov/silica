import SilicaKit
import SwiftUI

/// The hub catalog: the verified shelf, search with filters, and the downloads under way.
struct CatalogView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let catalog = app.catalog
        Group {
            if app.live.overview == nil {
                if app.live.initialising {
                    StateMessage(kind: .loading, title: Loc.tr("Opening the catalog…"))
                } else {
                    StateMessage(
                        kind: .error, title: Loc.tr("The server is not running"),
                        detail: Loc.tr("The catalog needs the silica server. Start it to browse and download models."),
                        actions: startActions)
                }
            } else {
                switch catalog.availability {
                case .unknown, .loading: StateMessage(kind: .loading, title: Loc.tr("Opening the catalog…"))
                case .unsupported:
                    StateMessage(
                        kind: .empty, title: Loc.tr("This server has no model catalog"),
                        detail: HubError.unsupported.errorDescription)
                case .unreachable(let reason):
                    StateMessage(
                        kind: .error, title: Loc.tr("The server is not running"), detail: reason,
                        actions: [(Strings.retry, { Task { await catalog.reload() } })])
                case .failed(let reason):
                    StateMessage(
                        kind: .error, title: Loc.tr("Could not load the catalog"), detail: reason,
                        actions: [(Strings.retry, { Task { await catalog.reload() } })])
                case .ready: CatalogContent()
                }
            }
        }
        .task(id: app.live.overview != nil) {
            guard app.live.overview != nil, catalog.availability == .unknown else { return }
            await catalog.load()
        }
        .sheet(
            isPresented: Binding(get: { catalog.detail != nil }, set: { if !$0 { catalog.closeDetail() } })
        ) {
            CatalogDetailSheet().environment(app).appLocale()
        }
    }

    private var startActions: [(title: String, run: () -> Void)] {
        guard app.managesLocalServer, app.server.state.canStart else { return [] }
        return [(Loc.tr("Start server"), { Task { await app.startServer() } })]
    }
}

private struct CatalogContent: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings

    private static let kinds: [ModelKind] = [.chat, .vision, .embedding, .rerank, .asr, .tts, .image, .separation]

    var body: some View {
        let catalog = app.catalog
        @Bindable var bindable = catalog
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 12) {
                if !catalog.downloadsEnabled {
                    Banner(
                        text: Loc.tr(
                            "The server has no models folder, so downloads are off. Choose a models folder in Settings, Server, then restart the server."
                        ),
                        action: (
                            Loc.tr("Open Settings"),
                            {
                                app.settingsTab = .server
                                openSettings()
                            }
                        ))
                }
                DownloadsPanel()
                if catalog.isBrowsing { VerifiedShelf() }
                ResultsSection()
            }
            .padding(16)
        }
        .searchable(text: $bindable.text, prompt: Loc.tr("Search Hugging Face models"))
        .toolbar {
            ToolbarItemGroup {
                Menu {
                    Picker(Loc.tr("Kind"), selection: $bindable.kind) {
                        Text(Loc.tr("All kinds")).tag(ModelKind?.none)
                        ForEach(Self.kinds, id: \.self) { kind in
                            Label(kind.title, systemImage: kind.symbolName).tag(ModelKind?.some(kind))
                        }
                    }
                    .pickerStyle(.inline)
                } label: {
                    Text(catalog.kind?.title ?? Loc.tr("All kinds"))
                }
                .help(Loc.tr("Show models of one kind"))
                Menu {
                    Picker(Loc.tr("Format"), selection: $bindable.format) {
                        Text(Loc.tr("All formats")).tag(HubFormat?.none)
                        Text(HubFormat.mlx.title).tag(HubFormat?.some(.mlx))
                        Text(HubFormat.gguf.title).tag(HubFormat?.some(.gguf))
                    }
                    .pickerStyle(.inline)
                } label: {
                    Text(catalog.format?.title ?? Loc.tr("All formats"))
                }
                .help(Loc.tr("Show models of one format"))
                Toggle(isOn: $bindable.showUnsupported) {
                    Label(Loc.tr("Show unsupported models"), systemImage: "exclamationmark.triangle")
                }
                .help(Loc.tr("Also list models silica cannot run, such as other formats"))
                Menu {
                    Picker(Strings.modelsSortBy, selection: $bindable.sort) {
                        ForEach(HubSort.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.inline)
                } label: {
                    Text(Loc.format("%1$@: %2$@", Strings.modelsSortBy, catalog.sort.title))
                }
                Button {
                    Task { await catalog.reload() }
                } label: {
                    Label(Loc.tr("Reload the catalog"), systemImage: "arrow.clockwise")
                }
                .help(Loc.tr("Reload the catalog"))
                .accessibilityLabel(Loc.tr("Reload the catalog"))
            }
        }
    }
}

// MARK: - Verified shelf

private struct VerifiedShelf: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let catalog = app.catalog
        if let featured = catalog.featured, !featured.models.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Label(Loc.tr("Verified with silica"), systemImage: "checkmark.seal").font(.title3.bold())
                    Text(Loc.tr("Models verified with silica. A good place to start."))
                        .font(.caption).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityAddTraits(.isHeader)
                if featured.offline {
                    Banner(
                        text: Loc.tr(
                            "Hugging Face cannot be reached. This is the saved list, without sizes or memory checks."),
                        tone: .warn)
                }
                ForEach(HubText.groupedByKind(featured.models), id: \.kind) { group in
                    VStack(alignment: .leading, spacing: 8) {
                        Label(group.kind.title, systemImage: group.kind.symbolName)
                            .font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
                            .accessibilityAddTraits(.isHeader)
                        ForEach(group.entries) { entry in HubModelRow(model: entry.model, entry: entry) }
                    }
                }
            }
        } else if let problem = catalog.featuredProblem {
            Banner(text: Loc.format("%1$@. %2$@", problem.title, problem.detail), tone: .warn)
        }
    }
}

// MARK: - Results

private struct ResultsSection: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let catalog = app.catalog
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(catalog.isBrowsing ? Loc.tr("All models on Hugging Face") : Loc.tr("Results"))
                    .font(.title3.bold()).accessibilityAddTraits(.isHeader)
                if catalog.searchPhase == .loading { ProgressView().controlSize(.small) }
            }
            switch catalog.searchPhase {
            case .idle, .loading:
                if catalog.results.isEmpty {
                    StateMessage(kind: .loading, title: Loc.tr("Searching…"))
                }
            case .failed(let problem):
                StateMessage(
                    kind: .error, title: problem.title, detail: problem.detail,
                    actions: [(Strings.retry, { Task { await catalog.runSearch() } })])
            case .loaded:
                if catalog.results.isEmpty {
                    StateMessage(
                        kind: .empty, title: Loc.tr("No models found"),
                        detail: Loc.tr("Try other words, or clear the filters."),
                        actions: catalog.isBrowsing ? [] : [(Strings.modelsClearFilters, catalog.clearFilters)])
                    LoadMoreFooter()
                } else {
                    if !catalog.sizesComplete {
                        Banner(
                            text: Loc.tr(
                                "Some sizes could not be read (Hugging Face is slow or limiting requests). Those rows show no size or memory check."
                            ), tone: .warn)
                    }
                    ForEach(catalog.results) { model in HubModelRow(model: model, entry: nil) }
                    LoadMoreFooter()
                }
            }
        }
    }
}

private struct LoadMoreFooter: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let catalog = app.catalog
        VStack(spacing: 6) {
            if let problem = catalog.moreProblem {
                Banner(text: Loc.format("%1$@. %2$@", problem.title, problem.detail), tone: .warn)
            }
            if catalog.hasMore {
                HStack {
                    Spacer()
                    Button {
                        Task { await catalog.loadMore() }
                    } label: {
                        if catalog.loadingMore {
                            ProgressView().controlSize(.small)
                        } else {
                            Text(Loc.tr("Load more"))
                        }
                    }
                    .disabled(catalog.loadingMore)
                    Spacer()
                }
            }
        }
    }
}

// MARK: - Row

struct HubModelRow: View {
    @Environment(AppModel.self) private var app
    let model: HubModel
    let entry: HubFeaturedEntry?

    var body: some View {
        let catalog = app.catalog
        let installed = catalog.isInstalled(model)
        let active = app.downloads.download(forRepo: model.id)
        Panel {
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text(model.name).font(.headline).lineLimit(1).truncationMode(.middle)
                        KindBadge(kind: model.kind)
                        Tag(text: model.format.title)
                        if let quantization = model.quantization { Tag(text: quantization) }
                        if model.variantCount > 1 {
                            Tag(text: Loc.format("%lld quantizations", model.variantCount))
                        }
                        if model.gated { Tag(text: Loc.tr("Gated"), systemImage: "lock.fill") }
                        if !model.isSupported {
                            Tag(text: Loc.tr("Not supported"), systemImage: "exclamationmark.triangle")
                        }
                        if installed { StateBadge(label: Loc.tr("Installed"), tone: .ok) }
                    }
                    HStack(spacing: 4) {
                        Text(Loc.format("by %1$@", HubText.author(of: model)))
                        if let license = model.license { Text("·"); Text(license) }
                    }
                    .font(.caption).foregroundStyle(.secondary)
                    if let note = entry?.note { Text(note).font(.callout) }
                    HubStats(model: model)
                    HubFitLine(fit: model.fit)
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(spoken(installed: installed))
                Spacer(minLength: 8)
                VStack(alignment: .trailing, spacing: 6) {
                    if let active {
                        StateBadge(label: DownloadText.state(active), tone: DownloadText.tone(active))
                    }
                    if installed, let name = catalog.installedName(model),
                        let served = app.models.models.first(where: { $0.id == name })
                    {
                        LibraryActions(model: served, store: app.models)
                    }
                    Button(installed ? Loc.tr("Details") : Loc.tr("Download…")) {
                        Task { await catalog.open(model, featured: entry) }
                    }
                    .controlSize(.small)
                    .accessibilityLabel(
                        Loc.format("%1$@: %2$@", installed ? Loc.tr("Details") : Loc.tr("Download…"), model.name))
                }
            }
        }
    }

    private func spoken(installed: Bool) -> String {
        var text = HubText.summary(of: model, memory: app.live.overview?.memory)
        if installed && !model.installed { text += ", " + Loc.tr("Installed") }
        if let note = entry?.note { text += ". " + note }
        return text
    }
}

private struct HubStats: View {
    let model: HubModel

    var body: some View {
        HStack(spacing: 12) {
            if let size = model.sizeBytes {
                Label(Fmt.bytes(size), systemImage: "internaldrive").help(Loc.tr("Size of the download"))
            }
            if let downloads = model.downloads {
                Label(HubText.count(downloads), systemImage: "arrow.down.circle").help(Loc.tr("Downloads"))
            }
            if let likes = model.likes {
                Label(HubText.count(likes), systemImage: "heart").help(Loc.tr("Likes"))
            }
            if let updated = model.lastModified {
                Label(Fmt.relative(updated, now: Date()), systemImage: "clock").help(Loc.tr("Last updated"))
            }
        }
        .font(.caption).foregroundStyle(.secondary).labelStyle(.titleAndIcon)
    }
}

/// The gateway's memory verdict for a hub model, worded like the one under local models.
struct HubFitLine: View {
    @Environment(AppModel.self) private var app
    let fit: HubFit?
    /// The full breakdown with the pointer to Limits (the sheet); a list row gets one short line.
    var detailed = false
    var beforeOpeningLimits: () -> Void = {}

    var body: some View {
        if let fit {
            let memory = app.live.overview?.memory
            let result = fit.modelFit(memory: memory)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Image(systemName: result.symbolName).foregroundStyle(result.tone.color)
                    Text(text(fit, result, memory)).font(.caption).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                if let breakdown = ReserveBreakdown(fit) {
                    MemoryBreakdownView(
                        breakdown: breakdown, detailed: detailed, beforeOpeningLimits: beforeOpeningLimits)
                }
            }
        }
    }

    private func text(_ fit: HubFit, _ result: ModelFit, _ memory: MemoryInfo?) -> String {
        if let footprint = fit.footprintBytes, let memory {
            let free = max(memory.limitBytes - memory.reservedBytes, 0)
            return result.sentence(need: footprint, free: free, limit: memory.limitBytes)
        }
        switch fit.verdict {
        case .fits: return Loc.tr("Fits the memory limit.")
        case .fitsAfterUnloading: return Loc.tr("Fits after other models are unloaded.")
        case .exceedsLimit: return Loc.tr("Exceeds the memory limit.")
        case .unknown: return Loc.tr("Memory need unknown: the size is not published.")
        }
    }
}

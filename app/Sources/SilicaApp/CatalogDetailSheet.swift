import AppKit
import SilicaKit
import SwiftUI

/// One repository: files, quantizations, disk and memory against the Mac, and the download button.
struct CatalogDetailSheet: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        let catalog = app.catalog
        if let detail = catalog.detail {
            VStack(alignment: .leading, spacing: 0) {
                header(detail.model)
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        facts(detail.model)
                        switch detail.phase {
                        case .loading:
                            HStack {
                                ProgressView().controlSize(.small); Text(Loc.tr("Reading the file list…"))
                            }
                        case .failed(let problem):
                            Banner(
                                text: Loc.format("%1$@. %2$@", problem.title, problem.detail), tone: .danger,
                                action: (
                                    Strings.retry,
                                    { Task { await catalog.open(detail.model, featured: detail.featured) } }
                                ))
                        case .loaded(let loaded): loadedContent(detail, loaded)
                        }
                    }
                    .padding(16)
                }
                Divider()
                footer(detail)
            }
            .frame(width: 600, height: 640)
        }
    }

    // MARK: - Parts

    private func header(_ model: HubModel) -> some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 6) {
                Text(model.name).font(.title2.bold()).textSelection(.enabled)
                HStack(spacing: 8) {
                    Text(Loc.format("by %1$@", HubText.author(of: model))).foregroundStyle(.secondary)
                    KindBadge(kind: model.kind)
                    Tag(text: model.format.title)
                    if model.gated { Tag(text: Loc.tr("Gated"), systemImage: "lock.fill") }
                    if app.catalog.isInstalled(model) { StateBadge(label: Loc.tr("Installed"), tone: .ok) }
                }
            }
            Spacer()
            if let url = app.catalog.pageURL(for: model) {
                Link(destination: url) { Label(Loc.tr("Open on Hugging Face"), systemImage: "arrow.up.right.square") }
                    .help(url.absoluteString)
            }
        }
        .padding(16)
        .accessibilityElement(children: .contain)
    }

    private func facts(_ model: HubModel) -> some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), alignment: .topLeading)], alignment: .leading, spacing: 8)
        {
            if let quantization = model.quantization { FactRow(title: Loc.tr("Quantization"), value: quantization) }
            if let license = model.license { FactRow(title: Loc.tr("License"), value: license) }
            FactRow(title: Loc.tr("Downloads"), value: HubText.count(model.downloads))
            FactRow(title: Loc.tr("Likes"), value: HubText.count(model.likes))
            FactRow(title: Loc.tr("Last updated"), value: Fmt.relative(model.lastModified, now: Date()))
            if let name = app.catalog.installedName(model) {
                FactRow(title: Loc.tr("Installed as"), value: name, monospaced: true)
            }
        }
    }

    @ViewBuilder private func loadedContent(_ detail: CatalogDetail, _ loaded: HubModelDetail) -> some View {
        if !loaded.variants.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Text(Loc.tr("Choose a quantization")).font(.headline)
                Text(Loc.tr("Smaller files load faster and need less memory; larger ones keep more quality."))
                    .font(.caption).foregroundStyle(.secondary)
                ForEach(loaded.variants) { variant in
                    VariantRow(variant: variant, selected: variant.id == detail.variantID) {
                        app.catalog.selectVariant(variant.id)
                    }
                }
            }
        }
        let files = DownloadGating.filesToFetch(detail: loaded, variant: detail.variant)
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(files) { file in
                    HStack {
                        Text(file.path).font(.caption.monospaced()).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Text(Fmt.bytes(file.sizeBytes)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            .padding(.top, 4)
        } label: {
            Text(
                Loc.format(
                    "Files to download: %1$lld, %2$@", files.count,
                    Fmt.bytes(files.reduce(0) { $0 + ($1.sizeBytes ?? 0) }))
            )
            .font(.headline)
        }
        folderName(detail)
        capacity(detail)
    }

    private func folderName(_ detail: CatalogDetail) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(Loc.tr("Folder name")).font(.subheadline.weight(.medium))
            TextField(
                Loc.tr("Folder name"),
                text: Binding(get: { detail.folderName }, set: { app.catalog.setFolderName($0) })
            )
            .labelsHidden()
            .font(.body.monospaced())
            .disableAutocorrection(true)
            Text(Loc.tr("The model is installed in a folder of this name in the server's models folder."))
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private func capacity(_ detail: CatalogDetail) -> some View {
        if let gate = app.catalog.gate {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .top, spacing: 24) {
                    FactRow(
                        title: Loc.tr("Download size"), value: gate.needBytes.map { Fmt.bytes($0) } ?? Loc.tr("unknown")
                    )
                    FactRow(
                        title: Loc.tr("Free disk space"),
                        value: gate.freeBytes.map { Fmt.bytes($0) } ?? Loc.tr("unknown"))
                }
                if case .insufficientDisk = gate.block {
                    Label(Loc.tr("Not enough room for this download."), systemImage: "xmark.octagon").foregroundStyle(
                        .red)
                }
                HubFitLine(
                    fit: detail.variant?.fit ?? detail.loadedDetail?.model.fit ?? detail.model.fit, detailed: true,
                    beforeOpeningLimits: { app.catalog.closeDetail() })
            }
        }
    }

    private func footer(_ detail: CatalogDetail) -> some View {
        let catalog = app.catalog
        let gate = catalog.gate
        let acknowledged = detail.acknowledgedMemory
        let acknowledgedUnsupported = detail.acknowledgedUnsupported
        let reason = gate?.reason(acknowledgedMemory: acknowledged, acknowledgedUnsupported: acknowledgedUnsupported)
        return VStack(alignment: .leading, spacing: 8) {
            if let gate, gate.unsupported, gate.block == nil {
                Toggle(
                    Loc.tr("Download it anyway, I know silica cannot run it"),
                    isOn: Binding(get: { acknowledgedUnsupported }, set: { catalog.setAcknowledgedUnsupported($0) }))
            }
            if let gate, gate.exceedsMemory, gate.block == nil {
                Toggle(
                    Loc.tr("Download it anyway, I know it will not load on this Mac"),
                    isOn: Binding(get: { acknowledged }, set: { catalog.setAcknowledgedMemory($0) }))
            }
            if let reason {
                Label(
                    reason,
                    systemImage: (gate?.exceedsMemory == true || gate?.unsupported == true) && gate?.block == nil
                        ? "exclamationmark.triangle" : "info.circle"
                )
                .font(.callout).foregroundStyle(gate?.block == nil ? Color.orange : Color.secondary)
                if gate?.block == .downloadsOff || gate?.block == .needsToken {
                    Button(Loc.tr("Open Settings")) {
                        app.settingsTab = .server
                        openSettings()
                    }
                    .controlSize(.small)
                }
            }
            if let message = detail.startError { Banner(text: message, tone: .danger) }
            HStack {
                if detail.starting { ProgressView().controlSize(.small) }
                Spacer()
                Button(Strings.cancel, role: .cancel) { catalog.closeDetail() }
                    .keyboardShortcut(.cancelAction)
                Button(Loc.tr("Download")) { Task { await catalog.startDownload() } }
                    .keyboardShortcut(.defaultAction)
                    .disabled(
                        gate?.canStart(
                            acknowledgedMemory: acknowledged, acknowledgedUnsupported: acknowledgedUnsupported) != true
                            || detail.starting
                    )
                    .help(reason ?? Loc.tr("Download this model to the server's models folder"))
                    .accessibilityHint(reason ?? "")
            }
        }
        .padding(16)
    }
}

private struct VariantRow: View {
    @Environment(AppModel.self) private var app
    let variant: HubVariant
    let selected: Bool
    let select: () -> Void

    var body: some View {
        let fit = variant.fit?.modelFit(memory: app.live.overview?.memory) ?? .unknown
        Button(action: select) {
            HStack(spacing: 8) {
                Image(systemName: selected ? "largecircle.fill.circle" : "circle")
                    .foregroundStyle(selected ? Color.accentColor : Color.secondary)
                Text(variant.quantization ?? variant.id).font(.body.weight(.medium))
                Spacer()
                Text(Fmt.bytes(variant.sizeBytes)).font(.body.monospacedDigit()).foregroundStyle(.secondary)
                Image(systemName: fit.symbolName).foregroundStyle(fit.tone.color)
            }
            .padding(.horizontal, 10).padding(.vertical, 6)
            .background(selected ? Color.accentColor.opacity(0.12) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
            .overlay(
                RoundedRectangle(cornerRadius: 8).stroke(selected ? Color.accentColor : Color.secondary.opacity(0.3))
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(
            Loc.format(
                "%1$@, %2$@, %3$@", variant.quantization ?? variant.id, Fmt.bytes(variant.sizeBytes), verdict(fit))
        )
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }

    private func verdict(_ fit: ModelFit) -> String {
        switch fit {
        case .loaded, .fitsNow: Loc.tr("fits in memory")
        case .needsUnloading: Loc.tr("fits after unloading other models")
        case .tooLarge: Loc.tr("exceeds the memory limit")
        case .unknown: Loc.tr("memory need unknown")
        }
    }
}

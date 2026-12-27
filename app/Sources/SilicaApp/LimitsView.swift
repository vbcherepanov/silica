import SilicaKit
import SwiftUI

struct LimitsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        if let limits = app.limits { content(limits) }
    }

    @ViewBuilder private func content(_ limits: LimitsViewModel) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let error = limits.error { Banner(text: error, tone: .danger) }
                if let outcome = limits.outcome { OutcomeBanner(limits: limits, outcome: outcome) }
                if limits.snapshot == nil && limits.error == nil {
                    StateMessage(kind: .loading, title: Loc.tr("Loading limits…"))
                } else if limits.snapshot != nil {
                    GlobalLimitsCard(limits: limits)
                    ModelLimitsTable(limits: limits)
                }
                if let cache = app.responseCache { ResponseCacheCard(cache: cache) }
            }
            .padding(16)
        }
        .inspector(
            isPresented: Binding(
                get: { limits.selectedModel != nil }, set: { if !$0 { limits.selectedModelID = nil } })
        ) {
            ModelLimitsEditor(limits: limits).appLocale()
        }
        .inspectorColumnWidth(min: 280, ideal: 320, max: 420)
        .onAppear {
            limits.start()
            app.responseCache.start()
        }
        .onDisappear {
            limits.stop()
            app.responseCache.stop()
        }
        .confirmationDialog(
            Text(Loc.format("Reload %1$@?", limits.pendingReload ?? "")),
            isPresented: Binding(get: { limits.pendingReload != nil }, set: { if !$0 { limits.cancelReload() } }),
            presenting: limits.pendingReload
        ) { id in
            Button(Loc.tr("Reload"), role: .destructive) { Task { await limits.confirmReload() } }
            Button(Strings.cancel, role: .cancel) { limits.cancelReload() }
        } message: { _ in
            Text(Loc.tr("The model stops after its running requests finish and loads again with the new limits."))
        }
        .confirmationDialog(
            Text(Loc.tr("Reset measured sizing?")),
            isPresented: Binding(
                get: { limits.pendingCalibrationReset }, set: { if !$0 { limits.cancelCalibrationReset() } })
        ) {
            Button(Loc.tr("Reset measured sizing"), role: .destructive) {
                Task { await limits.confirmCalibrationReset() }
            }
            Button(Strings.cancel, role: .cancel) { limits.cancelCalibrationReset() }
        } message: {
            Text(
                Loc.tr(
                    "silica forgets what it measured about each model. Until a model loads again it is planned from the size of its weights, which can be less exact. Loaded models keep running as they are."
                ))
        }
        .accessibilityElement(children: .contain)
        .appLocale()
    }
}

private struct OutcomeBanner: View {
    let limits: LimitsViewModel
    let outcome: LimitsOutcome

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                Text(outcome.headline).font(.callout.weight(.semibold))
                Spacer()
                Button {
                    limits.dismissOutcome()
                } label: {
                    Label("Dismiss", systemImage: "xmark")
                }
                .labelStyle(.iconOnly).buttonStyle(.borderless).help("Dismiss").accessibilityLabel("Dismiss")
            }
            if let detail = outcome.detail { Text(detail).font(.callout).foregroundStyle(.secondary) }
            ForEach(outcome.reloadModels, id: \.self) { id in
                Button(Loc.format("Reload %1$@…", id)) { limits.requestReload(id) }
            }
        }
        .padding(10)
        .background(Color.green.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .contain)
    }
}

/// Title, where the value comes from, a reset button, the control, plain-language help and a problem line.
private struct LimitRow<Control: View>: View {
    let title: LocalizedStringKey
    let source: LimitSource
    var resetAction: (() -> Void)?
    let help: LocalizedStringKey
    var problem: String?
    @ViewBuilder var control: Control

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            HStack(spacing: 8) {
                Text(SourceText.title(source)).font(.caption).foregroundStyle(.secondary)
                    .padding(.horizontal, 6).padding(.vertical, 1)
                    .background(.quaternary, in: Capsule())
                if source.isOverride, let resetAction {
                    Button("Reset to default", action: resetAction).buttonStyle(.link).font(.caption)
                }
            }
            control
            Text(help).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let problem { Text(problem).font(.caption).foregroundStyle(.red) }
        }
    }
}

enum SourceText {
    static func title(_ source: LimitSource) -> String {
        switch source {
        case .override: Loc.tr("Set here")
        case .config, .absolute: Loc.tr("From the config file")
        case .default, .utilization, .unknown: Loc.tr("Default")
        }
    }
}

private struct GlobalLimitsCard: View {
    @Bindable var limits: LimitsViewModel
    @Environment(AppModel.self) private var app

    var body: some View {
        if let global = limits.snapshot?.global, limits.globalDraft != nil {
            let problems = limits.globalProblems()
            Panel {
                VStack(alignment: .leading, spacing: 16) {
                    HStack {
                        Text("Memory of silica").font(.title3.bold())
                        Spacer()
                        Text(
                            Loc.format(
                                "This Mac has %1$@; %2$@ is free now", Fmt.bytes(global.physicalMemoryBytes),
                                global.availableMemoryBytes.map(Fmt.bytes) ?? Strings.none)
                        )
                        .font(.callout).foregroundStyle(.secondary)
                    }
                    gauges(global)
                    Divider()
                    memoryLimit(global, problem: problems["limit"] ?? limits.fieldError("global.limit"))
                    Divider()
                    swapLimit(global, problem: problems["swap"] ?? limits.fieldError("global.swap"))
                    Divider()
                    LimitRow(
                        title: "Refuse to load when memory is short", source: global.requireAvailableSource,
                        resetAction: { Task { await limits.resetGlobalField("require") } },
                        help:
                            "Before a model loads, silica checks the memory the Mac can give right now. If it is not enough, idle models are stopped first; if that does not help, the request gets an \"insufficient memory\" answer instead of the Mac starting to swap."
                    ) {
                        Toggle(
                            "Refuse to load when memory is short",
                            isOn: Binding(
                                get: { limits.globalDraft?.requireAvailable ?? true },
                                set: { limits.globalDraft?.requireAvailable = $0 })
                        )
                        .labelsHidden()
                    }
                    HStack {
                        Button("Apply") { Task { await limits.saveGlobal() } }
                            .keyboardShortcut(.defaultAction)
                            .disabled(!limits.globalIsDirty || limits.busy)
                        Button("Revert") { limits.globalDraft = GlobalLimitsDraft(global) }
                            .disabled(!limits.globalIsDirty)
                        Spacer()
                        if global.source == .override || global.swapLimitSource.isOverride
                            || global.requireAvailableSource.isOverride
                        {
                            Button("Reset all to default") { Task { await limits.resetGlobal() } }
                                .disabled(limits.busy)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    @ViewBuilder private func gauges(_ global: GlobalLimits) -> some View {
        let memory = app.live.overview?.memory
        let used = memory?.engineFootprintBytes ?? memory?.reservedBytes ?? 0
        HStack(alignment: .top, spacing: 24) {
            PressureGauge(
                label: Strings.overviewMemoryInUse, used: used, limit: global.memoryLimitBytes,
                valueText: Usage.text(used: used, limit: global.memoryLimitBytes),
                hint: Strings.overviewMemoryInUseHint, offText: Strings.none)
            PressureGauge(
                label: Strings.overviewSwap, used: global.swapGrowthBytes, limit: global.swapLimitBytes,
                valueText: Usage.text(used: global.swapGrowthBytes, limit: global.swapLimitBytes),
                hint: Loc.tr("Swap growth since silica started."),
                offText: Loc.format("%1$@, check is off", Fmt.bytes(global.swapGrowthBytes)))
        }
    }

    @ViewBuilder private func memoryLimit(_ global: GlobalLimits, problem: String?) -> some View {
        let draft = limits.globalDraft
        let physicalGiB = max(Usage.gib(global.physicalMemoryBytes), 1)
        let limitBinding = Binding(
            get: { limits.globalDraft?.limitGiB ?? 0 }, set: { limits.globalDraft?.limitGiB = $0 })
        LimitRow(
            title: "Memory limit", source: global.source,
            resetAction: { Task { await limits.resetGlobalField("limit") } },
            help:
                "The most memory all loaded models may reserve together. It protects the Mac from running out of memory. When a new model does not fit, the model unused for the longest time is stopped; if nothing can be stopped, the request gets an \"insufficient memory\" answer.",
            problem: problem
        ) {
            VStack(alignment: .leading, spacing: 8) {
                Slider(value: limitBinding, in: 1...physicalGiB, step: 0.5) {
                    Text("Memory limit")
                }
                .labelsHidden()
                .accessibilityValue(
                    Usage.text(used: Usage.bytes(gib: draft?.limitGiB ?? 0), limit: global.physicalMemoryBytes))
                HStack {
                    TextField(
                        "GiB", value: limitBinding, format: .number.precision(.fractionLength(0...2)).locale(Loc.locale)
                    )
                    .frame(width: 80).multilineTextAlignment(.trailing)
                    Text("GiB")
                    Text(
                        Loc.format(
                            "= %1$@ of the memory of this Mac", Fmt.percent(limits.globalPercent))
                    )
                    .foregroundStyle(.secondary)
                    Spacer()
                    ForEach([0.5, 0.6, 0.7, 0.8], id: \.self) { share in
                        Button(Fmt.percent(share)) { limits.setGlobalPercent(share) }
                    }
                }
                if global.minimumMemoryLimitBytes > 0,
                    Usage.bytes(gib: draft?.limitGiB ?? 0) < global.minimumMemoryLimitBytes
                {
                    Toggle(
                        Loc.format(
                            "Apply anyway when below %1$@ (loaded and pinned models need it)",
                            Fmt.bytes(global.minimumMemoryLimitBytes)),
                        isOn: Binding(
                            get: { limits.globalDraft?.force ?? false }, set: { limits.globalDraft?.force = $0 })
                    )
                    .font(.caption)
                }
            }
        }
    }

    @ViewBuilder private func swapLimit(_ global: GlobalLimits, problem: String?) -> some View {
        let enabled = limits.globalDraft?.swapEnabled ?? true
        LimitRow(
            title: "Swap growth limit", source: global.swapLimitSource,
            resetAction: { Task { await limits.resetGlobalField("swap") } },
            help:
                "How much the system swap may grow after silica starts. Swapping makes the Mac slow and wears the SSD. When the growth passes the limit, silica stops one model: an idle one first, otherwise a busy one (its running requests fail), the biggest first. It loads again on the next request.",
            problem: problem
        ) {
            VStack(alignment: .leading, spacing: 6) {
                Toggle(
                    "Check swap growth",
                    isOn: Binding(
                        get: { limits.globalDraft?.swapEnabled ?? true }, set: { limits.globalDraft?.swapEnabled = $0 })
                )
                HStack {
                    TextField(
                        "GiB",
                        value: Binding(
                            get: { limits.globalDraft?.swapGiB ?? 1 }, set: { limits.globalDraft?.swapGiB = $0 }),
                        format: .number.precision(.fractionLength(0...2)).locale(Loc.locale)
                    )
                    .frame(width: 80).multilineTextAlignment(.trailing).disabled(!enabled)
                    Text("GiB")
                }
                if !enabled {
                    Label(
                        "With the check off silica never stops a model because of swap. A model that does not fit can make the whole Mac slow and wear out the SSD.",
                        systemImage: "exclamationmark.triangle.fill"
                    )
                    .font(.caption).foregroundStyle(.orange)
                }
                if global.swapLimitIsAutomatic {
                    Text("Chosen automatically from the memory of this Mac.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }
}

private struct ModelLimitsTable: View {
    @Bindable var limits: LimitsViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Limits of models").font(.title3.bold())
            Text("Select a model to change its limits. Changes apply the next time the model loads.")
                .font(.callout).foregroundStyle(.secondary)
            if limits.snapshot?.models.contains(where: { $0.sizing == .auto }) == true {
                Button("Reset measured sizing…") { limits.requestCalibrationReset() }
                    .disabled(limits.busy)
                    .help("Forgets what silica measured about the models, so each is planned from its weights again.")
            }
            let rows = limits.snapshot?.models.sorted { $0.id < $1.id } ?? []
            if rows.isEmpty {
                Text("No models are configured").foregroundStyle(.secondary)
            } else {
                Table(rows, selection: $limits.selectedModelID) {
                    TableColumn("Model") { (row: ModelLimits) in
                        HStack(spacing: 4) {
                            Text(row.id).lineLimit(1).help(row.id)
                            if row.hasOverride { Image(systemName: "slider.horizontal.3").foregroundStyle(.secondary) }
                        }
                    }
                    .width(min: 110, ideal: 150)
                    TableColumn("Weights") { (row: ModelLimits) in Text(Fmt.bytes(row.weightsBytes)) }
                        .width(min: 60, ideal: 70)
                    TableColumn("KV budget") { (row: ModelLimits) in
                        if row.kvBudgetIsScratch {
                            Text(Loc.format("%1$@ · working", Fmt.bytes(row.kvBudgetBytes))).lineLimit(1)
                                .help(Loc.tr("Working memory of a model without a context cache."))
                        } else {
                            Text(Fmt.bytes(row.kvBudgetBytes))
                        }
                    }
                    .width(min: 70, ideal: 105)
                    TableColumn("Parallel") { (row: ModelLimits) in
                        if row.kvBudgetIsScratch {
                            Text(Strings.none).foregroundStyle(.secondary)
                        } else {
                            Text(row.maxNumSeqs > 0 ? Fmt.int(row.maxNumSeqs) : Loc.tr("default"))
                        }
                    }
                    .width(min: 110, ideal: 150)
                    TableColumn("Context") { (row: ModelLimits) in
                        if row.kvBudgetIsScratch {
                            Text(Strings.none).foregroundStyle(.secondary)
                        } else {
                            Text(row.maxModelLen > 0 ? Fmt.int(row.maxModelLen) : Loc.tr("model default"))
                        }
                    }
                    .width(min: 95, ideal: 105)
                    TableColumn("Cap") { (row: ModelLimits) in
                        Text(row.memoryCapBytes.map(Fmt.bytes) ?? Loc.tr("none"))
                    }
                    .width(min: 50, ideal: 70)
                    TableColumn("Hard limit") { (row: ModelLimits) in Text(Fmt.bytes(row.hardLimitBytes)) }
                        .width(min: 95, ideal: 105)
                    TableColumn("In use") { (row: ModelLimits) in
                        if row.loaded, let used = row.footprintActualBytes {
                            Text(Usage.text(used: used, limit: row.activeHardLimitBytes ?? row.hardLimitBytes))
                                .lineLimit(1).help(
                                    Usage.text(used: used, limit: row.activeHardLimitBytes ?? row.hardLimitBytes))
                        } else {
                            Text(Strings.none).foregroundStyle(.secondary)
                        }
                    }
                    .width(min: 100, ideal: 150)
                }
                .frame(height: CGFloat(rows.count) * 26 + 34)
                .accessibilityLabel("Limits of models")
            }
        }
    }
}

private struct ModelLimitsEditor: View {
    @Bindable var limits: LimitsViewModel

    var body: some View {
        if let model = limits.selectedModel, limits.modelDraft != nil {
            let problems = limits.modelProblems()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text(model.id).font(.headline.monospaced()).textSelection(.enabled)
                    if model.reloadRequired {
                        Label(
                            "Loaded with older values: reload the model to use the saved ones.",
                            systemImage: "arrow.triangle.2.circlepath"
                        )
                        .font(.caption).foregroundStyle(.orange)
                        Button("Reload…") { limits.requestReload(model.id) }
                    }
                    if model.kvLimitedByCap {
                        Text(
                            model.kvBudgetIsScratch
                                ? Loc.tr("The working memory is reduced so the model fits under its cap.")
                                : Loc.tr("The KV budget is reduced so the model fits under its cap.")
                        )
                        .font(.caption).foregroundStyle(.secondary)
                    }
                    if model.kvShrunkToFit {
                        Text(
                            model.kvBudgetIsScratch
                                ? Loc.tr("The working memory is reduced so the model fits the memory limit of silica.")
                                : Loc.tr("The KV budget is reduced so the model fits the memory limit of silica.")
                        )
                        .font(.caption).foregroundStyle(.secondary)
                    }
                    if let basis = LimitsViewModel.sizingText(model) {
                        FactRow(title: Loc.tr("Sizing"), value: basis)
                    }
                    if let kills = LimitsViewModel.killsText(model) {
                        Label(kills, systemImage: "exclamationmark.triangle")
                            .font(.caption).foregroundStyle(.orange)
                    }
                    if model.kvBudgetIsScratch {
                        LimitRow(
                            title: "Working memory", source: model.kvBudgetSource,
                            resetAction: { Task { await limits.resetModelField("kv") } },
                            help:
                                "Memory the model uses while it works, besides its weights. This kind of model has no context cache, so there is nothing else to set; it counts against the memory limit.",
                            problem: problems["kv"] ?? limits.fieldError("model.kv")
                        ) { gibField(\.kvGiB) }
                    } else {
                        LimitRow(
                            title: "KV budget", source: model.kvBudgetSource,
                            resetAction: { Task { await limits.resetModelField("kv") } },
                            help:
                                "Memory for the conversation context (KV cache). More lets more and longer conversations run at once; it counts against the memory limit.",
                            problem: problems["kv"] ?? limits.fieldError("model.kv")
                        ) { gibField(\.kvGiB) }
                        LimitRow(
                            title: "Parallel requests", source: model.maxNumSeqsSource,
                            resetAction: { Task { await limits.resetModelField("seqs") } },
                            help: "How many requests the model works on at once. Further requests wait in the queue.",
                            problem: problems["seqs"] ?? limits.fieldError("model.seqs")
                        ) { intField(\.maxNumSeqs) }
                        LimitRow(
                            title: "Context length", source: model.maxModelLenSource,
                            resetAction: { Task { await limits.resetModelField("len") } },
                            help:
                                "The longest prompt plus answer, in tokens; 0 keeps the limit of the model itself. Longer requests are refused.",
                            problem: problems["len"] ?? limits.fieldError("model.len")
                        ) { intField(\.maxModelLen) }
                    }
                    LimitRow(
                        title: "Memory cap", source: model.memoryCapSource,
                        resetAction: { Task { await limits.resetModelField("cap") } },
                        help:
                            "A ceiling for everything this model uses. The system stops the model if it goes above; the KV budget is reduced to fit under the cap. A running request then fails and the model loads again on the next one.",
                        problem: problems["cap"] ?? limits.fieldError("model.cap")
                    ) {
                        Toggle(
                            "Set an explicit cap",
                            isOn: Binding(
                                get: { limits.modelDraft?.capEnabled ?? false },
                                set: { limits.modelDraft?.capEnabled = $0 }))
                        if limits.modelDraft?.capEnabled == true { gibField(\.capGiB) }
                        Text(Loc.format("At least %1$@", Fmt.bytes(model.minimumBytes)))
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    FactRow(title: Loc.tr("Effective hard limit"), value: Fmt.bytes(model.hardLimitBytes))
                    if model.loaded, let used = model.footprintActualBytes {
                        FactRow(
                            title: Loc.tr("Memory in use"),
                            value: Usage.text(used: used, limit: model.activeHardLimitBytes ?? model.hardLimitBytes))
                    }
                    HStack {
                        Button("Save") { Task { await limits.saveModel() } }
                            .keyboardShortcut(.defaultAction)
                            .disabled(!limits.modelIsDirty || limits.busy)
                        Button("Revert") {
                            limits.selectedModelID = model.id; limits.modelDraft = ModelLimitsDraft(model)
                        }
                        .disabled(!limits.modelIsDirty)
                    }
                    if model.hasOverride {
                        Button("Reset all to default") { Task { await limits.resetModel() } }.disabled(limits.busy)
                    }
                }
                .padding(16)
            }
        }
    }

    private func gibField(_ path: WritableKeyPath<ModelLimitsDraft, Double>) -> some View {
        HStack {
            TextField(
                "GiB",
                value: Binding(
                    get: { limits.modelDraft?[keyPath: path] ?? 0 }, set: { limits.modelDraft?[keyPath: path] = $0 }),
                format: .number.precision(.fractionLength(0...2)).locale(Loc.locale)
            )
            .frame(width: 90).multilineTextAlignment(.trailing)
            Text("GiB")
        }
    }

    private func intField(_ path: WritableKeyPath<ModelLimitsDraft, Int>) -> some View {
        TextField(
            "Value",
            value: Binding(
                get: { limits.modelDraft?[keyPath: path] ?? 0 }, set: { limits.modelDraft?[keyPath: path] = $0 }),
            format: .number.grouping(.never).locale(Loc.locale)
        )
        .frame(width: 110).multilineTextAlignment(.trailing)
    }
}

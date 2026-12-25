import SilicaKit
import SwiftUI

struct ModelCardView: View {
    let model: Model
    let store: ModelsViewModel

    var body: some View {
        let memory = ModelMemoryFigures(model)
        let engine = model.engine
        let pending = store.pending[model.id]
        let transient = ModelRules.isTransient(model.state) || pending != nil
        let kvRatio = Fmt.ratio(engine?.kvUsedBytes, engine?.kvBudgetBytes)
        let hitRate = Fmt.ratio(engine?.prefixHitsTotal, engine?.prefixQueriesTotal)

        Panel {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Text(model.id).font(.headline.monospaced()).textSelection(.enabled)
                    StateBadge(label: Strings.state(model.state), tone: ModelRules.tone(model.state))
                    KindBadge(kind: model.kind)
                    if let backend = model.backendText { Tag(text: backend) }
                    if model.isDefault { Tag(text: Strings.modelsDefault) }
                    if model.pinned { Tag(text: Strings.modelsPinned, systemImage: "pin.fill") }
                    Tag(text: Strings.source(model.source))
                }
                Text(
                    model.aliases.isEmpty
                        ? model.path
                        : Loc.format(
                            "%1$@ · %2$@: %3$@", model.path, Strings.modelsAliases,
                            model.aliases.joined(separator: ", "))
                )
                .font(.caption.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)

                if model.state == .failed {
                    Banner(
                        text: Loc.format(
                            "%1$@ %2$@", Strings.modelsFailed, model.errorReason?.text ?? Strings.modelsNoErrorText),
                        tone: .danger)
                }
                if model.state == .unavailable {
                    UnavailableNotice(model: model)
                }
                if model.state != .unavailable {
                    if transient {
                        let text = pending.map { Strings.modelsPending(action: $0.title) } ?? Strings.state(model.state)
                        HStack {
                            ProgressView().progressViewStyle(.linear).accessibilityLabel(text)
                            Text(text).font(.caption).foregroundStyle(.secondary)
                        }
                    }

                    LazyVGrid(
                        columns: [GridItem(.adaptive(minimum: 150), alignment: .topLeading)], alignment: .leading,
                        spacing: 8
                    ) {
                        FactRow(title: Strings.modelsWeights, value: Fmt.bytes(model.weightsBytes))
                        FactRow(title: Strings.modelsFootprint, value: Fmt.bytes(model.footprintBytes))
                        if memory.hasProcess {
                            FactRow(title: Strings.modelsSwapped, value: Fmt.bytes(memory.swappedBytes))
                        }
                        if model.kind.servesChat {
                            FactRow(title: Strings.modelsContext, value: Fmt.int(model.maxModelLen))
                        } else {
                            FactRow(title: Loc.tr("Working memory"), value: Fmt.bytes(model.kvBudgetBytes))
                        }
                        FactRow(title: Strings.modelsInflight, value: Fmt.int(model.inflight))
                        FactRow(title: Strings.modelsWaiting, value: Fmt.int(model.waiting))
                        if model.kind.servesChat {
                            FactRow(
                                title: Strings.modelsTPS,
                                value: Fmt.rate(model.tokensPerSecond, unit: Strings.tokensPerSecondUnit))
                        }
                        FactRow(title: Strings.modelsLoadTime, value: Fmt.ms(model.loadMs))
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            FactRow(
                                title: Strings.modelsLastUsed, value: Fmt.relative(model.lastUsedAt, now: context.date)
                            )
                            .help(Fmt.dateTime(model.lastUsedAt))
                        }
                        if model.kind.servesChat {
                            FactRow(title: Strings.modelsPreemptions, value: Fmt.int(engine?.preemptionsTotal))
                        }
                    }

                    HStack(alignment: .top, spacing: 24) {
                        if memory.hasProcess {
                            PressureGauge(
                                label: Strings.modelsMemoryInUse, used: memory.footprintBytes,
                                limit: memory.hardLimitBytes,
                                valueText: Usage.text(used: memory.footprintBytes, limit: memory.hardLimitBytes),
                                hint: Strings.modelsMemoryInUseHint,
                                offText: Loc.tr("The gateway did not report a hard limit."))
                        }
                        if model.kind.servesChat {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(Strings.modelsKVCache).font(.caption).foregroundStyle(.secondary)
                                    Spacer()
                                    Text(
                                        Loc.format(
                                            "%1$@ / %2$@ (%3$@)", Fmt.bytes(engine?.kvUsedBytes),
                                            Fmt.bytes(engine?.kvBudgetBytes), Fmt.percent(kvRatio))
                                    )
                                    .font(.caption.monospacedDigit())
                                }
                                ProgressView(value: kvRatio ?? 0).tint((kvRatio ?? 0) >= 0.9 ? .orange : .accentColor)
                                    .accessibilityLabel(Strings.modelsKVCache)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            VStack(alignment: .leading, spacing: 4) {
                                Text(Strings.modelsPrefixCache).font(.caption).foregroundStyle(.secondary)
                                Text(
                                    Loc.format(
                                        "%1$@ %2$@ · %3$@ %4$@", Strings.modelsPrefixRAM,
                                        Fmt.bytes(engine?.prefixRamBytes),
                                        Strings.modelsPrefixDisk, Fmt.bytes(engine?.prefixDiskBytes))
                                ).font(.callout.monospacedDigit())
                                Text(
                                    Loc.format(
                                        "%1$@ %2$@ (%3$@/%4$@)", Strings.modelsPrefixHitRate, Fmt.percent(hitRate),
                                        Fmt.int(engine?.prefixHitsTotal), Fmt.int(engine?.prefixQueriesTotal))
                                ).font(.callout.monospacedDigit())
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }

                    HStack {
                        Text(Loc.format("%1$@:", Strings.modelsCapabilities)).font(.caption).foregroundStyle(.secondary)
                        let caps = capabilities()
                        if caps.isEmpty { Text(Strings.none) } else { ForEach(caps, id: \.self) { Tag(text: $0) } }
                    }

                    FitLine(model: model)

                    if store.offersThinking(model) { ThinkingRow(model: model, store: store) }

                    ActionsRow(model: model, store: store)

                    if let failure = store.failures[model.id] {
                        HStack {
                            Text(
                                Loc.format(
                                    "%1$@ %2$@", Strings.modelsActionFailed(action: failure.action.title),
                                    failure.message))
                            Text(failure.code).font(.caption.monospaced()).foregroundStyle(.secondary)
                            Spacer()
                            Button {
                                store.dismissFailure(model.id)
                            } label: {
                                Image(systemName: "xmark")
                            }
                            .buttonStyle(.borderless).accessibilityLabel(Strings.dismiss)
                        }
                        .padding(8)
                        .background(Color.red.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(model.id)
    }

    private func capabilities() -> [String] {
        if !model.kind.servesChat { return model.capabilitySummary }
        var list: [String] = []
        if model.capabilities.chatTemplate { list.append(Strings.capChatTemplate) }
        if model.capabilities.thinking { list.append(Strings.capThinking) }
        if model.capabilities.toolCalling { list.append(Strings.capToolCalling) }
        if model.kind == .vision { list.insert(contentsOf: model.capabilitySummary, at: 0) }
        return list
    }
}

struct ActionsRow: View {
    let model: Model
    let store: ModelsViewModel

    var body: some View {
        let availability = store.actions(for: model)
        let busy = store.pending[model.id] != nil
        let enabled: (ModelAction) -> Bool = { availability.allows($0) && !busy }
        HStack {
            Button {
                Task { await store.load(model.id) }
            } label: {
                Label(Strings.actionLoad, systemImage: "play.fill")
            }
            .disabled(!enabled(.load)).help(Strings.hintLoad)
            Button {
                store.requestUnload(model.id)
            } label: {
                Label(Strings.actionUnload, systemImage: "stop.fill")
            }
            .disabled(!enabled(.unload)).help(Strings.hintUnload)
            Button {
                Task { await store.togglePin(model) }
            } label: {
                Label(
                    model.pinned ? Strings.actionUnpin : Strings.actionPin,
                    systemImage: model.pinned ? "pin.slash" : "pin")
            }
            .disabled(!enabled(.pin)).help(Strings.hintPin)
            Button {
                Task { await store.makeDefault(model.id) }
            } label: {
                Label(Strings.actionDefault, systemImage: "star")
            }
            .disabled(!enabled(.default)).help(Strings.hintDefault)
            Button {
                store.requestActivate(model.id)
            } label: {
                Label(Strings.actionActivate, systemImage: "bolt.fill")
            }
            .buttonStyle(.borderedProminent)
            .disabled(!enabled(.activate)).help(Strings.hintActivate)
        }
        .accessibilityElement(children: .contain)
    }
}

/// Sets how much the model thinks by default; the gateway reads it when the server starts.
private struct ThinkingRow: View {
    let model: Model
    let store: ModelsViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Picker(
                "Thinking",
                selection: Binding(
                    get: { store.thinking(for: model) }, set: { store.setThinking($0, for: model) })
            ) {
                ForEach(ThinkingChoice.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.menu).fixedSize()
            Text("Models without a thinking mode ignore this. Takes effect when the server starts.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

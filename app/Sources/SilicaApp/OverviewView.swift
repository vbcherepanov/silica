import Charts
import SilicaKit
import SwiftUI

struct OverviewView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let live = app.live
        ScrollView {
            if let overview = live.overview {
                content(overview, live: live)
                    .padding(16)
            } else if live.unauthorized {
                StateMessage(kind: .error, title: Strings.signInTitle, detail: Strings.signInIntro)
            } else if let error = live.loadError {
                StateMessage(
                    kind: .error, title: Strings.loadFailed, detail: error,
                    actions: [(Strings.retry, { Task { await app.live.restart() } })])
            } else {
                StateMessage(kind: .loading, title: Strings.overviewLoading)
            }
        }
    }

    @ViewBuilder
    private func content(_ overview: Overview, live: LiveViewModel) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Panel {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 200), alignment: .topLeading)], alignment: .leading,
                    spacing: 12
                ) {
                    FactRow(
                        title: Strings.overviewVersion,
                        value: overview.version.isEmpty ? Strings.none : overview.version)
                    FactRow(title: Strings.overviewUptime, value: Fmt.duration(overview.uptimeMs))
                    FactRow(
                        title: Strings.overviewHost,
                        value:
                            Loc.format(
                                "%1$@ · %2$@", overview.host.chip.isEmpty ? Strings.none : overview.host.chip,
                                Fmt.bytes(overview.host.memoryTotalBytes))
                    )
                    VStack(alignment: .leading, spacing: 2) {
                        Text(Strings.overviewDefaultModel).font(.caption).foregroundStyle(.secondary)
                        if let name = overview.defaultModel {
                            Button(name) { app.selection = .models }
                                .buttonStyle(.link).font(.body.monospaced())
                        } else {
                            Text(Strings.none)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    FactRow(
                        title: Strings.overviewRequestsTotal,
                        value:
                            Loc.format(
                                "%1$@ (%2$@)", Fmt.int(overview.totals.requestsTotal),
                                Strings.overviewErrors(overview.totals.errorsTotal))
                    )
                    FactRow(
                        title: Strings.overviewTokensTotal,
                        value:
                            Loc.format(
                                "%1$@ / %2$@", Fmt.int(overview.totals.promptTokensTotal),
                                Fmt.int(overview.totals.generationTokensTotal))
                    )
                }
            }

            MemorySection(memory: overview.memory, models: app.models.models)

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 12)], spacing: 12) {
                StatTile(
                    title: Strings.overviewRunning, value: Fmt.int(overview.totals.running), points: live.history,
                    pick: { Double($0.running) })
                StatTile(
                    title: Strings.overviewWaiting, value: Fmt.int(overview.totals.waiting), points: live.history,
                    pick: { Double($0.waiting) })
                StatTile(
                    title: Strings.overviewTokensPerSecond, value: Fmt.plainRate(overview.totals.tokensPerSecond),
                    unit: Strings.tokensPerSecondUnit, points: live.history, pick: { $0.tokensPerSecond })
                StatTile(
                    title: Strings.overviewRequestsPerSecond, value: Fmt.plainRate(overview.totals.requestsPerSecond),
                    unit: Strings.requestsPerSecondUnit, points: live.history, pick: { $0.requestsPerSecond })
            }
            Text(Strings.overviewWindow).font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct MemorySection: View {
    let memory: MemoryInfo
    let models: [Model]

    var body: some View {
        let figures = MemoryFigures(memory)
        let segments = MemoryBreakdown.segments(of: models)
        Panel {
            VStack(alignment: .leading, spacing: 12) {
                Text(Strings.overviewMemory).font(.headline)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 160), alignment: .topLeading)], alignment: .leading) {
                    FactRow(title: Strings.overviewMemoryLimit, value: Fmt.bytes(memory.limitBytes))
                    FactRow(
                        title: Strings.overviewMemoryReserved,
                        value:
                            Loc.format(
                                "%1$@ (%2$@)", Fmt.bytes(memory.reservedBytes),
                                Fmt.percent(Fmt.ratio(memory.reservedBytes, memory.limitBytes)))
                    )
                    FactRow(title: Strings.overviewMemoryActive, value: Fmt.bytes(memory.engineActiveBytes))
                    FactRow(
                        title: Strings.overviewMemoryFree,
                        value: Fmt.bytes(max(memory.limitBytes - memory.reservedBytes, 0)))
                }
                Chart {
                    ForEach(segments) { segment in
                        BarMark(x: .value("Reserved", segment.bytes), y: .value("Memory", ""), height: 22)
                            .foregroundStyle(by: .value("Model", segment.id))
                    }
                    RuleMark(x: .value("Active", min(memory.engineActiveBytes, memory.limitBytes)))
                        .foregroundStyle(.primary)
                        .lineStyle(StrokeStyle(lineWidth: 2))
                    RuleMark(x: .value("Limit", max(memory.limitBytes, 1)))
                        .foregroundStyle(.red)
                        .lineStyle(StrokeStyle(lineWidth: 2, dash: [4, 3]))
                        .annotation(position: .top, alignment: .trailing, spacing: 2) {
                            Text(Loc.format("Limit %1$@", Fmt.bytes(memory.limitBytes))).font(.caption2)
                                .foregroundStyle(.red)
                        }
                }
                .chartXScale(domain: 0...max(memory.limitBytes, 1))
                .chartYAxis(.hidden)
                .chartXAxis {
                    AxisMarks(position: .bottom, values: MemoryAxis.ticks(limit: memory.limitBytes)) { value in
                        AxisGridLine()
                        AxisValueLabel { if let bytes = value.as(Int.self) { Text(Fmt.bytes(bytes)) } }
                    }
                }
                .chartLegend(position: .bottom, alignment: .leading)
                .frame(height: 90)
                .accessibilityLabel(
                    Strings.overviewMemorySummary(
                        reserved: Fmt.bytes(memory.reservedBytes), limit: Fmt.bytes(memory.limitBytes),
                        active: Fmt.bytes(memory.engineActiveBytes)))
                Text(Strings.overviewMemoryActiveHint).font(.caption).foregroundStyle(.secondary)
                if segments.isEmpty { Text(Strings.overviewMemoryNoModels).foregroundStyle(.secondary) }
                Divider()
                HStack(alignment: .top, spacing: 24) {
                    PressureGauge(
                        label: Strings.overviewMemoryInUse, used: figures.footprintBytes, limit: figures.limitBytes,
                        valueText: Usage.text(used: figures.footprintBytes, limit: figures.limitBytes),
                        hint: Strings.overviewMemoryInUseHint, offText: Strings.none)
                    PressureGauge(
                        label: Strings.overviewSwap, used: figures.swappedBytes, limit: figures.swapLimitBytes,
                        valueText: Usage.text(used: figures.swappedBytes, limit: figures.swapLimitBytes),
                        hint: Strings.overviewSwapHint,
                        offText:
                            Loc.format(
                                "%1$@ %2$@", Strings.overviewSwapOff,
                                Strings.overviewSwapUsed(Fmt.bytes(figures.swappedBytes))))
                }
            }
        }
    }
}

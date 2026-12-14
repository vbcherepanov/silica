import SilicaKit
import SwiftUI

/// Downloads under way and finished: progress, speed, remaining time, and the controls the server allows.
struct DownloadsPanel: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let downloads = app.downloads
        @Bindable var bindable = downloads
        if !downloads.downloads.isEmpty || downloads.availability != .ready {
            Panel {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(Loc.tr("Downloads"), systemImage: "arrow.down.circle").font(.headline)
                            .accessibilityAddTraits(.isHeader)
                        Spacer()
                        if downloads.hasFinished {
                            Button(Loc.tr("Clear finished")) { Task { await downloads.clearFinished() } }
                                .controlSize(.small)
                                .help(Loc.tr("Forget the finished downloads. Installed models stay."))
                        }
                    }
                    switch downloads.availability {
                    case .unreachable(let reason), .failed(let reason):
                        Banner(
                            text: reason, tone: .warn,
                            action: (Strings.retry, { Task { await downloads.refresh() } }))
                    case .unsupported:
                        Banner(text: HubError.unsupported.errorDescription ?? "", tone: .warn)
                    case .unknown, .ready: EmptyView()
                    }
                    ForEach(downloads.ordered) { download in
                        DownloadRow(download: download)
                        if download.id != downloads.ordered.last?.id { Divider() }
                    }
                }
            }
            .confirmationDialog(
                Text(bindable.cancelRequest.map { Loc.format("Cancel the download of %1$@?", $0.name) } ?? ""),
                isPresented: Binding(
                    get: { bindable.cancelRequest != nil }, set: { if !$0 { bindable.dismissCancel() } }),
                presenting: bindable.cancelRequest
            ) { _ in
                Button(Loc.tr("Cancel download"), role: .destructive) { Task { await downloads.confirmCancel() } }
                Button(Loc.tr("Keep downloading"), role: .cancel) { downloads.dismissCancel() }
            } message: { _ in
                Text(Loc.tr("The files received so far are deleted."))
            }
        }
    }
}

struct DownloadRow: View {
    @Environment(AppModel.self) private var app
    let download: Download

    var body: some View {
        let downloads = app.downloads
        let busy = downloads.pending.contains(download.id)
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(download.name).font(.body.weight(.medium)).lineLimit(1).truncationMode(.middle)
                if let variant = download.variant, !variant.isEmpty { Tag(text: variant) }
                StateBadge(label: DownloadText.state(download), tone: DownloadText.tone(download))
                Spacer()
                controls(busy: busy)
            }
            Text(download.repo).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            if showsProgress {
                progress
                HStack(spacing: 10) {
                    Text(DownloadText.bytes(download)).monospacedDigit()
                    if let speed = DownloadText.speed(download) { Text(speed).monospacedDigit() }
                    if let eta = DownloadText.eta(download) { Text(eta).monospacedDigit() }
                    if download.filesTotal > 0 {
                        Text(Loc.format("%1$lld of %2$lld files", download.filesDone, download.filesTotal))
                    }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            if download.state == .failed {
                Text(DownloadText.failure(download.error)).font(.callout).foregroundStyle(.red)
                    .textSelection(.enabled)
            }
            if let message = downloads.failures[download.id] {
                Banner(
                    text: message, tone: .danger,
                    action: (Strings.dismiss, { downloads.dismissFailure(download.id) }))
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var showsProgress: Bool {
        switch download.state {
        case .running, .paused, .queued: true
        case .failed: download.doneBytes > 0
        case .completed, .cancelled, .unknown: false
        }
    }

    @ViewBuilder private var progress: some View {
        let spoken = DownloadText.spoken(download)
        if let ratio = DownloadText.progress(download) {
            ProgressView(value: ratio)
                .tint(DownloadText.tone(download) == .danger ? Color.red : Color.accentColor)
                .accessibilityLabel(Loc.format("Download progress of %1$@", download.name))
                .accessibilityValue(spoken)
        } else {
            ProgressView().progressViewStyle(.linear)
                .accessibilityLabel(Loc.format("Download progress of %1$@", download.name))
                .accessibilityValue(spoken)
        }
    }

    @ViewBuilder private func controls(busy: Bool) -> some View {
        let downloads = app.downloads
        HStack(spacing: 6) {
            switch download.state {
            case .running, .queued:
                Button(Loc.tr("Pause")) { Task { await downloads.pause(download.id) } }
                Button(Loc.tr("Cancel")) { downloads.requestCancel(download) }
            case .paused:
                Button(Loc.tr("Resume")) { Task { await downloads.resume(download.id) } }
                Button(Loc.tr("Cancel")) { downloads.requestCancel(download) }
            case .failed:
                Button(Strings.retry) { Task { await downloads.retry(download.id) } }
                Button(Loc.tr("Cancel")) { downloads.requestCancel(download) }
            case .completed:
                if let served = app.models.models.first(where: { $0.id == download.installedAs }) {
                    LibraryActions(model: served, store: app.models)
                }
                Button(Loc.tr("Remove")) { Task { await downloads.remove(download.id) } }
                    .help(Loc.tr("Forget this download. The installed model stays."))
            case .cancelled, .unknown:
                Button(Loc.tr("Remove")) { Task { await downloads.remove(download.id) } }
            }
        }
        .controlSize(.small)
        .disabled(busy)
        .accessibilityElement(children: .contain)
    }
}

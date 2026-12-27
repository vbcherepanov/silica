import AppKit
import SilicaKit
import SwiftUI
import UniformTypeIdentifiers

/// "Try": one tab per kind of model, all talking to the public API of this server with the app's own token.
struct TryView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var tryOut = app.tryOut
        VStack(spacing: 0) {
            Picker("Kind", selection: $tryOut.kind) {
                ForEach(ModelKind.tryable, id: \.self) { kind in
                    Label(kind.title, systemImage: kind.symbolName).tag(kind)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .padding(12)
            Divider()
            if tryOut.kind != .chat, tryOut.modelCount(for: tryOut.kind) == 0 {
                StateMessage(
                    kind: .empty, title: Loc.tr("No model of this kind"),
                    detail: Loc.format(
                        "Put a %1$@ model in a model folder and rescan; it appears here once the server has found it.",
                        tryOut.kind.title))
            } else {
                switch tryOut.kind {
                case .embedding: EmbeddingPanel(model: tryOut.embedding)
                case .rerank: RerankPanel(model: tryOut.rerank)
                case .asr: TranscribePanel(model: tryOut.transcribe)
                case .tts: SpeechPanel(model: tryOut.speech)
                case .image: ImagePanel(model: tryOut.image)
                case .separation: SeparatePanel(model: tryOut.separate)
                default: ChatView()
                }
            }
        }
        .onDisappear { app.tryOut.leave() }
        .onChange(of: tryOut.kind) { _, _ in app.tryOut.leave() }
    }
}

// MARK: - Shared pieces

private struct TryModelPicker: View {
    let choices: [Model]
    @Binding var selection: String

    var body: some View {
        Picker("Model", selection: $selection) {
            Text("auto (first model of this kind)").tag("auto")
            ForEach(choices, id: \.id) { Text($0.id).tag($0.id) }
        }
        .frame(maxWidth: 420)
    }
}

private struct TryRunBar: View {
    let title: String
    let status: TryStatus
    let canRun: Bool
    let run: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button(action: run) { Label(title, systemImage: "play.fill") }
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(!canRun)
                if status.sending { ProgressView().controlSize(.small) }
            }
            if let error = status.error { Banner(text: error, tone: .danger) }
            TokenNotice(needsToken: status.needsToken).padding(.horizontal, -12)
        }
    }
}

private struct TryFacts: View {
    let facts: [(String, String)]

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), alignment: .topLeading)], alignment: .leading, spacing: 8)
        {
            ForEach(facts.indices, id: \.self) { FactRow(title: facts[$0].0, value: facts[$0].1) }
        }
    }
}

private func fixed(_ value: Double, _ digits: Int = 2) -> String {
    value.formatted(.number.precision(.fractionLength(digits)).locale(Loc.locale))
}

private func timeText(_ seconds: Double) -> String { Fmt.duration(seconds * 1000) }

private func limitLine(_ parts: [String]) -> some View {
    Text(parts.joined(separator: " · ")).font(.caption).foregroundStyle(.secondary)
}

// MARK: - Embeddings

private struct EmbeddingPanel: View {
    @Bindable var model: EmbeddingTryViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                TryModelPicker(choices: model.choices, selection: $model.model)
                if let limits = model.limits {
                    limitLine(model.choices.isEmpty ? [] : summary(limits))
                }
                Text(
                    "Enter two to five short texts. The grid shows how close their meanings are, from 0 (unrelated) to 1 (the same)."
                )
                .font(.callout).foregroundStyle(.secondary)
                ForEach(model.texts.indices, id: \.self) { index in
                    HStack {
                        TextField(Loc.format("Text %1$lld", index + 1), text: $model.texts[index], axis: .vertical)
                            .lineLimit(1...3)
                            .textFieldStyle(.roundedBorder)
                        Button {
                            model.removeText(at: index)
                        } label: {
                            Image(systemName: "minus.circle")
                        }
                        .buttonStyle(.borderless).disabled(!model.canRemove)
                        .accessibilityLabel(Loc.format("Remove text %1$lld", index + 1))
                    }
                }
                Button("Add a text") { model.addText() }.disabled(!model.canAdd)
                TryRunBar(title: Loc.tr("Compare"), status: model.status, canRun: model.canRun) {
                    Task { await model.run() }
                }
                if let result = model.result { EmbeddingResultView(result: result) }
            }
            .padding(16)
        }
    }

    private func summary(_ limits: EmbeddingLimits) -> [String] {
        var parts: [String] = []
        if limits.dimensions > 0 { parts.append(Loc.format("%lld dimensions", limits.dimensions)) }
        if limits.maxBatch > 0 { parts.append(Loc.format("Texts per request: up to %lld", limits.maxBatch)) }
        return parts
    }
}

private struct EmbeddingResultView: View {
    let result: EmbeddingTryResult

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                TryFacts(facts: [
                    (Loc.tr("Dimensions"), Fmt.int(result.dimensions)),
                    (Loc.tr("Time"), timeText(result.seconds)),
                    (Loc.tr("Tokens"), Fmt.int(result.promptTokens)),
                    (Loc.tr("Model"), result.model),
                ])
                Grid(horizontalSpacing: 4, verticalSpacing: 4) {
                    GridRow {
                        Color.clear.frame(width: 24, height: 1)
                        ForEach(result.texts.indices, id: \.self) { column in
                            Text(verbatim: "\(column + 1)").font(.caption.weight(.semibold)).frame(width: 64)
                        }
                    }
                    ForEach(result.texts.indices, id: \.self) { row in
                        GridRow {
                            Text(verbatim: "\(row + 1)").font(.caption.weight(.semibold)).frame(width: 24)
                            ForEach(result.texts.indices, id: \.self) { column in
                                let value = result.matrix[row][column]
                                Text(fixed(value))
                                    .font(.callout.monospacedDigit())
                                    .frame(width: 64, height: 28)
                                    .background(
                                        Color.accentColor.opacity(max(value, 0) * 0.55),
                                        in: RoundedRectangle(cornerRadius: 4)
                                    )
                                    .overlay(RoundedRectangle(cornerRadius: 4).stroke(.separator))
                            }
                        }
                    }
                }
                .accessibilityElement(children: .contain)
                .accessibilityLabel(Loc.tr("Similarity of the texts"))
                ForEach(result.texts.indices, id: \.self) { index in
                    Text(Loc.format("%1$lld: %2$@", index + 1, result.texts[index]))
                        .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                }
            }
        }
    }
}

// MARK: - Rerank

private struct RerankPanel: View {
    @Bindable var model: RerankTryViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                TryModelPicker(choices: model.choices, selection: $model.model)
                if let most = model.limits?.maxDocuments, most > 0 {
                    limitLine([Loc.format("Documents: up to %lld", most)])
                }
                Text(
                    "Write a question and some candidate passages. The model puts the passages in order of how well they answer it."
                )
                .font(.callout).foregroundStyle(.secondary)
                TextField("Query", text: $model.query, axis: .vertical).lineLimit(1...3).textFieldStyle(.roundedBorder)
                ForEach(model.documents.indices, id: \.self) { index in
                    HStack {
                        TextField(
                            Loc.format("Document %1$lld", index + 1), text: $model.documents[index], axis: .vertical
                        )
                        .lineLimit(1...4)
                        .textFieldStyle(.roundedBorder)
                        Button {
                            model.removeDocument(at: index)
                        } label: {
                            Image(systemName: "minus.circle")
                        }
                        .buttonStyle(.borderless).disabled(!model.canRemove)
                        .accessibilityLabel(Loc.format("Remove document %1$lld", index + 1))
                    }
                }
                Button("Add a document") { model.addDocument() }.disabled(!model.canAdd)
                TryRunBar(title: Loc.tr("Rank"), status: model.status, canRun: model.canRun) {
                    Task { await model.run() }
                }
                if let result = model.result {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            TryFacts(facts: [
                                (Loc.tr("Time"), timeText(result.seconds)),
                                (Loc.tr("Tokens"), Fmt.int(result.promptTokens)),
                                (Loc.tr("Model"), result.model),
                            ])
                            ForEach(Array(result.rows.enumerated()), id: \.element.id) { position, row in
                                HStack(alignment: .top, spacing: 10) {
                                    Text(verbatim: "\(position + 1)").font(.headline).frame(width: 22)
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(row.text).textSelection(.enabled)
                                        ProgressView(value: min(max(row.score, 0), 1))
                                            .accessibilityLabel(Loc.format("Score %1$@", fixed(row.score, 3)))
                                        Text(
                                            Loc.format(
                                                "Score %1$@ · was document %2$lld", fixed(row.score, 3), row.index + 1)
                                        )
                                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .padding(16)
        }
    }
}

// MARK: - Speech to text

private struct TranscribePanel: View {
    @Bindable var model: TranscribeTryViewModel
    @State private var dropTargeted = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                TryModelPicker(choices: model.choices, selection: $model.model)
                if let limits = model.limits { limitLine(summary(limits)) }
                Text(
                    "Choose an audio file, drop one here, or record from the microphone. The sound goes to this server only."
                )
                .font(.callout).foregroundStyle(.secondary)
                HStack {
                    Button {
                        if let url = AudioFileReader.choose() { load(url) }
                    } label: {
                        Label("Choose a file…", systemImage: "doc.badge.plus")
                    }
                    .disabled(model.recording)
                    if model.recording {
                        Button {
                            Task { await model.stopRecording() }
                        } label: {
                            Label("Stop recording", systemImage: "stop.circle.fill").foregroundStyle(.red)
                        }
                    } else {
                        Button {
                            Task { await model.startRecording() }
                        } label: {
                            Label("Record", systemImage: "mic.fill")
                        }
                        .disabled(model.status.sending)
                    }
                    if model.recording {
                        Label("Recording…", systemImage: "circle.fill").foregroundStyle(.red).font(.caption)
                    }
                }
                if let name = model.audioName {
                    HStack {
                        Image(systemName: "waveform")
                        Text(name).lineLimit(1).truncationMode(.middle)
                        if let duration = model.audioDuration {
                            Text(timeText(duration)).foregroundStyle(.secondary).monospacedDigit()
                        }
                        Button {
                            model.clearAudio()
                        } label: {
                            Image(systemName: "xmark.circle")
                        }
                        .buttonStyle(.borderless).accessibilityLabel(Loc.tr("Remove the audio"))
                    }
                    .padding(8)
                    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
                }
                languageField
                if model.limits?.timestamps == true {
                    Toggle("Show timestamps by segment", isOn: $model.wantSegments)
                }
                TryRunBar(title: Loc.tr("Transcribe"), status: model.status, canRun: model.canRun) {
                    Task { await model.run() }
                }
                if let result = model.result { TranscriptView(result: result) }
            }
            .padding(16)
        }
        .overlay {
            if dropTargeted { RoundedRectangle(cornerRadius: 10).stroke(Color.accentColor, lineWidth: 3).padding(6) }
        }
        .dropDestination(
            for: URL.self,
            action: { urls, _ in
                guard let url = urls.first else { return false }
                load(url)
                return true
            }, isTargeted: { dropTargeted = $0 })
    }

    @ViewBuilder private var languageField: some View {
        let languages = model.languages
        if !languages.isEmpty, languages.count <= 120 {
            Picker("Language", selection: $model.language) {
                Text(model.canDetectLanguage ? Loc.tr("Detect") : Loc.tr("Model default")).tag("")
                ForEach(languages, id: \.self) { Text(LanguageCode.nameWithCode($0)).tag($0) }
            }
            .frame(maxWidth: 360)
        } else {
            TextField("Language code (optional, for example en)", text: $model.language)
                .textFieldStyle(.roundedBorder).frame(maxWidth: 320)
        }
        if model.canTranslate {
            Picker("Task", selection: $model.task) {
                Text("Write what is said").tag(TranscribeTryViewModel.transcribeTask)
                Text("Translate to English").tag(TranscribeTryViewModel.translateTask)
            }
            .pickerStyle(.segmented).frame(maxWidth: 420)
        }
    }

    private func load(_ url: URL) {
        Task {
            if let loaded = await AudioFileReader.load(url) {
                model.setAudio(
                    loaded.data, name: loaded.name, fileExtension: loaded.fileExtension, duration: loaded.duration)
            }
        }
    }

    private func summary(_ limits: SpeechRecognitionLimits) -> [String] {
        var parts: [String] = []
        if limits.maxAudioSeconds > 0 {
            parts.append(Loc.format("Audio: up to %1$@", timeText(limits.maxAudioSeconds)))
        }
        if limits.maxAudioBytes > 0 { parts.append(Loc.format("File: up to %1$@", Fmt.bytes(limits.maxAudioBytes))) }
        if !limits.formats.isEmpty { parts.append(limits.formats.joined(separator: ", ")) }
        if !limits.languages.isEmpty {
            parts.append(Loc.format("Languages: %1$@", LanguageCode.summary(limits.languages)))
        }
        return parts
    }
}

private struct TranscriptView: View {
    let result: TranscribeTryResult

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                TryFacts(facts: facts)
                Text(result.text.isEmpty ? Loc.tr("(nothing recognised)") : result.text)
                    .textSelection(.enabled)
                if !result.segments.isEmpty {
                    Divider()
                    ForEach(result.segments.indices, id: \.self) { index in
                        let segment = result.segments[index]
                        HStack(alignment: .top) {
                            Text(verbatim: "\(timeText(segment.start)) – \(timeText(segment.end))")
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                .frame(width: 120, alignment: .leading)
                            Text(segment.text).textSelection(.enabled)
                        }
                    }
                }
            }
        }
    }

    private var facts: [(String, String)] {
        var list: [(String, String)] = [
            (Loc.tr("Audio"), result.audioSeconds.map(timeText) ?? Strings.none),
            (Loc.tr("Time"), timeText(result.seconds)),
        ]
        if let factor = result.realTimeFactor {
            list.append((Loc.tr("Real-time factor"), fixed(factor, 3)))
            if factor > 0 { list.append((Loc.tr("Faster than real time"), Loc.format("%1$@×", fixed(1 / factor, 1)))) }
        }
        list.append((Loc.tr("Language"), result.language.map(LanguageCode.nameWithCode) ?? Strings.none))
        return list
    }
}

// MARK: - Voice separation

private struct SeparatePanel: View {
    @Bindable var model: SeparateTryViewModel
    @State private var dropTargeted = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                TryModelPicker(choices: model.choices, selection: $model.model)
                if let limits = model.limits { limitLine(summary(limits)) }
                Text(
                    "Choose an audio file or drop one here. The model splits the voices into one recording per speaker and checks whether they overlap. The sound goes to this server only."
                )
                .font(.callout).foregroundStyle(.secondary)
                Button {
                    if let url = AudioFileReader.choose() { load(url) }
                } label: {
                    Label("Choose a file…", systemImage: "doc.badge.plus")
                }
                if let name = model.audioName {
                    HStack {
                        Image(systemName: "waveform")
                        Text(name).lineLimit(1).truncationMode(.middle)
                        if let duration = model.audioDuration {
                            Text(timeText(duration)).foregroundStyle(.secondary).monospacedDigit()
                        }
                        Button {
                            model.clearAudio()
                        } label: {
                            Image(systemName: "xmark.circle")
                        }
                        .buttonStyle(.borderless).accessibilityLabel(Loc.tr("Remove the audio"))
                    }
                    .padding(8)
                    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
                }
                TryRunBar(title: Loc.tr("Separate"), status: model.status, canRun: model.canRun) {
                    Task { await model.run() }
                }
                if let result = model.result {
                    SeparationResultView(result: result, model: model)
                }
            }
            .padding(16)
        }
        .overlay {
            if dropTargeted { RoundedRectangle(cornerRadius: 10).stroke(Color.accentColor, lineWidth: 3).padding(6) }
        }
        .dropDestination(
            for: URL.self,
            action: { urls, _ in
                guard let url = urls.first else { return false }
                load(url)
                return true
            }, isTargeted: { dropTargeted = $0 })
    }

    private func load(_ url: URL) {
        Task {
            if let loaded = await AudioFileReader.load(url) {
                model.setAudio(
                    loaded.data, name: loaded.name, fileExtension: loaded.fileExtension, duration: loaded.duration)
            }
        }
    }

    private func summary(_ limits: SpeechSeparationLimits) -> [String] {
        var parts: [String] = []
        if limits.speakers > 0 { parts.append(Loc.format("%lld speakers", limits.speakers)) }
        if limits.maxAudioSeconds > 0 {
            parts.append(Loc.format("Audio: up to %1$@", timeText(limits.maxAudioSeconds)))
        }
        if limits.maxAudioBytes > 0 { parts.append(Loc.format("File: up to %1$@", Fmt.bytes(limits.maxAudioBytes))) }
        if !limits.formats.isEmpty { parts.append(limits.formats.joined(separator: ", ")) }
        return parts
    }
}

private struct SeparationResultView: View {
    let result: SeparationTryResult
    @Bindable var model: SeparateTryViewModel
    @State private var saveError: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Panel {
                VStack(alignment: .leading, spacing: 10) {
                    TryFacts(facts: facts)
                    if result.sources.isEmpty {
                        Text("(no voices were separated)").foregroundStyle(.secondary)
                    }
                    ForEach(result.sources) { source in sourceRow(source) }
                    if let saveError { Banner(text: saveError, tone: .danger) }
                }
            }
            overlapPanel
        }
    }

    private func sourceRow(_ source: SeparatedSource) -> some View {
        HStack {
            Text(Loc.format("Speaker %1$lld", source.speaker + 1)).frame(minWidth: 90, alignment: .leading)
            if model.playingSpeaker == source.speaker {
                Button {
                    model.stopPlayback()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
            } else {
                Button {
                    model.play(speaker: source.speaker)
                } label: {
                    Label("Play", systemImage: "play.fill")
                }
            }
            Button {
                saveError = WAVSaver.save(source.wav, suggestedName: "speaker-\(source.speaker + 1).wav")
            } label: {
                Label("Save as WAV…", systemImage: "square.and.arrow.down")
            }
            Text(Loc.format("Speaking: %1$@", timeText(source.activeSeconds))).foregroundStyle(.secondary)
                .monospacedDigit()
            if let decibels = SeparationTryResult.decibels(rms: source.rms) {
                Text(Loc.format("Level: %1$@ dB", fixed(decibels, 1))).foregroundStyle(.secondary).monospacedDigit()
            }
        }
    }

    private var overlapPanel: some View {
        Panel {
            VStack(alignment: .leading, spacing: 8) {
                Label(
                    result.verdict.title,
                    systemImage: result.verdict == .detected ? "exclamationmark.triangle" : "checkmark.circle")
                if result.verdict != .unknown {
                    TryFacts(facts: overlapFacts)
                }
                ForEach(result.overlap.segments.indices, id: \.self) { index in
                    let segment = result.overlap.segments[index]
                    Text(verbatim: "\(timeText(segment.start)) – \(timeText(segment.end))")
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var overlapFacts: [(String, String)] {
        var list: [(String, String)] = [
            (Loc.tr("Overlap"), timeText(result.overlap.overlapSeconds)),
            (Loc.tr("Both speaking"), timeText(result.overlap.bothActiveSeconds)),
        ]
        if let correlation = result.overlap.medianCorrelation {
            list.append((Loc.tr("Median correlation"), fixed(correlation)))
        }
        return list
    }

    private var facts: [(String, String)] {
        var list: [(String, String)] = [
            (Loc.tr("Audio"), result.audioSeconds.map(timeText) ?? Strings.none),
            (Loc.tr("Time"), timeText(result.seconds)),
        ]
        if let factor = result.realTimeFactor { list.append((Loc.tr("Real-time factor"), fixed(factor, 3))) }
        if let gain = result.gain { list.append((Loc.tr("Gain"), Loc.format("%1$@×", fixed(gain)))) }
        return list
    }
}

// MARK: - Text to speech

private struct SpeechPanel: View {
    @Bindable var model: SpeechTryViewModel
    @State private var saveError: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                TryModelPicker(choices: model.choices, selection: $model.model)
                if let limits = model.limits {
                    limitLine(
                        [
                            limits.voices.isEmpty ? "" : Loc.format("%lld voices", limits.voices.count),
                            model.languages.isEmpty
                                ? "" : Loc.format("Languages: %1$@", LanguageCode.summary(model.languages)),
                            limits.maxInputChars > 0 ? Loc.format("%lld characters", limits.maxInputChars) : "",
                        ].filter { !$0.isEmpty })
                }
                TextEditor(text: $model.text)
                    .font(.body)
                    .frame(minHeight: 110, maxHeight: 200)
                    .padding(4)
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(.separator))
                    .accessibilityLabel(Loc.tr("Text to speak"))
                if let mismatch = model.mismatch { mismatchBanner(mismatch) }
                if model.cloning != nil { VoiceSourcePanel(model: model) }
                HStack {
                    if !model.languages.isEmpty {
                        Picker("Language", selection: $model.language) {
                            Text(automaticTitle).tag("")
                            ForEach(model.languages, id: \.self) { Text(LanguageCode.nameWithCode($0)).tag($0) }
                        }
                        .frame(maxWidth: 300)
                    }
                    if !model.voiceOptions.isEmpty, model.source == .builtIn {
                        Picker("Voice", selection: $model.voice) {
                            Text("Default").tag("")
                            ForEach(model.voiceOptions) { Text($0.title).tag($0.id) }
                        }
                        .frame(maxWidth: 360)
                    }
                    Spacer()
                    Text(Loc.format("%lld characters", model.text.count)).font(.caption).foregroundStyle(.secondary)
                }
                if let bounds = model.speedBounds {
                    HStack {
                        Text("Speed")
                        Slider(value: $model.speed, in: bounds, step: 0.05).frame(width: 200)
                        Text(Loc.format("%1$@×", fixed(model.speed))).monospacedDigit()
                    }
                }
                speakBar
                if let result = model.result {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            TryFacts(facts: facts(result))
                            HStack {
                                if model.playing {
                                    Button {
                                        model.stopPlayback()
                                    } label: {
                                        Label("Stop", systemImage: "stop.fill")
                                    }
                                } else {
                                    Button {
                                        model.play()
                                    } label: {
                                        Label("Play", systemImage: "play.fill")
                                    }
                                }
                                Button {
                                    saveError = WAVSaver.save(result.wav)
                                } label: {
                                    Label("Save as WAV…", systemImage: "square.and.arrow.down")
                                }
                            }
                            if let saveError { Banner(text: saveError, tone: .danger) }
                        }
                    }
                }
            }
            .padding(16)
        }
    }

    private var speakBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                if model.status.sending || model.playing {
                    Button {
                        model.stop()
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                    }
                    .keyboardShortcut(.escape, modifiers: [])
                } else {
                    Button {
                        model.start()
                    } label: {
                        Label("Speak", systemImage: "play.fill")
                    }
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(!model.canRun)
                }
                Toggle("Play when ready", isOn: $model.autoplay).toggleStyle(.checkbox)
                if model.status.sending { ProgressView().controlSize(.small) }
                if model.status.sending {
                    Text(
                        model.firstSoundSeconds == nil
                            ? Loc.tr("Waiting for the first sound…")
                            : Loc.format("Sound received: %1$@", timeText(model.heardSeconds))
                    )
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            if let error = model.status.error { Banner(text: error, tone: .danger) }
            TokenNotice(needsToken: model.status.needsToken).padding(.horizontal, -12)
        }
    }

    private var automaticTitle: String {
        if let code = model.effectiveLanguage, model.language.isEmpty {
            return Loc.format("Automatic (%1$@)", LanguageCode.name(code))
        }
        return Loc.tr("Automatic")
    }

    private func mismatchBanner(_ mismatch: SpeechTryViewModel.LanguageMismatch) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Banner(
                text: Loc.format(
                    "The text looks %1$@, but %2$@ speaks only: %3$@. It will be read with a voice of another language.",
                    LanguageCode.name(mismatch.detected), mismatch.model,
                    LanguageCode.summary(mismatch.spoken, limit: 12)
                ))
            if mismatch.alternatives.isEmpty {
                Text("No installed speech model lists this language.").font(.caption).foregroundStyle(.secondary)
            } else {
                HStack {
                    Text("Models that speak it:").font(.caption).foregroundStyle(.secondary)
                    ForEach(mismatch.alternatives, id: \.self) { id in
                        Button(Loc.format("Use %1$@", id)) { model.use(model: id) }
                    }
                }
            }
        }
    }

    private func facts(_ result: SpeechTryResult) -> [(String, String)] {
        var list: [(String, String)] = [
            (Loc.tr("Audio"), result.audioSeconds.map(timeText) ?? Strings.none),
            (Loc.tr("Time"), timeText(result.seconds)),
        ]
        if let first = result.timeToFirstAudio { list.append((Loc.tr("To the first sound"), timeText(first))) }
        list.append((Loc.tr("Size"), Fmt.bytes(result.wav.count)))
        if let factor = result.realTimeFactor { list.append((Loc.tr("Speed"), RealTime.words(factor))) }
        return list
    }
}

// MARK: - Voice sample

/// Chooses where a cloned voice comes from: a sample sent with the request, or a voice kept on the server.
private struct VoiceSourcePanel: View {
    @Bindable var model: SpeechTryViewModel
    @State private var naming = false
    @State private var voiceName = ""
    @State private var pendingDelete: StoredVoice?

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                Text("Voice").font(.headline)
                Picker("Voice source", selection: $model.source) {
                    if !model.referenceRequired { Text("Built-in voice").tag(SpeechTryViewModel.VoiceSource.builtIn) }
                    Text("Voice sample").tag(SpeechTryViewModel.VoiceSource.sample)
                    Text("Stored voice").tag(SpeechTryViewModel.VoiceSource.stored)
                }
                .pickerStyle(.segmented).labelsHidden().frame(maxWidth: 520)
                if model.referenceRequired {
                    Text("This model speaks only with a voice sample or a stored voice.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                switch model.source {
                case .builtIn: EmptyView()
                case .sample: sampleControls
                case .stored: storedControls
                }
                Text("Clone only a voice whose owner has agreed to it.").font(.caption).foregroundStyle(.secondary)
            }
        }
        .task { await model.refreshVoices() }
        .alert(Loc.tr("Name of the voice"), isPresented: $naming) {
            TextField("Name", text: $voiceName)
            Button("Save") { Task { await model.saveSample(as: voiceName) } }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Letters, digits, dots, dashes and underscores; up to 64 characters.")
        }
        .confirmationDialog(
            Loc.format("Delete the voice “%1$@”?", pendingDelete?.name ?? ""), isPresented: deleting,
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) {
                if let voice = pendingDelete { Task { await model.deleteVoice(voice) } }
            }
        } message: {
            Text("The sample is removed from the server. This cannot be undone.")
        }
    }

    private var deleting: Binding<Bool> {
        Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } })
    }

    @ViewBuilder private var sampleControls: some View {
        if let limits = model.cloning {
            Text(sampleLimits(limits)).font(.caption).foregroundStyle(.secondary)
        }
        HStack {
            Button {
                if let url = AudioFileReader.choose() { load(url) }
            } label: {
                Label("Choose a file…", systemImage: "doc.badge.plus")
            }
            .disabled(model.recordingSample)
            if model.recordingSample {
                Button {
                    Task { await model.stopSampleRecording() }
                } label: {
                    Label("Stop recording", systemImage: "stop.circle.fill").foregroundStyle(.red)
                }
            } else {
                Button {
                    Task { await model.startSampleRecording() }
                } label: {
                    Label("Record", systemImage: "mic.fill")
                }
            }
        }
        if let sample = model.sample {
            HStack {
                Image(systemName: "waveform")
                Text(sample.name).lineLimit(1).truncationMode(.middle)
                if let duration = sample.duration {
                    Text(timeText(duration)).foregroundStyle(.secondary).monospacedDigit()
                }
                Button {
                    model.clearSample()
                } label: {
                    Image(systemName: "xmark.circle")
                }
                .buttonStyle(.borderless).accessibilityLabel(Loc.tr("Remove the audio"))
                Spacer()
                Button("Keep as a voice…") {
                    voiceName = ""
                    naming = true
                }
            }
        }
        if model.showsTranscript {
            TextField(
                model.transcriptMode == "required"
                    ? Loc.tr("What the sample says (required)") : Loc.tr("What the sample says (optional)"),
                text: $model.referenceText
            )
            .textFieldStyle(.roundedBorder)
        }
    }

    @ViewBuilder private var storedControls: some View {
        if model.stored.isEmpty {
            Text("No stored voices yet. Choose a sample and press “Keep as a voice…”.")
                .font(.callout).foregroundStyle(.secondary)
        } else {
            Picker("Stored voice", selection: $model.storedVoice) {
                Text("Choose…").tag("")
                ForEach(model.stored) { voice in
                    Text(voice.durationSeconds.map { "\(voice.name) · \(timeText($0))" } ?? voice.name).tag(voice.name)
                }
            }
            .frame(maxWidth: 420)
            if let chosen = model.stored.first(where: { $0.name == model.storedVoice }), !chosen.shared {
                Button("Delete this voice…", role: .destructive) { pendingDelete = chosen }
            }
        }
        if let error = model.voicesError { Banner(text: error, tone: .danger) }
    }

    private func sampleLimits(_ limits: VoiceCloningLimits) -> String {
        var parts: [String] = []
        if limits.maxSeconds > 0 {
            parts.append(
                Loc.format("Sample: %1$@ to %2$@", timeText(limits.minSeconds), timeText(limits.maxSeconds)))
        }
        if limits.maxBytes > 0 { parts.append(Loc.format("File: up to %1$@", Fmt.bytes(limits.maxBytes))) }
        if !limits.formats.isEmpty { parts.append(limits.formats.joined(separator: ", ")) }
        return parts.joined(separator: " · ")
    }

    private func load(_ url: URL) {
        Task {
            if let loaded = await AudioFileReader.load(url) {
                model.setSample(
                    loaded.data, name: loaded.name, fileExtension: loaded.fileExtension, duration: loaded.duration)
            }
        }
    }
}

// MARK: - Image generation

private struct ImagePanel: View {
    @Bindable var model: ImageTryViewModel
    @State private var saveError: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                TryModelPicker(choices: model.choices, selection: $model.model)
                limitLine(summary)
                Text(Loc.tr("Describe the picture. Generating can take a minute or more; the bar shows each step."))
                    .font(.callout).foregroundStyle(.secondary)
                TextField(Loc.tr("Prompt"), text: $model.prompt, axis: .vertical)
                    .lineLimit(2...6).textFieldStyle(.roundedBorder)
                Text(
                    Loc.format(
                        "%1$@ of %2$@ characters", Fmt.int(model.prompt.count),
                        Fmt.int(ImageTryViewModel.maxPromptCharacters))
                )
                .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                if model.takesNegativePrompt {
                    TextField(Loc.tr("What to avoid (optional)"), text: $model.negativePrompt, axis: .vertical)
                        .lineLimit(1...3).textFieldStyle(.roundedBorder)
                }
                options
                runBar
                if let saveError { Banner(text: saveError, tone: .danger) }
                if let result = model.result { ImageResultView(result: result, saveError: $saveError) }
            }
            .padding(16)
        }
    }

    private var summary: [String] {
        guard let limits = model.limits else { return [] }
        var parts: [String] = []
        if let size = model.defaultSizeText { parts.append(Loc.format("Size: %1$@", size)) }
        if limits.maxSide > 0 {
            parts.append(Loc.format("Sides: %1$lld to %2$lld pixels", max(limits.minSide, 1), limits.maxSide))
        }
        if let steps = model.defaultSteps { parts.append(Loc.format("Steps: %1$lld", steps)) }
        if limits.maxImages > 0 { parts.append(Loc.format("Images: up to %lld", limits.maxImages)) }
        return parts
    }

    @ViewBuilder private var options: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Toggle(Loc.tr("Choose the size"), isOn: $model.customSize)
                        .onChange(of: model.customSize) { _, on in if on { model.adoptDefaultSize() } }
                    if model.customSize {
                        TextField(Loc.tr("Width"), value: $model.width, format: .number.grouping(.never))
                            .frame(width: 80).textFieldStyle(.roundedBorder)
                        Text(verbatim: "×")
                        TextField(Loc.tr("Height"), value: $model.height, format: .number.grouping(.never))
                            .frame(width: 80).textFieldStyle(.roundedBorder)
                        Text(Loc.tr("pixels")).font(.caption).foregroundStyle(.secondary)
                    } else if let size = model.defaultSizeText {
                        Text(Loc.format("Model default: %1$@", size)).font(.caption).foregroundStyle(.secondary)
                    }
                }
                HStack {
                    Toggle(Loc.tr("Choose the steps"), isOn: $model.customSteps)
                        .onChange(of: model.customSteps) { _, on in if on { model.adoptDefaultSteps() } }
                    if model.customSteps {
                        Stepper(value: $model.steps, in: 1...(model.maxSteps ?? 500)) {
                            Text(verbatim: "\(model.steps)").monospacedDigit()
                        }
                    } else if let steps = model.defaultSteps {
                        Text(Loc.format("Model default: %1$lld", steps)).font(.caption).foregroundStyle(.secondary)
                    }
                }
                HStack {
                    TextField(Loc.tr("Seed (empty: random)"), text: $model.seedText)
                        .frame(maxWidth: 260).textFieldStyle(.roundedBorder)
                    Text(Loc.tr("The same seed with the same settings gives the same picture."))
                        .font(.caption).foregroundStyle(.secondary)
                }
                if model.takesGuidance {
                    HStack {
                        Toggle(Loc.tr("Choose the guidance"), isOn: $model.customGuidance)
                        if model.customGuidance {
                            Slider(value: $model.guidance, in: 0...20).frame(maxWidth: 220)
                            Text(fixed(model.guidance, 1)).monospacedDigit().frame(width: 40, alignment: .leading)
                        }
                    }
                }
                if model.maxCount > 1 {
                    Stepper(
                        Loc.format("Pictures: %1$lld", model.count), value: $model.count, in: 1...model.maxCount)
                }
            }
        }
    }

    private var runBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button {
                    model.start()
                } label: {
                    Label(Loc.tr("Generate"), systemImage: "play.fill")
                }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(!model.canRun)
                if model.status.sending {
                    Button(role: .cancel) {
                        model.cancel()
                    } label: {
                        Label(Loc.tr("Stop"), systemImage: "stop.fill")
                    }
                }
            }
            if model.status.sending, let progress = model.progress {
                VStack(alignment: .leading, spacing: 4) {
                    if progress.steps > 0 {
                        ProgressView(value: progress.fraction)
                    } else {
                        ProgressView().progressViewStyle(.linear)
                    }
                    Text(progressText(progress)).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
                .frame(maxWidth: 420)
            }
            if let error = model.status.error { Banner(text: error, tone: .danger) }
            TokenNotice(needsToken: model.status.needsToken).padding(.horizontal, -12)
        }
    }

    private func progressText(_ progress: ImageProgressState) -> String {
        guard progress.steps > 0 else { return Loc.tr("Waiting for the model…") }
        let steps = Loc.format("Step %1$lld of %2$lld", progress.step, progress.steps)
        return progress.images > 1
            ? Loc.format("Picture %1$lld of %2$lld, %3$@", progress.image + 1, progress.images, steps) : steps
    }
}

private struct ImageResultView: View {
    let result: ImageTryResult
    @Binding var saveError: String?

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 12) {
                TryFacts(facts: facts)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 260), alignment: .top)], alignment: .leading) {
                    ForEach(result.images) { image in
                        VStack(alignment: .leading, spacing: 6) {
                            PNGPreview(png: image.png)
                            HStack {
                                if let seed = image.seed {
                                    Text(Loc.format("Seed: %1$@", String(seed))).font(.caption)
                                        .foregroundStyle(.secondary).textSelection(.enabled)
                                }
                                Spacer()
                                Button(Loc.tr("Save…")) {
                                    saveError = ImageSaver.save(image, of: result.images.count)
                                }
                            }
                        }
                    }
                }
                if result.images.count > 1 {
                    Button(Loc.tr("Save all…")) { saveError = ImageSaver.saveAll(result.images) }
                }
            }
        }
    }

    private var facts: [(String, String)] {
        var list: [(String, String)] = [
            (Loc.tr("Time"), timeText(result.seconds)), (Loc.tr("Model"), result.model),
            (Loc.tr("Pictures"), Fmt.int(result.images.count)),
        ]
        if let size = result.size { list.append((Loc.tr("Size"), "\(size.width)×\(size.height)")) }
        return list
    }
}

/// Shows a PNG scaled to the column; decoded once, not on every redraw while another run reports progress.
private struct PNGPreview: View {
    let png: Data
    @State private var decoded: NSImage?

    var body: some View {
        Group {
            if let decoded {
                Image(nsImage: decoded).resizable().scaledToFit()
                    .accessibilityLabel(Loc.tr("Generated picture"))
            } else {
                Label(Loc.tr("The picture could not be shown."), systemImage: "photo.badge.exclamationmark")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: 512)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .task(id: png) { decoded = NSImage(data: png) }
    }
}

/// Writes generated pictures where the user says. Returns an error text, or nil when saved or cancelled.
enum ImageSaver {
    @MainActor static func save(_ image: GeneratedImage, of count: Int) -> String? {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = ImageFileName.suggested(index: image.id, of: count)
        guard panel.runModal() == .OK, let url = panel.url else { return nil }
        do {
            try image.png.write(to: url, options: .atomic)
            return nil
        } catch {
            return SystemFailure.describe(error).text
        }
    }

    /// Asks for a folder and writes every picture into it, never over a file that is already there.
    @MainActor static func saveAll(_ images: [GeneratedImage]) -> String? {
        guard let folder = FolderPicker.choose() else { return nil }
        let directory = URL(fileURLWithPath: folder, isDirectory: true)
        do {
            for image in images {
                let name = ImageFileName.suggested(index: image.id, of: images.count)
                try image.png.write(to: freeName(name, in: directory), options: .atomic)
            }
            return nil
        } catch {
            return SystemFailure.describe(error).text
        }
    }

    private static func freeName(_ name: String, in directory: URL) -> URL {
        let base = (name as NSString).deletingPathExtension
        var candidate = directory.appendingPathComponent(name)
        var number = 2
        while FileManager.default.fileExists(atPath: candidate.path) {
            candidate = directory.appendingPathComponent("\(base) \(number).png")
            number += 1
        }
        return candidate
    }
}

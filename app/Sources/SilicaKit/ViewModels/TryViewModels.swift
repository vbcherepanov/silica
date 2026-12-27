import Foundation
import Observation

// MARK: - Audio devices

public struct RecordedAudio: Sendable, Equatable {
    public var data: Data
    public var duration: Double?
    public var fileExtension: String

    public init(data: Data, duration: Double?, fileExtension: String) {
        self.data = data
        self.duration = duration
        self.fileExtension = fileExtension
    }
}

public enum AudioError: Error, Equatable, LocalizedError {
    case microphoneDenied
    case noInput
    case failed(String)
    case unavailable

    public var errorDescription: String? {
        switch self {
        case .microphoneDenied:
            Loc.tr("Microphone access is off. Allow it for silica in System Settings, Privacy & Security, Microphone.")
        case .noInput: Loc.tr("Nothing was recorded.")
        case .failed(let detail): Loc.format("Audio failed: %1$@", detail)
        case .unavailable: Loc.tr("Audio is not available here.")
        }
    }
}

/// Records from the default microphone. The recording lives in a temporary file that is removed after it is read.
public protocol AudioRecording: Sendable {
    @MainActor func start() async throws
    @MainActor func stop() async throws -> RecordedAudio
    @MainActor func cancel()
}

public protocol AudioPlayback: Sendable {
    @MainActor func play(_ wav: Data, onFinish: @escaping @MainActor () -> Void) throws
    /// Starts a player that takes raw PCM16 as it arrives; `onFinish` runs after the last sample was played.
    @MainActor func startStream(sampleRate: Int, channels: Int, onFinish: @escaping @MainActor () -> Void) throws
        -> any PCMSink
    @MainActor func stop()
}

/// The playing end of a streamed utterance.
@MainActor
public protocol PCMSink: AnyObject {
    /// PCM16 little-endian, whole frames.
    func append(_ pcm: Data)
    /// No more audio is coming; playback ends after what was queued.
    func finish()
    /// Silences at once; `onFinish` does not run.
    func stop()
}

/// Used where there is no audio hardware to talk to (tests, previews).
public struct UnavailableAudio: AudioRecording, AudioPlayback {
    public init() {}
    @MainActor public func start() async throws { throw AudioError.unavailable }
    @MainActor public func stop() async throws -> RecordedAudio { throw AudioError.unavailable }
    @MainActor public func cancel() {}
    @MainActor public func play(_ wav: Data, onFinish: @escaping @MainActor () -> Void) throws {
        throw AudioError.unavailable
    }
    @MainActor public func startStream(sampleRate: Int, channels: Int, onFinish: @escaping @MainActor () -> Void) throws
        -> any PCMSink
    {
        throw AudioError.unavailable
    }
    @MainActor public func stop() {}
}

// MARK: - Shared pieces

/// Progress of one request of a try-out tab.
public struct TryStatus: Equatable, Sendable {
    public var sending = false
    public var error: String?
    /// The last request was refused for lack of a valid token.
    public var needsToken = false

    mutating func begin() {
        sending = true
        error = nil
        needsToken = false
    }

    mutating func fail(_ failure: any Error) {
        sending = false
        error = ModelsViewModel.message(of: failure)
        switch failure {
        case ChatError.unauthorized, TryError.tokenUnavailable: needsToken = true
        default: break
        }
    }

    mutating func end() { sending = false }

    mutating func clearTokenError() {
        guard needsToken else { return }
        needsToken = false
        error = nil
    }
}

/// What a try-out tab needs from the app: a client for the public API, the model list and a clock.
@MainActor
public struct TryContext {
    public var makeClient: @MainActor () throws -> any ModalityClient
    public var models: @MainActor () -> [Model]
    public var clock: @Sendable () -> Double
    /// Called once when the server refuses the app's token: makes a new one. Returns nil when it worked, otherwise why
    /// it did not.
    public var recoverCredentials: @MainActor () async -> String?

    public init(
        makeClient: @escaping @MainActor () throws -> any ModalityClient,
        models: @escaping @MainActor () -> [Model],
        clock: @escaping @Sendable () -> Double = { Date().timeIntervalSinceReferenceDate },
        recoverCredentials: @escaping @MainActor () async -> String? = { Loc.tr("No way to create a token here.") }
    ) {
        self.makeClient = makeClient
        self.models = models
        self.clock = clock
        self.recoverCredentials = recoverCredentials
    }

    /// Runs one request and measures only the request itself. When the server refuses the token, a new token is made
    /// and the request is sent once more; a second refusal is shown as it is.
    public func perform<T: Sendable>(_ call: @Sendable (any ModalityClient) async throws -> T) async throws -> (
        value: T, seconds: Double
    ) {
        func attempt() async throws -> (value: T, seconds: Double) {
            let client = try makeClient()
            let started = clock()
            let value = try await call(client)
            return (value, clock() - started)
        }
        do {
            return try await attempt()
        } catch ChatError.unauthorized {
            if let reason = await recoverCredentials() { throw TryError.tokenUnavailable(reason) }
            return try await attempt()
        }
    }

    /// Models a tab can use: of the kind, and not refused by the server.
    public func choices(for kind: ModelKind) -> [Model] {
        models().filter { $0.kind == kind && $0.state != .unavailable }.sorted { $0.id < $1.id }
    }

    /// The model a request with this name would reach, for reading its limits before sending.
    public func resolve(_ name: String, kind: ModelKind) -> Model? {
        let candidates = choices(for: kind)
        if name != "auto" { return candidates.first { $0.id == name } }
        // The server answers `auto` with its default of the kind, else a ready model, else the first one.
        return candidates.first { $0.defaultFor?.contains(kind.rawValue) == true }
            ?? candidates.first { $0.state == .ready } ?? candidates.first
    }
}

public enum Similarity {
    /// Cosine similarity of every pair; a zero vector is similar to nothing.
    public static func matrix(_ vectors: [[Double]]) -> [[Double]] {
        let norms = vectors.map { sqrt($0.reduce(0) { $0 + $1 * $1 }) }
        return vectors.indices.map { row in
            vectors.indices.map { column in
                guard norms[row] > 0, norms[column] > 0, vectors[row].count == vectors[column].count else { return 0 }
                let dot = zip(vectors[row], vectors[column]).reduce(0) { $0 + $1.0 * $1.1 }
                return min(max(dot / (norms[row] * norms[column]), -1), 1)
            }
        }
    }
}

// MARK: - Embeddings

public struct EmbeddingTryResult: Equatable, Sendable {
    public var texts: [String]
    public var matrix: [[Double]]
    public var dimensions: Int
    public var promptTokens: Int
    public var seconds: Double
    public var model: String
}

@MainActor
@Observable
public final class EmbeddingTryViewModel {
    public static let minTexts = 2
    public static let maxTexts = 5

    public var texts = ["", ""]
    public var model = "auto"
    public private(set) var status = TryStatus()
    public func clearTokenError() { status.clearTokenError() }
    public private(set) var result: EmbeddingTryResult?

    private let context: TryContext

    public init(context: TryContext) {
        self.context = context
    }

    public var choices: [Model] { context.choices(for: .embedding) }
    public var limits: EmbeddingLimits? { context.resolve(model, kind: .embedding)?.modality?.embedding }
    private var filled: [String] {
        texts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }
    public var canAdd: Bool { texts.count < Self.maxTexts }
    public var canRemove: Bool { texts.count > Self.minTexts }
    public var canRun: Bool { !status.sending && filled.count >= Self.minTexts }

    public func addText() { if canAdd { texts.append("") } }

    public func removeText(at index: Int) {
        guard canRemove, texts.indices.contains(index) else { return }
        texts.remove(at: index)
    }

    public func run() async {
        guard canRun else { return }
        let inputs = filled
        if let batch = limits?.maxBatch, batch > 0, inputs.count > batch {
            status.fail(TryError.tooManyItems(limit: batch))
            return
        }
        status.begin()
        do {
            let model = model
            let (outcome, elapsed) = try await context.perform { try await $0.embed(model: model, inputs: inputs) }
            result = EmbeddingTryResult(
                texts: inputs, matrix: Similarity.matrix(outcome.vectors), dimensions: outcome.dimensions,
                promptTokens: outcome.promptTokens, seconds: elapsed, model: outcome.model)
            status.end()
        } catch is CancellationError {
            status.end()
        } catch {
            status.fail(error)
        }
    }
}

public enum TryError: Error, Equatable, LocalizedError {
    case tooManyItems(limit: Int)
    case tooLong(limit: Int, actual: Int)
    case audioBytes(size: Int, limit: Int)
    case audioSeconds(seconds: Double, limit: Double)
    case noAudio
    case tokenUnavailable(String)
    case sampleFormat(String, allowed: [String])
    case sampleBytes(size: Int, limit: Int)
    case sampleSeconds(seconds: Double, min: Double, max: Double)
    case voiceName
    case noPrompt
    case imageSide(min: Int, max: Int)
    case imageMultiple(Int)
    case imagePixels(max: Int)
    case imageSteps(max: Int)
    case imageSeed
    case imageGuidance

    public var errorDescription: String? {
        switch self {
        case .tooManyItems(let limit): Loc.format("This model takes at most %1$lld items at a time.", limit)
        case .tooLong(let limit, let actual):
            Loc.format("The text has %1$lld characters; this model takes at most %2$lld.", actual, limit)
        case .audioBytes(let size, let limit):
            Loc.format("The audio is %1$@, over the limit of %2$@.", Fmt.bytes(size), Fmt.bytes(limit))
        case .audioSeconds(let seconds, let limit):
            Loc.format(
                "The audio lasts %1$@, over the limit of %2$@.", Fmt.duration(seconds * 1000),
                Fmt.duration(limit * 1000))
        case .noAudio: Loc.tr("Choose an audio file or record one first.")
        case .sampleFormat(let format, let allowed):
            Loc.format(
                "A sample in the format “%1$@” is not accepted here. Use one of: %2$@.", format,
                allowed.joined(separator: ", "))
        case .sampleBytes(let size, let limit):
            Loc.format("The sample is %1$@, over the limit of %2$@.", Fmt.bytes(size), Fmt.bytes(limit))
        case .sampleSeconds(let seconds, let min, let max):
            Loc.format(
                "The sample lasts %1$@; this model wants between %2$@ and %3$@.", Fmt.duration(seconds * 1000),
                Fmt.duration(min * 1000), Fmt.duration(max * 1000))
        case .voiceName:
            Loc.tr(
                "A voice name has up to 64 letters, digits, dots, dashes or underscores, and starts with a letter or digit."
            )
        case .noPrompt: Loc.tr("Write a prompt first.")
        case .imageSide(let min, let max):
            max > 0
                ? Loc.format("Each side must be between %1$lld and %2$lld pixels.", min, max)
                : Loc.format("Each side must be at least %1$lld pixels.", min)
        case .imageMultiple(let step): Loc.format("Each side must be a multiple of %1$lld.", step)
        case .imagePixels(let max):
            Loc.format("The picture may have at most %1$@ pixels in total.", Fmt.int(max))
        case .imageSteps(let max): Loc.format("This model takes at most %1$lld steps.", max)
        case .imageSeed: Loc.tr("The seed must be a whole number.")
        case .imageGuidance: Loc.tr("The guidance must not be negative.")
        case .tokenUnavailable(let reason):
            Loc.format(
                "The server asks for a token and the app could not create its own: %1$@. Check that the server is running, or create a token on the Tokens screen.",
                reason)
        }
    }
}

// MARK: - Rerank

public struct RerankRow: Equatable, Sendable, Identifiable {
    public var id: Int { index }
    public var index: Int
    public var text: String
    public var score: Double
}

public struct RerankTryResult: Equatable, Sendable {
    public var query: String
    public var rows: [RerankRow]
    public var promptTokens: Int
    public var seconds: Double
    public var model: String
}

@MainActor
@Observable
public final class RerankTryViewModel {
    public static let minDocuments = 2
    public static let maxDocuments = 8

    public var query = ""
    public var documents = ["", ""]
    public var model = "auto"
    public private(set) var status = TryStatus()
    public func clearTokenError() { status.clearTokenError() }
    public private(set) var result: RerankTryResult?

    private let context: TryContext

    public init(context: TryContext) {
        self.context = context
    }

    public var choices: [Model] { context.choices(for: .rerank) }
    public var limits: RerankLimits? { context.resolve(model, kind: .rerank)?.modality?.rerank }
    private var filled: [String] {
        documents.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }
    public var canAdd: Bool { documents.count < Self.maxDocuments }
    public var canRemove: Bool { documents.count > Self.minDocuments }
    public var canRun: Bool {
        !status.sending && !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && filled.count >= Self.minDocuments
    }

    public func addDocument() { if canAdd { documents.append("") } }

    public func removeDocument(at index: Int) {
        guard canRemove, documents.indices.contains(index) else { return }
        documents.remove(at: index)
    }

    public func run() async {
        guard canRun else { return }
        let inputs = filled
        let question = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if let most = limits?.maxDocuments, most > 0, inputs.count > most {
            status.fail(TryError.tooManyItems(limit: most))
            return
        }
        status.begin()
        do {
            let model = model
            let (outcome, elapsed) = try await context.perform {
                try await $0.rerank(model: model, query: question, documents: inputs)
            }
            let rows = outcome.hits.compactMap { hit -> RerankRow? in
                guard inputs.indices.contains(hit.index) else { return nil }
                return RerankRow(index: hit.index, text: inputs[hit.index], score: hit.score)
            }
            result = RerankTryResult(
                query: question, rows: rows, promptTokens: outcome.promptTokens, seconds: elapsed, model: outcome.model)
            status.end()
        } catch is CancellationError {
            status.end()
        } catch {
            status.fail(error)
        }
    }
}

// MARK: - Speech to text

public struct TranscribeTryResult: Equatable, Sendable {
    public var text: String
    public var language: String?
    public var audioSeconds: Double?
    public var seconds: Double
    public var segments: [TranscriptSegment]
    public var model: String

    /// Processing time divided by audio time; below 1 is faster than real time.
    public var realTimeFactor: Double? {
        guard let audioSeconds, audioSeconds > 0 else { return nil }
        return seconds / audioSeconds
    }
}

@MainActor
@Observable
public final class TranscribeTryViewModel {
    public var model = "auto" {
        didSet {
            if !canTranslate { task = Self.transcribeTask }
            if !language.isEmpty, !languages.contains(LanguageCode.base(language)), !languages.isEmpty {
                language = ""
            }
        }
    }
    /// ISO 639-1 code, or empty for "detect".
    public var language = ""
    public static let transcribeTask = "transcribe"
    public static let translateTask = "translate"
    /// `transcribe` keeps the spoken language; `translate` asks for English text when the model offers it.
    public var task = TranscribeTryViewModel.transcribeTask
    public var wantSegments = false
    public private(set) var audioName: String?
    public private(set) var audioDuration: Double?
    public private(set) var recording = false
    public private(set) var status = TryStatus()
    public func clearTokenError() { status.clearTokenError() }
    public private(set) var result: TranscribeTryResult?

    private var audio: Data?
    private var fileExtension = "wav"
    private let context: TryContext
    private let recorder: any AudioRecording

    public init(context: TryContext, recorder: any AudioRecording) {
        self.context = context
        self.recorder = recorder
    }

    public var choices: [Model] { context.choices(for: .asr) }
    public var limits: SpeechRecognitionLimits? { context.resolve(model, kind: .asr)?.modality?.asr }
    public var hasAudio: Bool { audio != nil }
    public var canRun: Bool { !status.sending && !recording && audio != nil }
    /// Languages the model lists, in the order of their names; empty when it does not say.
    public var languages: [String] { LanguageCode.normalised(limits?.languages ?? []) }
    public var canTranslate: Bool { limits?.tasks.contains(Self.translateTask) == true }
    public var canDetectLanguage: Bool { limits?.languageDetection ?? true }

    /// Takes a chosen file; limits are checked when it is sent, so a change of model is honoured.
    public func setAudio(_ data: Data, name: String, fileExtension: String, duration: Double?) {
        audio = data
        audioName = name
        self.fileExtension = fileExtension.isEmpty ? "wav" : fileExtension.lowercased()
        audioDuration = duration
        result = nil
        status = TryStatus()
    }

    public func clearAudio() {
        audio = nil
        audioName = nil
        audioDuration = nil
    }

    public func startRecording() async {
        guard !recording, !status.sending else { return }
        status = TryStatus()
        do {
            try await recorder.start()
            recording = true
        } catch {
            status.fail(error)
        }
    }

    public func stopRecording() async {
        guard recording else { return }
        recording = false
        do {
            let recorded = try await recorder.stop()
            setAudio(
                recorded.data, name: Loc.tr("Recording"), fileExtension: recorded.fileExtension,
                duration: recorded.duration)
        } catch {
            status.fail(error)
        }
    }

    public func cancelRecording() {
        guard recording else { return }
        recording = false
        recorder.cancel()
    }

    public func run() async {
        guard !status.sending else { return }
        guard let audio else {
            status.fail(TryError.noAudio)
            return
        }
        if let limits {
            if limits.maxAudioBytes > 0, audio.count > limits.maxAudioBytes {
                status.fail(TryError.audioBytes(size: audio.count, limit: limits.maxAudioBytes))
                return
            }
            if limits.maxAudioSeconds > 0, let audioDuration, audioDuration > limits.maxAudioSeconds {
                status.fail(TryError.audioSeconds(seconds: audioDuration, limit: limits.maxAudioSeconds))
                return
            }
        }
        status.begin()
        do {
            let model = model
            let fileExtension = fileExtension
            let spoken = language.isEmpty ? nil : language
            let chosenTask = canTranslate && task == Self.translateTask ? task : nil
            let segments = wantSegments && limits?.timestamps == true
            let (outcome, elapsed) = try await context.perform {
                try await $0.transcribe(
                    model: model, audio: audio, fileExtension: fileExtension, language: spoken, task: chosenTask,
                    segments: segments)
            }
            result = TranscribeTryResult(
                text: outcome.text, language: outcome.language, audioSeconds: outcome.audioSeconds ?? audioDuration,
                seconds: elapsed, segments: outcome.segments, model: model)
            status.end()
        } catch is CancellationError {
            status.end()
        } catch {
            status.fail(error)
        }
    }
}

// MARK: - Voice separation

/// What the overlap check said about the recording.
public enum OverlapOutcome: Equatable, Sendable {
    case detected, notDetected, unknown

    public init(_ detected: Bool?) {
        switch detected {
        case .some(true): self = .detected
        case .some(false): self = .notDetected
        case .none: self = .unknown
        }
    }

    public var title: String {
        switch self {
        case .detected: Loc.tr("Overlap detected")
        case .notDetected: Loc.tr("No overlap detected")
        case .unknown: Loc.tr("Overlap unknown")
        }
    }
}

public struct SeparationTryResult: Equatable, Sendable {
    public var model: String
    public var audioSeconds: Double?
    public var seconds: Double
    public var gain: Double?
    public var overlap: OverlapVerdict
    public var sources: [SeparatedSource]

    public var verdict: OverlapOutcome { OverlapOutcome(overlap.detected) }

    /// Processing time divided by audio time; below 1 is faster than real time.
    public var realTimeFactor: Double? {
        guard let audioSeconds, audioSeconds > 0 else { return nil }
        return seconds / audioSeconds
    }

    /// Level of a voice in dB below full scale; nil for silence.
    public static func decibels(rms: Double) -> Double? {
        guard rms > 0 else { return nil }
        return 20 * log10(rms)
    }
}

@MainActor
@Observable
public final class SeparateTryViewModel {
    public var model = "auto"
    public private(set) var audioName: String?
    public private(set) var audioDuration: Double?
    public private(set) var status = TryStatus()
    public func clearTokenError() { status.clearTokenError() }
    public private(set) var result: SeparationTryResult?
    /// The speaker whose voice is playing now.
    public private(set) var playingSpeaker: Int?

    private var audio: Data?
    private var fileExtension = "wav"
    private let context: TryContext
    private let player: any AudioPlayback

    public init(context: TryContext, player: any AudioPlayback) {
        self.context = context
        self.player = player
    }

    public var choices: [Model] { context.choices(for: .separation) }
    public var limits: SpeechSeparationLimits? { context.resolve(model, kind: .separation)?.modality?.separation }
    public var hasAudio: Bool { audio != nil }
    public var canRun: Bool { !status.sending && audio != nil }

    /// Takes a chosen file; limits are checked when it is sent, so a change of model is honoured.
    public func setAudio(_ data: Data, name: String, fileExtension: String, duration: Double?) {
        stopPlayback()
        audio = data
        audioName = name
        self.fileExtension = fileExtension.isEmpty ? "wav" : fileExtension.lowercased()
        audioDuration = duration
        result = nil
        status = TryStatus()
    }

    public func clearAudio() {
        audio = nil
        audioName = nil
        audioDuration = nil
    }

    public func run() async {
        guard !status.sending else { return }
        guard let audio else {
            status.fail(TryError.noAudio)
            return
        }
        if let limits {
            if limits.maxAudioBytes > 0, audio.count > limits.maxAudioBytes {
                status.fail(TryError.audioBytes(size: audio.count, limit: limits.maxAudioBytes))
                return
            }
            if limits.maxAudioSeconds > 0, let audioDuration, audioDuration > limits.maxAudioSeconds {
                status.fail(TryError.audioSeconds(seconds: audioDuration, limit: limits.maxAudioSeconds))
                return
            }
        }
        stopPlayback()
        status.begin()
        do {
            let model = model
            let fileExtension = fileExtension
            let (outcome, elapsed) = try await context.perform {
                try await $0.separate(model: model, audio: audio, fileExtension: fileExtension, speakers: nil)
            }
            result = SeparationTryResult(
                model: outcome.model, audioSeconds: outcome.audioSeconds ?? audioDuration, seconds: elapsed,
                gain: outcome.gain, overlap: outcome.overlap, sources: outcome.sources)
            status.end()
        } catch is CancellationError {
            status.end()
        } catch {
            status.fail(error)
        }
    }

    /// Plays one voice; whatever played before stops.
    public func play(speaker: Int) {
        guard let source = result?.sources.first(where: { $0.speaker == speaker }) else { return }
        stopPlayback()
        do {
            try player.play(source.wav) { [weak self] in
                if self?.playingSpeaker == speaker { self?.playingSpeaker = nil }
            }
            playingSpeaker = speaker
        } catch {
            status.fail(error)
        }
    }

    public func stopPlayback() {
        guard playingSpeaker != nil else { return }
        player.stop()
        playingSpeaker = nil
    }
}

// MARK: - Text to speech

public struct SpeechTryResult: Equatable, Sendable {
    public var wav: Data
    public var audioSeconds: Double?
    public var seconds: Double
    /// From sending the request to the first audio; nil when the audio came in one piece and no time was taken.
    public var timeToFirstAudio: Double?

    public var realTimeFactor: Double? {
        guard let audioSeconds, audioSeconds > 0 else { return nil }
        return seconds / audioSeconds
    }
}

@MainActor
@Observable
public final class SpeechTryViewModel {
    /// The model cannot speak the language the text is written in.
    public struct LanguageMismatch: Equatable, Sendable {
        public var detected: String
        public var model: String
        /// Languages the chosen model speaks.
        public var spoken: [String]
        /// Other installed speech models that list the detected language.
        public var alternatives: [String]
    }

    public var text = "" {
        didSet { if text != oldValue { detected = LanguageCode.detect(in: text) } }
    }
    public var model = "auto" {
        didSet { if model != oldValue { reconcileChoices() } }
    }
    /// Empty means "from the text": the detected language when the model speaks it, else the model's own default.
    public var language = "" {
        didSet { if language != oldValue { reconcileChoices() } }
    }
    /// Empty means the model's own default voice.
    public var voice = ""
    public var speed = 1.0
    /// Where the voice comes from: the model's built-in voices, a sample sent with the request, or a stored voice.
    public enum VoiceSource: Equatable, Sendable { case builtIn, sample, stored }
    public struct Sample: Equatable, Sendable {
        public var data: Data
        public var name: String
        public var fileExtension: String
        public var duration: Double?
    }
    private var chosenSource = VoiceSource.builtIn
    /// What the request will use. A model without cloning always uses its built-in voices; a cloning-only model never
    /// does.
    public var source: VoiceSource {
        get {
            if cloning == nil { return .builtIn }
            if referenceRequired, chosenSource == .builtIn {
                return sample == nil && !storedVoice.isEmpty ? .stored : .sample
            }
            return chosenSource
        }
        set { chosenSource = newValue }
    }
    public var referenceText = ""
    /// Name of the chosen stored voice.
    public var storedVoice = ""
    public private(set) var sample: Sample?
    public private(set) var stored: [StoredVoice] = []
    public private(set) var recordingSample = false
    public private(set) var voicesError: String?
    public private(set) var detected: String?
    public private(set) var status = TryStatus()
    public func clearTokenError() { status.clearTokenError() }
    public private(set) var result: SpeechTryResult?
    public private(set) var playing = false
    /// Seconds of sound received so far in this request, and when the first of it came.
    public private(set) var heardSeconds = 0.0
    public private(set) var firstSoundSeconds: Double?
    /// Play the sound as it arrives. Persisted by whoever owns the preference.
    public var autoplay = true {
        didSet { if autoplay != oldValue { onAutoplayChange?(autoplay) } }
    }
    public var onAutoplayChange: ((Bool) -> Void)?

    private let context: TryContext
    private let player: any AudioPlayback
    private let recorder: any AudioRecording
    private var sink: (any PCMSink)?
    private var runTask: Task<Void, Never>?

    public init(context: TryContext, player: any AudioPlayback, recorder: any AudioRecording = UnavailableAudio()) {
        self.context = context
        self.player = player
        self.recorder = recorder
    }

    // MARK: Voice cloning

    public var cloning: VoiceCloningLimits? { limits?.voiceCloning }
    public var referenceRequired: Bool { cloning?.referenceRequired == true }
    /// "optional", "required" or "ignored": what the model does with the transcript of a sample.
    public var transcriptMode: String { cloning?.referenceText ?? "ignored" }
    public var showsTranscript: Bool { source == .sample && transcriptMode != "ignored" }

    private var voiceReady: Bool {
        switch source {
        case .builtIn: !referenceRequired
        case .sample:
            sample != nil
                && (transcriptMode != "required"
                    || !referenceText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        case .stored: !storedVoice.isEmpty
        }
    }

    /// Takes a sample after checking it against what the model accepts, so a bad one is refused before it is sent.
    public func setSample(_ data: Data, name: String, fileExtension: String, duration: Double?) {
        let ext = fileExtension.isEmpty ? "wav" : fileExtension.lowercased()
        if let cloning {
            if !cloning.formats.isEmpty, !cloning.formats.contains(ext) {
                status.fail(TryError.sampleFormat(ext, allowed: cloning.formats))
                return
            }
            if cloning.maxBytes > 0, data.count > cloning.maxBytes {
                status.fail(TryError.sampleBytes(size: data.count, limit: cloning.maxBytes))
                return
            }
            if let duration, cloning.maxSeconds > 0, duration < cloning.minSeconds || duration > cloning.maxSeconds {
                status.fail(
                    TryError.sampleSeconds(seconds: duration, min: cloning.minSeconds, max: cloning.maxSeconds))
                return
            }
        }
        sample = Sample(data: data, name: name, fileExtension: ext, duration: duration)
        source = .sample
        status = TryStatus()
    }

    public func clearSample() {
        sample = nil
        if referenceRequired == false, source == .sample { source = .builtIn }
    }

    public func startSampleRecording() async {
        guard !recordingSample, !status.sending else { return }
        do {
            try await recorder.start()
            recordingSample = true
        } catch {
            status.fail(error)
        }
    }

    public func stopSampleRecording() async {
        guard recordingSample else { return }
        recordingSample = false
        do {
            let recorded = try await recorder.stop()
            setSample(
                recorded.data, name: Loc.tr("Recording"), fileExtension: recorded.fileExtension,
                duration: recorded.duration)
        } catch {
            status.fail(error)
        }
    }

    public func cancelSampleRecording() {
        guard recordingSample else { return }
        recordingSample = false
        recorder.cancel()
    }

    public func refreshVoices() async {
        do {
            stored = try await context.perform { try await $0.voices() }.value.sorted { $0.name < $1.name }
            voicesError = nil
            if source == .stored, !stored.contains(where: { $0.name == storedVoice }) { storedVoice = "" }
        } catch is CancellationError {
            return
        } catch {
            voicesError = ModelsViewModel.message(of: error)
        }
    }

    /// Keeps the current sample on the server under a name, so later requests can name it instead of sending it.
    @discardableResult
    public func saveSample(as name: String) async -> Bool {
        guard let sample else { return false }
        let clean = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard clean.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"#, options: .regularExpression) != nil else {
            status.fail(TryError.voiceName)
            return false
        }
        let transcript = showsTranscript ? referenceText : nil
        do {
            let made = try await context.perform {
                try await $0.createVoice(
                    name: clean, sample: sample.data, fileExtension: sample.fileExtension, referenceText: transcript)
            }.value
            await refreshVoices()
            storedVoice = made.name
            source = .stored
            status = TryStatus()
            return true
        } catch is CancellationError {
            return false
        } catch {
            status.fail(error)
            return false
        }
    }

    public func deleteVoice(_ voice: StoredVoice) async {
        do {
            _ = try await context.perform { try await $0.deleteVoice(id: voice.id) }
            if storedVoice == voice.name { storedVoice = "" }
            await refreshVoices()
        } catch is CancellationError {
            return
        } catch {
            status.fail(error)
        }
    }

    public var choices: [Model] { context.choices(for: .tts) }
    public var limits: SpeechSynthesisLimits? { context.resolve(model, kind: .tts)?.modality?.tts }
    /// The speed slider is shown only when the model lets the speed change.
    public var speedBounds: ClosedRange<Double>? { limits?.speedBounds }
    public var canRun: Bool {
        !status.sending && !recordingSample && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && voiceReady
    }

    /// Languages the model speaks, from its language list and the languages its voices are grouped by.
    public var languages: [String] {
        guard let limits else { return [] }
        return LanguageCode.normalised(limits.languages + Array(limits.voicesByLanguage.keys))
    }

    /// The language the request will carry: the picked one, else the detected one when the model speaks it.
    public var effectiveLanguage: String? {
        if !language.isEmpty { return languages.contains(language) ? language : nil }
        if let detected, languages.contains(detected) { return detected }
        return nil
    }

    /// Voices of the effective language (all voices when it is unknown), with readable names.
    public var voiceOptions: [VoiceOption] {
        guard let limits else { return [] }
        var languageOf: [String: String] = [:]
        for (code, ids) in limits.voicesByLanguage {
            for id in ids where languageOf[id] == nil { languageOf[id] = LanguageCode.base(code) }
        }
        let wanted = effectiveLanguage
        let all = limits.voices.isEmpty ? limits.voicesByLanguage.values.flatMap { $0 } : limits.voices
        var seen = Set<String>()
        let unique = all.filter { seen.insert($0).inserted }
        let parsed = unique.map {
            VoiceOption.parse($0, languages: languageOf, showLanguage: wanted == nil && languages.count > 1)
        }
        guard let wanted else { return parsed }
        let own = limits.voicesByLanguage.first { LanguageCode.base($0.key) == wanted }?.value
        if let own {
            let allowed = Set(own)
            return parsed.filter { allowed.contains($0.id) }
        }
        // No grouping from the server: fall back to what the voice names say, and keep voices that say nothing.
        let derived = unique.map { VoiceOption.parse($0, showLanguage: true) }
        return zip(parsed, derived).filter { $1.language == nil || $1.language == wanted }.map(\.0)
    }

    /// Set when the text looks like a language the chosen model does not speak.
    public var mismatch: LanguageMismatch? {
        guard let detected, let current = context.resolve(model, kind: .tts), !languages.isEmpty,
            !languages.contains(detected)
        else { return nil }
        let others = choices.filter { other in
            other.id != current.id
                && LanguageCode.normalised(other.modality?.tts?.languages ?? []).contains(detected)
        }
        return LanguageMismatch(
            detected: detected, model: current.id, spoken: languages, alternatives: others.map(\.id))
    }

    /// Switches to another model, for the one-click fix of a language mismatch.
    public func use(model id: String) {
        language = ""
        model = id
    }

    private func reconcileChoices() {
        if !language.isEmpty, !languages.contains(language) { language = "" }
        if !voice.isEmpty, !voiceOptions.contains(where: { $0.id == voice }) { voice = "" }
    }

    /// Starts the request in the background so that `stop()` can cancel it.
    public func start() {
        guard canRun, runTask == nil else { return }
        runTask = Task { [weak self] in
            await self?.run()
            self?.runTask = nil
        }
    }

    /// Stops the request, which makes the server stop the synthesis, and silences the sound.
    public func stop() {
        runTask?.cancel()
        stopPlayback()
    }

    public func run() async {
        guard canRun else { return }
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let most = limits?.maxInputChars, most > 0, input.count > most {
            status.fail(TryError.tooLong(limit: most, actual: input.count))
            return
        }
        stopPlayback()
        status.begin()
        heardSeconds = 0
        firstSoundSeconds = nil
        let model = model
        let chosenVoice = voice.isEmpty || source != .builtIn ? nil : voice
        let reference: VoiceReference? =
            switch source {
            case .builtIn: nil
            case .sample:
                sample.map {
                    .sample(
                        $0.data, fileExtension: $0.fileExtension,
                        text: showsTranscript ? referenceText.trimmingCharacters(in: .whitespacesAndNewlines) : nil)
                }
            case .stored: .stored(name: storedVoice)
            }
        let chosenLanguage = effectiveLanguage
        let chosenSpeed = speedBounds.map { min(max(speed, $0.lowerBound), $0.upperBound) }
        let started = context.clock()
        do {
            let stream = try await context.perform {
                try await $0.openSpeech(
                    model: model, text: input, voice: chosenVoice, language: chosenLanguage, speed: chosenSpeed,
                    reference: reference)
            }.value
            if autoplay {
                sink = try player.startStream(sampleRate: stream.sampleRate, channels: stream.channels) {
                    [weak self] in
                    self?.playing = false
                    self?.sink = nil
                }
                playing = true
            }
            var pcm = Data()
            let bytesPerSecond = Double(stream.sampleRate * stream.channels * 2)
            for try await chunk in stream.chunks {
                if firstSoundSeconds == nil { firstSoundSeconds = context.clock() - started }
                pcm.append(chunk)
                heardSeconds = Double(pcm.count) / bytesPerSecond
                sink?.append(chunk)
            }
            guard !pcm.isEmpty else { throw ChatError.invalidEvent }
            sink?.finish()
            result = SpeechTryResult(
                wav: WAVFile.make(pcm: pcm, sampleRate: stream.sampleRate, channels: stream.channels),
                audioSeconds: heardSeconds, seconds: context.clock() - started, timeToFirstAudio: firstSoundSeconds)
            status.end()
        } catch is CancellationError {
            silence()
            status.end()
        } catch {
            silence()
            status.fail(error)
        }
    }

    private func silence() {
        sink?.stop()
        sink = nil
        playing = false
    }

    public func play() {
        guard let wav = result?.wav, !playing else { return }
        do {
            try player.play(wav) { [weak self] in self?.playing = false }
            playing = true
        } catch {
            status.fail(error)
        }
    }

    public func stopPlayback() {
        guard playing else { return }
        if let sink {
            sink.stop()
            self.sink = nil
        } else {
            player.stop()
        }
        playing = false
    }
}

// MARK: - Image generation

public struct ImageTryResult: Equatable, Sendable {
    public var images: [GeneratedImage]
    public var prompt: String
    public var seconds: Double
    public var model: String
    /// The size that was asked for; nil when the model's own default was used.
    public var size: (width: Int, height: Int)?

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.images == rhs.images && lhs.prompt == rhs.prompt && lhs.seconds == rhs.seconds && lhs.model == rhs.model
            && lhs.size?.width == rhs.size?.width && lhs.size?.height == rhs.size?.height
    }
}

/// Where a running generation is: picture `image` of `images`, step `step` of `steps`.
public struct ImageProgressState: Equatable, Sendable {
    public var image: Int
    public var images: Int
    public var step: Int
    public var steps: Int

    /// Share of the whole request that is done, from 0 to 1.
    public var fraction: Double {
        guard steps > 0, images > 0 else { return 0 }
        return min(1, (Double(image) + Double(step) / Double(steps)) / Double(images))
    }
}

public enum ImageFileName {
    /// "image.png" for one picture, "image-2-of-4.png" and so on for several.
    public static func suggested(index: Int, of count: Int) -> String {
        count <= 1 ? "image.png" : "image-\(index + 1)-of-\(count).png"
    }
}

@MainActor
@Observable
public final class ImageTryViewModel {
    public static let maxPromptCharacters = 4000
    /// The most pictures one request may ask for (docs/gateway-spec.md, "Modalities").
    public static let maxCount = 16
    static let fallbackSide = 1024
    static let fallbackSteps = 20
    static let fallbackGuidance = 3.5

    public var prompt = ""
    public var negativePrompt = ""
    public var model = "auto" {
        didSet { clampToLimits() }
    }
    public var customSize = false
    public var width = ImageTryViewModel.fallbackSide
    public var height = ImageTryViewModel.fallbackSide
    public var customSteps = false
    public var steps = ImageTryViewModel.fallbackSteps
    /// Empty: the model picks a random seed.
    public var seedText = ""
    public var customGuidance = false
    public var guidance = ImageTryViewModel.fallbackGuidance
    public var count = 1
    public private(set) var status = TryStatus()
    public func clearTokenError() { status.clearTokenError() }
    public private(set) var progress: ImageProgressState?
    public private(set) var result: ImageTryResult?

    private let context: TryContext
    private var task: Task<Void, Never>?

    public init(context: TryContext) {
        self.context = context
    }

    public var choices: [Model] { context.choices(for: .image) }
    public var limits: ImageGenerationLimits? { context.resolve(model, kind: .image)?.modality?.image }
    public var takesNegativePrompt: Bool { limits?.negativePrompt ?? false }
    public var takesGuidance: Bool { limits?.guidance ?? false }
    /// How many pictures one request may make: the model's own limit, else one.
    public var maxCount: Int {
        let own = limits?.maxImages ?? 0
        return own > 0 ? min(own, Self.maxCount) : 1
    }
    public var maxSteps: Int? { (limits?.maxSteps ?? 0) > 0 ? limits?.maxSteps : nil }

    public var canRun: Bool {
        !status.sending && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// The size and steps the model uses when the fields are left alone, for the hints next to them.
    public var defaultSizeText: String? {
        guard let limits, limits.defaultWidth > 0, limits.defaultHeight > 0 else { return nil }
        return "\(limits.defaultWidth)×\(limits.defaultHeight)"
    }

    public var defaultSteps: Int? { (limits?.defaultSteps ?? 0) > 0 ? limits?.defaultSteps : nil }

    /// Switching the model keeps the numbers inside what the new model accepts.
    private func clampToLimits() {
        count = min(max(count, 1), maxCount)
        if let most = maxSteps { steps = min(steps, most) }
    }

    /// Fills the custom fields with the model's defaults when the user turns them on.
    public func adoptDefaultSize() {
        guard let limits, limits.defaultWidth > 0, limits.defaultHeight > 0 else { return }
        width = limits.defaultWidth
        height = limits.defaultHeight
    }

    public func adoptDefaultSteps() {
        if let defaultSteps { steps = defaultSteps }
    }

    /// The request the fields describe, checked against the model's limits the same way the gateway checks it.
    func makeRequest() throws -> ImageRequest {
        let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw TryError.noPrompt }
        guard text.count <= Self.maxPromptCharacters else {
            throw TryError.tooLong(limit: Self.maxPromptCharacters, actual: text.count)
        }
        let negative = takesNegativePrompt ? negativePrompt.trimmingCharacters(in: .whitespacesAndNewlines) : ""
        guard negative.count <= Self.maxPromptCharacters else {
            throw TryError.tooLong(limit: Self.maxPromptCharacters, actual: negative.count)
        }
        if count > maxCount, maxCount >= 1 { throw TryError.tooManyItems(limit: maxCount) }
        var size: (Int, Int)?
        if customSize {
            try checkSize()
            size = (width, height)
        }
        var chosenSteps: Int?
        if customSteps {
            guard steps >= 1 else { throw TryError.imageSteps(max: maxSteps ?? 1) }
            if let most = maxSteps, steps > most { throw TryError.imageSteps(max: most) }
            chosenSteps = steps
        }
        var seed: Int64?
        let seedInput = seedText.trimmingCharacters(in: .whitespaces)
        if !seedInput.isEmpty {
            guard let parsed = Int64(seedInput) else { throw TryError.imageSeed }
            seed = parsed
        }
        var chosenGuidance: Double?
        if takesGuidance, customGuidance {
            guard guidance >= 0 else { throw TryError.imageGuidance }
            chosenGuidance = guidance
        }
        return ImageRequest(
            model: model, prompt: text, negativePrompt: negative, width: size?.0, height: size?.1, count: count,
            steps: chosenSteps, seed: seed, guidance: chosenGuidance)
    }

    private func checkSize() throws {
        let limits = limits ?? ImageGenerationLimits()
        let low = max(limits.minSide, 1)
        for side in [width, height] {
            if side < low || (limits.maxSide > 0 && side > limits.maxSide) {
                throw TryError.imageSide(min: low, max: limits.maxSide)
            }
            if limits.sideMultiple > 1, side % limits.sideMultiple != 0 {
                throw TryError.imageMultiple(limits.sideMultiple)
            }
        }
        if limits.maxPixels > 0, width * height > limits.maxPixels { throw TryError.imagePixels(max: limits.maxPixels) }
    }

    /// Starts a run that `cancel()` can stop.
    public func start() {
        guard canRun, task == nil else { return }
        task = Task { [weak self] in
            await self?.run()
            self?.task = nil
        }
    }

    public func cancel() {
        task?.cancel()
    }

    public func run() async {
        guard canRun else { return }
        let request: ImageRequest
        do {
            request = try makeRequest()
        } catch {
            status.fail(error)
            return
        }
        status.begin()
        progress = ImageProgressState(image: 0, images: request.count, step: 0, steps: 0)
        defer { progress = nil }
        do {
            let (images, elapsed) = try await context.perform { client in
                var finished: [GeneratedImage]?
                for try await event in client.generateImages(request) {
                    switch event {
                    case .progress(let image, let step, let steps):
                        await self.apply(image: image, of: request.count, step: step, steps: steps)
                    case .finished(let pictures):
                        finished = pictures
                    }
                }
                // A stream that ends quietly was cancelled; the client reports every other early end.
                guard let finished else { throw CancellationError() }
                return finished
            }
            let size = request.width.flatMap { width in request.height.map { (width, $0) } }
            result = ImageTryResult(
                images: images, prompt: request.prompt, seconds: elapsed,
                model: context.resolve(model, kind: .image)?.id ?? model, size: size.map { (width: $0.0, height: $0.1) }
            )
            status.end()
        } catch is CancellationError {
            status.end()
        } catch {
            status.fail(error)
        }
    }

    private func apply(image: Int, of images: Int, step: Int, steps: Int) {
        progress = ImageProgressState(image: image, images: images, step: step, steps: steps)
    }
}

// MARK: - The tab host

@MainActor
@Observable
public final class TryViewModel {
    public var kind: ModelKind = .chat
    public let embedding: EmbeddingTryViewModel
    public let rerank: RerankTryViewModel
    public let transcribe: TranscribeTryViewModel
    public let speech: SpeechTryViewModel
    public let image: ImageTryViewModel
    public let separate: SeparateTryViewModel
    private let models: @MainActor () -> [Model]

    public init(
        context: TryContext, recorder: any AudioRecording, player: any AudioPlayback
    ) {
        embedding = EmbeddingTryViewModel(context: context)
        rerank = RerankTryViewModel(context: context)
        transcribe = TranscribeTryViewModel(context: context, recorder: recorder)
        speech = SpeechTryViewModel(context: context, player: player, recorder: recorder)
        image = ImageTryViewModel(context: context)
        separate = SeparateTryViewModel(context: context, player: player)
        models = context.models
    }

    /// Kinds that have at least one usable model show first-class; the others stay selectable so the empty tab can
    /// say what is missing.
    public func modelCount(for kind: ModelKind) -> Int {
        models().filter { model in
            (kind == .chat ? model.kind.servesChat : model.kind == kind) && model.state != .unavailable
        }.count
    }

    /// A token was made by hand: errors about a missing token no longer apply.
    public func credentialsChanged() {
        embedding.clearTokenError()
        rerank.clearTokenError()
        transcribe.clearTokenError()
        speech.clearTokenError()
        image.clearTokenError()
        separate.clearTokenError()
    }

    public func leave() {
        speech.stopPlayback()
        separate.stopPlayback()
        transcribe.cancelRecording()
        speech.cancelSampleRecording()
    }
}

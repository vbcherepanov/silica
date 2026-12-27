import Foundation

/// What a model does (docs/gateway-spec.md, "Modalities"). Kinds the app does not know decode to `.unknown`.
public enum ModelKind: String, Sendable, Codable, CaseIterable, Hashable {
    case chat, vision, embedding, rerank, asr, tts, image, separation, unknown

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = ModelKind(rawValue: raw) ?? .unknown
    }

    /// Chat and vision models run the generate op. A model of unknown kind is offered where chat is, because the
    /// gateway also lets it pass the pre-check until the engine reports the real kind.
    public var servesChat: Bool { self == .chat || self == .vision || self == .unknown }

    /// Kinds that have a try-out tab in the app.
    public static let tryable: [ModelKind] = [.chat, .embedding, .rerank, .asr, .tts, .image, .separation]

    public var title: String {
        switch self {
        case .chat: Loc.tr("Chat")
        case .vision: Loc.tr("Vision")
        case .embedding: Loc.tr("Embeddings")
        case .rerank: Loc.tr("Reranking")
        case .asr: Loc.tr("Speech to text")
        case .tts: Loc.tr("Text to speech")
        case .image: Loc.tr("Image generation")
        case .separation: Loc.tr("Voice separation")
        case .unknown: Loc.tr("Unknown")
        }
    }

    public var symbolName: String {
        switch self {
        case .chat: "bubble.left.and.bubble.right"
        case .vision: "eye"
        case .embedding: "point.3.connected.trianglepath.dotted"
        case .rerank: "list.number"
        case .asr: "waveform"
        case .tts: "speaker.wave.2"
        case .image: "photo"
        case .separation: "person.2.wave.2"
        case .unknown: "questionmark.circle"
        }
    }

    /// Order of the groups in pickers.
    public var sortRank: Int {
        switch self {
        case .chat: 0
        case .vision: 1
        case .embedding: 2
        case .rerank: 3
        case .asr: 4
        case .tts: 5
        case .image: 6
        case .separation: 7
        case .unknown: 8
        }
    }

    /// Text-model group of the menu-bar picker: chat, vision and not-yet-known models.
    public var pickerGroup: ModelKind { servesChat ? .chat : self }
}

/// What runs a model: the engine says it in `capabilities.backend` and `capabilities.device`.
public enum ModelBackend {
    public static func title(_ raw: String) -> String {
        switch raw.lowercased() {
        case "mlx": "MLX"
        case "whisper.cpp": "whisper.cpp"
        case "ctranslate2": "CTranslate2"
        default: raw
        }
    }

    public static func deviceTitle(_ raw: String) -> String {
        switch raw.lowercased() {
        case "gpu": "GPU"
        case "cpu": "CPU"
        default: raw
        }
    }
}

extension KeyedDecodingContainer {
    /// One malformed or missing field must not break the whole model list.
    func lenient<T: Decodable>(_ key: Key, _ fallback: T) -> T {
        ((try? decodeIfPresent(T.self, forKey: key)) ?? nil) ?? fallback
    }
}

public struct VisionLimits: Sendable, Codable, Equatable {
    public var maxImages = 0
    public var maxImagePixels = 0
    public var maxImageBytes = 0
    public var formats: [String] = []
    public var processorMaxPixels = 0

    enum CodingKeys: String, CodingKey {
        case maxImages = "max_images"
        case maxImagePixels = "max_image_pixels"
        case maxImageBytes = "max_image_bytes"
        case formats
        case processorMaxPixels = "processor_max_pixels"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        maxImages = c.lenient(.maxImages, 0)
        maxImagePixels = c.lenient(.maxImagePixels, 0)
        maxImageBytes = c.lenient(.maxImageBytes, 0)
        formats = c.lenient(.formats, [])
        processorMaxPixels = c.lenient(.processorMaxPixels, 0)
    }
}

public struct EmbeddingLimits: Sendable, Codable, Equatable {
    public var dimensions = 0
    public var minDimensions = 0
    public var maxBatch = 0
    public var maxInputTokens = 0
    public var normalized = false
    public var instruction = false

    enum CodingKeys: String, CodingKey {
        case dimensions
        case minDimensions = "min_dimensions"
        case maxBatch = "max_batch"
        case maxInputTokens = "max_input_tokens"
        case normalized, instruction
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        dimensions = c.lenient(.dimensions, 0)
        minDimensions = c.lenient(.minDimensions, 0)
        maxBatch = c.lenient(.maxBatch, 0)
        maxInputTokens = c.lenient(.maxInputTokens, 0)
        normalized = c.lenient(.normalized, false)
        instruction = c.lenient(.instruction, false)
    }
}

public struct RerankLimits: Sendable, Codable, Equatable {
    public var maxDocuments = 0
    public var maxInputTokens = 0

    enum CodingKeys: String, CodingKey {
        case maxDocuments = "max_documents"
        case maxInputTokens = "max_input_tokens"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        maxDocuments = c.lenient(.maxDocuments, 0)
        maxInputTokens = c.lenient(.maxInputTokens, 0)
    }
}

public struct SpeechRecognitionLimits: Sendable, Codable, Equatable {
    public var sampleRate = 0
    public var maxAudioSeconds = 0.0
    public var maxAudioBytes = 0
    public var formats: [String] = []
    public var languages: [String] = []
    public var languageDetection = false
    public var timestamps = false
    public var wordTimestamps = false
    public var tasks: [String] = []
    public var prompt = false

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case maxAudioSeconds = "max_audio_seconds"
        case maxAudioBytes = "max_audio_bytes"
        case formats, languages
        case languageDetection = "language_detection"
        case timestamps
        case wordTimestamps = "word_timestamps"
        case tasks, prompt
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sampleRate = c.lenient(.sampleRate, 0)
        maxAudioSeconds = c.lenient(.maxAudioSeconds, 0)
        maxAudioBytes = c.lenient(.maxAudioBytes, 0)
        formats = c.lenient(.formats, [])
        languages = c.lenient(.languages, [])
        languageDetection = c.lenient(.languageDetection, false)
        timestamps = c.lenient(.timestamps, false)
        wordTimestamps = c.lenient(.wordTimestamps, false)
        tasks = c.lenient(.tasks, [])
        prompt = c.lenient(.prompt, false)
    }
}

public struct VoiceCloningLimits: Sendable, Codable, Equatable {
    public var minSeconds = 0.0
    public var maxSeconds = 0.0
    public var maxBytes = 0
    public var formats: [String] = []
    public var referenceText = ""
    /// Every request must carry a sample or a stored voice (a cloning-only model).
    public var referenceRequired = false

    enum CodingKeys: String, CodingKey {
        case minSeconds = "min_seconds"
        case maxSeconds = "max_seconds"
        case maxBytes = "max_bytes"
        case formats
        case referenceText = "reference_text"
        case referenceRequired = "reference_required"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        minSeconds = c.lenient(.minSeconds, 0)
        maxSeconds = c.lenient(.maxSeconds, 0)
        maxBytes = c.lenient(.maxBytes, 0)
        formats = c.lenient(.formats, [])
        referenceText = c.lenient(.referenceText, "")
        referenceRequired = c.lenient(.referenceRequired, false)
    }
}

public struct SpeechSynthesisLimits: Sendable, Codable, Equatable {
    public var sampleRate = 0
    public var voices: [String] = []
    public var voicesByLanguage: [String: [String]] = [:]
    public var defaultVoice = ""
    public var languages: [String] = []
    public var maxInputChars = 0
    public var streaming = false
    public var formats: [String] = []
    /// `[min, max]`; `[1, 1]` or an absent range means the speed cannot be changed.
    public var speedRange: [Double] = []
    public var instructions = false
    public var voiceCloning: VoiceCloningLimits?

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case voices
        case voicesByLanguage = "voices_by_language"
        case defaultVoice = "default_voice"
        case languages
        case maxInputChars = "max_input_chars"
        case streaming, formats
        case speedRange = "speed_range"
        case instructions
        case voiceCloning = "voice_cloning"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sampleRate = c.lenient(.sampleRate, 0)
        voices = c.lenient(.voices, [])
        voicesByLanguage = c.lenient(.voicesByLanguage, [:])
        defaultVoice = c.lenient(.defaultVoice, "")
        languages = c.lenient(.languages, [])
        maxInputChars = c.lenient(.maxInputChars, 0)
        streaming = c.lenient(.streaming, false)
        formats = c.lenient(.formats, [])
        speedRange = c.lenient(.speedRange, [])
        instructions = c.lenient(.instructions, false)
        voiceCloning = c.lenient(.voiceCloning, nil as VoiceCloningLimits?)
    }

    /// The speed bounds when the model lets the speed change.
    public var speedBounds: ClosedRange<Double>? {
        guard speedRange.count == 2, speedRange[0] < speedRange[1], speedRange[0] > 0 else { return nil }
        return speedRange[0]...speedRange[1]
    }
}

public struct ImageGenerationLimits: Sendable, Codable, Equatable {
    public var maxImages = 0
    public var minSide = 0
    public var maxSide = 0
    public var sideMultiple = 0
    public var maxPixels = 0
    public var defaultWidth = 0
    public var defaultHeight = 0
    public var defaultSteps = 0
    public var maxSteps = 0
    public var guidance = false
    public var negativePrompt = false
    public var formats: [String] = []

    enum CodingKeys: String, CodingKey {
        case maxImages = "max_images"
        case minSide = "min_side"
        case maxSide = "max_side"
        case sideMultiple = "side_multiple"
        case maxPixels = "max_pixels"
        case defaultWidth = "default_width"
        case defaultHeight = "default_height"
        case defaultSteps = "default_steps"
        case maxSteps = "max_steps"
        case guidance
        case negativePrompt = "negative_prompt"
        case formats
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        maxImages = c.lenient(.maxImages, 0)
        minSide = c.lenient(.minSide, 0)
        maxSide = c.lenient(.maxSide, 0)
        sideMultiple = c.lenient(.sideMultiple, 0)
        maxPixels = c.lenient(.maxPixels, 0)
        defaultWidth = c.lenient(.defaultWidth, 0)
        defaultHeight = c.lenient(.defaultHeight, 0)
        defaultSteps = c.lenient(.defaultSteps, 0)
        maxSteps = c.lenient(.maxSteps, 0)
        guidance = c.lenient(.guidance, false)
        negativePrompt = c.lenient(.negativePrompt, false)
        formats = c.lenient(.formats, [])
    }
}

public struct OverlapGateLimits: Sendable, Codable, Equatable {
    /// What the verdict is measured on (for example `sources`).
    public var basis = ""
    public var frameSeconds = 0.0
    public var activeDb = 0.0
    public var maxCorrelation = 0.0
    public var minRunSeconds = 0.0

    enum CodingKeys: String, CodingKey {
        case basis
        case frameSeconds = "frame_seconds"
        case activeDb = "active_db"
        case maxCorrelation = "max_correlation"
        case minRunSeconds = "min_run_seconds"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        basis = c.lenient(.basis, "")
        frameSeconds = c.lenient(.frameSeconds, 0)
        activeDb = c.lenient(.activeDb, 0)
        maxCorrelation = c.lenient(.maxCorrelation, 0)
        minRunSeconds = c.lenient(.minRunSeconds, 0)
    }
}

public struct SpeechSeparationLimits: Sendable, Codable, Equatable {
    public var sampleRate = 0
    /// How many voices the model splits a recording into.
    public var speakers = 0
    public var maxAudioSeconds = 0.0
    public var maxAudioBytes = 0
    public var formats: [String] = []
    public var outputFormat = ""
    /// Length of the piece the model works on at a time.
    public var windowSeconds = 0.0
    public var overlapGate: OverlapGateLimits?

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case speakers
        case maxAudioSeconds = "max_audio_seconds"
        case maxAudioBytes = "max_audio_bytes"
        case formats
        case outputFormat = "output_format"
        case windowSeconds = "window_seconds"
        case overlapGate = "overlap_gate"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sampleRate = c.lenient(.sampleRate, 0)
        speakers = c.lenient(.speakers, 0)
        maxAudioSeconds = c.lenient(.maxAudioSeconds, 0)
        maxAudioBytes = c.lenient(.maxAudioBytes, 0)
        formats = c.lenient(.formats, [])
        outputFormat = c.lenient(.outputFormat, "")
        windowSeconds = c.lenient(.windowSeconds, 0)
        overlapGate = c.lenient(.overlapGate, nil as OverlapGateLimits?)
    }
}

/// The capability object of a loaded or probed model (`modality` of the admin model view). Exactly one of the
/// kind blocks is present; fields the gateway adds later are ignored.
public struct ModalityCaps: Sendable, Codable, Equatable {
    public var operations: [String] = []
    public var maxConcurrency = 0
    /// What runs the model (`mlx`, `whisper.cpp`, `ctranslate2`); empty when the engine did not say.
    public var backend = ""
    /// `gpu` or `cpu`; empty when the engine did not say.
    public var device = ""
    public var vision: VisionLimits?
    public var embedding: EmbeddingLimits?
    public var rerank: RerankLimits?
    public var asr: SpeechRecognitionLimits?
    public var tts: SpeechSynthesisLimits?
    public var image: ImageGenerationLimits?
    public var separation: SpeechSeparationLimits?

    enum CodingKeys: String, CodingKey {
        case operations
        case maxConcurrency = "max_concurrency"
        case backend, device, vision, embedding, rerank, asr, tts, image, separation
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        operations = c.lenient(.operations, [])
        maxConcurrency = c.lenient(.maxConcurrency, 0)
        backend = c.lenient(.backend, "")
        device = c.lenient(.device, "")
        vision = c.lenient(.vision, nil as VisionLimits?)
        embedding = c.lenient(.embedding, nil as EmbeddingLimits?)
        rerank = c.lenient(.rerank, nil as RerankLimits?)
        asr = c.lenient(.asr, nil as SpeechRecognitionLimits?)
        tts = c.lenient(.tts, nil as SpeechSynthesisLimits?)
        image = c.lenient(.image, nil as ImageGenerationLimits?)
        separation = c.lenient(.separation, nil as SpeechSeparationLimits?)
    }
}

extension Model {
    /// "MLX · GPU" when the engine said how the model runs; nil otherwise.
    public var backendText: String? {
        let parts = [
            modality.map(\.backend).flatMap { $0.isEmpty ? nil : ModelBackend.title($0) },
            modality.map(\.device).flatMap { $0.isEmpty ? nil : ModelBackend.deviceTitle($0) },
        ].compactMap { $0 }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    /// Short facts about what the model can do, from the capability object; empty until the model is probed.
    public var capabilitySummary: [String] {
        guard let modality else { return [] }
        switch kind {
        case .vision:
            guard let vision = modality.vision, vision.maxImages > 0 else { return [] }
            return [Loc.format("Images: up to %lld", vision.maxImages)]
        case .embedding:
            guard let limits = modality.embedding else { return [] }
            var parts: [String] = []
            if limits.dimensions > 0 { parts.append(Loc.format("%lld dimensions", limits.dimensions)) }
            if limits.maxBatch > 0 { parts.append(Loc.format("Texts per request: up to %lld", limits.maxBatch)) }
            if limits.instruction { parts.append(Loc.tr("takes an instruction")) }
            return parts
        case .rerank:
            guard let limits = modality.rerank, limits.maxDocuments > 0 else { return [] }
            return [Loc.format("Documents: up to %lld", limits.maxDocuments)]
        case .asr:
            guard let limits = modality.asr else { return [] }
            var parts: [String] = []
            parts.append(
                limits.languages.isEmpty
                    ? Loc.tr("any language") : Loc.format("%lld languages", limits.languages.count))
            if limits.languageDetection { parts.append(Loc.tr("detects the language")) }
            if limits.timestamps { parts.append(Loc.tr("timestamps")) }
            if limits.tasks.contains("translate") { parts.append(Loc.tr("translation")) }
            if limits.maxAudioSeconds > 0 {
                parts.append(Loc.format("Audio: up to %1$@", Fmt.duration(limits.maxAudioSeconds * 1000)))
            }
            return parts
        case .tts:
            guard let limits = modality.tts else { return [] }
            var parts: [String] = []
            if !limits.voices.isEmpty || !limits.languages.isEmpty {
                parts.append(
                    Loc.format(
                        "%1$@, %2$@", Loc.format("%lld voices", limits.voices.count),
                        Loc.format("%lld languages", limits.languages.count)))
            }
            if limits.speedBounds != nil { parts.append(Loc.tr("speed control")) }
            if limits.voiceCloning != nil { parts.append(Loc.tr("voice cloning")) }
            return parts
        case .image:
            guard let limits = modality.image, limits.maxImages > 0 else { return [] }
            return [Loc.format("Images: up to %lld", limits.maxImages)]
        case .separation:
            guard let limits = modality.separation else { return [] }
            var parts: [String] = []
            if limits.speakers > 0 { parts.append(Loc.format("%lld speakers", limits.speakers)) }
            if limits.overlapGate != nil { parts.append(Loc.tr("overlap check")) }
            if limits.maxAudioSeconds > 0 {
                parts.append(Loc.format("Audio: up to %1$@", Fmt.duration(limits.maxAudioSeconds * 1000)))
            }
            return parts
        case .chat, .unknown:
            return []
        }
    }

    /// The server's error text for this model in the app's language, with the original words as the detail.
    public var errorReason: LocalizedReason? {
        error.map { ServerReason.describe($0) }
    }

    /// `kind` is the same for models the gateway already decided about and for ones it only suspects.
    public var isAvailable: Bool { state != .unavailable }

    /// The shell command the server's reason names ("pip install …"), so it can be copied. Plain text, not a secret.
    public var installCommand: String? {
        guard state == .unavailable, let error else { return nil }
        return InstallHint.command(in: error)
    }
}

public enum InstallHint {
    private static let pattern: NSRegularExpression? = try? NSRegularExpression(
        pattern:
            #"(?:(?:python3?\s+-m\s+)?pip3?\s+install|uv\s+(?:pip\s+)?(?:install|add)|pipx\s+install|uv\s+sync|brew\s+install|conda\s+install)\s+[^\n`"'<>;|&]+"#
    )

    /// The first install command in `text`, without trailing punctuation.
    public static func command(in text: String) -> String? {
        guard let match = pattern?.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
            let range = Range(match.range, in: text)
        else { return nil }
        let command = text[range].trimmingCharacters(in: CharacterSet(charactersIn: " .,;:)]}"))
        return command.isEmpty ? nil : command
    }
}

extension RequestRecord {
    /// What a non-chat request processed ("3 items · 12 s in"); nil for chat requests and when nothing was counted.
    public var workText: String? {
        var parts: [String] = []
        // Speech requests always have one item; the count only says something for embeddings and reranking.
        if let items, items > 0, kind == .embedding || kind == .rerank {
            parts.append(Loc.format("%lld items", items))
        }
        if let audioInSeconds, audioInSeconds > 0 {
            parts.append(Loc.format("%1$@ of audio in", Fmt.duration(audioInSeconds * 1000)))
        }
        if let audioOutSeconds, audioOutSeconds > 0 {
            parts.append(Loc.format("%1$@ of audio out", Fmt.duration(audioOutSeconds * 1000)))
        }
        if let chars, chars > 0 { parts.append(Loc.format("%lld characters", chars)) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}

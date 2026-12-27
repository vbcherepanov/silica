import Foundation

public struct EmbeddingOutcome: Sendable, Equatable {
    public var vectors: [[Double]]
    public var promptTokens: Int
    /// The model that answered; the gateway fills it in when the request said `auto`.
    public var model: String
    public var dimensions: Int { vectors.first?.count ?? 0 }
}

public struct RerankHit: Sendable, Equatable {
    public var index: Int
    public var score: Double
}

public struct RerankOutcome: Sendable, Equatable {
    /// Best first, as the gateway sorted them.
    public var hits: [RerankHit]
    public var promptTokens: Int
    public var model: String
}

public struct TranscriptSegment: Sendable, Equatable {
    public var start: Double
    public var end: Double
    public var text: String
}

public struct TranscriptOutcome: Sendable, Equatable {
    public var text: String
    public var language: String?
    /// Seconds of audio, from the answer.
    public var audioSeconds: Double?
    public var segments: [TranscriptSegment]
}

public struct SpeechOutcome: Sendable, Equatable {
    /// A complete WAV file (the header is repaired when the gateway streamed it with unknown lengths).
    public var wav: Data
    public var durationSeconds: Double?
}

/// Speech as it arrives: the format is known from the response headers before the first sample.
public struct SpeechStream: Sendable {
    public var sampleRate: Int
    public var channels: Int
    /// PCM16 little-endian, whole frames only.
    public var chunks: AsyncThrowingStream<Data, any Error>

    public init(sampleRate: Int, channels: Int, chunks: AsyncThrowingStream<Data, any Error>) {
        self.sampleRate = sampleRate
        self.channels = channels
        self.chunks = chunks
    }
}

/// A voice stored on the server from a sample (`/v1/audio/voices`).
public struct StoredVoice: Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var durationSeconds: Double?
    public var bytes: Int
    public var referenceText: String?
    /// Made through the admin socket: every token can use it, none can delete it.
    public var shared: Bool

    public init(
        id: String, name: String, durationSeconds: Double? = nil, bytes: Int = 0, referenceText: String? = nil,
        shared: Bool = false
    ) {
        self.id = id
        self.name = name
        self.durationSeconds = durationSeconds
        self.bytes = bytes
        self.referenceText = referenceText
        self.shared = shared
    }
}

/// Where the voice of a cloning request comes from.
public enum VoiceReference: Sendable, Equatable {
    case sample(Data, fileExtension: String, text: String?)
    case stored(name: String)
}

/// One request of `POST /v1/images/generations`. Fields left nil take the model's own default.
public struct ImageRequest: Sendable, Equatable {
    public var model: String
    public var prompt: String
    public var negativePrompt: String
    public var width: Int?
    public var height: Int?
    public var count: Int
    public var steps: Int?
    public var seed: Int64?
    public var guidance: Double?

    public init(
        model: String, prompt: String, negativePrompt: String = "", width: Int? = nil, height: Int? = nil,
        count: Int = 1, steps: Int? = nil, seed: Int64? = nil, guidance: Double? = nil
    ) {
        self.model = model
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.width = width
        self.height = height
        self.count = count
        self.steps = steps
        self.seed = seed
        self.guidance = guidance
    }
}

public struct GeneratedImage: Sendable, Equatable, Identifiable {
    public var id: Int
    /// A PNG file.
    public var png: Data
    /// The seed that made this picture (the request's seed plus its position).
    public var seed: Int64?

    public init(id: Int, png: Data, seed: Int64?) {
        self.id = id
        self.png = png
        self.seed = seed
    }
}

public enum ImageEvent: Sendable, Equatable {
    /// One denoising step of picture `image` (counted from 0).
    case progress(image: Int, step: Int, steps: Int)
    case finished([GeneratedImage])
}

/// A stretch of the recording where two voices sound at once.
public struct OverlapSegment: Sendable, Equatable, Decodable {
    public var start: Double
    public var end: Double

    public init(start: Double, end: Double) {
        self.start = start
        self.end = end
    }
}

/// The gateway's verdict on whether voices overlap in the recording.
public struct OverlapVerdict: Sendable, Equatable, Decodable {
    /// nil when the model could not tell.
    public var detected: Bool?
    public var basis: String
    public var segments: [OverlapSegment]
    public var overlapSeconds: Double
    public var bothActiveSeconds: Double
    public var medianCorrelation: Double?

    enum CodingKeys: String, CodingKey {
        case detected, basis, segments
        case overlapSeconds = "overlap_seconds"
        case bothActiveSeconds = "both_active_seconds"
        case medianCorrelation = "median_correlation"
    }

    public init(
        detected: Bool?, basis: String = "", segments: [OverlapSegment] = [], overlapSeconds: Double = 0,
        bothActiveSeconds: Double = 0, medianCorrelation: Double? = nil
    ) {
        self.detected = detected
        self.basis = basis
        self.segments = segments
        self.overlapSeconds = overlapSeconds
        self.bothActiveSeconds = bothActiveSeconds
        self.medianCorrelation = medianCorrelation
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        detected = c.lenient(.detected, nil as Bool?)
        basis = c.lenient(.basis, "")
        segments = c.lenient(.segments, [])
        overlapSeconds = c.lenient(.overlapSeconds, 0)
        bothActiveSeconds = c.lenient(.bothActiveSeconds, 0)
        medianCorrelation = c.lenient(.medianCorrelation, nil as Double?)
    }
}

/// One voice of the recording as its own file.
public struct SeparatedSource: Sendable, Equatable, Identifiable {
    public var speaker: Int
    /// A complete WAV file.
    public var wav: Data
    public var samples: Int
    /// Level of the voice, 0...1 of full scale.
    public var rms: Double
    public var activeSeconds: Double
    public var id: Int { speaker }

    public init(speaker: Int, wav: Data, samples: Int = 0, rms: Double = 0, activeSeconds: Double = 0) {
        self.speaker = speaker
        self.wav = wav
        self.samples = samples
        self.rms = rms
        self.activeSeconds = activeSeconds
    }
}

public struct SeparationOutcome: Sendable, Equatable {
    public var model: String
    public var sampleRate: Int
    /// Seconds of audio, from the answer.
    public var audioSeconds: Double?
    /// The factor the gateway applied to the voices so they do not clip.
    public var gain: Double?
    public var overlap: OverlapVerdict
    public var sources: [SeparatedSource]

    public init(
        model: String, sampleRate: Int, audioSeconds: Double?, gain: Double?, overlap: OverlapVerdict,
        sources: [SeparatedSource]
    ) {
        self.model = model
        self.sampleRate = sampleRate
        self.audioSeconds = audioSeconds
        self.gain = gain
        self.overlap = overlap
        self.sources = sources
    }
}

/// `POST /v1/audio/separations` as the gateway answers it; fields the app does not use are ignored.
struct SeparationResponse: Decodable {
    struct Source: Decodable {
        var speaker: Int
        var audio: String
        var samples: Int?
        var rms: Double?
        var activeSeconds: Double?

        enum CodingKeys: String, CodingKey {
            case speaker, audio, samples, rms
            case activeSeconds = "active_seconds"
        }
    }

    struct Usage: Decodable {
        var audioSeconds: Double?

        enum CodingKeys: String, CodingKey { case audioSeconds = "audio_seconds" }
    }

    var model: String?
    var sampleRate: Int?
    var duration: Double?
    var gain: Double?
    var overlap: OverlapVerdict?
    var sources: [Source]
    var usage: Usage?

    enum CodingKeys: String, CodingKey {
        case model, duration, gain, overlap, sources, usage
        case sampleRate = "sample_rate"
    }

    /// Turns the base64 audio into WAV files; an answer whose audio is not base64 is invalid.
    func outcome(requestedModel: String) throws -> SeparationOutcome {
        let separated = try sources.map { source -> SeparatedSource in
            guard let audio = Data(base64Encoded: source.audio) else { throw ChatError.invalidEvent }
            return SeparatedSource(
                speaker: source.speaker, wav: WAVFile.normalised(audio), samples: source.samples ?? 0,
                rms: source.rms ?? 0, activeSeconds: source.activeSeconds ?? 0)
        }
        return SeparationOutcome(
            model: model ?? requestedModel, sampleRate: sampleRate ?? 0,
            audioSeconds: duration ?? usage?.audioSeconds, gain: gain,
            overlap: overlap ?? OverlapVerdict(detected: nil), sources: separated.sorted { $0.speaker < $1.speaker })
    }
}

/// The public `/v1` routes that are not chat, called with the same token and address as the built-in chat.
public protocol ModalityClient: Sendable {
    func embed(model: String, inputs: [String]) async throws -> EmbeddingOutcome
    func rerank(model: String, query: String, documents: [String]) async throws -> RerankOutcome
    func transcribe(
        model: String, audio: Data, fileExtension: String, language: String?, task: String?, segments: Bool
    ) async throws -> TranscriptOutcome
    /// Splits the voices of one recording into a file per speaker; `speakers` nil leaves the count to the model.
    func separate(model: String, audio: Data, fileExtension: String, speakers: Int?) async throws
        -> SeparationOutcome
    func speak(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?
    ) async throws -> SpeechOutcome
    /// Starts the speech and returns once the server answered; the audio follows chunk by chunk.
    func openSpeech(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?
    ) async throws -> SpeechStream
    func voices() async throws -> [StoredVoice]
    func createVoice(name: String, sample: Data, fileExtension: String, referenceText: String?) async throws
        -> StoredVoice
    func deleteVoice(id: String) async throws
    /// Streams the progress of the generation, then the pictures. Ends without `finished` only when cancelled.
    func generateImages(_ request: ImageRequest) -> AsyncThrowingStream<ImageEvent, any Error>
}

public struct OpenAIModalityClient: ModalityClient {
    private let baseURL: URL
    private let key: Secret?
    private let session: URLSession

    public init(endpoint: ChatEndpoint, key: Secret?, configuration: URLSessionConfiguration = .ephemeral) throws {
        guard let url = endpoint.baseURL else { throw ChatError.insecureEndpoint }
        guard endpoint.secure || ServeSettings.isLoopback(endpoint.host) else { throw ChatError.insecureEndpoint }
        configuration.httpCookieStorage = nil
        configuration.urlCache = nil
        configuration.timeoutIntervalForRequest = 600
        configuration.tlsMinimumSupportedProtocolVersion = .TLSv12
        baseURL = url
        self.key = key
        session = URLSession(
            configuration: configuration, delegate: LocalCATrustDelegate(caPEM: endpoint.caCertificatePEM),
            delegateQueue: nil)
    }

    // MARK: - Routes

    public func embed(model: String, inputs: [String]) async throws -> EmbeddingOutcome {
        let body = try JSONSerialization.data(withJSONObject: ["model": model, "input": inputs])
        let object = try await json(path: "v1/embeddings", body: body, contentType: "application/json")
        guard let data = object["data"] as? [[String: Any]] else { throw ChatError.invalidEvent }
        let ordered = data.sorted { ($0["index"] as? Int ?? 0) < ($1["index"] as? Int ?? 0) }
        let vectors = ordered.compactMap { ($0["embedding"] as? [Any])?.compactMap { Self.number($0) } }
        guard vectors.count == inputs.count else { throw ChatError.invalidEvent }
        let usage = object["usage"] as? [String: Any]
        return EmbeddingOutcome(
            vectors: vectors, promptTokens: usage?["prompt_tokens"] as? Int ?? 0,
            model: object["model"] as? String ?? model)
    }

    public func rerank(model: String, query: String, documents: [String]) async throws -> RerankOutcome {
        let body = try JSONSerialization.data(withJSONObject: ["model": model, "query": query, "documents": documents])
        let object = try await json(path: "v1/rerank", body: body, contentType: "application/json")
        guard let results = object["results"] as? [[String: Any]] else { throw ChatError.invalidEvent }
        let hits = results.compactMap { item -> RerankHit? in
            guard let index = item["index"] as? Int, let score = Self.number(item["relevance_score"] as Any) else {
                return nil
            }
            return RerankHit(index: index, score: score)
        }
        let usage = object["usage"] as? [String: Any]
        return RerankOutcome(
            hits: hits, promptTokens: usage?["prompt_tokens"] as? Int ?? 0, model: object["model"] as? String ?? model)
    }

    public func transcribe(
        model: String, audio: Data, fileExtension: String, language: String?, task: String?, segments: Bool
    ) async throws -> TranscriptOutcome {
        var form = MultipartForm()
        form.addField("model", model)
        form.addField("response_format", "verbose_json")
        if let language, !language.isEmpty { form.addField("language", language) }
        if let task, !task.isEmpty { form.addField("task", task) }
        if segments { form.addField("timestamp_granularities[]", "segment") }
        // The gateway never uses the file name; it sniffs the content.
        form.addFile("file", fileName: "audio.\(fileExtension)", contentType: "application/octet-stream", data: audio)
        let object = try await json(path: "v1/audio/transcriptions", body: form.encoded, contentType: form.contentType)
        guard let text = object["text"] as? String else { throw ChatError.invalidEvent }
        let usage = object["usage"] as? [String: Any]
        let parsed = (object["segments"] as? [[String: Any]] ?? []).compactMap { item -> TranscriptSegment? in
            guard let text = item["text"] as? String else { return nil }
            return TranscriptSegment(
                start: Self.number(item["start"] as Any) ?? 0, end: Self.number(item["end"] as Any) ?? 0,
                text: text.trimmingCharacters(in: .whitespaces))
        }
        return TranscriptOutcome(
            text: text, language: object["language"] as? String,
            audioSeconds: Self.number(object["duration"] as Any) ?? Self.number(usage?["seconds"] as Any),
            segments: parsed)
    }

    public func separate(model: String, audio: Data, fileExtension: String, speakers: Int?) async throws
        -> SeparationOutcome
    {
        var form = MultipartForm()
        form.addField("model", model)
        if let speakers { form.addField("speakers", "\(speakers)") }
        form.addFile("file", fileName: "audio.\(fileExtension)", contentType: "application/octet-stream", data: audio)
        let data = try await send(path: "v1/audio/separations", body: form.encoded, contentType: form.contentType)
        let response: SeparationResponse
        do {
            response = try JSONDecoder().decode(SeparationResponse.self, from: data)
        } catch {
            throw ChatError.invalidEvent
        }
        return try response.outcome(requestedModel: model)
    }

    public func speak(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?
    ) async throws -> SpeechOutcome {
        let (body, contentType) = try Self.speechBody(
            model: model, text: text, voice: voice, language: language, speed: speed, reference: reference,
            format: "wav")
        let data = try await send(path: "v1/audio/speech", body: body, contentType: contentType)
        let wav = WAVFile.normalised(data)
        guard let info = WAVFile.info(wav) else { throw ChatError.invalidEvent }
        return SpeechOutcome(wav: wav, durationSeconds: info.durationSeconds)
    }

    public func openSpeech(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?
    ) async throws -> SpeechStream {
        let (body, contentType) = try Self.speechBody(
            model: model, text: text, voice: voice, language: language, speed: speed, reference: reference,
            format: "pcm")
        var request = URLRequest(url: baseURL.appendingPathComponent("v1/audio/speech"))
        request.httpMethod = "POST"
        request.setValue(contentType, forHTTPHeaderField: "Content-Type")
        if let key { request.setValue("Bearer \(key.reveal())", forHTTPHeaderField: "Authorization") }
        request.httpBody = body
        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await session.bytes(for: request)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            throw ChatError.transport(SystemFailure.describe(error).text)
        }
        guard let http = response as? HTTPURLResponse else { throw ChatError.invalidEvent }
        guard (200..<300).contains(http.statusCode) else {
            var head = Data()
            do {
                for try await byte in bytes {
                    head.append(byte)
                    if head.count >= 16 * 1024 { break }
                }
            } catch {
                // The status is what matters; a broken body only shortens the message.
            }
            throw OpenAIChatClient.failure(status: http.statusCode, body: head)
        }
        let rate = Int(http.value(forHTTPHeaderField: "X-Audio-Sample-Rate") ?? "") ?? 24000
        let channels = max(1, Int(http.value(forHTTPHeaderField: "X-Audio-Channels") ?? "") ?? 1)
        let frame = 2 * channels
        // Small enough to start playing at once, large enough not to wake the player for every few bytes.
        let flushAt = max(frame, rate * frame / 20 / frame * frame)
        let chunks = AsyncThrowingStream<Data, any Error> { continuation in
            let reader = Task {
                var pending = Data()
                do {
                    for try await byte in bytes {
                        pending.append(byte)
                        if pending.count >= flushAt {
                            let whole = pending.count / frame * frame
                            continuation.yield(pending.prefix(whole))
                            pending = Data(pending.dropFirst(whole))
                        }
                    }
                    let whole = pending.count / frame * frame
                    if whole > 0 { continuation.yield(pending.prefix(whole)) }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish(throwing: CancellationError())
                } catch let error as URLError where error.code == .cancelled {
                    continuation.finish(throwing: CancellationError())
                } catch {
                    continuation.finish(throwing: ChatError.transport(SystemFailure.describe(error).text))
                }
            }
            continuation.onTermination = { _ in reader.cancel() }
        }
        return SpeechStream(sampleRate: rate, channels: channels, chunks: chunks)
    }

    private static func speechBody(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?,
        format: String
    ) throws -> (Data, String) {
        var fields: [String: Any] = ["model": model, "input": text, "response_format": format]
        if let language, !language.isEmpty { fields["language"] = language }
        if let speed { fields["speed"] = speed }
        switch reference {
        case .sample(let audio, let fileExtension, let transcript):
            var form = MultipartForm()
            for (name, value) in fields { form.addField(name, "\(value)") }
            if let transcript, !transcript.isEmpty { form.addField("reference_text", transcript) }
            form.addFile(
                "reference_audio", fileName: "sample.\(fileExtension)", contentType: "application/octet-stream",
                data: audio)
            return (form.encoded, form.contentType)
        case .stored(let name):
            fields["voice"] = name
        case nil:
            if let voice, !voice.isEmpty { fields["voice"] = voice }
        }
        return (try JSONSerialization.data(withJSONObject: fields), "application/json")
    }

    public func voices() async throws -> [StoredVoice] {
        let data = try await send(path: "v1/audio/voices", method: "GET", body: nil, contentType: nil)
        let object = try? JSONSerialization.jsonObject(with: data)
        let items = (object as? [String: Any])?["data"] as? [[String: Any]] ?? object as? [[String: Any]]
        guard let items else { throw ChatError.invalidEvent }
        return items.compactMap(Self.voice)
    }

    public func createVoice(name: String, sample: Data, fileExtension: String, referenceText: String?) async throws
        -> StoredVoice
    {
        var form = MultipartForm()
        form.addField("name", name)
        if let referenceText, !referenceText.isEmpty { form.addField("reference_text", referenceText) }
        form.addFile(
            "file", fileName: "sample.\(fileExtension)", contentType: "application/octet-stream", data: sample)
        let object = try await json(path: "v1/audio/voices", body: form.encoded, contentType: form.contentType)
        guard let voice = Self.voice(object) else { throw ChatError.invalidEvent }
        return voice
    }

    public func deleteVoice(id: String) async throws {
        let escaped = id.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? id
        _ = try await send(path: "v1/audio/voices/\(escaped)", method: "DELETE", body: nil, contentType: nil)
    }

    private static func voice(_ item: [String: Any]) -> StoredVoice? {
        guard let id = item["id"] as? String, let name = item["name"] as? String else { return nil }
        return StoredVoice(
            id: id, name: name, durationSeconds: number(item["duration_seconds"] as Any),
            bytes: item["bytes"] as? Int ?? 0, referenceText: item["reference_text"] as? String,
            shared: item["shared"] as? Bool ?? false)
    }

    // MARK: - Images

    public func generateImages(_ request: ImageRequest) -> AsyncThrowingStream<ImageEvent, any Error> {
        let (stream, continuation) = AsyncThrowingStream<ImageEvent, any Error>.makeStream()
        let task = Task {
            do {
                try await runImages(request, continuation)
                continuation.finish()
            } catch is CancellationError {
                continuation.finish()
            } catch let error as ChatError {
                continuation.finish(throwing: error)
            } catch let error as URLError where error.code == .cancelled {
                continuation.finish()
            } catch {
                continuation.finish(throwing: ChatError.transport(SystemFailure.describe(error).text))
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    private func runImages(
        _ parameters: ImageRequest, _ continuation: AsyncThrowingStream<ImageEvent, any Error>.Continuation
    ) async throws {
        var request = URLRequest(url: baseURL.appendingPathComponent("v1/images/generations"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let key { request.setValue("Bearer \(key.reveal())", forHTTPHeaderField: "Authorization") }
        request.httpBody = try JSONSerialization.data(withJSONObject: Self.imageBody(parameters))
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse else { throw ChatError.invalidEvent }
        guard (200..<300).contains(http.statusCode) else {
            var body = Data()
            for try await byte in bytes {
                body.append(byte)
                if body.count > 16 * 1024 { break }
            }
            throw OpenAIChatClient.failure(status: http.statusCode, body: body)
        }
        var parser = SSEParser()
        var line = Data()
        var finished = false
        for try await byte in bytes {
            line.append(byte)
            guard byte == 0x0A else { continue }
            let messages: [SSEMessage]
            do { messages = try parser.feed(line) } catch { throw ChatError.invalidEvent }
            line.removeAll(keepingCapacity: true)
            for message in messages where message.data != "[DONE]" {
                guard let event = try Self.imageEvent(from: message.data) else { continue }
                if case .finished = event { finished = true }
                continuation.yield(event)
            }
        }
        guard finished else { throw ChatError.invalidEvent }
    }

    static func imageBody(_ request: ImageRequest) -> [String: Any] {
        var body: [String: Any] = [
            "model": request.model, "prompt": request.prompt, "n": request.count, "stream": true,
            "response_format": "b64_json",
        ]
        if let width = request.width, let height = request.height { body["size"] = "\(width)x\(height)" }
        if let steps = request.steps { body["steps"] = steps }
        if let seed = request.seed { body["seed"] = seed }
        if let guidance = request.guidance { body["guidance"] = guidance }
        if !request.negativePrompt.isEmpty { body["negative_prompt"] = request.negativePrompt }
        return body
    }

    /// One SSE event of the stream; nil for event types this app does not know.
    static func imageEvent(from json: String) throws -> ImageEvent? {
        guard let object = (try? JSONSerialization.jsonObject(with: Data(json.utf8))) as? [String: Any] else {
            throw ChatError.invalidEvent
        }
        if let error = object["error"] as? [String: Any] {
            throw ChatError.server(error["message"] as? String ?? Loc.tr("The server reported an error."))
        }
        switch object["type"] as? String {
        case "image_generation.progress":
            guard let step = object["step"] as? Int, let steps = object["steps"] as? Int else {
                throw ChatError.invalidEvent
            }
            return .progress(image: object["image"] as? Int ?? 0, step: step, steps: steps)
        case "image_generation.completed":
            guard let items = object["data"] as? [[String: Any]], !items.isEmpty else { throw ChatError.invalidEvent }
            let images = try items.enumerated().map { index, item -> GeneratedImage in
                guard let text = item["b64_json"] as? String, let png = Data(base64Encoded: text), !png.isEmpty else {
                    throw ChatError.invalidEvent
                }
                return GeneratedImage(id: index, png: png, seed: (item["seed"] as? NSNumber)?.int64Value)
            }
            return .finished(images)
        default:
            return nil
        }
    }

    // MARK: - Transport

    private func json(path: String, body: Data, contentType: String) async throws -> [String: Any] {
        let data = try await send(path: path, body: body, contentType: contentType)
        guard let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw ChatError.invalidEvent
        }
        return object
    }

    private func send(path: String, method: String = "POST", body: Data?, contentType: String?) async throws -> Data {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = method
        if let contentType { request.setValue(contentType, forHTTPHeaderField: "Content-Type") }
        if let key { request.setValue("Bearer \(key.reveal())", forHTTPHeaderField: "Authorization") }
        request.httpBody = body
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            throw ChatError.transport(SystemFailure.describe(error).text)
        }
        guard let http = response as? HTTPURLResponse else { throw ChatError.invalidEvent }
        guard (200..<300).contains(http.statusCode) else {
            throw OpenAIChatClient.failure(status: http.statusCode, body: data.prefix(16 * 1024))
        }
        return data
    }

    static func number(_ value: Any) -> Double? {
        (value as? NSNumber).map(\.doubleValue)
    }
}

/// `multipart/form-data` body; values are never logged.
struct MultipartForm {
    let boundary = "silica-" + UUID().uuidString
    private var body = Data()

    var contentType: String { "multipart/form-data; boundary=\(boundary)" }

    mutating func addField(_ name: String, _ value: String) {
        body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n".utf8))
    }

    mutating func addFile(_ name: String, fileName: String, contentType: String, data: Data) {
        body.append(
            Data(
                "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"; filename=\"\(fileName)\"\r\nContent-Type: \(contentType)\r\n\r\n"
                    .utf8))
        body.append(data)
        body.append(Data("\r\n".utf8))
    }

    var encoded: Data { body + Data("--\(boundary)--\r\n".utf8) }
}

/// Reads and repairs the header of a PCM WAV file. A streamed answer has 0xFFFFFFFF lengths, which players refuse.
public enum WAVFile {
    public struct Info: Sendable, Equatable {
        public var sampleRate: Int
        public var channels: Int
        public var bitsPerSample: Int
        public var dataBytes: Int

        public var durationSeconds: Double? {
            let bytesPerSecond = sampleRate * channels * bitsPerSample / 8
            return bytesPerSecond > 0 ? Double(dataBytes) / Double(bytesPerSecond) : nil
        }
    }

    private static func u16(_ data: Data, _ offset: Int) -> Int {
        Int(data[data.startIndex + offset]) | Int(data[data.startIndex + offset + 1]) << 8
    }

    private static func u32(_ data: Data, _ offset: Int) -> Int {
        u16(data, offset) | u16(data, offset + 2) << 16
    }

    /// Header facts with the data length taken from the real size of the file.
    public static func info(_ data: Data) -> Info? {
        guard data.count >= 44, data.prefix(4) == Data("RIFF".utf8), data.dropFirst(8).prefix(4) == Data("WAVE".utf8)
        else { return nil }
        var offset = 12
        var format: (rate: Int, channels: Int, bits: Int)?
        while offset + 8 <= data.count {
            let id = String(decoding: data.dropFirst(offset).prefix(4), as: UTF8.self)
            let size = u32(data, offset + 4)
            let body = offset + 8
            if id == "fmt ", body + 16 <= data.count {
                format = (u32(data, body + 4), u16(data, body + 2), u16(data, body + 14))
            } else if id == "data", let format {
                let available = data.count - body
                let length = size == 0xFFFF_FFFF || size > available ? available : size
                return Info(
                    sampleRate: format.rate, channels: format.channels, bitsPerSample: format.bits, dataBytes: length)
            }
            // Chunks are padded to an even size.
            offset = body + size + (size & 1)
            if size == 0xFFFF_FFFF { return nil }
        }
        return nil
    }

    /// A complete 16-bit PCM file around raw samples.
    public static func make(pcm: Data, sampleRate: Int, channels: Int) -> Data {
        var header = Data()
        func put32(_ value: Int) { for byte in 0..<4 { header.append(UInt8((value >> (8 * byte)) & 0xFF)) } }
        func put16(_ value: Int) { for byte in 0..<2 { header.append(UInt8((value >> (8 * byte)) & 0xFF)) } }
        header.append(Data("RIFF".utf8))
        put32(36 + pcm.count)
        header.append(Data("WAVEfmt ".utf8))
        put32(16)
        put16(1)
        put16(channels)
        put32(sampleRate)
        put32(sampleRate * channels * 2)
        put16(channels * 2)
        put16(16)
        header.append(Data("data".utf8))
        put32(pcm.count)
        return header + pcm
    }

    /// The same file with the RIFF and data lengths set to what is there; unchanged when the header is already right.
    public static func normalised(_ data: Data) -> Data {
        guard let info = info(data) else { return data }
        var offset = 12
        var dataOffset: Int?
        while offset + 8 <= data.count {
            let id = String(decoding: data.dropFirst(offset).prefix(4), as: UTF8.self)
            let size = u32(data, offset + 4)
            if id == "data" {
                dataOffset = offset
                break
            }
            offset += 8 + size + (size & 1)
        }
        guard let dataOffset else { return data }
        let end = dataOffset + 8 + info.dataBytes
        var fixed = Data(data.prefix(end))
        func put(_ value: Int, at position: Int) {
            for byte in 0..<4 { fixed[fixed.startIndex + position + byte] = UInt8((value >> (8 * byte)) & 0xFF) }
        }
        put(end - 8, at: 4)
        put(info.dataBytes, at: dataOffset + 4)
        return fixed
    }
}

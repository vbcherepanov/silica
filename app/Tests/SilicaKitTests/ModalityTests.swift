import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers

@testable import SilicaKit

// MARK: - Helpers

private func modelJSON(
    id: String, kind: String? = nil, state: String = "unloaded", error: String? = nil, modality: String? = nil
) -> String {
    var fields = [
        #""id":"\#(id)""#, #""path":"/m/\#(id)""#, #""aliases":[]"#, #""source":"discovered""#,
        #""state":"\#(state)""#, #""pinned":false"#, #""is_default":false"#,
        error.map { #""error":"\#($0)""# } ?? #""error":null"#,
        #""weights_bytes":1000"#, #""footprint_bytes":2000"#, #""kv_budget_bytes":536870912"#,
        #""max_model_len":0"#, #""max_num_seqs":1"#, #""inflight":0"#, #""waiting":0"#, #""tokens_per_second":0"#,
        #""capabilities":{}"#,
    ]
    if let kind { fields.append(#""kind":"\#(kind)""#) }
    if let modality { fields.append(#""modality":\#(modality)"#) }
    return "{" + fields.joined(separator: ",") + "}"
}

private let embeddingCaps =
    #"{"operations":["embed"],"max_concurrency":1,"backend":"mlx","device":"gpu","embedding":{"dimensions":1024,"min_dimensions":1,"max_batch":128,"max_input_tokens":8192,"normalized":true,"instruction":true}}"#
private let ttsCaps =
    #"{"operations":["speak"],"backend":"mlx","device":"gpu","tts":{"sample_rate":24000,"voices":["a","b","c"],"default_voice":"a","languages":["en","fr"],"max_input_chars":500,"speed_range":[0.5,2.0],"voice_cloning":null}}"#
private let asrCaps =
    #"{"operations":["transcribe"],"backend":"whisper.cpp","device":"cpu","asr":{"sample_rate":16000,"max_audio_seconds":600,"max_audio_bytes":1000,"formats":["wav","mp3"],"languages":[],"language_detection":true,"timestamps":true,"tasks":["transcribe","translate"]}}"#

private func png(width: Int, height: Int) -> Data {
    let space = CGColorSpaceCreateDeviceRGB()
    let context = CGContext(
        data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
    let output = NSMutableData()
    let image = context?.makeImage()
    if let image, let destination = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil)
    {
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
    }
    return output as Data
}

private func wav(samples: Int, rate: Int = 8000, unknownLength: Bool = false) -> Data {
    func le(_ value: Int, _ bytes: Int) -> [UInt8] { (0..<bytes).map { UInt8((value >> (8 * $0)) & 0xFF) } }
    let dataBytes = samples * 2
    var out = Data("RIFF".utf8)
    out.append(contentsOf: le(unknownLength ? 0xFFFF_FFFF : 36 + dataBytes, 4))
    out.append(Data("WAVEfmt ".utf8))
    out.append(contentsOf: le(16, 4) + le(1, 2) + le(1, 2) + le(rate, 4) + le(rate * 2, 4) + le(2, 2) + le(16, 2))
    out.append(Data("data".utf8))
    out.append(contentsOf: le(unknownLength ? 0xFFFF_FFFF : dataBytes, 4))
    out.append(Data(count: dataBytes))
    return out
}

// MARK: - Decoding

@Suite(.english) struct ModelKindDecodingTests {
    @Test func absentKindIsChatAndUnknownKindIsUnknown() throws {
        #expect(try decode(Model.self, modelJSON(id: "a")).kind == .chat)
        #expect(try decode(Model.self, modelJSON(id: "a", kind: "unknown")).kind == .unknown)
        let odd = try decode(Model.self, modelJSON(id: "a", kind: "hologram"))
        #expect(odd.kind == .unknown && odd.kind.title == "Unknown" && !odd.kind.symbolName.isEmpty)
        #expect(odd.kind.servesChat)
    }

    @Test func everyKindDecodesAndRendersAWord() throws {
        for kind in ModelKind.allCases {
            let model = try decode(Model.self, modelJSON(id: "m", kind: kind.rawValue))
            #expect(model.kind == kind && !kind.title.isEmpty)
        }
    }

    @Test func embeddingCapabilitiesAndBackend() throws {
        let model = try decode(Model.self, modelJSON(id: "bge", kind: "embedding", modality: embeddingCaps))
        #expect(model.kind == .embedding && model.backendText == "MLX · GPU")
        #expect(model.modality?.embedding?.dimensions == 1024 && model.modality?.embedding?.maxBatch == 128)
        #expect(model.capabilitySummary.first == "1,024 dimensions")
        #expect(!model.kind.servesChat)
    }

    @Test func speechCapabilitiesSummaryAndSpeedBounds() throws {
        let model = try decode(Model.self, modelJSON(id: "kokoro", kind: "tts", modality: ttsCaps))
        #expect(model.capabilitySummary.first == "3 voices, 2 languages")
        #expect(model.modality?.tts?.speedBounds == 0.5...2.0)
        #expect(model.capabilitySummary.contains("speed control") && !model.capabilitySummary.contains("voice cloning"))
        let fixed = #"{"tts":{"speed_range":[1,1],"voices":[]}}"#
        let noSpeed = try decode(Model.self, modelJSON(id: "x", kind: "tts", modality: fixed))
        #expect(noSpeed.modality?.tts?.speedBounds == nil)
    }

    @Test func asrBackendAndCpuAreShown() throws {
        let model = try decode(Model.self, modelJSON(id: "w", kind: "asr", modality: asrCaps))
        #expect(model.backendText == "whisper.cpp · CPU")
        #expect(model.capabilitySummary.contains("any language") && model.capabilitySummary.contains("translation"))
    }

    @Test func aMalformedCapabilityBlockDoesNotBreakTheModel() throws {
        let broken = #"{"backend":"mlx","embedding":"nonsense","vision":{"max_images":"many"}}"#
        let model = try decode(Model.self, modelJSON(id: "m", kind: "embedding", modality: broken))
        #expect(model.id == "m" && model.modality?.embedding == nil && model.modality?.vision?.maxImages == 0)
        #expect(model.capabilitySummary.isEmpty && model.backendText == "MLX")
    }

    @Test func unavailableKeepsTheServersReasonAndFindsTheInstallCommand() throws {
        let reason = "whisper.cpp is not installed: run `pip install pywhispercpp` and rescan."
        let model = try decode(Model.self, modelJSON(id: "w", kind: "asr", state: "unavailable", error: reason))
        #expect(model.state == .unavailable && !model.isAvailable && model.error == reason)
        #expect(model.installCommand == "pip install pywhispercpp")
        #expect(Strings.state(.unavailable) == "Unavailable")
        let plain = try decode(Model.self, modelJSON(id: "w", state: "unavailable", error: "no weights in folder"))
        #expect(plain.installCommand == nil)
        let loaded = try decode(Model.self, modelJSON(id: "w", state: "failed", error: "pip install nothing"))
        #expect(loaded.installCommand == nil)
    }

    @Test func installCommandVariants() {
        #expect(InstallHint.command(in: "missing: pip install mlx-audio.") == "pip install mlx-audio")
        #expect(InstallHint.command(in: "try uv pip install foo now'") == "uv pip install foo now")
        #expect(
            InstallHint.command(in: "python3 -m pip install foo bar, then retry")
                == "python3 -m pip install foo bar, then retry")
        #expect(InstallHint.command(in: "brew install whisper-cpp") == "brew install whisper-cpp")
        let real =
            "kind asr needs the optional extra 'whispercpp' (missing: pywhispercpp); install it with `uv sync --extra whispercpp` or everything with `uv sync --extra media`"
        #expect(InstallHint.command(in: real) == "uv sync --extra whispercpp")
        #expect(InstallHint.command(in: "nothing to run here") == nil)
    }

    @Test func requestRecordsCarryModalityAndFallBackToTheRoute() throws {
        let json =
            #"{"id":"r1","model":"m","route":"embeddings","stream":false,"state":"done","modality":"embedding","items":3,"chars":120}"#
        let record = try decode(RequestRecord.self, json)
        #expect(record.kind == .embedding && record.workText == "3 items · 120 characters")
        let old = try decode(
            RequestRecord.self,
            #"{"id":"r2","model":"m","route":"transcription","stream":false,"state":"done","audio_in_seconds":12.5}"#)
        #expect(old.modality == nil && old.kind == .asr && old.route == .transcription)
        #expect(old.workText?.contains("audio in") == true && old.workText?.contains("item") == false)
        let speech = try decode(
            RequestRecord.self,
            #"{"id":"r5","model":"k","route":"speech","stream":false,"state":"done","items":1,"audio_out_seconds":3.3,"chars":14}"#
        )
        #expect(speech.workText?.contains("audio out") == true && speech.workText?.contains("item") == false)
        let chat = try decode(
            RequestRecord.self, #"{"id":"r3","model":"m","route":"chat","stream":true,"state":"done"}"#)
        #expect(chat.kind == .chat && chat.workText == nil)
        let odd = try decode(
            RequestRecord.self,
            #"{"id":"r4","model":"m","route":"image-edit","stream":false,"state":"done","modality":"hologram"}"#)
        #expect(odd.kind == .unknown && odd.route == .unknown)
    }

    @Test func limitsMarkTheScratchBudget() throws {
        let json =
            #"{"id":"bge","state":"ready","loaded":true,"weights_bytes":1,"kind":"embedding","kv_budget_is_scratch":true,"kv_budget_bytes":1073741824}"#
        let limits = try decode(ModelLimits.self, json)
        #expect(limits.kind == .embedding && limits.kvBudgetIsScratch)
        let chat = try decode(ModelLimits.self, #"{"id":"c","state":"ready"}"#)
        #expect(chat.kind == .chat && !chat.kvBudgetIsScratch)
    }
}

// MARK: - Models list, rules, panel

@MainActor
@Suite(.english) struct KindAwareScreensTests {
    private func models() throws -> [Model] {
        try [
            decode(Model.self, modelJSON(id: "chat-a", kind: "chat", state: "ready")),
            decode(Model.self, modelJSON(id: "vl", kind: "vision", state: "unloaded")),
            decode(Model.self, modelJSON(id: "bge", kind: "embedding", state: "ready", modality: embeddingCaps)),
            decode(Model.self, modelJSON(id: "kokoro", kind: "tts", state: "unloaded", modality: ttsCaps)),
            decode(Model.self, modelJSON(id: "w", kind: "asr", state: "unavailable", error: "pip install x")),
        ]
    }

    @Test func modelsFilterByKind() throws {
        let store = ModelsViewModel(client: StubClient())
        store.applySnapshot(try models())
        #expect(store.availableKinds == [.chat, .vision, .embedding, .asr, .tts])
        store.kindFilter = .embedding
        #expect(store.visible.map(\.id) == ["bge"])
        store.clearFilters()
        #expect(store.kindFilter == nil && store.visible.count == 5)
    }

    @Test func unavailableModelsCannotBeLoadedPinnedOrMadeDefault() throws {
        let all = try models()
        let missing = try #require(all.first { $0.id == "w" })
        let actions = ModelRules.availableActions(for: missing, among: all)
        #expect(!actions.load && !actions.pin && !actions.makeDefault && !actions.activate)
        let embedding = try #require(all.first { $0.id == "bge" })
        let forEmbedding = ModelRules.availableActions(for: embedding, among: all)
        #expect(forEmbedding.unload && forEmbedding.pin && !forEmbedding.makeDefault && !forEmbedding.activate)
        #expect(ModelRules.stateOrder.first == .failed && ModelRules.stateOrder.contains(.unavailable))
    }

    @Test func rulesOfferOnlyModelsOfAFittingKind() throws {
        let store = ModelsViewModel(client: StubClient())
        store.applySnapshot(try models())
        let routing = RoutingViewModel(client: StubClient(), models: store)
        #expect(routing.modelChoices == ["chat-a", "vl"])
        #expect(routing.modelChoices(requiring: .vision) == ["vl"])
        #expect(routing.kindNote(for: "bge", requiring: .chatOrVision)?.contains("Embeddings") == true)
        #expect(routing.kindNote(for: "chat-a", requiring: .vision) != nil)
        #expect(routing.kindNote(for: "vl", requiring: .vision) == nil)
        #expect(routing.kindNote(for: "w", requiring: .chatOrVision)?.contains("unavailable") == true)
        #expect(routing.kindNote(for: "not-configured", requiring: .vision) == nil)
    }

    @Test func dryRunKnowsWhatKindTheRequestNeeds() throws {
        let store = ModelsViewModel(client: StubClient())
        let routing = RoutingViewModel(client: StubClient(), models: store)
        let plain = try decode(RoutingTestResult.self, #"{"facts":{"has_images":false},"rules":[]}"#)
        let pictures = try decode(RoutingTestResult.self, #"{"facts":{"has_images":true},"rules":[]}"#)
        #expect(routing.requiredKind(of: plain) == .chatOrVision && routing.requiredKind(of: pictures) == .vision)
        var input = RoutingTestInput()
        input.hasImages = true
        guard case .object(let body) = input.request().request, case .array(let messages)? = body["messages"],
            case .object(let message)? = messages.first, case .array(let parts)? = message["content"]
        else {
            Issue.record("a dry run with pictures must send content parts")
            return
        }
        #expect(parts.count == 2)
    }

    @Test func panelGroupsByKindAndOnlyChatModelsCanBeChosen() throws {
        let w = PanelWorld()
        w.overview = try makeOverview()
        w.models = try models()
        let panel = w.panel()
        #expect(panel.modelGroups.map(\.kind) == [.chat, .embedding, .asr, .tts])
        let chat = try #require(panel.modelGroups.first)
        #expect(chat.choices.map(\.id) == ["chat-a", "vl"] && chat.choices.allSatisfy(\.selectable))
        let others = panel.modelGroups.dropFirst().flatMap(\.choices)
        #expect(others.allSatisfy { !$0.selectable })
        panel.choose("bge")
        #expect(panel.pending == nil)
        #expect(panel.activeModel?.id == "chat-a")
    }

    @Test func requestsFilterByKind() async throws {
        let json = [
            #"{"id":"1","model":"m","route":"chat","stream":false,"state":"done"}"#,
            #"{"id":"2","model":"b","route":"embeddings","stream":false,"state":"done","modality":"embedding"}"#,
            #"{"id":"3","model":"k","route":"speech","stream":false,"state":"done"}"#,
        ]
        let client = StubClient()
        let records = try json.map { try decode(RequestRecord.self, $0) }
        client.onRequests = { records }
        let store = RequestsViewModel(client: client)
        await store.refresh()
        #expect(store.kinds == [.chat, .embedding, .tts])
        store.kindFilter = .tts
        #expect(store.filtered.map(\.id) == ["3"])
    }
}

// MARK: - Pictures in chat

@MainActor
@Suite(.english) struct ChatPicturesTests {
    private func vision(maxImages: Int = 2, maxBytes: Int = 0, maxPixels: Int = 0) throws -> Model {
        let caps =
            #"{"operations":["generate"],"vision":{"max_images":\#(maxImages),"max_image_bytes":\#(maxBytes),"max_image_pixels":\#(maxPixels),"formats":["png","jpeg"]}}"#
        return try decode(Model.self, modelJSON(id: "vl", kind: "vision", state: "ready", modality: caps))
    }

    @Test func headerFactsAndLimitsAreCheckedBeforeSending() throws {
        let small = png(width: 4, height: 3)
        let header = try #require(ImageAttachments.inspect(small))
        #expect(header.format == "png" && header.width == 4 && header.height == 3 && header.mimeType == "image/png")
        #expect(ImageAttachments.inspect(Data("not an image".utf8)) == nil)
        let limits = try #require(vision(maxImages: 1, maxPixels: 20).modality?.vision)
        #expect(throws: AttachmentError.pixels(name: "big.png", pixels: 100, limit: 20)) {
            _ = try ImageAttachments.make(
                data: png(width: 10, height: 10), name: "big.png", limits: limits, current: [])
        }
        let first = try ImageAttachments.make(data: small, name: "a.png", limits: limits, current: [])
        #expect(throws: AttachmentError.count(limit: 1)) {
            _ = try ImageAttachments.make(data: small, name: "b.png", limits: limits, current: [first])
        }
        let tiny = try #require(vision(maxBytes: 20).modality?.vision)
        #expect(throws: AttachmentError.bytes(name: "a.png", size: small.count, limit: 20)) {
            _ = try ImageAttachments.make(data: small, name: "a.png", limits: tiny, current: [])
        }
        #expect(throws: AttachmentError.notAnImage(name: "x.txt")) {
            _ = try ImageAttachments.make(data: Data("x".utf8), name: "x.txt", limits: nil, current: [])
        }
    }

    @Test func aFormatTheModelDoesNotListIsRefused() throws {
        let caps = #"{"vision":{"max_images":4,"formats":["jpeg"]}}"#
        let model = try decode(Model.self, modelJSON(id: "vl", kind: "vision", state: "ready", modality: caps))
        #expect(throws: AttachmentError.format(name: "a.png", format: "PNG")) {
            _ = try ImageAttachments.make(
                data: png(width: 2, height: 2), name: "a.png", limits: model.modality?.vision, current: [])
        }
    }

    @Test func turnsWithPicturesEncodeAsContentParts() throws {
        let image = ChatImage(data: Data([1, 2, 3]), mimeType: "image/png", width: 1, height: 1, name: "a.png")
        let plain =
            try JSONSerialization.jsonObject(
                with: JSONEncoder().encode(ChatTurn(role: "user", content: "hi"))) as? [String: Any]
        #expect(plain?["content"] as? String == "hi")
        let turn = ChatTurn(role: "user", content: "what is this?", images: [image])
        let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(turn)) as? [String: Any]
        let parts = try #require(object?["content"] as? [[String: Any]])
        #expect(parts.map { $0["type"] as? String } == ["image_url", "text"])
        let url = (parts[0]["image_url"] as? [String: Any])?["url"] as? String
        #expect(url == "data:image/png;base64,AQID")
        #expect(parts[1]["text"] as? String == "what is this?")
    }

    @Test func chatSendsThePicturesWithTheMessage() async throws {
        let seen = ParameterBox()
        let (stream, continuation) = AsyncThrowingStream<ChatEvent, any Error>.makeStream()
        let model = try vision()
        let chat = ChatViewModel(
            makeClient: {
                ScriptedChat { parameters in
                    seen.set(parameters)
                    return stream
                }
            }, models: { [model] })
        #expect(chat.model == "auto" && chat.visionModel?.id == "vl")
        #expect(chat.addImage(data: png(width: 2, height: 2), name: "a.png"))
        #expect(chat.attachments.count == 1 && chat.canSend)
        chat.input = "describe"
        chat.send()
        #expect(chat.attachments.isEmpty && chat.messages.first?.images.count == 1)
        #expect(await waitUntil { seen.value != nil })
        let turn = seen.value?.messages.last
        #expect(turn?.images.count == 1 && turn?.content == "describe")
        continuation.finish()
        #expect(await waitUntil { !chat.sending })
    }

    @Test func aModelThatCannotReadPicturesBlocksSending() throws {
        let plain = try decode(Model.self, modelJSON(id: "text", kind: "chat", state: "ready"))
        let chat = ChatViewModel(
            makeClient: { ScriptedChat { _ in AsyncThrowingStream { $0.finish() } } }, models: { [plain] })
        chat.model = "text"
        chat.addImage(data: png(width: 2, height: 2), name: "a.png")
        #expect(chat.imageBlocker?.contains("text") == true && !chat.canSend)
        let none = ChatViewModel(
            makeClient: { ScriptedChat { _ in AsyncThrowingStream { $0.finish() } } }, models: { [plain] })
        none.addImage(data: png(width: 2, height: 2), name: "a.png")
        #expect(none.imageBlocker != nil)
        none.removeImage(none.attachments[0].id)
        #expect(none.imageBlocker == nil && none.attachments.isEmpty)
    }

    @Test func aRefusedPictureKeepsItsReason() throws {
        let model = try vision(maxImages: 1)
        let chat = ChatViewModel(
            makeClient: { ScriptedChat { _ in AsyncThrowingStream { $0.finish() } } }, models: { [model] })
        #expect(chat.addImage(data: png(width: 2, height: 2), name: "a.png"))
        #expect(!chat.addImage(data: png(width: 2, height: 2), name: "b.png"))
        #expect(chat.attachmentError?.contains("1") == true && chat.attachments.count == 1)
        chat.dismissAttachmentError()
        #expect(chat.attachmentError == nil)
    }
}

final class ParameterBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: ChatParameters?
    var value: ChatParameters? { lock.withLock { stored } }
    func set(_ parameters: ChatParameters) { lock.withLock { stored = parameters } }
}

// MARK: - Public API client

private func body(of request: URLRequest) -> Data {
    if let body = request.httpBody { return body }
    guard let stream = request.httpBodyStream else { return Data() }
    stream.open()
    defer { stream.close() }
    var data = Data()
    var buffer = [UInt8](repeating: 0, count: 4096)
    while stream.hasBytesAvailable {
        let count = stream.read(&buffer, maxLength: buffer.count)
        if count <= 0 { break }
        data.append(buffer, count: count)
    }
    return data
}

private func stubbed() -> URLSessionConfiguration {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubURLProtocol.self]
    return configuration
}

@Suite(.serialized, .english) struct ModalityClientTests {
    private func client(port: Int, key: String? = "tok") throws -> OpenAIModalityClient {
        try OpenAIModalityClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: port), key: key.map(Secret.init),
            configuration: stubbed())
    }

    @Test func embeddingsSendTheInputAndReadVectorsInOrder() async throws {
        let answer =
            #"{"object":"list","model":"bge","data":[{"index":1,"embedding":[0,1]},{"index":0,"embedding":[1,0]}],"usage":{"prompt_tokens":7,"total_tokens":7}}"#
        StubURLProtocol.set(port: 18101, .init(chunks: [answer]))
        let outcome = try await client(port: 18101).embed(model: "auto", inputs: ["a", "b"])
        #expect(outcome.vectors == [[1, 0], [0, 1]] && outcome.promptTokens == 7 && outcome.model == "bge")
        let request = try #require(StubURLProtocol.lastRequest(port: 18101))
        #expect(
            request.url?.path == "/v1/embeddings" && request.value(forHTTPHeaderField: "Authorization") == "Bearer tok")
        let sent = try #require(try JSONSerialization.jsonObject(with: body(of: request)) as? [String: Any])
        #expect(sent["input"] as? [String] == ["a", "b"] && sent["model"] as? String == "auto")
    }

    @Test func aCountMismatchIsAnInvalidAnswer() async throws {
        StubURLProtocol.set(port: 18102, .init(chunks: [#"{"data":[{"index":0,"embedding":[1]}]}"#]))
        await #expect(throws: ChatError.invalidEvent) {
            _ = try await client(port: 18102).embed(model: "m", inputs: ["a", "b"])
        }
    }

    @Test func rerankReadsScores() async throws {
        let answer =
            #"{"model":"rr","results":[{"index":1,"relevance_score":0.9},{"index":0,"relevance_score":0.1}],"usage":{"prompt_tokens":5}}"#
        StubURLProtocol.set(port: 18103, .init(chunks: [answer]))
        let outcome = try await client(port: 18103).rerank(model: "auto", query: "q", documents: ["x", "y"])
        #expect(outcome.hits == [RerankHit(index: 1, score: 0.9), RerankHit(index: 0, score: 0.1)])
        let request = try #require(StubURLProtocol.lastRequest(port: 18103))
        #expect(request.url?.path == "/v1/rerank")
    }

    @Test func transcriptionIsAMultipartUpload() async throws {
        let answer =
            #"{"text":"hello","language":"en","duration":2.5,"segments":[{"start":0,"end":2.5,"text":" hello"}]}"#
        StubURLProtocol.set(port: 18104, .init(chunks: [answer]))
        let outcome = try await client(port: 18104).transcribe(
            model: "w", audio: Data("RIFFxxxx".utf8), fileExtension: "wav", language: "en", task: "translate",
            segments: true)
        #expect(outcome.text == "hello" && outcome.language == "en" && outcome.audioSeconds == 2.5)
        #expect(outcome.segments == [TranscriptSegment(start: 0, end: 2.5, text: "hello")])
        let request = try #require(StubURLProtocol.lastRequest(port: 18104))
        #expect(request.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("multipart/form-data; boundary=") == true)
        let text = String(decoding: body(of: request), as: UTF8.self)
        for part in [
            "name=\"model\"", "name=\"language\"", "name=\"task\"", "name=\"file\"", "verbose_json",
            "timestamp_granularities[]",
        ] {
            #expect(text.contains(part), "missing \(part)")
        }
    }

    @Test func speechReturnsARepairedWav() async throws {
        // The gateway streams with unknown lengths; players need real ones.
        let streamed = wav(samples: 800, unknownLength: true)
        StubURLProtocol.set(port: 18105, .init(chunks: [String(decoding: streamed, as: UTF8.self)]))
        let direct = WAVFile.info(streamed)
        #expect(direct?.dataBytes == 1600 && direct?.durationSeconds == 0.1)
        let fixed = WAVFile.normalised(streamed)
        #expect(fixed.count == streamed.count)
        let riff = fixed.dropFirst(4).prefix(4).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        #expect(riff == fixed.count - 8)
        #expect(WAVFile.normalised(wav(samples: 10)) == wav(samples: 10))
        #expect(WAVFile.info(Data("nope".utf8)) == nil)
    }

    @Test func cloningSendsTheSampleAsAMultipartFilePart() async throws {
        // The stub answers text only, so the audio cannot be decoded; the request is what this test looks at.
        StubURLProtocol.set(port: 18108, .init(chunks: ["not audio"]))
        _ = try? await client(port: 18108).speak(
            model: "cb", text: "hi", voice: "ignored", language: "ru", speed: nil,
            reference: .sample(Data("RIFFsample".utf8), fileExtension: "wav", text: "words"))
        let request = try #require(StubURLProtocol.lastRequest(port: 18108))
        #expect(request.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("multipart/form-data") == true)
        let text = String(decoding: body(of: request), as: UTF8.self)
        for part in [
            "name=\"reference_audio\"", "name=\"reference_text\"", "name=\"language\"", "name=\"model\"",
        ] {
            #expect(text.contains(part), "missing \(part)")
        }
        #expect(!text.contains("name=\"voice\""))
    }

    @Test func voicesAreListedCreatedAndDeletedThroughTheVoicesRoute() async throws {
        let list =
            #"{"object":"list","data":[{"id":"voice_1","object":"voice","name":"anna","bytes":100,"duration_seconds":4.5,"shared":true}]}"#
        StubURLProtocol.set(port: 18109, .init(chunks: [list]))
        let listed = try await client(port: 18109).voices()
        #expect(listed == [StoredVoice(id: "voice_1", name: "anna", durationSeconds: 4.5, bytes: 100, shared: true)])
        let made = #"{"id":"voice_2","object":"voice","name":"boris","bytes":9}"#
        StubURLProtocol.set(port: 18110, .init(chunks: [made]))
        let voice = try await client(port: 18110).createVoice(
            name: "boris", sample: Data("RIFF".utf8), fileExtension: "wav", referenceText: "hi")
        #expect(voice.id == "voice_2")
        let create = try #require(StubURLProtocol.lastRequest(port: 18110))
        #expect(create.url?.path == "/v1/audio/voices" && create.httpMethod == "POST")
        StubURLProtocol.set(port: 18111, .init(status: 204, chunks: []))
        try await client(port: 18111).deleteVoice(id: "voice_2")
        let delete = try #require(StubURLProtocol.lastRequest(port: 18111))
        #expect(delete.httpMethod == "DELETE" && delete.url?.path == "/v1/audio/voices/voice_2")
    }

    @Test func speechStreamsRawPcmWithTheFormatFromTheHeaders() async throws {
        StubURLProtocol.set(
            port: 18112,
            .init(
                chunks: [], headers: ["X-Audio-Sample-Rate": "16000", "X-Audio-Channels": "1"],
                binary: [
                    Data(repeating: 1, count: 3000), Data(repeating: 2, count: 2001), Data(repeating: 3, count: 7),
                ]
            ))
        let stream = try await client(port: 18112).openSpeech(
            model: "k", text: "hi", voice: "a", language: nil, speed: nil, reference: nil)
        #expect(stream.sampleRate == 16000 && stream.channels == 1)
        var total = 0
        for try await chunk in stream.chunks {
            #expect(chunk.count % 2 == 0)
            total += chunk.count
        }
        // 5008 bytes arrived; the odd last byte is not a whole frame.
        #expect(total == 5008)
        let request = try #require(StubURLProtocol.lastRequest(port: 18112))
        let body = String(decoding: body(of: request), as: UTF8.self)
        #expect(body.contains("\"response_format\":\"pcm\"") || body.contains("\"response_format\" : \"pcm\""))
    }

    @Test func aRefusedSpeechStreamThrowsBeforeAnyAudio() async throws {
        StubURLProtocol.set(
            port: 18113, .init(status: 401, chunks: [#"{"error":{"message":"Incorrect API key provided"}}"#]))
        await #expect(throws: ChatError.unauthorized("Incorrect API key provided")) {
            _ = try await client(port: 18113).openSpeech(
                model: "k", text: "hi", voice: nil, language: nil, speed: nil, reference: nil)
        }
    }

    @Test func serverErrorsKeepTheServersMessage() async throws {
        let answer =
            #"{"error":{"message":"model bge is a embedding model, but this endpoint needs a chat model","code":"unsupported_modality"}}"#
        StubURLProtocol.set(port: 18106, .init(status: 400, chunks: [answer]))
        do {
            _ = try await client(port: 18106).speak(
                model: "bge", text: "hi", voice: nil, language: nil, speed: nil, reference: nil)
            Issue.record("must throw")
        } catch let error as ChatError {
            #expect(
                error
                    == .http(
                        status: 400, message: "model bge is a embedding model, but this endpoint needs a chat model"))
        }
        StubURLProtocol.set(port: 18107, .init(status: 401, chunks: [#"{"error":{"message":"invalid token"}}"#]))
        await #expect(throws: ChatError.unauthorized("invalid token")) {
            _ = try await client(port: 18107).embed(model: "m", inputs: ["a"])
        }
    }

    @Test func plainHttpIsOnlyForThisMac() {
        #expect(throws: ChatError.insecureEndpoint) {
            _ = try OpenAIModalityClient(endpoint: ChatEndpoint(secure: false, host: "10.1.2.3", port: 1), key: nil)
        }
    }
}

// MARK: - Try-out view models

final class StubModality: ModalityClient, @unchecked Sendable {
    var onEmbed: @Sendable (String, [String]) async throws -> EmbeddingOutcome = { _, _ in
        EmbeddingOutcome(vectors: [], promptTokens: 0, model: "m")
    }
    var onRerank: @Sendable (String, String, [String]) async throws -> RerankOutcome = { _, _, _ in
        RerankOutcome(hits: [], promptTokens: 0, model: "m")
    }
    var onTranscribe: @Sendable (Data, String, String?, String?, Bool) async throws -> TranscriptOutcome = {
        _, _, _, _, _ in
        TranscriptOutcome(text: "", language: nil, audioSeconds: nil, segments: [])
    }
    var onSeparate: @Sendable (String, Data, String, Int?) async throws -> SeparationOutcome = { model, _, _, _ in
        SeparationOutcome(
            model: model, sampleRate: 0, audioSeconds: nil, gain: nil, overlap: OverlapVerdict(detected: nil),
            sources: [])
    }
    var onSpeakReference: @Sendable (VoiceReference?) -> Void = { _ in }
    var onVoices: @Sendable () async throws -> [StoredVoice] = { [] }
    var onCreateVoice: @Sendable (String, Data, String?) async throws -> StoredVoice = { name, _, _ in
        StoredVoice(id: "voice_1", name: name)
    }
    var onDeleteVoice: @Sendable (String) async throws -> Void = { _ in }
    var onSpeak: @Sendable (String, String?, String?, Double?) async throws -> SpeechOutcome = { _, _, _, _ in
        SpeechOutcome(wav: Data(), durationSeconds: nil)
    }

    func embed(model: String, inputs: [String]) async throws -> EmbeddingOutcome { try await onEmbed(model, inputs) }
    func rerank(model: String, query: String, documents: [String]) async throws -> RerankOutcome {
        try await onRerank(model, query, documents)
    }
    func transcribe(
        model: String, audio: Data, fileExtension: String, language: String?, task: String?, segments: Bool
    ) async throws -> TranscriptOutcome { try await onTranscribe(audio, fileExtension, language, task, segments) }
    func separate(model: String, audio: Data, fileExtension: String, speakers: Int?) async throws
        -> SeparationOutcome
    { try await onSeparate(model, audio, fileExtension, speakers) }
    func speak(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?
    ) async throws -> SpeechOutcome {
        onSpeakReference(reference)
        return try await onSpeak(text, voice, language, speed)
    }
    var onStream: (@Sendable () async throws -> SpeechStream)?
    func openSpeech(
        model: String, text: String, voice: String?, language: String?, speed: Double?, reference: VoiceReference?
    ) async throws -> SpeechStream {
        if let onStream { return try await onStream() }
        let outcome = try await speak(
            model: model, text: text, voice: voice, language: language, speed: speed, reference: reference)
        let info = WAVFile.info(outcome.wav)
        let pcm = outcome.wav.dropFirst(44)
        return SpeechStream(
            sampleRate: info?.sampleRate ?? 24000, channels: info?.channels ?? 1,
            chunks: AsyncThrowingStream { continuation in
                if !pcm.isEmpty { continuation.yield(Data(pcm)) }
                continuation.finish()
            })
    }
    func voices() async throws -> [StoredVoice] { try await onVoices() }
    func createVoice(name: String, sample: Data, fileExtension: String, referenceText: String?) async throws
        -> StoredVoice
    { try await onCreateVoice(name, sample, referenceText) }
    func deleteVoice(id: String) async throws { try await onDeleteVoice(id) }
    var onImages: @Sendable (ImageRequest) -> AsyncThrowingStream<ImageEvent, any Error> = { _ in
        AsyncThrowingStream { $0.finish() }
    }
    func generateImages(_ request: ImageRequest) -> AsyncThrowingStream<ImageEvent, any Error> {
        onImages(request)
    }
}

@MainActor
final class FakeAudio: AudioRecording, AudioPlayback {
    var recorded: RecordedAudio?
    var startError: AudioError?
    var played: [Data] = []
    var finish: (@MainActor () -> Void)?
    var cancelled = false

    func start() async throws { if let startError { throw startError } }
    func stop() async throws -> RecordedAudio {
        guard let recorded else { throw AudioError.noInput }
        return recorded
    }
    func cancel() { cancelled = true }
    func play(_ wav: Data, onFinish: @escaping @MainActor () -> Void) throws {
        played.append(wav)
        finish = onFinish
    }
    func stop() { finish = nil }

    var sinks: [FakeSink] = []
    var streamError: AudioError?
    func startStream(sampleRate: Int, channels: Int, onFinish: @escaping @MainActor () -> Void) throws -> any PCMSink {
        if let streamError { throw streamError }
        let sink = FakeSink(sampleRate: sampleRate, onFinish: onFinish)
        sinks.append(sink)
        return sink
    }
}

@MainActor
final class FakeSink: PCMSink {
    let sampleRate: Int
    var chunks: [Data] = []
    var finished = false
    var stopped = false
    let onFinish: @MainActor () -> Void

    init(sampleRate: Int, onFinish: @escaping @MainActor () -> Void) {
        self.sampleRate = sampleRate
        self.onFinish = onFinish
    }

    func append(_ pcm: Data) { chunks.append(pcm) }
    func finish() { finished = true }
    func stop() { stopped = true }
    /// The player ran out of queued sound.
    func playedOut() { onFinish() }
}

@MainActor
@Suite(.english) struct TryViewModelTests {
    private func context(_ client: StubModality, models: [Model], clock: FakeClock = FakeClock()) -> TryContext {
        TryContext(makeClient: { client }, models: { models }, clock: { clock.now })
    }

    @Test func embeddingsBuildASimilarityMatrix() async throws {
        let client = StubModality()
        client.onEmbed = { _, inputs in
            #expect(inputs == ["cat", "kitten", "car"])
            return EmbeddingOutcome(vectors: [[1, 0], [0.9, 0.1], [0, 1]], promptTokens: 9, model: "bge")
        }
        let bge = try decode(
            Model.self, modelJSON(id: "bge", kind: "embedding", state: "ready", modality: embeddingCaps))
        let vm = EmbeddingTryViewModel(context: context(client, models: [bge]))
        vm.texts = ["cat", " ", "kitten", "car"]
        #expect(vm.canRun && vm.choices.map(\.id) == ["bge"] && vm.limits?.dimensions == 1024)
        await vm.run()
        let result = try #require(vm.result)
        #expect(result.dimensions == 2 && result.promptTokens == 9 && result.model == "bge")
        #expect(result.matrix[0][0] == 1 && result.matrix[0][2] == 0)
        #expect(result.matrix[0][1] > 0.99 && result.matrix[0][1] == result.matrix[1][0])
        #expect(vm.status.error == nil && !vm.status.sending)
    }

    @Test func embeddingsNeedTwoTextsAndRespectTheBatchLimit() async throws {
        let tight = #"{"embedding":{"dimensions":4,"max_batch":2}}"#
        let model = try decode(Model.self, modelJSON(id: "e", kind: "embedding", state: "ready", modality: tight))
        let vm = EmbeddingTryViewModel(context: context(StubModality(), models: [model]))
        vm.texts = ["only one", ""]
        #expect(!vm.canRun)
        vm.texts = ["a", "b"]
        vm.addText()
        vm.texts[2] = "c"
        await vm.run()
        #expect(vm.status.error?.contains("at most 2") == true && vm.result == nil)
        #expect(vm.canAdd && vm.canRemove)
        for _ in 0..<5 { vm.addText() }
        #expect(vm.texts.count == EmbeddingTryViewModel.maxTexts)
    }

    @Test func similarityHandlesZeroVectors() {
        #expect(Similarity.matrix([[0, 0], [1, 0]]) == [[0, 0], [0, 1]])
        #expect(Similarity.matrix([[1, 0], [-1, 0]])[0][1] == -1)
    }

    @Test func rerankOrdersByScoreAndMapsBackToTheDocuments() async throws {
        let client = StubModality()
        client.onRerank = { _, query, documents in
            #expect(query == "capital of France" && documents == ["Berlin", "Paris"])
            return RerankOutcome(
                hits: [
                    RerankHit(index: 1, score: 0.99), RerankHit(index: 0, score: 0.02), RerankHit(index: 7, score: 0.5),
                ],
                promptTokens: 12, model: "rr")
        }
        let vm = RerankTryViewModel(context: context(client, models: []))
        #expect(!vm.canRun)
        vm.query = "capital of France"
        vm.documents = ["Berlin", "", "Paris"]
        await vm.run()
        let result = try #require(vm.result)
        #expect(result.rows.map(\.text) == ["Paris", "Berlin"] && result.rows.map(\.index) == [1, 0])
        #expect(result.promptTokens == 12)
    }

    @Test func transcriptionChecksTheAudioAgainstTheLimitsBeforeSending() async throws {
        let client = StubModality()
        nonisolated(unsafe) var sent = 0
        client.onTranscribe = { _, _, _, _, _ in
            sent += 1
            return TranscriptOutcome(text: "hi", language: "en", audioSeconds: 4, segments: [])
        }
        let model = try decode(Model.self, modelJSON(id: "w", kind: "asr", state: "ready", modality: asrCaps))
        let clock = FakeClock()
        let vm = TranscribeTryViewModel(context: context(client, models: [model], clock: clock), recorder: FakeAudio())
        await vm.run()
        #expect(vm.status.error?.contains("Choose an audio file") == true && sent == 0)
        vm.setAudio(Data(count: 5000), name: "big.wav", fileExtension: "WAV", duration: 3)
        await vm.run()
        #expect(vm.status.error?.contains("limit") == true && sent == 0)
        vm.setAudio(Data(count: 500), name: "long.wav", fileExtension: "wav", duration: 7200)
        await vm.run()
        #expect(vm.status.error?.contains("lasts") == true && sent == 0)
        vm.setAudio(Data(count: 500), name: "ok.wav", fileExtension: "wav", duration: 4)
        #expect(vm.canRun)
        await vm.run()
        let result = try #require(vm.result)
        #expect(sent == 1 && result.text == "hi" && result.audioSeconds == 4)
        #expect(result.realTimeFactor == 0)
        #expect(vm.limits?.timestamps == true)
    }

    @Test func realTimeFactorIsProcessingOverAudio() {
        let result = TranscribeTryResult(
            text: "", language: nil, audioSeconds: 10, seconds: 2, segments: [], model: "w")
        #expect(result.realTimeFactor == 0.2)
        #expect(
            TranscribeTryResult(text: "", language: nil, audioSeconds: nil, seconds: 2, segments: [], model: "w")
                .realTimeFactor == nil)
        #expect(SpeechTryResult(wav: Data(), audioSeconds: 4, seconds: 1).realTimeFactor == 0.25)
    }

    @Test func recordingFeedsTheTranscriptionAndMicrophoneDenialIsExplained() async throws {
        let audio = FakeAudio()
        audio.recorded = RecordedAudio(data: Data(count: 100), duration: 1.5, fileExtension: "wav")
        let vm = TranscribeTryViewModel(context: context(StubModality(), models: []), recorder: audio)
        await vm.startRecording()
        #expect(vm.recording && !vm.canRun)
        await vm.stopRecording()
        #expect(!vm.recording && vm.hasAudio && vm.audioDuration == 1.5 && vm.canRun)
        audio.startError = .microphoneDenied
        await vm.startRecording()
        #expect(!vm.recording && vm.status.error?.contains("Microphone access is off") == true)
        audio.startError = nil
        await vm.startRecording()
        vm.cancelRecording()
        #expect(audio.cancelled && !vm.recording)
    }

    @Test func speechUsesTheVoiceAndClampsTheSpeed() async throws {
        let client = StubModality()
        nonisolated(unsafe) var seen: (String, String?, Double?)?
        client.onSpeak = { text, voice, _, speed in
            seen = (text, voice, speed)
            return SpeechOutcome(wav: wav(samples: 800), durationSeconds: 0.1)
        }
        let model = try decode(Model.self, modelJSON(id: "k", kind: "tts", state: "ready", modality: ttsCaps))
        let audio = FakeAudio()
        let clock = FakeClock()
        let vm = SpeechTryViewModel(context: context(client, models: [model], clock: clock), player: audio)
        #expect(!vm.canRun && vm.voiceOptions.map(\.id) == ["a", "b", "c"] && vm.speedBounds == 0.5...2.0)
        vm.text = "  Hello there.  "
        vm.voice = "b"
        vm.speed = 9
        await vm.run()
        #expect(seen?.0 == "Hello there." && seen?.1 == "b" && seen?.2 == 2.0)
        #expect(vm.result?.audioSeconds == 0.1 && audio.sinks.count == 1 && vm.playing)
        #expect(audio.sinks[0].finished && audio.sinks[0].chunks.map(\.count) == [1600])
        audio.sinks[0].playedOut()
        #expect(!vm.playing)
        vm.play()
        #expect(vm.playing && audio.played.count == 1)
        vm.stopPlayback()
        #expect(!vm.playing)
    }

    private let kokoroCaps =
        #"{"backend":"mlx","device":"gpu","tts":{"voices":["af_heart","bm_george","ef_dora","jf_alpha"],"languages":["en","es","ja"],"voices_by_language":{"en":["af_heart","bm_george"],"es":["ef_dora"],"ja":["jf_alpha"]},"speed_range":[0.5,2.0]}}"#
    private let qwenCaps =
        #"{"backend":"mlx","device":"gpu","tts":{"voices":["vivian","ryan"],"languages":["en","zh","ru"]}}"#

    @Test func voiceNamesAreReadable() {
        let heart = VoiceOption.parse("af_heart")
        #expect(heart.name == "Heart" && heart.gender == .female && heart.title == "Heart, female (af_heart)")
        let george = VoiceOption.parse("bm_george", showLanguage: true)
        #expect(george.gender == .male && george.title == "English: George, male (bm_george)")
        let plain = VoiceOption.parse("vivian")
        #expect(plain.name == "Vivian" && plain.gender == nil && plain.title == "Vivian (vivian)")
        #expect(VoiceOption.parse("Ryan").title == "Ryan")
        #expect(LanguageCode.base("EN-us") == "en" && LanguageCode.base("zh_CN") == "zh")
        #expect(LanguageCode.name("ru") == "Russian")
        #expect(LanguageCode.detect(in: "привет") == "ru" && LanguageCode.detect(in: "привет медведь") == "ru")
        #expect(LanguageCode.detect(in: "?") == nil)
    }

    @Test func speechPicksVoicesByLanguageAndSendsTheLanguage() async throws {
        let client = StubModality()
        nonisolated(unsafe) var language: String?
        client.onSpeak = { _, _, code, _ in
            language = code
            return SpeechOutcome(wav: wav(samples: 8), durationSeconds: 0.001)
        }
        let kokoro = try decode(Model.self, modelJSON(id: "kokoro", kind: "tts", state: "ready", modality: kokoroCaps))
        let vm = SpeechTryViewModel(context: context(client, models: [kokoro]), player: FakeAudio())
        #expect(vm.languages == ["en", "ja", "es"].sorted { LanguageCode.name($0) < LanguageCode.name($1) })
        #expect(vm.voiceOptions.count == 4 && vm.voiceOptions.allSatisfy { $0.language != nil })
        vm.language = "es"
        #expect(vm.voiceOptions.map(\.id) == ["ef_dora"])
        vm.voice = "ef_dora"
        vm.language = "en"
        #expect(vm.voice.isEmpty && vm.voiceOptions.map(\.id) == ["af_heart", "bm_george"])
        vm.text = "Hello"
        await vm.run()
        #expect(language == "en")
        vm.language = "xx"
        #expect(vm.language.isEmpty)
    }

    @Test func speechDetectsTheLanguageAndWarnsWhenTheModelDoesNotSpeakIt() async throws {
        let kokoro = try decode(Model.self, modelJSON(id: "kokoro", kind: "tts", state: "ready", modality: kokoroCaps))
        let qwen = try decode(Model.self, modelJSON(id: "qwen", kind: "tts", state: "ready", modality: qwenCaps))
        let client = StubModality()
        nonisolated(unsafe) var language: String? = "unset"
        client.onSpeak = { _, _, code, _ in
            language = code
            return SpeechOutcome(wav: wav(samples: 8), durationSeconds: 0.001)
        }
        let vm = SpeechTryViewModel(context: context(client, models: [kokoro, qwen]), player: FakeAudio())
        vm.model = "kokoro"
        vm.text = "Привет, медведь. Как твои дела сегодня?"
        #expect(vm.detected == "ru" && vm.effectiveLanguage == nil)
        let warning = try #require(vm.mismatch)
        #expect(warning.model == "kokoro" && warning.alternatives == ["qwen"] && warning.detected == "ru")
        await vm.run()
        #expect(language == nil)
        vm.use(model: "qwen")
        #expect(vm.mismatch == nil && vm.effectiveLanguage == "ru")
        await vm.run()
        #expect(language == "ru")
        vm.text = "Good morning, how are you doing today?"
        #expect(vm.effectiveLanguage == "en" && vm.mismatch == nil)
        vm.text = "x"
        #expect(vm.detected == nil && vm.mismatch == nil)
    }

    @Test func transcriptionOffersTranslationOnlyWhenTheModelDoes() async throws {
        let client = StubModality()
        nonisolated(unsafe) var seenTask: String? = "unset"
        client.onTranscribe = { _, _, _, task, _ in
            seenTask = task
            return TranscriptOutcome(text: "hi", language: "ru", audioSeconds: 1, segments: [])
        }
        let model = try decode(Model.self, modelJSON(id: "w", kind: "asr", state: "ready", modality: asrCaps))
        let vm = TranscribeTryViewModel(context: context(client, models: [model]), recorder: FakeAudio())
        #expect(vm.canTranslate)
        vm.setAudio(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 1)
        await vm.run()
        #expect(seenTask == nil)
        vm.task = TranscribeTryViewModel.translateTask
        await vm.run()
        #expect(seenTask == "translate")
        let plain = try decode(
            Model.self,
            modelJSON(
                id: "p", kind: "asr", state: "ready",
                modality: #"{"asr":{"languages":["en","ru"],"tasks":["transcribe"]}}"#
            ))
        let other = TranscribeTryViewModel(context: context(client, models: [plain]), recorder: FakeAudio())
        #expect(
            !other.canTranslate
                && other.languages == ["en", "ru"].sorted { LanguageCode.name($0) < LanguageCode.name($1) })
    }

    private let cloneCaps =
        #"{"backend":"mlx","device":"gpu","tts":{"languages":["en","ru"],"voices":[],"voice_cloning":{"min_seconds":1,"max_seconds":30,"max_bytes":1000,"formats":["wav","mp3"],"reference_text":"required","reference_required":true}}}"#

    @Test func aCloningOnlyModelNeedsASampleBeforeItCanSpeak() async throws {
        let client = StubModality()
        nonisolated(unsafe) var sent: VoiceReference?
        client.onSpeakReference = { sent = $0 }
        client.onSpeak = { _, voice, _, _ in
            #expect(voice == nil)
            return SpeechOutcome(wav: wav(samples: 8), durationSeconds: 0.001)
        }
        let model = try decode(Model.self, modelJSON(id: "cb", kind: "tts", state: "ready", modality: cloneCaps))
        let vm = SpeechTryViewModel(context: context(client, models: [model]), player: FakeAudio())
        vm.model = "cb"
        #expect(vm.referenceRequired && vm.source == .sample && vm.showsTranscript)
        vm.text = "Hello"
        #expect(!vm.canRun)
        vm.setSample(Data(count: 500), name: "me.wav", fileExtension: "WAV", duration: 5)
        #expect(vm.sample?.fileExtension == "wav" && !vm.canRun)
        vm.referenceText = "  my words "
        #expect(vm.canRun)
        await vm.run()
        #expect(sent == .sample(Data(count: 500), fileExtension: "wav", text: "my words"))
    }

    @Test func aSampleIsCheckedAgainstTheModelsLimitsBeforeSending() throws {
        let model = try decode(Model.self, modelJSON(id: "cb", kind: "tts", state: "ready", modality: cloneCaps))
        let vm = SpeechTryViewModel(context: context(StubModality(), models: [model]), player: FakeAudio())
        vm.model = "cb"
        vm.setSample(Data(count: 10), name: "a.flac", fileExtension: "flac", duration: 5)
        #expect(vm.sample == nil && vm.status.error?.contains("flac") == true)
        vm.setSample(Data(count: 5000), name: "a.wav", fileExtension: "wav", duration: 5)
        #expect(vm.sample == nil && vm.status.error?.contains("limit") == true)
        vm.setSample(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 90)
        #expect(vm.sample == nil && vm.status.error?.contains("between") == true)
    }

    @Test func storedVoicesAreListedCreatedUsedAndDeleted() async throws {
        let client = StubModality()
        nonisolated(unsafe) var voices = [StoredVoice(id: "voice_a", name: "anna", durationSeconds: 4)]
        client.onVoices = { voices }
        client.onCreateVoice = { name, _, text in
            let made = StoredVoice(id: "voice_b", name: name, referenceText: text)
            voices.append(made)
            return made
        }
        client.onDeleteVoice = { id in voices.removeAll { $0.id == id } }
        nonisolated(unsafe) var sent: VoiceReference?
        client.onSpeakReference = { sent = $0 }
        client.onSpeak = { _, _, _, _ in SpeechOutcome(wav: wav(samples: 8), durationSeconds: 0.001) }
        let model = try decode(Model.self, modelJSON(id: "cb", kind: "tts", state: "ready", modality: cloneCaps))
        let vm = SpeechTryViewModel(context: context(client, models: [model]), player: FakeAudio())
        vm.model = "cb"
        await vm.refreshVoices()
        #expect(vm.stored.map(\.name) == ["anna"])
        vm.setSample(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 5)
        #expect(await !vm.saveSample(as: "bad name!"))
        #expect(vm.status.error?.contains("64 letters") == true)
        vm.referenceText = "hello"
        #expect(await vm.saveSample(as: "boris"))
        #expect(vm.source == .stored && vm.storedVoice == "boris" && vm.stored.map(\.name) == ["anna", "boris"])
        vm.text = "Hi"
        await vm.run()
        #expect(sent == .stored(name: "boris"))
        await vm.deleteVoice(try #require(vm.stored.last))
        #expect(vm.storedVoice.isEmpty && vm.stored.map(\.name) == ["anna"])
        client.onVoices = { throw ChatError.http(status: 503, message: "voices_unavailable") }
        await vm.refreshVoices()
        #expect(vm.voicesError?.contains("503") == true)
    }

    @Test func autoPicksTheServersDefaultOfTheKind() throws {
        let plain = try decode(Model.self, modelJSON(id: "a", kind: "tts", state: "ready"))
        var other = try decode(Model.self, modelJSON(id: "z", kind: "tts", state: "unloaded"))
        other.defaultFor = ["tts"]
        let tryContext = context(StubModality(), models: [plain, other])
        #expect(tryContext.resolve("auto", kind: .tts)?.id == "z")
        #expect(tryContext.resolve("a", kind: .tts)?.id == "a")
    }

    private func pcmStream(
        _ chunks: [Data], rate: Int = 1000, failAfter: Error? = nil
    ) -> @Sendable () async throws -> SpeechStream {
        {
            SpeechStream(
                sampleRate: rate, channels: 1,
                chunks: AsyncThrowingStream { continuation in
                    for chunk in chunks { continuation.yield(chunk) }
                    continuation.finish(throwing: failAfter)
                })
        }
    }

    @Test func speechPlaysFromTheFirstChunkAndTimesTheFirstSound() async throws {
        let client = StubModality()
        client.onStream = pcmStream([Data(count: 400), Data(count: 600), Data(count: 1000)])
        let model = try decode(Model.self, modelJSON(id: "k", kind: "tts", state: "ready", modality: ttsCaps))
        let audio = FakeAudio()
        let clock = FakeClock()
        let vm = SpeechTryViewModel(context: context(client, models: [model], clock: clock), player: audio)
        vm.text = "Hello"
        await vm.run()
        let sink = try #require(audio.sinks.first)
        #expect(sink.chunks.map(\.count) == [400, 600, 1000] && sink.finished && !sink.stopped)
        let result = try #require(vm.result)
        #expect(result.audioSeconds == 1.0 && vm.heardSeconds == 1.0 && result.timeToFirstAudio != nil)
        #expect(WAVFile.info(result.wav)?.dataBytes == 2000 && WAVFile.info(result.wav)?.sampleRate == 1000)
        #expect(vm.playing)
        sink.playedOut()
        #expect(!vm.playing)
    }

    @Test func autoplayOffKeepsTheSoundSilentAndTellsThePreferenceOwner() async throws {
        let client = StubModality()
        client.onStream = pcmStream([Data(count: 200)])
        let model = try decode(Model.self, modelJSON(id: "k", kind: "tts", state: "ready", modality: ttsCaps))
        let audio = FakeAudio()
        let vm = SpeechTryViewModel(context: context(client, models: [model]), player: audio)
        nonisolated(unsafe) var saved: Bool?
        vm.onAutoplayChange = { saved = $0 }
        vm.autoplay = false
        #expect(saved == false)
        vm.text = "Hi"
        await vm.run()
        #expect(audio.sinks.isEmpty && !vm.playing && vm.result != nil)
        vm.play()
        #expect(vm.playing && audio.played.count == 1)
    }

    @Test func aStreamThatBreaksHalfwayStopsTheSoundAndShowsTheError() async throws {
        let client = StubModality()
        client.onStream = pcmStream([Data(count: 400)], failAfter: ChatError.transport("connection lost"))
        let model = try decode(Model.self, modelJSON(id: "k", kind: "tts", state: "ready", modality: ttsCaps))
        let audio = FakeAudio()
        let vm = SpeechTryViewModel(context: context(client, models: [model]), player: audio)
        vm.text = "Hi"
        await vm.run()
        #expect(audio.sinks[0].stopped && !vm.playing && vm.result == nil)
        #expect(vm.status.error?.contains("connection lost") == true)
    }

    @Test func stoppingCancelsTheRequestAndSilencesTheSound() async throws {
        let client = StubModality()
        let (chunks, feed) = AsyncThrowingStream<Data, any Error>.makeStream()
        client.onStream = { SpeechStream(sampleRate: 1000, channels: 1, chunks: chunks) }
        let model = try decode(Model.self, modelJSON(id: "k", kind: "tts", state: "ready", modality: ttsCaps))
        let audio = FakeAudio()
        let vm = SpeechTryViewModel(context: context(client, models: [model]), player: audio)
        vm.text = "Hi"
        vm.start()
        feed.yield(Data(count: 100))
        #expect(await waitUntil { vm.heardSeconds > 0 })
        #expect(vm.status.sending && vm.playing)
        vm.stop()
        #expect(await waitUntil { !vm.status.sending })
        #expect(audio.sinks[0].stopped && !vm.playing && vm.status.error == nil)
        feed.finish()
    }

    @Test func realTimeIsDescribedInWords() {
        #expect(RealTime.words(1.0) == "About as fast as real time")
        #expect(RealTime.words(0.5) == "2 times faster than real time")
        #expect(RealTime.words(0.163) == "6.1 times faster than real time")
        #expect(RealTime.words(4.0) == "4 times slower than real time")
        #expect(RealTime.words(4.27) == "4.3 times slower than real time")
    }

    @Test func speechRefusesTextOverTheLimitAndSkipsSpeedWhenFixed() async throws {
        let client = StubModality()
        nonisolated(unsafe) var speed: Double? = -1
        client.onSpeak = { _, _, _, value in
            speed = value
            return SpeechOutcome(wav: wav(samples: 8), durationSeconds: 0.001)
        }
        let model = try decode(Model.self, modelJSON(id: "k", kind: "tts", state: "ready", modality: ttsCaps))
        let vm = SpeechTryViewModel(context: context(client, models: [model]), player: FakeAudio())
        vm.text = String(repeating: "x", count: 501)
        await vm.run()
        #expect(vm.status.error?.contains("501") == true && vm.result == nil)
        let fixedSpeed = #"{"tts":{"voices":[],"speed_range":[1,1],"max_input_chars":10}}"#
        let plain = try decode(Model.self, modelJSON(id: "p", kind: "tts", state: "ready", modality: fixedSpeed))
        let other = SpeechTryViewModel(context: context(client, models: [plain]), player: FakeAudio())
        other.text = "ok"
        await other.run()
        #expect(speed == nil)
    }

    @Test func serverErrorsAndMissingTokensAreShown() async throws {
        let client = StubModality()
        client.onEmbed = { _, _ in throw ChatError.unauthorized("bad token") }
        let vm = EmbeddingTryViewModel(context: context(client, models: []))
        vm.texts = ["a", "b"]
        await vm.run()
        #expect(vm.status.error?.contains("No way to create a token here.") == true)
        #expect(vm.status.needsToken && !vm.status.sending)
        client.onEmbed = { _, _ in throw ChatError.http(status: 400, message: "model x is a tts model") }
        await vm.run()
        #expect(
            vm.status.error == "The server answered with an error (HTTP 400).\nmodel x is a tts model"
                && !vm.status.needsToken)
    }

    @Test func aRefusedTokenIsRenewedOnceAndTheRequestIsRepeated() async throws {
        let client = StubModality()
        nonisolated(unsafe) var calls = 0
        client.onEmbed = { _, inputs in
            calls += 1
            if calls == 1 { throw ChatError.unauthorized("Incorrect API key provided") }
            return EmbeddingOutcome(vectors: inputs.map { _ in [1, 0] }, promptTokens: 2, model: "bge")
        }
        nonisolated(unsafe) var recovered = 0
        let tryContext = TryContext(
            makeClient: { client }, models: { [] },
            recoverCredentials: {
                recovered += 1
                return nil
            })
        let vm = EmbeddingTryViewModel(context: tryContext)
        vm.texts = ["a", "b"]
        await vm.run()
        #expect(calls == 2 && recovered == 1 && vm.result != nil && vm.status.error == nil && !vm.status.needsToken)
    }

    @Test func aFailedTokenRenewalSaysWhyInTheAppLanguage() async throws {
        let client = StubModality()
        client.onSpeak = { _, _, _, _ in throw ChatError.unauthorized("Incorrect API key provided") }
        let tryContext = TryContext(
            makeClient: { client }, models: { [] }, recoverCredentials: { "the server is not running" })
        let vm = SpeechTryViewModel(context: tryContext, player: FakeAudio())
        vm.text = "hi"
        await vm.run()
        let message = try #require(vm.status.error)
        #expect(message.contains("the server is not running") && message.contains("Tokens"))
        #expect(!message.contains("Incorrect API key") && vm.status.needsToken)
        vm.clearTokenError()
        #expect(vm.status.error == nil && !vm.status.needsToken)
    }

    @Test func aSecondRefusalIsShownWrappedAndNotRetriedAgain() async throws {
        let client = StubModality()
        nonisolated(unsafe) var calls = 0
        client.onRerank = { _, _, _ in
            calls += 1
            throw ChatError.unauthorized("Incorrect API key provided")
        }
        let tryContext = TryContext(makeClient: { client }, models: { [] }, recoverCredentials: { nil })
        let vm = RerankTryViewModel(context: tryContext)
        vm.query = "q"
        vm.documents = ["a", "b"]
        await vm.run()
        #expect(calls == 2 && vm.status.needsToken)
        let message = try #require(vm.status.error)
        #expect(message.hasPrefix("The server did not accept the app's token") && message.contains("Create chat token"))
    }

    @Test func tabsKnowWhichKindsHaveModels() throws {
        let bge = try decode(Model.self, modelJSON(id: "bge", kind: "embedding", state: "ready"))
        let gone = try decode(Model.self, modelJSON(id: "w", kind: "asr", state: "unavailable"))
        let chat = try decode(Model.self, modelJSON(id: "c", kind: "vision", state: "ready"))
        let host = TryViewModel(
            context: context(StubModality(), models: [bge, gone, chat]), recorder: FakeAudio(), player: FakeAudio())
        #expect(host.modelCount(for: .embedding) == 1 && host.modelCount(for: .asr) == 0)
        #expect(host.modelCount(for: .chat) == 1 && host.modelCount(for: .tts) == 0)
    }
}

@Suite(.russian) struct KindWordsInRussianTests {
    @Test func kindsAndStatesReadNaturally() {
        #expect(ModelKind.embedding.title == "Эмбеддинги")
        #expect(ModelKind.asr.title == "Речь в текст" && ModelKind.tts.title == "Текст в речь")
        #expect(Strings.state(.unavailable) == "Недоступна")
        #expect(AppSection.tryOut.title == "Проба")
        #expect(Loc.format("%lld voices", 3) == "3 голоса" && Loc.format("%lld voices", 5) == "5 голосов")
        #expect(Loc.format("%lld languages", 21) == "21 язык")
    }
}

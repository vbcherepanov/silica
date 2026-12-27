import Foundation
import Testing

@testable import SilicaKit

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

private func configuration() -> URLSessionConfiguration {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubURLProtocol.self]
    return configuration
}

private let separationCaps =
    #"{"operations":["separate"],"backend":"mlx","device":"gpu","separation":{"sample_rate":8000,"speakers":2,"max_audio_seconds":300,"max_audio_bytes":1000,"formats":["wav","mp3"],"output_format":"wav","window_seconds":4,"overlap_gate":{"basis":"sources","frame_seconds":0.05,"active_db":-40,"max_correlation":0.3,"min_run_seconds":0.2}}}"#

private func separationModel(
    _ id: String = "sepformer", state: String = "ready", caps: String? = separationCaps
) throws -> Model {
    let fields =
        [
            #""id":"\#(id)""#, #""path":"/m/\#(id)""#, #""aliases":[]"#, #""source":"discovered""#,
            #""state":"\#(state)""#, #""pinned":false"#, #""is_default":false"#, #""error":null"#,
            #""weights_bytes":1000"#, #""footprint_bytes":2000"#, #""kv_budget_bytes":0"#, #""max_model_len":0"#,
            #""max_num_seqs":1"#, #""inflight":0"#, #""waiting":0"#, #""tokens_per_second":0"#, #""capabilities":{}"#,
            #""kind":"separation""#,
        ] + (caps.map { [#""modality":\#($0)"#] } ?? [])
    return try decode(Model.self, "{" + fields.joined(separator: ",") + "}")
}

private func wavBytes(samples: Int, rate: Int = 8000) -> Data {
    func le(_ value: Int, _ bytes: Int) -> [UInt8] { (0..<bytes).map { UInt8((value >> (8 * $0)) & 0xFF) } }
    let dataBytes = samples * 2
    var out = Data("RIFF".utf8)
    out.append(contentsOf: le(36 + dataBytes, 4))
    out.append(Data("WAVEfmt ".utf8))
    out.append(contentsOf: le(16, 4) + le(1, 2) + le(1, 2) + le(rate, 4) + le(rate * 2, 4) + le(2, 2) + le(16, 2))
    out.append(Data("data".utf8))
    out.append(contentsOf: le(dataBytes, 4))
    out.append(Data(count: dataBytes))
    return out
}

private func answer(detected: String = "true") -> String {
    let first = wavBytes(samples: 40).base64EncodedString()
    let second = wavBytes(samples: 80).base64EncodedString()
    return """
        {"id":"sep_1","object":"audio.separation","model":"sepformer","sample_rate":8000,"duration":2.5,"gain":0.8,
         "overlap":{"detected":\(detected),"basis":"sources","segments":[{"start":0.5,"end":1.25}],
         "overlap_seconds":0.75,"both_active_seconds":1.5,"median_correlation":0.12},
         "sources":[{"speaker":1,"format":"wav","audio":"\(second)","samples":80,"rms":0.05,"active_seconds":1.9},
         {"speaker":0,"format":"wav","audio":"\(first)","samples":40,"rms":0.1,"active_seconds":2.1}],
         "usage":{"audio_seconds":2.5}}
        """
}

@Suite(.english) struct SeparationKindTests {
    @Test func theKindHasATitleAnIconAndAUniqueRank() {
        #expect(ModelKind.separation.rawValue == "separation")
        #expect(ModelKind.separation.title == "Voice separation" && !ModelKind.separation.symbolName.isEmpty)
        #expect(ModelKind.tryable.contains(.separation) && !ModelKind.separation.servesChat)
        let ranks = ModelKind.allCases.map(\.sortRank)
        #expect(Set(ranks).count == ranks.count)
    }

    @Test func capabilitiesDecodeWithTheOverlapGate() throws {
        let model = try separationModel()
        let limits = try #require(model.modality?.separation)
        #expect(model.kind == .separation && model.backendText == "MLX · GPU")
        #expect(limits.sampleRate == 8000 && limits.speakers == 2 && limits.maxAudioSeconds == 300)
        #expect(limits.maxAudioBytes == 1000 && limits.formats == ["wav", "mp3"] && limits.outputFormat == "wav")
        #expect(limits.windowSeconds == 4)
        let gate = try #require(limits.overlapGate)
        #expect(gate.basis == "sources" && gate.frameSeconds == 0.05 && gate.activeDb == -40)
        #expect(gate.maxCorrelation == 0.3 && gate.minRunSeconds == 0.2)
        #expect(model.capabilitySummary == ["2 speakers", "overlap check", "Audio: up to 5 min"])
    }

    @Test func missingOptionalCapabilityFieldsFallBack() throws {
        let sparse = try separationModel(caps: #"{"separation":{"speakers":2}}"#)
        let limits = try #require(sparse.modality?.separation)
        #expect(limits.speakers == 2 && limits.overlapGate == nil && limits.formats.isEmpty)
        #expect(limits.maxAudioSeconds == 0 && limits.outputFormat == "")
        #expect(sparse.capabilitySummary == ["2 speakers"])
        let broken = try separationModel(caps: #"{"separation":{"speakers":"two","overlap_gate":5}}"#)
        #expect(broken.modality?.separation?.speakers == 0 && broken.modality?.separation?.overlapGate == nil)
        let bare = try separationModel(caps: nil)
        #expect(bare.modality == nil && bare.capabilitySummary.isEmpty)
        let empty = try separationModel(caps: "{}")
        #expect(empty.modality?.separation == nil && empty.capabilitySummary.isEmpty)
    }

    @Test func theJournalKnowsTheRoute() throws {
        let record = try decode(
            RequestRecord.self, #"{"id":"r1","model":"s","route":"separation","stream":false,"state":"done"}"#)
        #expect(record.route == .separation && record.kind == .separation)
        #expect(Strings.route(.separation) == "separation")
    }

    @Test func overlapVerdictToleratesNullAndMissingFields() throws {
        let unknown = try decode(OverlapVerdict.self, #"{"detected":null,"basis":"sources"}"#)
        #expect(unknown.detected == nil && unknown.segments.isEmpty && unknown.medianCorrelation == nil)
        #expect(unknown.overlapSeconds == 0 && unknown.bothActiveSeconds == 0)
        let none = try decode(OverlapVerdict.self, "{}")
        #expect(none.detected == nil && none.basis == "")
        #expect(OverlapOutcome(true) == .detected && OverlapOutcome(false) == .notDetected)
        #expect(OverlapOutcome(nil) == .unknown && OverlapOutcome.unknown.title == "Overlap unknown")
    }
}

@Suite(.serialized, .english) struct SeparationClientTests {
    private func client(port: Int) throws -> OpenAIModalityClient {
        try OpenAIModalityClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: port), key: Secret("tok"),
            configuration: configuration())
    }

    @Test func theUploadIsMultipartAndTheAnswerIsTyped() async throws {
        StubURLProtocol.set(port: 18401, .init(chunks: [answer()]))
        let outcome = try await client(port: 18401).separate(
            model: "auto", audio: Data("RIFFxxxx".utf8), fileExtension: "wav", speakers: 2)
        let request = try #require(StubURLProtocol.lastRequest(port: 18401))
        #expect(request.url?.path == "/v1/audio/separations" && request.httpMethod == "POST")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer tok")
        #expect(request.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("multipart/form-data; boundary=") == true)
        let text = String(decoding: body(of: request), as: UTF8.self)
        for part in ["name=\"model\"", "name=\"speakers\"", "name=\"file\"", "filename=\"audio.wav\""] {
            #expect(text.contains(part), "missing \(part)")
        }
        #expect(outcome.model == "sepformer" && outcome.sampleRate == 8000)
        #expect(outcome.audioSeconds == 2.5 && outcome.gain == 0.8)
        #expect(outcome.overlap.detected == true && outcome.overlap.segments == [OverlapSegment(start: 0.5, end: 1.25)])
        #expect(outcome.overlap.overlapSeconds == 0.75 && outcome.overlap.bothActiveSeconds == 1.5)
        #expect(outcome.overlap.medianCorrelation == 0.12)
        #expect(outcome.sources.map(\.speaker) == [0, 1])
        #expect(outcome.sources.map(\.wav) == [wavBytes(samples: 40), wavBytes(samples: 80)])
        #expect(outcome.sources.map(\.samples) == [40, 80] && outcome.sources.map(\.rms) == [0.1, 0.05])
        #expect(outcome.sources.map(\.activeSeconds) == [2.1, 1.9])
    }

    @Test func theSpeakersFieldIsLeftOutWhenNotAsked() async throws {
        StubURLProtocol.set(port: 18402, .init(chunks: [answer(detected: "false")]))
        let outcome = try await client(port: 18402).separate(
            model: "sepformer", audio: Data(count: 4), fileExtension: "mp3", speakers: nil)
        let request = try #require(StubURLProtocol.lastRequest(port: 18402))
        let text = String(decoding: body(of: request), as: UTF8.self)
        #expect(!text.contains("name=\"speakers\"") && text.contains("filename=\"audio.mp3\""))
        #expect(outcome.overlap.detected == false)
    }

    @Test func aNullVerdictAndMissingFieldsStillDecode() async throws {
        let audio = wavBytes(samples: 8).base64EncodedString()
        let minimal = #"{"sources":[{"speaker":0,"audio":"\#(audio)"}]}"#
        StubURLProtocol.set(port: 18403, .init(chunks: [minimal]))
        let outcome = try await client(port: 18403).separate(
            model: "m", audio: Data(count: 4), fileExtension: "wav", speakers: nil)
        #expect(outcome.model == "m" && outcome.sampleRate == 0 && outcome.audioSeconds == nil)
        #expect(outcome.gain == nil && outcome.overlap.detected == nil && outcome.overlap.segments.isEmpty)
        #expect(outcome.sources == [SeparatedSource(speaker: 0, wav: wavBytes(samples: 8))])
        StubURLProtocol.set(
            port: 18403, .init(chunks: [answer(detected: "null").replacingOccurrences(of: "\"gain\":0.8,", with: "")]))
        let unknown = try await client(port: 18403).separate(
            model: "m", audio: Data(count: 4), fileExtension: "wav", speakers: nil)
        #expect(unknown.overlap.detected == nil && unknown.gain == nil && unknown.audioSeconds == 2.5)
    }

    @Test func audioThatIsNotBase64IsAnInvalidAnswer() async throws {
        StubURLProtocol.set(port: 18404, .init(chunks: [#"{"sources":[{"speaker":0,"audio":"@@not base64@@"}]}"#]))
        await #expect(throws: ChatError.invalidEvent) {
            _ = try await client(port: 18404).separate(
                model: "m", audio: Data(count: 4), fileExtension: "wav", speakers: nil)
        }
        StubURLProtocol.set(port: 18405, .init(chunks: ["[1,2]"]))
        await #expect(throws: ChatError.invalidEvent) {
            _ = try await client(port: 18405).separate(
                model: "m", audio: Data(count: 4), fileExtension: "wav", speakers: nil)
        }
    }

    @Test func aRefusalSurfacesTheServersWords() async throws {
        StubURLProtocol.set(
            port: 18406, .init(status: 413, chunks: [#"{"error":{"message":"audio is too long"}}"#]))
        do {
            _ = try await client(port: 18406).separate(
                model: "m", audio: Data(count: 4), fileExtension: "wav", speakers: nil)
            Issue.record("the refusal was not thrown")
        } catch {
            #expect(ModelsViewModel.message(of: error).contains("too long"))
        }
    }
}

@MainActor
@Suite(.english) struct SeparationTryViewModelTests {
    private func make(
        _ client: StubModality, models: [Model]? = nil, audio: FakeAudio = FakeAudio()
    ) throws -> SeparateTryViewModel {
        let list = try models ?? [separationModel()]
        let clock = FakeClock()
        let context = TryContext(makeClient: { client }, models: { list }, clock: { clock.now })
        return SeparateTryViewModel(context: context, player: audio)
    }

    private func outcome(detected: Bool? = true) -> SeparationOutcome {
        SeparationOutcome(
            model: "sepformer", sampleRate: 8000, audioSeconds: 3, gain: 0.5,
            overlap: OverlapVerdict(detected: detected, overlapSeconds: 0.5),
            sources: [
                SeparatedSource(speaker: 0, wav: wavBytes(samples: 4), samples: 4, rms: 0.1, activeSeconds: 2),
                SeparatedSource(speaker: 1, wav: wavBytes(samples: 6), samples: 6, rms: 0, activeSeconds: 1),
            ])
    }

    @Test func startsIdleAndAsksForAudio() async throws {
        let vm = try make(StubModality())
        #expect(!vm.canRun && !vm.hasAudio && vm.result == nil && !vm.status.sending && vm.status.error == nil)
        #expect(vm.choices.map(\.id) == ["sepformer"] && vm.limits?.speakers == 2)
        await vm.run()
        #expect(vm.status.error?.contains("Choose an audio file") == true && vm.result == nil)
    }

    @Test func runningThenSuccessKeepsEverySpeakerAndTheVerdict() async throws {
        let client = StubModality()
        let gate = AsyncStream<Void>.makeStream()
        let sent = LockedBox<[(String, Int, String, Int?)]>([])
        let reply = outcome(detected: nil)
        client.onSeparate = { model, audio, fileExtension, speakers in
            sent.value.append((model, audio.count, fileExtension, speakers))
            for await _ in gate.stream { break }
            return reply
        }
        let vm = try make(client)
        vm.setAudio(Data(count: 500), name: "talk.WAV", fileExtension: "WAV", duration: 3)
        #expect(vm.canRun && vm.audioName == "talk.WAV")
        let task = Task { await vm.run() }
        while !vm.status.sending { await Task.yield() }
        #expect(!vm.canRun && vm.result == nil)
        gate.continuation.yield(())
        await task.value
        #expect(!vm.status.sending && vm.status.error == nil && vm.canRun)
        let result = try #require(vm.result)
        #expect(result.sources.map(\.speaker) == [0, 1] && result.verdict == .unknown)
        #expect(result.audioSeconds == 3 && result.gain == 0.5 && result.realTimeFactor == 0)
        let call = try #require(sent.value.first)
        #expect(call.0 == "auto" && call.1 == 500 && call.2 == "wav" && call.3 == nil)
    }

    @Test func limitsAreCheckedBeforeSending() async throws {
        let client = StubModality()
        let sent = LockedBox(0)
        client.onSeparate = { _, _, _, _ in
            sent.value += 1
            return SeparationOutcome(
                model: "m", sampleRate: 0, audioSeconds: nil, gain: nil, overlap: OverlapVerdict(detected: nil),
                sources: [])
        }
        let vm = try make(client)
        vm.setAudio(Data(count: 5000), name: "big.wav", fileExtension: "wav", duration: 3)
        await vm.run()
        #expect(vm.status.error?.contains("limit") == true && sent.value == 0)
        vm.setAudio(Data(count: 500), name: "long.wav", fileExtension: "wav", duration: 7200)
        await vm.run()
        #expect(vm.status.error?.contains("lasts") == true && sent.value == 0)
        vm.setAudio(Data(count: 500), name: "ok.wav", fileExtension: "", duration: 10)
        await vm.run()
        #expect(sent.value == 1 && vm.status.error == nil && vm.result != nil)
    }

    @Test func aFailureShowsTheErrorAndKeepsNoResult() async throws {
        let client = StubModality()
        client.onSeparate = { _, _, _, _ in throw ChatError.invalidEvent }
        let vm = try make(client)
        vm.setAudio(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 1)
        await vm.run()
        #expect(vm.status.error != nil && !vm.status.sending && vm.result == nil && vm.canRun)
        let retry = SeparationOutcome(
            model: "m", sampleRate: 0, audioSeconds: nil, gain: nil, overlap: OverlapVerdict(detected: false),
            sources: [])
        client.onSeparate = { _, _, _, _ in retry }
        await vm.run()
        #expect(vm.status.error == nil && vm.result != nil)
    }

    @Test func aNewFileDropsTheOldResult() async throws {
        let client = StubModality()
        let reply = outcome()
        client.onSeparate = { _, _, _, _ in reply }
        let vm = try make(client)
        vm.setAudio(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 1)
        await vm.run()
        #expect(vm.result?.verdict == .detected)
        vm.setAudio(Data(count: 10), name: "b.wav", fileExtension: "wav", duration: 1)
        #expect(vm.result == nil)
        vm.clearAudio()
        #expect(!vm.hasAudio && vm.audioName == nil && vm.audioDuration == nil)
    }

    @Test func oneVoicePlaysAtATimeAndStops() async throws {
        let client = StubModality()
        let reply = outcome()
        client.onSeparate = { _, _, _, _ in reply }
        let audio = FakeAudio()
        let vm = try make(client, audio: audio)
        vm.setAudio(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 1)
        await vm.run()
        vm.play(speaker: 0)
        #expect(vm.playingSpeaker == 0 && audio.played == [wavBytes(samples: 4)])
        vm.play(speaker: 1)
        #expect(vm.playingSpeaker == 1 && audio.played.last == wavBytes(samples: 6))
        audio.finish?()
        #expect(vm.playingSpeaker == nil)
        vm.play(speaker: 0)
        vm.stopPlayback()
        #expect(vm.playingSpeaker == nil)
        vm.play(speaker: 7)
        #expect(vm.playingSpeaker == nil && audio.played.count == 3)
    }

    @Test func playbackFailureIsShown() async throws {
        let client = StubModality()
        let reply = outcome()
        client.onSeparate = { _, _, _, _ in reply }
        let vm = try make(client)
        vm.setAudio(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 1)
        await vm.run()
        let list = try [separationModel()]
        let silent = SeparateTryViewModel(
            context: TryContext(makeClient: { client }, models: { list }), player: UnavailableAudio())
        silent.setAudio(Data(count: 10), name: "a.wav", fileExtension: "wav", duration: 1)
        await silent.run()
        silent.play(speaker: 0)
        #expect(silent.playingSpeaker == nil && silent.status.error?.contains("not available") == true)
    }

    @Test func levelIsDecibelsBelowFullScale() {
        #expect(SeparationTryResult.decibels(rms: 1) == 0)
        #expect(SeparationTryResult.decibels(rms: 0.1).map { (($0 * 10).rounded()) / 10 } == -20)
        #expect(SeparationTryResult.decibels(rms: 0) == nil)
    }

    @Test func theHostOffersAndResetsThePanel() throws {
        let client = StubModality()
        let list = try [separationModel()]
        let host = TryViewModel(
            context: TryContext(makeClient: { client }, models: { list }), recorder: FakeAudio(), player: FakeAudio())
        #expect(host.modelCount(for: .separation) == 1 && host.separate.choices.count == 1)
        host.leave()
        #expect(host.separate.playingSpeaker == nil)
    }
}

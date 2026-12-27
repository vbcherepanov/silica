import Foundation
import Testing

@testable import SilicaKit

private func configuration() -> URLSessionConfiguration {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubURLProtocol.self]
    return configuration
}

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

private let imageCaps =
    #"{"operations":["generate_image"],"backend":"mlx","device":"gpu","image":{"max_images":4,"min_side":256,"max_side":2048,"side_multiple":16,"max_pixels":2097152,"default_width":1024,"default_height":1024,"default_steps":20,"max_steps":50,"guidance":true,"negative_prompt":false,"formats":["png"]}}"#

private func imageModel(
    _ id: String = "flux", state: String = "ready", caps: String? = imageCaps, kind: String = "image"
) throws -> Model {
    let fields =
        [
            #""id":"\#(id)""#, #""path":"/m/\#(id)""#, #""aliases":[]"#, #""source":"discovered""#,
            #""state":"\#(state)""#, #""pinned":false"#, #""is_default":false"#, #""error":null"#,
            #""weights_bytes":1000"#, #""footprint_bytes":2000"#, #""kv_budget_bytes":0"#, #""max_model_len":0"#,
            #""max_num_seqs":1"#, #""inflight":0"#, #""waiting":0"#, #""tokens_per_second":0"#, #""capabilities":{}"#,
            #""kind":"\#(kind)""#,
        ] + (caps.map { [#""modality":\#($0)"#] } ?? [])
    return try decode(Model.self, "{" + fields.joined(separator: ",") + "}")
}

private let pngBytes = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3])

private func completed(_ seeds: [Int64]) -> String {
    let items = seeds.map { #"{"b64_json":"\#(pngBytes.base64EncodedString())","seed":\#($0)}"# }
    return #"{"type":"image_generation.completed","created":1,"data":[\#(items.joined(separator: ","))]}"#
}

private func progress(_ image: Int, _ step: Int, _ steps: Int) -> String {
    #"{"type":"image_generation.progress","image":\#(image),"step":\#(step),"steps":\#(steps)}"#
}

private func sse(_ objects: [String]) -> [String] { objects.map { "data: \($0)\n\n" } + ["data: [DONE]\n\n"] }

@Suite(.serialized, .english) struct ImageClientTests {
    private func client(port: Int) throws -> OpenAIModalityClient {
        try OpenAIModalityClient(
            endpoint: ChatEndpoint(secure: false, host: "127.0.0.1", port: port), key: Secret("tok"),
            configuration: configuration())
    }

    private func collect(_ client: OpenAIModalityClient, _ request: ImageRequest) async throws -> [ImageEvent] {
        var events: [ImageEvent] = []
        for try await event in client.generateImages(request) { events.append(event) }
        return events
    }

    @Test func progressThenPictures() async throws {
        let chunks = sse([progress(0, 1, 2), progress(0, 2, 2), completed([7, 8])])
        StubURLProtocol.set(
            port: 18301, .init(chunks: chunks.flatMap { [String($0.prefix(9)), String($0.dropFirst(9))] }))
        let events = try await collect(try client(port: 18301), ImageRequest(model: "flux", prompt: "a cat", count: 2))
        #expect(
            events == [
                .progress(image: 0, step: 1, steps: 2), .progress(image: 0, step: 2, steps: 2),
                .finished([
                    GeneratedImage(id: 0, png: pngBytes, seed: 7), GeneratedImage(id: 1, png: pngBytes, seed: 8),
                ]),
            ])
        let request = try #require(StubURLProtocol.lastRequest(port: 18301))
        #expect(request.url?.path == "/v1/images/generations" && request.httpMethod == "POST")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer tok")
    }

    @Test func bodyHasOnlyWhatWasChosen() throws {
        let plain = OpenAIModalityClient.imageBody(ImageRequest(model: "auto", prompt: "p"))
        #expect(Set(plain.keys) == ["model", "prompt", "n", "stream", "response_format"])
        #expect(plain["stream"] as? Bool == true && plain["response_format"] as? String == "b64_json")
        let full = OpenAIModalityClient.imageBody(
            ImageRequest(
                model: "flux", prompt: "p", negativePrompt: "blur", width: 512, height: 768, count: 3, steps: 12,
                seed: 99, guidance: 4.5))
        #expect(full["size"] as? String == "512x768" && full["n"] as? Int == 3 && full["steps"] as? Int == 12)
        #expect(full["seed"] as? Int64 == 99 && full["guidance"] as? Double == 4.5)
        #expect(full["negative_prompt"] as? String == "blur")
        #expect(OpenAIModalityClient.imageBody(ImageRequest(model: "m", prompt: "p", width: 512))["size"] == nil)
    }

    @Test func requestBodyIsSent() async throws {
        StubURLProtocol.set(port: 18302, .init(chunks: sse([completed([1])])))
        _ = try await collect(
            try client(port: 18302), ImageRequest(model: "flux", prompt: "a cat", width: 640, height: 480, seed: 5))
        let request = try #require(StubURLProtocol.lastRequest(port: 18302))
        let object = try JSONSerialization.jsonObject(with: body(of: request))
        let sent = try #require(object as? [String: Any])
        #expect(
            sent["prompt"] as? String == "a cat" && sent["size"] as? String == "640x480" && sent["seed"] as? Int == 5)
    }

    @Test func errorEventAfterTheStreamStartedIsReported() async throws {
        let chunks = sse([progress(0, 1, 4), #"{"error":{"message":"engine crashed","type":"server_error"}}"#])
        StubURLProtocol.set(port: 18303, .init(chunks: chunks))
        await #expect(throws: ChatError.server("engine crashed")) {
            _ = try await collect(try client(port: 18303), ImageRequest(model: "m", prompt: "p"))
        }
    }

    @Test func refusalBeforeTheStreamCarriesTheStatus() async throws {
        StubURLProtocol.set(
            port: 18304,
            .init(
                status: 400, chunks: [#"{"error":{"message":"n is 9, the model makes at most 4 images per request"}}"#])
        )
        await #expect(
            throws: ChatError.http(status: 400, message: "n is 9, the model makes at most 4 images per request")
        ) { _ = try await collect(try client(port: 18304), ImageRequest(model: "m", prompt: "p", count: 9)) }
        StubURLProtocol.set(port: 18305, .init(status: 401, chunks: [#"{"error":{"message":"bad key"}}"#]))
        await #expect(throws: ChatError.unauthorized("bad key")) {
            _ = try await collect(try client(port: 18305), ImageRequest(model: "m", prompt: "p"))
        }
    }

    @Test func streamThatEndsWithoutPicturesIsAnError() async throws {
        StubURLProtocol.set(port: 18306, .init(chunks: sse([progress(0, 1, 2)])))
        await #expect(throws: ChatError.invalidEvent) {
            _ = try await collect(try client(port: 18306), ImageRequest(model: "m", prompt: "p"))
        }
    }

    @Test func eventParsing() throws {
        #expect(try OpenAIModalityClient.imageEvent(from: progress(1, 3, 9)) == .progress(image: 1, step: 3, steps: 9))
        #expect(try OpenAIModalityClient.imageEvent(from: #"{"type":"something_new"}"#) == nil)
        #expect(throws: ChatError.invalidEvent) { try OpenAIModalityClient.imageEvent(from: "not json") }
        #expect(throws: ChatError.invalidEvent) {
            try OpenAIModalityClient.imageEvent(from: #"{"type":"image_generation.completed","data":[]}"#)
        }
        #expect(throws: ChatError.invalidEvent) {
            try OpenAIModalityClient.imageEvent(
                from: #"{"type":"image_generation.completed","data":[{"b64_json":"%%%"}]}"#)
        }
        #expect(throws: ChatError.invalidEvent) {
            try OpenAIModalityClient.imageEvent(from: #"{"type":"image_generation.progress","image":0}"#)
        }
    }
}

@MainActor
@Suite(.english) struct ImageTryViewModelTests {
    private func context(
        _ client: StubModality, models: [Model], recover: @escaping @MainActor () async -> String? = { "no" }
    ) -> TryContext {
        TryContext(makeClient: { client }, models: { models }, clock: { 0 }, recoverCredentials: recover)
    }

    private func make(
        models: [Model]? = nil, client: StubModality = StubModality(),
        recover: @escaping @MainActor () async -> String? = { "no" }
    ) throws -> (ImageTryViewModel, StubModality) {
        let list = try models ?? [imageModel()]
        return (ImageTryViewModel(context: context(client, models: list, recover: recover)), client)
    }

    private func answer(
        _ events: [ImageEvent], capture: LockedBox<ImageRequest?>? = nil
    ) -> @Sendable (ImageRequest) -> AsyncThrowingStream<ImageEvent, any Error> {
        { request in
            capture?.value = request
            return AsyncThrowingStream { continuation in
                for event in events { continuation.yield(event) }
                continuation.finish()
            }
        }
    }

    @Test func tabIsOfferedForImageModels() {
        #expect(ModelKind.tryable.contains(.image))
    }

    @Test func generatesAndKeepsThePictures() async throws {
        let (vm, client) = try make()
        let captured = LockedBox<ImageRequest?>(nil)
        let pictures = [GeneratedImage(id: 0, png: pngBytes, seed: 3)]
        client.onImages = answer([.progress(image: 0, step: 1, steps: 2), .finished(pictures)], capture: captured)
        vm.prompt = "  a lighthouse at dusk \n"
        await vm.run()
        #expect(vm.result?.images == pictures && vm.result?.prompt == "a lighthouse at dusk")
        #expect(vm.result?.model == "flux" && vm.result?.size == nil)
        #expect(vm.status.error == nil && !vm.status.sending && vm.progress == nil)
        let sent = try #require(captured.value)
        #expect(sent == ImageRequest(model: "auto", prompt: "a lighthouse at dusk"))
    }

    @Test func chosenOptionsAreSent() async throws {
        let (vm, client) = try make()
        let captured = LockedBox<ImageRequest?>(nil)
        client.onImages = answer([.finished([GeneratedImage(id: 0, png: pngBytes, seed: 1)])], capture: captured)
        vm.prompt = "p"
        vm.negativePrompt = "blur"
        vm.customSize = true
        vm.width = 512
        vm.height = 768
        vm.customSteps = true
        vm.steps = 30
        vm.seedText = " 42 "
        vm.customGuidance = true
        vm.guidance = 5
        vm.count = 2
        await vm.run()
        let sent = try #require(captured.value)
        // This model takes no negative prompt, so it is not sent.
        #expect(
            sent
                == ImageRequest(
                    model: "auto", prompt: "p", negativePrompt: "", width: 512, height: 768, count: 2, steps: 30,
                    seed: 42,
                    guidance: 5))
        #expect(vm.result?.size?.width == 512 && vm.result?.size?.height == 768)
    }

    @Test func guidanceAndNegativePromptFollowTheCapabilities() throws {
        var caps = imageCaps.replacingOccurrences(of: #""guidance":true"#, with: #""guidance":false"#)
        caps = caps.replacingOccurrences(of: #""negative_prompt":false"#, with: #""negative_prompt":true"#)
        let (vm, _) = try make(models: [try imageModel(caps: caps)])
        vm.prompt = "p"
        vm.negativePrompt = "blur"
        vm.customGuidance = true
        #expect(!vm.takesGuidance && vm.takesNegativePrompt)
        let request = try vm.makeRequest()
        #expect(request.guidance == nil && request.negativePrompt == "blur")
    }

    @Test func limitsAreReadFromTheModel() throws {
        let (vm, _) = try make()
        #expect(vm.maxCount == 4 && vm.maxSteps == 50 && vm.defaultSteps == 20 && vm.defaultSizeText == "1024×1024")
        #expect(vm.choices.map(\.id) == ["flux"])
        let (blind, _) = try make(models: [try imageModel(caps: nil)])
        #expect(blind.maxCount == 1 && blind.maxSteps == nil && blind.defaultSizeText == nil)
    }

    @Test func switchingModelsKeepsNumbersInRange() throws {
        let small = imageCaps.replacingOccurrences(of: #""max_images":4"#, with: #""max_images":2"#)
            .replacingOccurrences(of: #""max_steps":50"#, with: #""max_steps":8"#)
        let (vm, _) = try make(models: [try imageModel("a"), try imageModel("b", caps: small)])
        vm.model = "a"
        vm.count = 4
        vm.steps = 40
        vm.model = "b"
        #expect(vm.count == 2 && vm.steps == 8)
    }

    @Test func defaultsAreAdoptedWhenTurnedOn() throws {
        let (vm, _) = try make()
        vm.adoptDefaultSteps()
        vm.width = 1
        vm.adoptDefaultSize()
        #expect(vm.steps == 20 && vm.width == 1024 && vm.height == 1024)
    }

    @Test func checksFollowTheGatewaysRules() throws {
        let (vm, _) = try make()
        vm.prompt = "p"
        func failure(_ edit: () -> Void) -> TryError? {
            edit()
            do { _ = try vm.makeRequest() } catch let error as TryError { return error } catch { return nil }
            return nil
        }
        vm.prompt = "   "
        #expect(failure {} == .noPrompt)
        #expect(failure { vm.prompt = String(repeating: "x", count: 4001) } == .tooLong(limit: 4000, actual: 4001))
        vm.prompt = "p"
        vm.customSize = true
        #expect(failure { vm.width = 128 } == .imageSide(min: 256, max: 2048))
        #expect(failure { vm.width = 4096 } == .imageSide(min: 256, max: 2048))
        #expect(failure { vm.width = 1000 } == .imageMultiple(16))
        #expect(
            failure {
                vm.width = 2048; vm.height = 2048
            } == .imagePixels(max: 2_097_152))
        vm.customSize = false
        vm.customSteps = true
        #expect(failure { vm.steps = 51 } == .imageSteps(max: 50))
        #expect(failure { vm.steps = 0 } == .imageSteps(max: 50))
        vm.customSteps = false
        #expect(failure { vm.seedText = "abc" } == .imageSeed)
        vm.seedText = ""
        #expect(failure { vm.count = 5 } == .tooManyItems(limit: 4))
        vm.count = 1
        vm.customGuidance = true
        #expect(failure { vm.guidance = -1 } == .imageGuidance)
        vm.guidance = 3
        #expect((try? vm.makeRequest()) != nil)
    }

    @Test func aRefusedRequestNeverReachesTheServer() async throws {
        let (vm, client) = try make()
        let sent = LockedBox(false)
        client.onImages = { _ in
            sent.value = true
            return AsyncThrowingStream { $0.finish() }
        }
        vm.prompt = "p"
        vm.seedText = "x"
        await vm.run()
        #expect(!sent.value && vm.status.error == "The seed must be a whole number.")
        vm.prompt = ""
        #expect(!vm.canRun)
    }

    @Test func serverFailureShowsTheTranslatedReasonAndTheOriginal() async throws {
        let (vm, client) = try make()
        client.onImages = { _ in
            AsyncThrowingStream {
                $0.finish(throwing: ChatError.http(status: 503, message: "request queue is full: 3 requests waiting"))
            }
        }
        vm.prompt = "p"
        await vm.run()
        #expect(
            vm.status.error
                == "The request queue is full. Try again in a moment.\nrequest queue is full: 3 requests waiting")
        #expect(vm.result == nil && !vm.status.sending && vm.progress == nil)
    }

    @Test func refusedTokenIsRenewedOnce() async throws {
        let renewed = LockedBox(0)
        let (vm, client) = try make(recover: {
            renewed.value += 1
            return nil
        })
        let attempts = LockedBox(0)
        client.onImages = { _ in
            attempts.value += 1
            let first = attempts.value == 1
            return AsyncThrowingStream { continuation in
                if first {
                    continuation.finish(throwing: ChatError.unauthorized("expired"))
                } else {
                    continuation.yield(.finished([GeneratedImage(id: 0, png: pngBytes, seed: nil)]))
                    continuation.finish()
                }
            }
        }
        vm.prompt = "p"
        await vm.run()
        #expect(renewed.value == 1 && attempts.value == 2 && vm.result?.images.count == 1 && !vm.status.needsToken)
    }

    @Test func missingTokenIsFlagged() async throws {
        let (vm, client) = try make()
        client.onImages = { _ in AsyncThrowingStream { $0.finish(throwing: ChatError.unauthorized("no")) } }
        vm.prompt = "p"
        await vm.run()
        #expect(vm.status.needsToken && vm.status.error != nil)
        vm.clearTokenError()
        #expect(vm.status.error == nil)
    }

    @Test func stoppingEndsTheRunWithoutAnError() async throws {
        let (vm, client) = try make()
        let started = LockedBox(false)
        client.onImages = { _ in
            AsyncThrowingStream { continuation in
                started.value = true
                continuation.yield(.progress(image: 0, step: 1, steps: 20))
                continuation.onTermination = { _ in }
            }
        }
        vm.prompt = "p"
        vm.start()
        #expect(await waitUntil { started.value && vm.progress?.step == 1 })
        #expect(vm.status.sending)
        vm.cancel()
        #expect(await waitUntil { !vm.status.sending })
        #expect(vm.status.error == nil && vm.result == nil && vm.progress == nil)
    }

    @Test func progressIsReportedWhileRunning() async throws {
        let (vm, client) = try make()
        let seen = LockedBox<[ImageProgressState]>([])
        let gate = Gate()
        client.onImages = { _ in
            AsyncThrowingStream { continuation in
                Task {
                    continuation.yield(.progress(image: 1, step: 5, steps: 10))
                    await gate.wait()
                    continuation.yield(.finished([GeneratedImage(id: 0, png: pngBytes, seed: nil)]))
                    continuation.finish()
                }
            }
        }
        vm.prompt = "p"
        vm.count = 1
        vm.start()
        #expect(await waitUntil { vm.progress?.step == 5 })
        if let state = vm.progress { seen.value.append(state) }
        gate.open()
        #expect(await waitUntil { vm.result != nil })
        #expect(seen.value.first?.steps == 10 && seen.value.first?.image == 1)
    }

    @Test func fractionCoversTheWholeRequest() {
        #expect(ImageProgressState(image: 0, images: 2, step: 5, steps: 10).fraction == 0.25)
        #expect(ImageProgressState(image: 1, images: 2, step: 10, steps: 10).fraction == 1)
        #expect(ImageProgressState(image: 0, images: 1, step: 0, steps: 0).fraction == 0)
    }

    @Test func fileNames() {
        #expect(ImageFileName.suggested(index: 0, of: 1) == "image.png")
        #expect(ImageFileName.suggested(index: 1, of: 4) == "image-2-of-4.png")
    }

    @Test func hostCarriesTheImageTabAndItsTokenReset() throws {
        let vm = TryViewModel(
            context: context(StubModality(), models: [try imageModel()]), recorder: FakeAudio(), player: FakeAudio())
        #expect(vm.modelCount(for: .image) == 1 && vm.modelCount(for: .chat) == 0)
        vm.image.prompt = "p"
        vm.credentialsChanged()
    }
}

@Suite(.russian) struct ImageTryRussianTests {
    @Test func checkMessagesAreRussian() {
        #expect(TryError.noPrompt.errorDescription == "Сначала напишите описание.")
        let side = TryError.imageSide(min: 256, max: 2048).errorDescription ?? ""
        #expect(side.hasPrefix("Каждая сторона должна быть от 256 до 2") && side.hasSuffix("048 пикселей."))
        #expect(TryError.imageMultiple(16).errorDescription == "Каждая сторона должна быть кратна 16.")
        #expect(TryError.imageSeed.errorDescription == "Зерно должно быть целым числом.")
    }
}

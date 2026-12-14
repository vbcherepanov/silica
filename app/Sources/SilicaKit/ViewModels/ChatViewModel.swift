import Foundation
import Observation

public struct ChatMessage: Identifiable, Equatable, Sendable {
    public let id: UUID
    public var role: String
    public var content: String
    public var reasoning: String
    public var images: [ChatImage]
    public var failed = false

    public init(role: String, content: String, reasoning: String = "", images: [ChatImage] = []) {
        id = UUID()
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.images = images
    }
}

public struct ChatMetrics: Equatable, Sendable {
    /// Seconds from sending to the first content token.
    public var timeToFirstToken: Double?
    public var tokensPerSecond: Double?
    public var completionTokens: Int?
    public var promptTokens: Int?
    /// The rate was derived from streamed chunks because the server sent no usage.
    public var estimated = false
}

@MainActor
@Observable
public final class ChatViewModel {
    public private(set) var messages: [ChatMessage] = []
    public private(set) var sending = false
    public private(set) var error: String?
    /// The last request was refused for lack of a valid token (network mode needs one, also on this Mac).
    public private(set) var needsToken = false
    public private(set) var metrics = ChatMetrics()
    public var input = ""
    public var systemPrompt = ""
    public var temperature = 0.7
    public var model = "auto"
    /// Pictures waiting to go out with the next message.
    public private(set) var attachments: [ChatImage] = []
    /// Why the last picture was refused.
    public private(set) var attachmentError: String?

    private let makeClient: @MainActor () throws -> any ChatClient
    private let clock: @Sendable () -> Double
    private let models: @MainActor () -> [Model]
    private var task: Task<Void, Never>?
    /// Called once when the server refuses the token before anything was answered: makes a new token. Returns nil
    /// when it worked, otherwise why it did not.
    public var recoverCredentials: (@MainActor () async -> String?)?

    public init(
        makeClient: @escaping @MainActor () throws -> any ChatClient,
        clock: @escaping @Sendable () -> Double = { Date().timeIntervalSinceReferenceDate },
        models: @escaping @MainActor () -> [Model] = { [] }
    ) {
        self.makeClient = makeClient
        self.clock = clock
        self.models = models
    }

    public var canSend: Bool {
        !sending && imageBlocker == nil
            && (!input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachments.isEmpty)
    }

    // MARK: - Pictures

    /// The model that would read the pictures: the chosen one, or for `auto` the vision model the gateway would pick.
    public var visionModel: Model? {
        let all = models()
        if model != "auto" { return all.first { $0.id == model } }
        return all.first { $0.kind == .vision && $0.state == .ready }
            ?? all.first { $0.kind == .vision && $0.state != .unavailable }
    }

    /// Limits the attachments are checked against; nil while the model has not reported them.
    public var visionLimits: VisionLimits? { visionModel?.modality?.vision }

    /// Set when the chosen model is known not to read pictures.
    public var imageBlocker: String? {
        guard !allImages.isEmpty || !attachments.isEmpty else { return nil }
        if let chosen = visionModel, chosen.kind != .vision, chosen.kind != .unknown {
            return Loc.format("%1$@ cannot read pictures. Choose a vision model, or auto.", chosen.id)
        }
        if model == "auto", visionModel == nil, !models().isEmpty {
            return Loc.tr("No vision model is configured, so pictures cannot be read.")
        }
        return nil
    }

    private var allImages: [ChatImage] { messages.flatMap(\.images) }

    /// Checks a picture against the limits and queues it; the reason is kept when it is refused.
    @discardableResult
    public func addImage(data: Data, name: String) -> Bool {
        do {
            let image = try ImageAttachments.make(
                data: data, name: name, limits: visionLimits, current: allImages + attachments)
            attachments.append(image)
            attachmentError = nil
            return true
        } catch {
            attachmentError = ModelsViewModel.message(of: error)
            return false
        }
    }

    public func removeImage(_ id: UUID) {
        attachments.removeAll { $0.id == id }
        attachmentError = nil
    }

    public func dismissAttachmentError() { attachmentError = nil }

    public func send() {
        guard canSend else { return }
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        let images = attachments
        error = nil
        needsToken = false
        metrics = ChatMetrics()
        let client: any ChatClient
        do {
            client = try makeClient()
        } catch {
            self.error = ModelsViewModel.message(of: error)
            return
        }
        input = ""
        attachments = []
        attachmentError = nil
        var turns: [ChatTurn] = []
        let system = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !system.isEmpty { turns.append(ChatTurn(role: "system", content: system)) }
        turns += messages.filter { !$0.failed && (!$0.content.isEmpty || !$0.images.isEmpty) }.map {
            ChatTurn(role: $0.role, content: $0.content, images: $0.images)
        }
        turns.append(ChatTurn(role: "user", content: text, images: images))
        messages.append(ChatMessage(role: "user", content: text, images: images))
        messages.append(ChatMessage(role: "assistant", content: ""))
        let parameters = ChatParameters(model: model, messages: turns, temperature: temperature)
        sending = true
        let started = clock()
        task = Task { [weak self] in
            await self?.consume(client.stream(parameters), startedAt: started, retry: parameters)
        }
    }

    /// Stops the answer; what arrived so far stays in the transcript.
    public func stop() {
        task?.cancel()
    }

    public func clear() {
        task?.cancel()
        messages = []
        attachments = []
        attachmentError = nil
        metrics = ChatMetrics()
        error = nil
    }

    /// A token was made by hand: the error about a missing token no longer applies.
    public func credentialsChanged() {
        guard needsToken else { return }
        needsToken = false
        error = nil
    }

    private func consume(
        _ stream: AsyncThrowingStream<ChatEvent, any Error>, startedAt: Double, retry: ChatParameters?
    ) async {
        var firstToken: Double?
        var chunks = 0
        var lastTokenTime = startedAt
        do {
            for try await event in stream {
                switch event {
                case .content(let piece), .reasoning(let piece):
                    // Reasoning tokens are generated tokens too: the clock starts with whichever arrives first.
                    let now = clock()
                    if firstToken == nil {
                        firstToken = now
                        metrics.timeToFirstToken = now - startedAt
                    }
                    chunks += 1
                    lastTokenTime = now
                    if case .content = event { append(piece, reasoning: false) } else { append(piece, reasoning: true) }
                case .usage(let prompt, let completion):
                    metrics.promptTokens = prompt
                    metrics.completionTokens = completion
                    let end = max(clock(), lastTokenTime)
                    if let firstToken, end > firstToken {
                        metrics.tokensPerSecond = Double(completion) / (end - firstToken)
                    }
                    metrics.estimated = false
                case .finished:
                    break
                }
            }
            if metrics.tokensPerSecond == nil, let firstToken, lastTokenTime > firstToken, chunks > 1 {
                metrics.tokensPerSecond = Double(chunks - 1) / (lastTokenTime - firstToken)
                metrics.estimated = true
            }
        } catch {
            var failure: any Error = error
            var refused = false
            if case ChatError.unauthorized = error {
                refused = true
                if chunks == 0, let retry, let recover = recoverCredentials {
                    if let reason = await recover() {
                        failure = TryError.tokenUnavailable(reason)
                    } else if let fresh = try? makeClient() {
                        await consume(fresh.stream(retry), startedAt: startedAt, retry: nil)
                        return
                    }
                }
            }
            self.error = ModelsViewModel.message(of: failure)
            needsToken = refused
            if let index = messages.indices.last, messages[index].role == "assistant" {
                messages[index].failed = messages[index].content.isEmpty
            }
        }
        if let index = messages.indices.last, messages[index].role == "assistant", messages[index].content.isEmpty,
            messages[index].reasoning.isEmpty
        {
            messages.remove(at: index)
        }
        sending = false
        task = nil
    }

    private func append(_ piece: String, reasoning: Bool) {
        guard let index = messages.indices.last, messages[index].role == "assistant" else { return }
        if reasoning { messages[index].reasoning += piece } else { messages[index].content += piece }
    }
}

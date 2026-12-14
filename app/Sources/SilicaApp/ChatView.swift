import SilicaKit
import SwiftUI

struct ChatView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var chat = app.chat
        VStack(spacing: 0) {
            HStack {
                Picker("Model", selection: $chat.model) {
                    Text("auto (use rules)").tag("auto")
                    ForEach(chatModels, id: \.id) { model in
                        Text(model.kind == .vision ? Loc.format("%1$@ (vision)", model.id) : model.id).tag(model.id)
                    }
                }
                .frame(maxWidth: 320)
                HStack {
                    Text("Temperature")
                    Slider(value: $chat.temperature, in: 0...2, step: 0.1).frame(width: 120)
                    Text(chat.temperature.formatted(.number.precision(.fractionLength(1)).locale(Loc.locale)))
                        .monospacedDigit()
                }
                Spacer()
                Button("Clear") { chat.clear() }.disabled(chat.messages.isEmpty)
            }
            .padding(12)
            DisclosureGroup("System prompt") {
                TextField("Optional instructions", text: $chat.systemPrompt, axis: .vertical).lineLimit(1...5)
            }
            .padding(.horizontal, 12).padding(.bottom, 8)
            Divider()
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        if chat.messages.isEmpty {
                            StateMessage(
                                kind: .empty, title: Loc.tr("Ask something"),
                                detail: Loc.tr("The request goes to this Mac's own /v1/chat/completions."))
                        }
                        ForEach(chat.messages) { message in MessageBubble(message: message).id(message.id) }
                    }
                    .padding(16)
                }
                .onChange(of: chat.messages.last?.content) { _, _ in
                    if let id = chat.messages.last?.id { proxy.scrollTo(id, anchor: .bottom) }
                }
            }
            if let error = chat.error { Banner(text: error, tone: .danger).padding(.horizontal, 12) }
            if let blocker = chat.imageBlocker { Banner(text: blocker).padding(.horizontal, 12) }
            if let problem = chat.attachmentError {
                Banner(text: problem, tone: .danger, action: (Strings.dismiss, chat.dismissAttachmentError))
                    .padding(.horizontal, 12)
            }
            TokenNotice(needsToken: chat.needsToken)
            MetricsLine(metrics: chat.metrics).padding(.horizontal, 12).padding(.top, 6)
            if !chat.attachments.isEmpty {
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        ForEach(chat.attachments) { image in
                            PictureThumbnail(image: image)
                                .overlay(alignment: .topTrailing) {
                                    Button {
                                        chat.removeImage(image.id)
                                    } label: {
                                        Image(systemName: "xmark.circle.fill").symbolRenderingMode(.palette)
                                            .foregroundStyle(.white, .black.opacity(0.65))
                                    }
                                    .buttonStyle(.plain).padding(2)
                                    .accessibilityLabel(Loc.format("Remove %1$@", image.name))
                                }
                        }
                    }
                    .padding(.horizontal, 12).padding(.top, 6)
                }
                .scrollIndicators(.hidden)
            }
            HStack(alignment: .bottom) {
                Button {
                    ImageIntake.add(urls: ImageIntake.chooseFiles(), to: chat)
                } label: {
                    Label("Attach a picture", systemImage: "paperclip")
                }
                .labelStyle(.iconOnly)
                .help(Loc.tr("Attach a picture, or drop or paste one"))
                TextField("Message", text: $chat.input, axis: .vertical)
                    .lineLimit(1...6)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { chat.send() }
                    .onPasteCommand(of: ImageIntake.imageTypes + [.fileURL]) { providers in
                        ImageIntake.add(providers: providers, to: chat)
                    }
                if chat.sending {
                    Button {
                        chat.stop()
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                    }
                    .keyboardShortcut(".", modifiers: .command)
                } else {
                    Button {
                        chat.send()
                    } label: {
                        Label("Send", systemImage: "arrow.up.circle.fill")
                    }
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(!chat.canSend)
                }
            }
            .padding(12)
        }
        .dropDestination(for: URL.self) { urls, _ in
            ImageIntake.add(urls: urls, to: chat)
            return !urls.isEmpty
        }
    }

    private var chatModels: [Model] {
        app.models.models.filter { $0.kind.servesChat && $0.state != .unavailable }.sorted { $0.id < $1.id }
    }
}

/// Network mode (and a server that asked for a token) needs the app's own token, kept in the Keychain; the chat and the
/// other try-out tabs share it.
struct TokenNotice: View {
    @Environment(AppModel.self) private var app
    let needsToken: Bool

    var body: some View {
        if needsToken {
            VStack(alignment: .leading, spacing: 6) {
                Text(
                    "The server asks for a token. The app makes its own on the first refusal; if that did not work, make one here."
                )
                .font(.caption).foregroundStyle(.secondary)
                HStack {
                    Button("Create chat token") { Task { await app.createChatTokenByHand() } }
                    if let reason = app.tokens.error { Text(reason).font(.caption).foregroundStyle(.red) }
                }
            }
            .padding(.horizontal, 12)
        } else if app.tokens.hasChatToken {
            HStack {
                Text("The built-in chat uses its own token from the Keychain.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Forget") { Task { await app.tokens.forgetChatToken() } }.buttonStyle(.link).font(.caption)
            }
            .padding(.horizontal, 12)
        }
    }
}

private struct MessageBubble: View {
    let message: ChatMessage

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(message.role == "user" ? Loc.tr("You") : Loc.tr("Model")).font(.caption).foregroundStyle(.secondary)
            if !message.reasoning.isEmpty {
                DisclosureGroup("Reasoning") {
                    Text(message.reasoning).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                }
            }
            if !message.images.isEmpty {
                HStack(spacing: 6) { ForEach(message.images) { PictureThumbnail(image: $0, side: 72) } }
            }
            if !message.content.isEmpty || message.images.isEmpty {
                Text(message.content.isEmpty && message.role == "assistant" ? "…" : message.content)
                    .textSelection(.enabled)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            message.role == "user" ? Color.accentColor.opacity(0.12) : Color.secondary.opacity(0.08),
            in: RoundedRectangle(cornerRadius: 8)
        )
        .accessibilityElement(children: .combine)
    }
}

private struct MetricsLine: View {
    let metrics: ChatMetrics

    var body: some View {
        HStack(spacing: 16) {
            Text(Loc.format("First token: %1$@", metrics.timeToFirstToken.map { Fmt.ms($0 * 1000) } ?? "–"))
            Text(
                Loc.format(
                    "Speed: %1$@%2$@", Fmt.rate(metrics.tokensPerSecond, unit: Strings.tokensPerSecondUnit),
                    metrics.estimated ? Loc.tr(" (estimated)") : "")
            )
            if let tokens = metrics.completionTokens { Text(Loc.format("Tokens: %1$@", Fmt.int(tokens))) }
            Spacer()
        }
        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
    }
}

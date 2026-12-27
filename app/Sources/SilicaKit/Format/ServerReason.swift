import Foundation

/// A reason the server or the system gave, in the app's language, with the original words kept apart.
public struct LocalizedReason: Equatable, Sendable {
    /// The sentence to show.
    public var summary: String
    /// The original text when it says more than `summary`; nil when there is nothing to add.
    public var detail: String?
    /// False when no rule knew the text and `summary` is the generic sentence.
    public var isRecognised: Bool

    public init(summary: String, detail: String? = nil, isRecognised: Bool = true) {
        self.summary = summary
        self.detail = detail
        self.isRecognised = isRecognised
    }

    /// Summary, then the original text after a line break; views split on the first line break.
    public var text: String {
        guard let detail, !detail.isEmpty else { return summary }
        return summary + Self.separator + detail
    }

    public static let separator = "\n"

    /// The first line and the rest of a text made by `text`.
    public static func split(_ text: String) -> (summary: String, detail: String?) {
        guard let index = text.firstIndex(of: "\n") else { return (text, nil) }
        let rest = text[text.index(after: index)...].trimmingCharacters(in: .whitespacesAndNewlines)
        return (String(text[..<index]), rest.isEmpty ? nil : rest)
    }
}

/// Turns the texts the gateway and the engine produce (model reasons, load failures, refusals at start, command-line
/// errors) into sentences from the catalogue. The patterns follow the gateway sources: `internal/models`,
/// `internal/api/errors.go`, `cmd/silica` and the engine probe in `modalities/probe.py`.
public enum ServerReason {
    private struct Rule: Sendable {
        let regex: NSRegularExpression?
        let build: @Sendable (_ groups: [String], _ port: Int?) -> String

        init(_ pattern: String, _ build: @escaping @Sendable (_ groups: [String], _ port: Int?) -> String) {
            // The patterns are constants of this file; `brokenPatterns` lets a test prove that all of them compile.
            regex = try? NSRegularExpression(
                pattern: pattern, options: [.caseInsensitive, .dotMatchesLineSeparators])
            self.build = build
        }

        func match(_ text: String) -> [String]? {
            let range = NSRange(text.startIndex..., in: text)
            guard let found = regex?.firstMatch(in: text, range: range) else { return nil }
            return (0..<found.numberOfRanges).map { index in
                Range(found.range(at: index), in: text).map { String(text[$0]) } ?? ""
            }
        }
    }

    /// What the operating system says when a port is taken, as the gateway prints it.
    public static let addressInUseMarker = "address already in use"

    /// Rules whose pattern does not compile; always 0.
    static var brokenPatterns: Int { rules.filter { $0.regex == nil }.count }

    /// Describes `raw`. `port` is the port the server was asked to listen on, when the caller knows it.
    public static func describe(_ raw: String, port: Int? = nil) -> LocalizedReason {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            return LocalizedReason(summary: Strings.modelsNoErrorText, detail: nil, isRecognised: false)
        }
        for rule in rules {
            if let groups = rule.match(text) {
                let summary = rule.build(groups, port)
                return LocalizedReason(summary: summary, detail: summary == text ? nil : text)
            }
        }
        return LocalizedReason(
            summary: Loc.tr("A problem was reported that the app cannot explain. Its own words are shown below."),
            detail: text, isRecognised: false)
    }

    // MARK: - Number and name helpers

    private static func gib(_ text: String) -> String {
        guard let value = Double(text) else { return text }
        return Fmt.bytes(Int(value * 1_073_741_824))
    }

    private static func bytes(_ text: String) -> String {
        Int(text).map { Fmt.bytes($0) } ?? text
    }

    /// "1m0s", "10s", "1h2m3.5s" as a length of time.
    static func goDuration(_ text: String) -> String {
        var seconds = 0.0
        var number = ""
        for character in text {
            if character.isNumber || character == "." {
                number.append(character)
            } else {
                guard let value = Double(number) else { return text }
                switch character {
                case "h": seconds += value * 3600
                case "m": seconds += value * 60
                case "s": seconds += value
                default: return text
                }
                number = ""
            }
        }
        guard number.isEmpty else { return text }
        return Fmt.duration(seconds * 1000)
    }

    /// "chat or vision" as the kinds' own names.
    private static func kindList(_ text: String) -> String {
        text.components(separatedBy: " or ").map { name in
            let kind = ModelKind(rawValue: name.trimmingCharacters(in: .whitespaces))
            return kind.map(\.title) ?? name
        }.joined(separator: Loc.tr(" or "))
    }

    private static func kindName(_ text: String) -> String {
        ModelKind(rawValue: text)?.title ?? text
    }

    // MARK: - Rules, most specific first

    private static let rules: [Rule] = [
        // Start-up refusals and the port.
        Rule(#"address already in use|only one usage of each socket"#) { _, port in
            if let port {
                return Loc.format(
                    "Port %1$@ is already used by another program. Stop that program or choose another port.",
                    String(port))
            }
            return Loc.tr("The port is already used by another program. Stop that program or choose another port.")
        },
        Rule(#"non-loopback server\.host needs TLS|there is no local CA|needs TLS"#) { _, _ in
            Loc.tr(
                "The server is set to listen on the network but has no certificate. Set up the local CA on the Network screen or choose your own certificate files."
            )
        },
        Rule(#"above the physical memory|cannot read physical memory|memory limit resolved"#) { _, _ in
            Loc.tr("The memory limit is not usable on this Mac. Check the memory settings in the server settings.")
        },
        Rule(#"cert_file and key_file must be set together"#) { _, _ in
            Loc.tr("Both a certificate file and a key file are needed. Set both in the server settings.")
        },
        Rule(#"invalid configuration"#) { _, _ in
            Loc.tr("The server refused its settings as invalid. Check the server settings.")
        },
        // The interpreter.
        Rule(#"engine python interpreter is not configured"#) { _, _ in
            Loc.tr("No Python interpreter is set for the engine. Choose one in the server settings.")
        },
        Rule(#"the engine interpreter "([^"]*)" for this model is missing or not executable"#) { groups, _ in
            Loc.format(
                "The Python interpreter “%1$@” for this model is missing or cannot be run. Check its path in the server settings.",
                groups[1])
        },
        Rule(#"start engine "([^"]*)""#) { groups, _ in
            Loc.format(
                "The engine could not be started with the interpreter “%1$@”. Check its path in the server settings.",
                groups[1])
        },
        // Loading and memory.
        Rule(#"failed to load (\d+) times in a row, not retrying for ([0-9hms.]+)"#) { groups, _ in
            Loc.format(
                "The model failed to load %1$@ times in a row. The server will not try again for %2$@.", groups[1],
                goDuration(groups[2]))
        },
        Rule(#"model_load_backoff|load is held off after repeated failures"#) { _, _ in
            Loc.tr("The model failed to load several times in a row. The server waits before it tries again.")
        },
        Rule(
            #"insufficient memory: (.+?) needs ([\d.]+) GiB, but pinned models hold ([\d.]+) GiB of the ([\d.]+) GiB memory limit"#
        ) { groups, _ in
            Loc.format(
                "%1$@ needs %2$@, but pinned models already hold %3$@ of the %4$@ memory limit. Unpin a model or raise the limit.",
                groups[1], gib(groups[2]), gib(groups[3]), gib(groups[4]))
        },
        Rule(#"insufficient memory: (.+?) needs ([\d.]+) GiB, the Mac has ([\d.]+) GiB available"#) { groups, _ in
            Loc.format(
                "%1$@ needs %2$@, but only %3$@ of memory is free right now. Other applications use the rest; close some of them or unload a model.",
                groups[1], gib(groups[2]), gib(groups[3]))
        },
        Rule(#"insufficient[_ ]memory"#) { _, _ in
            Loc.tr("There is not enough memory to load the model.")
        },
        Rule(#"needs (\d+) bytes, limit is (\d+)"#) { groups, _ in
            Loc.format(
                "The model needs %1$@, more than the memory limit of %2$@. Raise the limit in the server settings or choose a smaller model.",
                bytes(groups[1]), bytes(groups[2]))
        },
        Rule(#"does not fit the memory limit|model_too_large"#) { _, _ in
            Loc.tr("The model is larger than the memory limit of the server.")
        },
        Rule(#"system swap grew by (\d+) bytes, limit (\d+)"#) { groups, _ in
            Loc.format(
                "The engine was stopped because the Mac started to swap: the swap grew by %1$@, the limit is %2$@.",
                bytes(groups[1]), bytes(groups[2]))
        },
        Rule(#"swap limit exceeded"#) { _, _ in
            Loc.tr("The engine was stopped because the Mac started to swap more than the limit allows.")
        },
        // Kinds and names.
        Rule(#"model "?([^"]+?)"? is an? (\w+) model, but this endpoint needs an? (.+?) model"#) { groups, _ in
            Loc.format(
                "%1$@ is a model of the kind “%2$@”, but this request needs one of the kind: %3$@.", groups[1],
                kindName(groups[2]), kindList(groups[3]))
        },
        Rule(#"another model kind than the probe"#) { _, _ in
            Loc.tr("The engine found a different kind of model than the first check. Rescan the models.")
        },
        Rule(#"no model of kind (\w+) is configured"#) { groups, _ in
            Loc.format("No model of the kind “%1$@” is set up on this server.", kindName(groups[1]))
        },
        Rule(#"unknown model: "?([^"]+)"?"#) { groups, _ in
            Loc.format("The server has no model named “%1$@”.", groups[1])
        },
        // Why a model is unavailable. The image stack (mflux and torch) is the one part of the engine the Python built
        // into the app does not carry, so it gets its own sentence before the general ones.
        Rule(#"needs optional dependencies: mflux \(extra 'image'\)"#) { _, _ in
            Loc.tr(
                "Image generation needs the engine's “image” extra (FLUX and torch), which the Python built into the app does not include. Install the engine with that extra into a Python of your own, choose it in the server settings, then rescan."
            )
        },
        // GGUF chat models run in llama.cpp's llama-server, a program the app does not include.
        Rule(#"needs optional dependencies: llama-server"#) { _, _ in
            Loc.tr(
                "GGUF models run in llama.cpp (llama-server), which the app does not include. Install it with Homebrew (brew install llama.cpp), then rescan."
            )
        },
        Rule(#"needs optional dependencies: (.+?) \(extra '([^']+)'\)"#) { groups, _ in
            Loc.format(
                "Optional components are missing: %1$@. Install the “%2$@” extra for the engine, then rescan.",
                groups[1], groups[2])
        },
        Rule(#"needs optional dependencies: ([^;]+)"#) { groups, _ in
            Loc.format(
                "Optional components are missing: %1$@. Install them for the engine, then rescan.",
                groups[1].trimmingCharacters(in: .whitespaces))
        },
        Rule(#"no known weights in the model folder"#) { _, _ in
            Loc.tr(
                "The model folder holds no weight files the server knows, so it cannot tell how much memory the model needs."
            )
        },
        Rule(#"has no config\.json"#) { _, _ in
            Loc.tr("The model folder has no config.json. MLX loads Hugging Face folders.")
        },
        Rule(#"is incomplete: shard files missing: (.+)"#) { groups, _ in
            Loc.format("The model is incomplete: weight files are missing (%1$@).", groups[1])
        },
        Rule(#"has no \.safetensors weights in its root"#) { _, _ in
            Loc.tr("The model folder has no .safetensors weights at its top level.")
        },
        Rule(#"does not describe an? (\w+) model"#) { groups, _ in
            Loc.format(
                "The model's config.json does not describe a model of the kind “%1$@”. Check the kind of the model.",
                kindName(groups[1]))
        },
        Rule(#"is not a speech model the engine can run"#) { _, _ in
            Loc.tr("The engine cannot run this speech model. It supports Parakeet, Nemotron and Whisper.")
        },
        Rule(#"holds no ggml-.*\.bin"#) { _, _ in
            Loc.tr("The folder holds no ggml Whisper model file (ggml-*.bin).")
        },
        Rule(#"is not a Kokoro, Qwen3-TTS, Chatterbox or KugelAudio model"#) { _, _ in
            Loc.tr(
                "The engine cannot run this text-to-speech model. It supports Kokoro, Qwen3-TTS, Chatterbox and KugelAudio."
            )
        },
        Rule(#"English-only Chatterbox"#) { _, _ in
            Loc.tr("Only the multilingual Chatterbox is supported; this one speaks English only.")
        },
        // Kokoro voices of languages whose text processing the built-in Python leaves out (Japanese, Chinese).
        Rule(#"voice "[jz][a-z]_[^"]*" is not available|language '(?:ja|zh)[^']*' is not served"#) { _, _ in
            Loc.tr(
                "Japanese and Chinese voices need a language pack that the Python built into the app does not include. Choose a voice of another language, or use your own Python with the engine's “audio” extra."
            )
        },
        // A library that a model needs and the built-in Python leaves out (for example OpenCV for video and some detectors).
        Rule(#"No module named '([A-Za-z0-9_]+)"#) { groups, _ in
            Loc.format(
                "The model needs the component “%1$@”, which the Python built into the app does not include. Use your own Python with the full engine installed, chosen in the server settings.",
                groups[1])
        },
        Rule(#"no usable voice packs|no preset speakers|Qwen3-TTS .* model; only"#) { _, _ in
            Loc.tr("This text-to-speech model has no voices the engine can use, or is a variant it does not support.")
        },
        Rule(#"does not name the output sample rate"#) { _, _ in
            Loc.tr("The text-to-speech model does not say its sample rate, so the engine cannot use it.")
        },
        Rule(#"is not a FLUX folder"#) { _, _ in
            Loc.tr("The engine cannot run this image model. It supports FLUX folders in the mflux layout.")
        },
        Rule(#"has no vision_config"#) { _, _ in
            Loc.tr("This model has no vision part, so it is not a vision model.")
        },
        Rule(#"probe failed"#) { _, _ in
            Loc.tr("The engine could not inspect this model.")
        },
        Rule(#"the engine does not support this model"#) { _, _ in
            Loc.tr("The engine does not support this model.")
        },
        // Running requests.
        Rule(#"engine exited"#) { _, _ in
            Loc.tr("The engine stopped while loading the model.")
        },
        Rule(#"engine crashed"#) { _, _ in
            Loc.tr("The engine process crashed. The next request starts it again.")
        },
        Rule(#"operation conflicts with the model state"#) { _, _ in
            Loc.tr("The model is busy with another operation. Try again in a moment.")
        },
        Rule(#"model failed to load|model_load_failed"#) { _, _ in
            Loc.tr("The model could not be loaded.")
        },
        Rule(#"model is unavailable|model_unavailable"#) { _, _ in
            Loc.tr("The server cannot use this model.")
        },
        Rule(#"request queue is full|queue_full"#) { _, _ in
            Loc.tr("The request queue is full. Try again in a moment.")
        },
        Rule(#"timed out waiting for the model"#) { _, _ in
            Loc.tr("The request waited too long for the model to become available.")
        },
        Rule(#"request cancelled by the server|engine cancelled the operation"#) { _, _ in
            Loc.tr("The server cancelled the request, for example because the model was unloaded.")
        },
        Rule(#"request deadline exceeded"#) { _, _ in
            Loc.tr("The request took longer than the server allows.")
        },
        Rule(#"consumer too slow"#) { _, _ in
            Loc.tr("The request was cancelled because the answer was read too slowly.")
        },
        Rule(#"media storage of the engine is full"#) { _, _ in
            Loc.tr("The temporary storage of the engine is full. Try again shortly.")
        },
        Rule(#"shutting down"#) { _, _ in
            Loc.tr("The server is shutting down.")
        },
        Rule(#"internal server error"#) { _, _ in
            Loc.tr("The server hit an internal error.")
        },
        // Token commands.
        Rule(#"token not found"#) { _, _ in Loc.tr("No token with this id exists.") },
        Rule(#"too many tokens"#) { _, _ in Loc.tr("There are too many tokens. Revoke some first.") },
        Rule(#"overlap is longer than 24h"#) { _, _ in
            Loc.tr("The overlap of the old and the new secret can be at most 24 hours.")
        },
        Rule(#"--rate .* must look like"#) { _, _ in
            Loc.tr("The rate limit must look like 60 or 60/min.")
        },
        Rule(#"token is revoked"#) { _, _ in Loc.tr("This token is already revoked.") },
    ]
}

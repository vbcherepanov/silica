import Foundation
import Testing

@testable import SilicaKit

/// Texts copied from the gateway and engine sources (internal/models, internal/api/errors.go, cmd/silica,
/// modalities/probe.py), with what the user must read instead.
private let known: [(raw: String, english: String)] = [
    (
        "model qwen failed to load 3 times in a row, not retrying for 1m0s: engine exited: exit status 1",
        "The model failed to load 3 times in a row. The server will not try again for \(Fmt.duration(60_000))."
    ),
    (
        "insufficient memory: qwen needs 20.0 GiB, but pinned models hold 12.0 GiB of the 24.0 GiB memory limit",
        "qwen needs \(Fmt.bytes(20 << 30)), but pinned models already hold \(Fmt.bytes(12 << 30)) of the \(Fmt.bytes(24 << 30)) memory limit. Unpin a model or raise the limit."
    ),
    (
        "insufficient memory: qwen needs 20.0 GiB, the Mac has 6.5 GiB available right now; other applications are using the rest and no loaded model can be unloaded to make room",
        "qwen needs \(Fmt.bytes(20 << 30)), but only \(Fmt.bytes(Int(6.5 * 1_073_741_824))) of memory is free right now. Other applications use the rest; close some of them or unload a model."
    ),
    ("insufficient memory", "There is not enough memory to load the model."),
    (
        "model does not fit the memory limit: qwen needs 2048 bytes, limit is 1024",
        "The model needs \(Fmt.bytes(2048)), more than the memory limit of \(Fmt.bytes(1024)). Raise the limit in the server settings or choose a smaller model."
    ),
    (
        "engine stopped: swap limit exceeded: system swap grew by 2048 bytes, limit 1024; model qwen was stopped",
        "The engine was stopped because the Mac started to swap: the swap grew by \(Fmt.bytes(2048)), the limit is \(Fmt.bytes(1024))."
    ),
    (
        #"model "bge" is a embedding model, but this endpoint needs a chat or vision model"#,
        "bge is a model of the kind “Embeddings”, but this request needs one of the kind: Chat or Vision."
    ),
    (
        "unknown model: \"nope\"", "The server has no model named “nope”."
    ),
    (
        "unknown model: no model of kind image is configured",
        "No model of the kind “Image generation” is set up on this server."
    ),
    (
        "needs optional dependencies: mlx_audio (extra 'speech'); install with `uv sync --extra speech` or everything with `uv sync --extra media`",
        "Optional components are missing: mlx_audio. Install the “speech” extra for the engine, then rescan."
    ),
    (
        "needs optional dependencies: llama-server (GGUF chat models); install llama.cpp",
        "GGUF models run in llama.cpp (llama-server), which the app does not include. Install it with Homebrew (brew install llama.cpp), then rescan."
    ),
    (
        "model is unavailable: g: needs optional dependencies: llama-server (GGUF chat models); install it with `brew install llama.cpp` or pass --llama-server PATH",
        "GGUF models run in llama.cpp (llama-server), which the app does not include. Install it with Homebrew (brew install llama.cpp), then rescan."
    ),
    (
        "needs optional dependencies: some_module (GGUF chat models); install it",
        "Optional components are missing: some_module (GGUF chat models). Install them for the engine, then rescan."
    ),
    (
        "no known weights in the model folder: the memory a model needs is derived from them",
        "The model folder holds no weight files the server knows, so it cannot tell how much memory the model needs."
    ),
    (
        "qwen has no config.json; MLX loads Hugging Face folders",
        "The model folder has no config.json. MLX loads Hugging Face folders."
    ),
    (
        "qwen is incomplete: shard files missing: model-2.safetensors, model-3.safetensors",
        "The model is incomplete: weight files are missing (model-2.safetensors, model-3.safetensors)."
    ),
    (
        "qwen has no .safetensors weights in its root (found gguf weights)",
        "The model folder has no .safetensors weights at its top level."
    ),
    (
        "qwen/config.json does not describe a vision model: KeyError('hidden_size')",
        "The model's config.json does not describe a model of the kind “Vision”. Check the kind of the model."
    ),
    (
        "flux is not a FLUX folder in the mflux layout; no other image model is wired in",
        "The engine cannot run this image model. It supports FLUX folders in the mflux layout."
    ),
    (
        "kokoro is not a Kokoro, Qwen3-TTS, Chatterbox or KugelAudio model; no other text-to-speech model has been validated",
        "The engine cannot run this text-to-speech model. It supports Kokoro, Qwen3-TTS, Chatterbox and KugelAudio."
    ),
    ("probe failed: context deadline exceeded", "The engine could not inspect this model."),
    ("the engine does not support this model", "The engine does not support this model."),
    (
        "engine python interpreter is not configured (--engine-python or SILICA_ENGINE_PYTHON)",
        "No Python interpreter is set for the engine. Choose one in the server settings."
    ),
    (
        #"the engine interpreter "python3" for this model is missing or not executable"#,
        "The Python interpreter “python3” for this model is missing or cannot be run. Check its path in the server settings."
    ),
    (
        #"start engine "python": fork/exec /x/python: no such file or directory"#,
        "The engine could not be started with the interpreter “python”. Check its path in the server settings."
    ),
    ("model failed to load: qwen: engine exited: exit status 2", "The engine stopped while loading the model."),
    ("model is unavailable: qwen: probe failed", "The engine could not inspect this model."),
    ("request queue is full: 512 requests waiting", "The request queue is full. Try again in a moment."),
    (
        "timed out waiting for the model to become available",
        "The request waited too long for the model to become available."
    ),
    ("engine crashed", "The engine process crashed. The next request starts it again."),
    (
        "a non-loopback server.host needs TLS: run `silica tls init` or set server.tls.cert_file and key_file",
        "The server is set to listen on the network but has no certificate. Set up the local CA on the Network screen or choose your own certificate files."
    ),
    (
        "model is unavailable: flux: needs optional dependencies: mflux (extra 'image'); install with `uv sync --extra image` or everything with `uv sync --extra media`",
        "Image generation needs the engine's “image” extra (FLUX and torch), which the Python built into the app does not include. Install the engine with that extra into a Python of your own, choose it in the server settings, then rescan."
    ),
    (
        #"voice "jf_alpha" is not available; use one of [af_alloy af_heart hf_alpha]"#,
        "Japanese and Chinese voices need a language pack that the Python built into the app does not include. Choose a voice of another language, or use your own Python with the engine's “audio” extra."
    ),
    (
        "language 'zh' is not served; supported: en, en-gb, es, fr, hi, it, pt, ja, zh",
        "Japanese and Chinese voices need a language pack that the Python built into the app does not include. Choose a voice of another language, or use your own Python with the engine's “audio” extra."
    ),
    (
        "MissingExtra: No module named 'cv2'; this model kind needs the optional dependencies: pip install 'silica-engine[vision]'",
        "The model needs the component “cv2”, which the Python built into the app does not include. Use your own Python with the full engine installed, chosen in the server settings."
    ),
    ("token not found", "No token with this id exists."),
    (
        "invalid configuration: server.port: 0 is not a valid port",
        "The server refused its settings as invalid. Check the server settings."
    ),
]

@Suite(.english) struct ServerReasonTests {
    @Test func everyPatternCompiles() {
        #expect(ServerReason.brokenPatterns == 0)
    }

    @Test(arguments: known) func knownTextsBecomeSentences(_ item: (raw: String, english: String)) {
        let reason = ServerReason.describe(item.raw)
        #expect(reason.isRecognised, "\(item.raw)")
        #expect(reason.summary == item.english, "\(item.raw)")
        #expect(reason.detail == item.raw, "the original words stay available")
    }

    @Test func otherMissingExtrasKeepTheGeneralSentence() {
        let reason = ServerReason.describe(
            "needs optional dependencies: mlx_audio (extra 'audio'); install with `uv sync --extra audio`")
        #expect(
            reason.summary
                == "Optional components are missing: mlx_audio. Install the “audio” extra for the engine, then rescan.")
    }

    @Test func onlyJapaneseAndChineseVoicesPointToTheLanguagePack() {
        let english = ServerReason.describe(#"voice "af_nova" is not available; use one of [af_heart]"#)
        #expect(!english.isRecognised)
        #expect(ServerReason.describe("language 'fr' is not served; supported: en").isRecognised == false)
    }

    @Test func imageAndLanguageReasonsAreTranslated() {
        Loc.$scopedLanguage.withValue("ru") {
            let image = ServerReason.describe(
                "needs optional dependencies: mflux (extra 'image'); install with `uv sync --extra image`")
            #expect(image.summary.hasPrefix("Для генерации изображений нужен дополнительный набор «image»"))
            let voice = ServerReason.describe(#"voice "zf_xiaobei" is not available; use one of [af_heart]"#)
            #expect(voice.summary.hasPrefix("Для японских и китайских голосов нужен языковой пакет"))
            let module = ServerReason.describe("No module named 'cv2'")
            #expect(module.summary.contains("«cv2»"))
        }
    }

    @Test func addressInUseNamesThePort() {
        let line = "listen on 127.0.0.1:8000: listen tcp 127.0.0.1:8000: bind: address already in use"
        #expect(
            ServerReason.describe(line, port: 8000).summary
                == "Port 8000 is already used by another program. Stop that program or choose another port.")
        #expect(
            ServerReason.describe(line).summary
                == "The port is already used by another program. Stop that program or choose another port.")
    }

    @Test func unknownTextGetsTheGenericSentenceAndKeepsItsWords() {
        let reason = ServerReason.describe("kv cache fragmentation at layer 12")
        #expect(!reason.isRecognised)
        #expect(reason.summary == "A problem was reported that the app cannot explain. Its own words are shown below.")
        #expect(reason.detail == "kv cache fragmentation at layer 12")
        #expect(reason.text == reason.summary + "\nkv cache fragmentation at layer 12")
    }

    @Test func emptyTextSaysNoReasonWasGiven() {
        let reason = ServerReason.describe("  \n")
        #expect(reason.summary == "No error text was reported." && reason.detail == nil && !reason.isRecognised)
    }

    @Test func textSplitsIntoSentenceAndDetail() {
        let (summary, detail) = LocalizedReason.split("one\ntwo\nthree")
        #expect(summary == "one" && detail == "two\nthree")
        #expect(LocalizedReason.split("only") == ("only", nil))
        #expect(LocalizedReason.split("one\n  \n").detail == nil)
    }

    @Test func goDurationsReadAsTime() {
        #expect(ServerReason.goDuration("10s") == Fmt.duration(10_000))
        #expect(ServerReason.goDuration("5m0s") == Fmt.duration(300_000))
        #expect(ServerReason.goDuration("1h2m3s") == Fmt.duration(3_723_000))
        #expect(ServerReason.goDuration("soon") == "soon")
    }

    @Test func modelErrorsCarryTheReason() throws {
        let model = try decode(
            Model.self,
            #"{"id":"m","path":"/m","aliases":[],"source":"discovered","state":"unavailable","pinned":false,"is_default":false,"error":"qwen has no config.json; MLX loads Hugging Face folders","unavailable_reason":"x","weights_bytes":1,"footprint_bytes":1,"kv_budget_bytes":1,"max_model_len":0,"max_num_seqs":1,"inflight":0,"waiting":0,"tokens_per_second":0,"capabilities":{}}"#
        )
        #expect(model.errorReason?.summary == "The model folder has no config.json. MLX loads Hugging Face folders.")
        #expect(model.errorReason?.detail == "qwen has no config.json; MLX loads Hugging Face folders")
        #expect(makeModel("a").errorReason == nil)
    }

    @Test func adminErrorsAreTranslatedWhereTheTextIsKnown() {
        let backoff = "model m failed to load 2 times in a row, not retrying for 10s: boom"
        let known = AdminError.server(status: 503, code: "model_load_backoff", message: backoff)
        #expect(known.errorDescription?.hasPrefix("The model failed to load 2 times in a row.") == true)
        #expect(known.errorDescription?.hasSuffix("\n" + backoff) == true)
        #expect(
            AdminError.insufficientMemory(message: "insufficient memory").errorDescription?.hasPrefix(
                "There is not enough memory") == true)
        #expect(AdminError.badRequest(message: "name must not be empty").errorDescription == "name must not be empty")
        #expect(
            AdminError.badRequest(message: "model is unavailable: m: engine exited").errorDescription?.hasPrefix(
                "The engine stopped while loading the model.") == true)
        let unknown = AdminError.server(status: 500, code: "x", message: "weird").errorDescription
        #expect(unknown?.hasSuffix("\nweird") == true && unknown?.hasPrefix("A problem was reported") == true)
        #expect(
            AdminError.commandFailed(message: "label already exists").errorDescription?.hasSuffix(
                "\nlabel already exists") == true)
    }

    @Test func chatErrorsKeepTheServersWordsAsDetail() {
        let queue = ChatError.http(status: 503, message: "request queue is full: 5 requests waiting")
        #expect(
            queue.errorDescription
                == "The request queue is full. Try again in a moment.\nrequest queue is full: 5 requests waiting")
        let odd = ChatError.http(status: 418, message: "short and stout")
        #expect(odd.errorDescription == "The server answered with an error (HTTP 418).\nshort and stout")
        #expect(ChatError.server("engine crashed").errorDescription?.hasPrefix("The engine process crashed") == true)
        #expect(
            ChatError.server("???").errorDescription == "The server reported an error.\n???")
    }
}

@Suite(.russian) struct ServerReasonRussianTests {
    @Test func everyKnownTextHasARussianSentence() {
        for item in known {
            let reason = ServerReason.describe(item.raw)
            #expect(
                reason.summary.contains(where: { ("а"..."я").contains($0) || ("А"..."Я").contains($0) }), "\(item.raw)")
            #expect(reason.detail == item.raw)
        }
    }

    @Test func sentenceIsGrammaticalWithNumbersAndTime() {
        let text = ServerReason.describe("model m failed to load 3 times in a row, not retrying for 10s: x").summary
        #expect(
            text
                == "Модель не загрузилась 3 раз подряд. Сервер не будет пробовать снова в течение \(Fmt.duration(10_000))."
        )
    }

    @Test func genericSentenceIsRussian() {
        let reason = ServerReason.describe("zzz")
        #expect(
            reason.summary
                == "Сообщено о проблеме, которую приложение не может объяснить. Её собственные слова показаны ниже.")
    }
}

@Suite(.english) struct SystemFailureTests {
    @Test func knownCodesBecomeSentences() {
        func summary(_ domain: String, _ code: Int) -> String {
            SystemFailure.describe(NSError(domain: domain, code: code)).summary
        }
        #expect(summary(NSCocoaErrorDomain, NSFileWriteOutOfSpaceError) == "The disk is full.")
        #expect(summary(NSPOSIXErrorDomain, Int(ENOSPC)) == "The disk is full.")
        #expect(
            summary(NSCocoaErrorDomain, NSFileWriteNoPermissionError)
                == "The app has no permission for this file or folder.")
        #expect(summary(NSCocoaErrorDomain, NSFileNoSuchFileError) == "The file or folder does not exist.")
        #expect(summary(NSCocoaErrorDomain, NSFileWriteVolumeReadOnlyError) == "The disk is read-only.")
        #expect(summary("AVFoundationErrorDomain", -11814) == "The audio device is not connected.")
        #expect(summary("AVFoundationErrorDomain", -11815) == "Another application is using the audio device.")
        #expect(summary("AVFoundationErrorDomain", -11819) == "The audio system was reset. Try again.")
        #expect(summary(NSOSStatusErrorDomain, 1_954_115_647) == "The audio is not in a format the Mac can play.")
        #expect(
            summary(NSURLErrorDomain, NSURLErrorNotConnectedToInternet) == "The Mac is not connected to the network.")
        #expect(summary(NSURLErrorDomain, NSURLErrorCannotConnectToHost).hasPrefix("Nothing answers"))
    }

    @Test func theSystemsOwnTextStaysAsTheDetail() {
        let error = NSError(
            domain: NSCocoaErrorDomain, code: NSFileWriteOutOfSpaceError,
            userInfo: [NSLocalizedDescriptionKey: "No space left on device"])
        let reason = SystemFailure.describe(error)
        #expect(reason.detail == "No space left on device" && reason.isRecognised)
        #expect(reason.text == "The disk is full.\nNo space left on device")
    }

    @Test func unknownErrorsGetTheGenericSentenceAndTheirOwnWords() {
        let error = NSError(domain: "Weird", code: 7, userInfo: [NSLocalizedDescriptionKey: "Flux capacitor failed"])
        let reason = SystemFailure.describe(error)
        #expect(!reason.isRecognised && reason.detail == "Flux capacitor failed")
        #expect(reason.summary == "The system reported an error. Its own words are shown below.")
    }

    @Test func appsOwnAudioErrorsAreNotWrapped() {
        let reason = SystemFailure.describe(AudioError.noInput)
        #expect(reason.summary == "Nothing was recorded." && reason.detail == nil)
    }

    @Test func russianSentences() {
        Loc.$scopedLanguage.withValue("ru") {
            let reason = SystemFailure.describe(NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC)))
            #expect(reason.summary == "Диск заполнен.")
        }
    }
}

@Suite(.english) struct LoadFailureCauseTests {
    @Test(arguments: [
        "engine fatal: MissingExtra: No module named 'cv2'",
        "engine exited during load: exit status 1: ModuleNotFoundError: No module named 'cv2'",
        "engine exited during load: exit status 1: event: error | ModuleNotFoundError: No module named 'cv2.dnn'",
    ])
    func missingModulesAreExplained(raw: String) {
        let reason = ServerReason.describe(raw)
        #expect(reason.isRecognised && reason.summary.contains("“cv2”"))
        #expect(reason.detail == raw)
    }
}

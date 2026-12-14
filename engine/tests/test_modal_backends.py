"""ASR, TTS and image backends and the handlers' new options, against fake models."""

# ruff: noqa: PT018 - compound asserts keep the table-like checks on one line

from __future__ import annotations

import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from silica_engine.modalities import asr_backends, tts_backends
from silica_engine.modalities.asr import AsrRequest
from silica_engine.modalities.base import Counters, JobCancelled, JobContext
from silica_engine.modalities.errors import (
    AudioTooLong,
    InvalidMedia,
    InvalidRequest,
    TooManyItems,
    UnsupportedFeature,
)
from silica_engine.modalities.frames import (
    GenerateImage,
    ImageProgress,
    Images,
    Speak,
)
from silica_engine.modalities.image import ImageFeatures, ImageHandler
from silica_engine.modalities.image_backends import flux_features, flux_variant
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.runtime import ModalityRuntime
from silica_engine.modalities.tts import REFERENCE_REQUIRED, Reference, TtsHandler, VoiceCloning
from silica_engine.modalities.tts_backends import (
    ChatterboxBackend,
    KokoroBackend,
    Qwen3TtsBackend,
    segments,
)

RATE = 16000
TTS_RATE = 24000
WAV_HEAD = b"RIFF\x24\x00\x00\x00WAVEfmt "


@pytest.fixture
def media(tmp_path: Path) -> MediaDir:
    root = tmp_path / "media"
    root.mkdir(mode=0o700)
    return MediaDir(root)


class Sink:
    def __init__(self) -> None:
        self.frames: list[Any] = []

    def context(self) -> JobContext:
        return JobContext(id="j", emit=self.frames.append, counters=Counters(), queue_ms=1.0)


def request(**changes: Any) -> AsrRequest:
    fields: dict[str, Any] = {
        "language": None,
        "task": "transcribe",
        "prompt": None,
        "timestamps": True,
        "word_timestamps": True,
    }
    fields.update(changes)
    return AsrRequest(**fields)


def never() -> None:
    return None


# --- words ---------------------------------------------------------------------------------------


def token(text: str, start: float, end: float) -> Any:
    return SimpleNamespace(text=text, start=start, end=end)


def test_words_from_tokens_merges_subwords_and_drops_language_tags() -> None:
    tokens = [
        token(" Bel", 0.0, 0.2),
        token("grade", 0.2, 0.5),
        token(" is", 0.6, 0.7),
        token("▁big", 0.8, 1.0),
        token(" <sl-SI>", 1.1, 1.2),
    ]
    words = asr_backends.words_from_tokens(tokens)
    assert [(w.text, w.start, w.end) for w in words] == [
        ("Belgrade", 0.0, 0.5),
        ("is", 0.6, 0.7),
        ("big", 0.8, 1.0),
    ]


def test_segments_from_words_split_on_sentence_ends() -> None:
    words = [
        asr_backends.Word(0.0, 0.5, "Hi."),
        asr_backends.Word(0.6, 0.9, "Bye"),
        asr_backends.Word(1.0, 1.4, "now!"),
    ]
    segments = asr_backends.segments_from_words(words)
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0.0, 0.5, "Hi."),
        (0.6, 1.4, "Bye now!"),
    ]
    assert [w.text for w in segments[1].words or []] == ["Bye", "now!"]


# --- transducers ---------------------------------------------------------------------------------


class FakeAligned:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.preprocessor_config = SimpleNamespace(sample_rate=RATE)

    def generate(self, audio: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        callback = kwargs.get("chunk_callback")
        if callback:
            callback(1, 2)
        return self._result()

    @staticmethod
    def _result() -> Any:
        sentence = SimpleNamespace(
            start=0.0,
            end=1.0,
            text=" Hello there. ",
            tokens=[token(" Hel", 0.0, 0.2), token("lo", 0.2, 0.4), token(" there.", 0.5, 1.0)],
        )
        return SimpleNamespace(text=" Hello there. ", sentences=[sentence])

    def stream_generate(self, audio: Any, **kwargs: Any) -> Iterator[Any]:
        self.calls.append(kwargs)
        for _ in range(3):
            yield self._result()


def test_parakeet_backend_words_and_cancellation() -> None:
    model = FakeAligned()
    backend = asr_backends.ParakeetBackend(model, ("en", "de"))
    assert backend.features.word_timestamps and backend.features.language_detection
    audio = np.zeros(RATE, dtype=np.float32)
    result = backend.transcribe(audio, request(), never)
    assert result.text == " Hello there. "
    assert model.calls[0]["chunk_duration"] == asr_backends.CHUNK_SECONDS
    assert model.calls[0]["overlap_duration"] == asr_backends.CHUNK_OVERLAP_SECONDS
    assert [w.text for w in result.segments[0].words or []] == ["Hello", "there."]
    plain = backend.transcribe(audio, request(word_timestamps=False), never)
    assert plain.segments[0].words is None
    none = backend.transcribe(audio, request(timestamps=False, word_timestamps=False), never)
    assert none.segments == []

    def stop() -> None:
        raise JobCancelled

    with pytest.raises(JobCancelled):
        backend.transcribe(audio, request(), stop)


def test_parakeet_reports_the_declared_language_not_a_silently_dropped_one() -> None:
    audio = np.zeros(RATE, dtype=np.float32)
    multi = asr_backends.ParakeetBackend(FakeAligned(), ("en", "de"))
    assert multi.transcribe(audio, request(language="de"), never).language == "de"
    assert multi.transcribe(audio, request(language=None), never).language is None
    single = asr_backends.ParakeetBackend(FakeAligned(), ("en",))
    assert single.transcribe(audio, request(language=None), never).language == "en"


def test_nemotron_backend_maps_language_codes_and_polls_every_chunk() -> None:
    config = {
        "prompt": {"prompt_dictionary": {"en-US": 0, "en": 0, "th-TH": 1, "sr": 2, "enGB": 3}}
    }
    keys = asr_backends.nemotron_prompt_keys(config)
    assert keys == {"en": "en", "th": "th-TH", "sr": "sr"}
    model = FakeAligned()
    backend = asr_backends.NemotronBackend(model, keys, "auto")
    assert backend.features.languages == ("en", "sr", "th")
    polls: list[int] = []
    audio = np.zeros(RATE, dtype=np.float32)
    backend.transcribe(audio, request(language="th"), lambda: polls.append(1))
    assert model.calls[-1]["language"] == "th-TH"
    assert len(polls) == 3
    backend.transcribe(audio, request(language=None), never)
    assert model.calls[-1]["language"] is None


# --- whisper -------------------------------------------------------------------------------------


class FakeMlxWhisper:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def decode(self, *args: Any) -> str:
        return "decoded"

    def generate(self, audio: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        self.decode()
        words = [
            {"start": 0.0, "end": 0.4, "word": " Hello"},
            {"start": 0.5, "end": 0.9, "word": " "},
        ]
        segment = {"start": 0.0, "end": 1.0, "text": " Hello ", "words": words}
        return SimpleNamespace(text=" Hello", segments=[segment], language="sr")


def test_mlx_whisper_backend_passes_options_and_checks_for_cancellation() -> None:
    model = FakeMlxWhisper()
    backend = asr_backends.MlxWhisperBackend(model)
    audio = np.zeros(RATE, dtype=np.float32)
    polls: list[int] = []
    result = backend.transcribe(
        audio,
        request(language="sr", task="translate", prompt="Beograd"),
        lambda: polls.append(1),
    )
    call = model.calls[0]
    assert (call["language"], call["task"], call["initial_prompt"]) == (
        "sr",
        "translate",
        "Beograd",
    )
    assert call["word_timestamps"] is True
    assert call["condition_on_previous_text"] is False
    assert call["compression_ratio_threshold"] == asr_backends.MLX_COMPRESSION_RATIO_LIMIT
    assert polls == [1]
    assert result.language == "sr"
    assert [w.text for w in result.segments[0].words or []] == ["Hello"]
    assert "decode" not in vars(model)

    def stop() -> None:
        raise JobCancelled

    with pytest.raises(JobCancelled):
        backend.transcribe(audio, request(), stop)
    assert "decode" not in vars(model)


class FakeCppModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.abort_seen: bool | None = None

    def transcribe(self, audio: Any, abort_callback: Any = None, **options: Any) -> list[Any]:
        self.calls.append(options)
        if abort_callback is not None:
            self.abort_seen = abort_callback()
        words = ["Hello", "world."]
        return [
            SimpleNamespace(t0=i * 50, t1=i * 50 + 40, text=f" {w}") for i, w in enumerate(words)
        ]


def test_whisper_cpp_backend_groups_words_into_segments() -> None:
    model = FakeCppModel()
    backend = asr_backends.WhisperCppBackend(model, lambda handle: "en")
    audio = np.zeros(RATE, dtype=np.float32)
    result = backend.transcribe(audio, request(), never)
    options = model.calls[0]
    assert options["max_len"] == 1 and options["token_timestamps"] is True
    assert options["language"] == "auto" and options["translate"] is False
    assert result.language == "en"
    assert result.text == "Hello world."
    assert [(s.start, s.end, s.text) for s in result.segments] == [(0.0, 0.9, "Hello world.")]
    assert [w.text for w in result.segments[0].words or []] == ["Hello", "world."]
    segment_mode = backend.transcribe(
        audio, request(word_timestamps=False, task="translate"), never
    )
    assert model.calls[1]["max_len"] == 0 and model.calls[1]["translate"] is True
    assert [s.text for s in segment_mode.segments] == ["Hello", "world."]


def test_whisper_cpp_abort_callback_raises_after_the_native_call_returns() -> None:
    model = FakeCppModel()
    backend = asr_backends.WhisperCppBackend(model, lambda handle: "en")

    def stop() -> None:
        raise JobCancelled

    with pytest.raises(JobCancelled):
        backend.transcribe(np.zeros(RATE, dtype=np.float32), request(), stop)
    assert model.abort_seen is True


class FakeCt2:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Iterator[Any], Any]:
        self.calls.append(kwargs)
        word = SimpleNamespace(start=0.0, end=0.5, word=" Zdravo")
        segment = SimpleNamespace(start=0.0, end=0.6, text=" Zdravo", words=[word])
        return iter([segment, segment]), SimpleNamespace(language="sr")


def test_faster_whisper_backend_polls_per_segment() -> None:
    model = FakeCt2()
    backend = asr_backends.FasterWhisperBackend(model)
    assert (backend.features.name, backend.features.device) == ("ctranslate2", "cpu")
    polls: list[int] = []
    result = backend.transcribe(
        np.zeros(RATE, dtype=np.float32), request(prompt="x"), lambda: polls.append(1)
    )
    assert polls == [1, 1]
    assert result.language == "sr" and result.text == "Zdravo Zdravo"
    assert model.calls[0]["initial_prompt"] == "x"
    assert [w.text for w in result.segments[0].words or []] == ["Zdravo"]


# --- tts: cloning and instructions ---------------------------------------------------------------


class CloneBackend:
    sample_rate = TTS_RATE
    voices: tuple[str, ...] = ("v",)
    default_voice = "v"
    languages = ("en",)
    speed_range = (1.0, 1.0)
    voices_by_language: dict[str, list[str]] = {}  # noqa: RUF012
    instructions = True

    def __init__(self, cloning: VoiceCloning | None) -> None:
        self.voice_cloning = cloning
        self.calls: list[tuple[str, str | None, Reference | None]] = []

    def resolve_language(self, language: str | None, voice: str) -> str:
        return language or "en"

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        language: str,
        *,
        instruct: str | None = None,
        reference: Reference | None = None,
    ) -> Iterator[Any]:
        self.calls.append((voice, instruct, reference))
        yield np.zeros(TTS_RATE // 2, dtype=np.float32)


def sample(media: MediaDir, name: str = "ref.wav") -> str:
    path = media.root / name
    path.write_bytes(WAV_HEAD + b"\x00" * 64)
    return str(path)


def cloning_handler(
    media: MediaDir,
    cloning: VoiceCloning | None,
    seconds: float = 3.0,
    **options: Any,
) -> tuple[TtsHandler, CloneBackend]:
    backend = CloneBackend(cloning)
    handler = TtsHandler(
        backend=backend,
        media=media,
        options=ModalityOptions(**options),
        model_bytes=1,
        read_audio=lambda path, rate, limit: np.zeros(int(seconds * rate), dtype=np.float32),
    )
    return handler, backend


def speak(handler: TtsHandler, **fields: Any) -> None:
    sink = Sink()
    handler.execute(handler.prepare(Speak(id="s", **fields)), sink.context())


def test_cloning_capabilities_list_the_limits(media: MediaDir) -> None:
    handler, _ = cloning_handler(
        media, VoiceCloning("optional", reference_required=False), max_reference_seconds=20
    )
    caps = handler.describe().capabilities["tts"]
    clone = caps["voice_cloning"]
    assert clone["max_seconds"] == 20 and clone["min_seconds"] == 1.0
    assert clone["reference_text"] == "optional" and clone["reference_required"] is False
    assert "wav" in clone["formats"] and clone["max_bytes"] > 0
    assert caps["instructions"] is True


def test_reference_reaches_the_backend_with_a_content_key(media: MediaDir) -> None:
    handler, backend = cloning_handler(media, VoiceCloning("optional"))
    speak(handler, text="Hello", reference_audio=sample(media), reference_text=" my words ")
    voice, _, reference = backend.calls[0]
    assert voice == "" and reference is not None
    assert reference.text == "my words" and len(reference.key) == 64
    assert reference.samples.size == TTS_RATE * 3
    speak(handler, text="Hello", reference_audio=sample(media))
    assert backend.calls[1][2] is not None and backend.calls[1][2].key == reference.key


@pytest.mark.parametrize(
    ("cloning", "fields", "error", "message"),
    [
        (None, {"reference_audio": "x"}, UnsupportedFeature, "clone"),
        (
            VoiceCloning("optional"),
            {"reference_audio": "x", "voice": "v"},
            InvalidRequest,
            "not both",
        ),
        (VoiceCloning("required"), {"reference_audio": "x"}, InvalidRequest, "reference_text"),
        (VoiceCloning("optional", reference_required=True), {}, InvalidRequest, "every request"),
        (
            VoiceCloning("optional"),
            {"reference_text": "words"},
            InvalidRequest,
            "needs reference_audio",
        ),
        (VoiceCloning("optional"), {"reference_audio": "/etc/hosts"}, InvalidRequest, "outside"),
    ],
)
def test_reference_validation(
    media: MediaDir, cloning: VoiceCloning | None, fields: dict[str, Any], error: type, message: str
) -> None:
    handler, _ = cloning_handler(media, cloning)
    with pytest.raises(error, match=message):
        handler.prepare(Speak(id="s", text="Hello", **fields))


def test_reference_duration_limits(media: MediaDir) -> None:
    long_handler, _ = cloning_handler(
        media, VoiceCloning("optional"), seconds=31, max_reference_seconds=30
    )
    with pytest.raises(AudioTooLong, match="30 seconds"):
        speak(long_handler, text="Hello", reference_audio=sample(media))
    short_handler, _ = cloning_handler(media, VoiceCloning("optional"), seconds=0.5)
    with pytest.raises(InvalidMedia, match="shorter"):
        speak(short_handler, text="Hello", reference_audio=sample(media))


def test_instruct_needs_the_capability_and_a_sane_length(media: MediaDir) -> None:
    handler, backend = cloning_handler(media, None)
    speak(handler, text="Hello", instruct=" calm ")
    assert backend.calls[0][1] == "calm"
    with pytest.raises(InvalidRequest, match="500"):
        handler.prepare(Speak(id="s", text="Hello", instruct="x" * 501))
    backend.instructions = False
    with pytest.raises(UnsupportedFeature, match="instructions"):
        handler.prepare(Speak(id="s", text="Hello", instruct="calm"))


# --- tts backends --------------------------------------------------------------------------------


class FakeChatterbox:
    sample_rate = TTS_RATE

    def __init__(self) -> None:
        self.prepared = 0
        self.generated: list[dict[str, Any]] = []

    def prepare_conditionals(self, audio: Any, rate: int) -> str:
        self.prepared += 1
        return f"conds-{self.prepared}"

    def generate(self, **kwargs: Any) -> Iterator[Any]:
        self.generated.append(kwargs)
        yield SimpleNamespace(audio=np.zeros((1, 10), dtype=np.float32))


def reference(key: str = "k") -> Reference:
    return Reference(np.zeros(TTS_RATE, dtype=np.float32), None, key)


def test_chatterbox_caches_the_conditioning_per_sample_and_splits_text() -> None:
    model = FakeChatterbox()
    backend = ChatterboxBackend(model)
    assert backend.voice_cloning == VoiceCloning("ignored", reference_required=True)
    assert backend.resolve_language(None, "") == "en"
    assert backend.resolve_language("DE-de", "") == "de"
    text = " ".join(["One sentence here."] * 40)
    pieces = list(backend.synthesize(text, "", 1.0, "en", reference=reference("a")))
    assert len(pieces) == len(model.generated) > 1
    assert model.prepared == 1
    assert {g["conds"] for g in model.generated} == {"conds-1"}
    list(backend.synthesize("Hi.", "", 1.0, "en", reference=reference("a")))
    assert model.prepared == 1
    list(backend.synthesize("Hi.", "", 1.0, "en", reference=reference("b")))
    assert model.prepared == 2
    with pytest.raises(InvalidRequest, match="reference_audio"):
        list(backend.synthesize("Hi.", "", 1.0, "en"))


def test_chatterbox_cache_keeps_the_last_eight_samples() -> None:
    model = FakeChatterbox()
    backend = ChatterboxBackend(model)
    for index in range(10):
        list(backend.synthesize("Hi.", "", 1.0, "en", reference=reference(str(index))))
    list(backend.synthesize("Hi.", "", 1.0, "en", reference=reference("9")))
    assert model.prepared == 10
    list(backend.synthesize("Hi.", "", 1.0, "en", reference=reference("0")))
    assert model.prepared == 11


def test_qwen3_base_variant_clones_and_has_no_preset_voices() -> None:
    model = SimpleNamespace(sample_rate=TTS_RATE, calls=[])

    def generate(**kwargs: Any) -> Iterator[Any]:
        model.calls.append(kwargs)
        yield SimpleNamespace(audio=np.zeros(10, dtype=np.float32))

    model.generate = generate
    backend = Qwen3TtsBackend(model, "base")
    assert backend.voices == () and backend.instructions is False
    assert backend.voice_cloning == VoiceCloning(REFERENCE_REQUIRED, reference_required=True)
    ref = Reference(np.zeros(TTS_RATE, dtype=np.float32), "words", "k")
    list(backend.synthesize("Hello", "", 1.0, "english", reference=ref))
    call = model.calls[0]
    assert call["ref_text"] == "words" and "voice" not in call
    with pytest.raises(ValueError, match="variant"):
        Qwen3TtsBackend(model, "voice_design")


def test_segments_split_by_sentence_and_keep_the_first_short() -> None:
    assert segments("A. B! C?") == ["A.", "B!", "C?"]
    assert segments("") == []
    text = "This sentence is spoken in a cloned voice, and it is long enough to measure speed."
    assert segments(text) == [
        "This sentence is spoken in a cloned voice,",
        "and it is long enough to measure speed.",
    ]
    assert segments("Short one, tiny.") == ["Short one, tiny."]
    assert segments("No clause mark in this fairly long sentence at all, ever") == [
        "No clause mark in this fairly long sentence at all,",
        "ever",
    ]


def test_segments_cut_a_long_sentence_at_clauses_then_at_spaces() -> None:
    sentence = "alpha beta, gamma delta, epsilon zeta eta theta"
    out = segments(sentence, limit=25, first=100)
    assert all(len(piece) <= 25 for piece in out)
    assert out[0] == "alpha beta, gamma delta,"
    assert " ".join(out) == sentence
    assert segments("x" * 25, limit=10, first=100) == ["x" * 10, "x" * 10, "x" * 5]


def test_every_backend_delivers_one_piece_per_segment_in_order() -> None:
    model = FakeChatterbox()
    backend = ChatterboxBackend(model)
    ref = Reference(np.zeros(TTS_RATE, dtype=np.float32), None, "k")
    list(backend.synthesize("First. Second. Third.", "", 1.0, "en", reference=ref))
    assert [g["text"] for g in model.generated] == ["First.", "Second.", "Third."]


def test_kokoro_hides_voices_whose_text_processor_is_missing(tmp_path: Path) -> None:
    voices = tmp_path / "voices"
    voices.mkdir()
    for name in ("af_heart", "jf_alpha", "zf_xiaobei"):
        (voices / f"{name}.safetensors").write_bytes(b"x")
    from silica_engine.modalities.tts_backends import kokoro_voices  # noqa: PLC0415

    assert kokoro_voices(voices, lambda letter: letter == "a") == ("af_heart",)
    assert kokoro_voices(voices, lambda letter: True) == ("af_heart", "jf_alpha", "zf_xiaobei")
    assert KokoroBackend.voice_cloning is None


# --- image ---------------------------------------------------------------------------------------


class FakeImage:
    width = 64
    height = 32

    def save(self, handle: Any, format: str) -> None:
        handle.write(b"\x89PNG-" + format.encode())


class FakeDiffusion:
    features = ImageFeatures("mlx", "gpu", 16, 4, 12, False, False, 0.0)

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def warm_up(self) -> None:
        pass

    def generate(self, **kwargs: Any) -> FakeImage:
        self.calls.append(kwargs)
        for step in range(1, kwargs["steps"] + 1):
            kwargs["on_step"](step, kwargs["steps"])
        return FakeImage()


def image_handler(media: MediaDir, **options: Any) -> tuple[ImageHandler, FakeDiffusion]:
    backend = FakeDiffusion()
    handler = ImageHandler(
        backend=backend, media=media, options=ModalityOptions(**options), model_bytes=1
    )
    return handler, backend


def test_image_request_writes_png_files_and_reports_progress(media: MediaDir) -> None:
    handler, backend = image_handler(media, min_image_side=16)
    sink = Sink()
    ctx = sink.context()
    op = GenerateImage(id="g", prompt=" a fox ", width=64, height=32, steps=2, seed=7, n=2)
    handler.execute(handler.prepare(op), ctx)
    progress = [f for f in sink.frames if isinstance(f, ImageProgress)]
    assert [(p.image, p.step, p.steps) for p in progress] == [
        (0, 1, 2),
        (0, 2, 2),
        (1, 1, 2),
        (1, 2, 2),
    ]
    (done,) = [f for f in sink.frames if isinstance(f, Images)]
    assert [i.seed for i in done.images] == [7, 8]
    assert [c["seed"] for c in backend.calls] == [7, 8] and backend.calls[0]["prompt"] == "a fox"
    for image in done.images:
        path = Path(image.path)
        assert path.parent == media.root and path.suffix == ".png"
        assert path.stat().st_mode & 0o777 == 0o600
        assert image.bytes == path.stat().st_size and (image.width, image.height) == (64, 32)
    assert (ctx.counters.items, ctx.counters.images, ctx.counters.steps) == (2, 2, 4)
    assert ctx.outputs == []


def test_a_cancel_on_a_later_image_leaves_no_png_behind(media: MediaDir) -> None:
    handler, backend = image_handler(media, min_image_side=16)
    sink = Sink()
    ctx = sink.context()
    generate = backend.generate

    def cancelling(**kwargs: Any) -> FakeImage:
        if kwargs["seed"] == 9:
            ctx.cancel.set()
        return generate(**kwargs)

    backend.generate = cancelling  # type: ignore[method-assign]
    op = GenerateImage(id="g", prompt="a fox", width=64, height=32, steps=2, seed=7, n=4)
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(op), ctx)
    assert not any(isinstance(f, Images) for f in sink.frames)
    produced = list(media.root.iterdir())
    assert len(produced) == 2 and sorted(ctx.outputs) == sorted(produced)
    ModalityRuntime._discard(ctx)
    assert list(media.root.iterdir()) == []


def test_image_capabilities_and_defaults(media: MediaDir) -> None:
    handler, backend = image_handler(media)
    caps = handler.describe().capabilities
    image = caps["image"]
    assert caps["operations"] == ["generate_image"] and caps["backend"] == "mlx"
    assert (image["side_multiple"], image["default_steps"], image["max_steps"]) == (16, 4, 12)
    assert image["guidance"] is False and image["formats"] == ["png"]
    prepared = handler.prepare(GenerateImage(id="g", prompt="x")).data
    assert (prepared.width, prepared.height, prepared.steps, prepared.n) == (512, 512, 4, 1)
    assert 0 <= prepared.seed < 2**31
    assert backend.calls == []


@pytest.mark.parametrize(
    ("fields", "error", "message"),
    [
        ({"prompt": "  "}, InvalidRequest, "empty"),
        ({"prompt": "x", "width": 100}, InvalidRequest, "multiple of 16"),
        ({"prompt": "x", "height": 128}, InvalidRequest, "256"),
        ({"prompt": "x", "width": 2048, "height": 1024}, InvalidRequest, "pixels"),
        ({"prompt": "x", "steps": 13}, InvalidRequest, "1..12"),
        ({"prompt": "x", "n": 5}, TooManyItems, "1..4"),
        ({"prompt": "x", "n": 0}, TooManyItems, "1..4"),
        ({"prompt": "x", "format": "jpeg"}, InvalidRequest, "png"),
        ({"prompt": "x", "negative_prompt": "blur"}, UnsupportedFeature, "negative"),
        ({"prompt": "x", "guidance": 3.0}, UnsupportedFeature, "guidance"),
    ],
)
def test_image_validation(
    media: MediaDir, fields: dict[str, Any], error: type, message: str
) -> None:
    handler, _ = image_handler(media)
    with pytest.raises(error, match=message):
        handler.prepare(GenerateImage(id="g", **fields))


def test_image_cancel_between_steps_keeps_finished_images(media: MediaDir) -> None:
    handler, backend = image_handler(media, min_image_side=16)
    sink = Sink()
    ctx = sink.context()
    original = sink.frames.append

    def emit(frame: Any) -> None:
        original(frame)
        if isinstance(frame, ImageProgress) and frame.image == 1:
            ctx.cancel.set()

    ctx.emit = emit
    op = GenerateImage(id="g", prompt="x", width=64, height=32, steps=2, n=3)
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(op), ctx)
    assert len(backend.calls) == 2
    assert len(list(media.root.iterdir())) == 1
    assert not any(isinstance(f, Images) for f in sink.frames)


def test_flux_variant_and_features(tmp_path: Path) -> None:
    schnell = tmp_path / "flux1-schnell-q4"
    schnell.mkdir()
    assert flux_variant(schnell) == "schnell"
    dev = tmp_path / "flux1-dev-q4"
    dev.mkdir()
    assert flux_variant(dev) == "dev"
    assert (
        flux_features("schnell").default_steps == 4 and flux_features("schnell").guidance is False
    )
    assert flux_features("dev").guidance is True and flux_features("dev").default_guidance > 0


def test_wav_reader_available() -> None:
    assert wave  # the module is part of the standard library used by the other audio tests


def _fake_kokoro_pipeline(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    built: list[tuple[Any, ...]] = []

    class FakeEn:
        @staticmethod
        def G2P(*args: Any, **kwargs: Any) -> str:  # noqa: N802 - mirrors the library
            built.append((args, kwargs))
            return f"g2p-{len(built)}"

    class FakeEspeak:
        @staticmethod
        def EspeakFallback(**kwargs: Any) -> str:  # noqa: N802
            return "fallback"

    module = SimpleNamespace(
        _get_misaki_en=lambda: FakeEn, _get_misaki_espeak=lambda: FakeEspeak, built=built
    )
    for name in ("mlx_audio.tts.models.kokoro", "mlx_audio.tts.models.kokoro.pipeline"):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["mlx_audio.tts.models.kokoro"], "pipeline", module, False)
    monkeypatch.setattr(tts_backends, "_G2P_BUILT", {})
    return module


def test_kokoro_adopts_the_prebuilt_g2p_instead_of_building_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_kokoro_pipeline(monkeypatch)
    tts_backends.prebuild_g2p("a")
    tts_backends.prebuild_g2p("a")  # a second call builds nothing
    assert len(fake.built) == 1
    seen: list[Any] = []
    with tts_backends._adopting_prebuilt_g2p("a"):
        seen.append(fake._get_misaki_en().G2P(trf=False))
    assert seen == ["g2p-1"]
    assert len(fake.built) == 1
    assert fake._get_misaki_en().G2P().startswith("g2p-")
    assert len(fake.built) == 2


def test_prebuild_ignores_languages_that_do_not_use_the_english_g2p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_kokoro_pipeline(monkeypatch)
    tts_backends.prebuild_g2p("j")
    assert fake.built == []

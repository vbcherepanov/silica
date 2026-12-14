"""ASR and TTS handlers against fake models: every frame path and every error path."""

from __future__ import annotations

import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from silica_engine.modalities.asr import (
    AsrFeatures,
    AsrHandler,
    AsrRequest,
    Transcription,
)
from silica_engine.modalities.base import Counters, JobCancelled, JobContext
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    InputTooLong,
    InvalidMedia,
    InvalidRequest,
    UnknownVoice,
    UnsupportedFeature,
    UnsupportedLanguage,
    UnsupportedMedia,
)
from silica_engine.modalities.frames import (
    AudioChunk,
    AudioEnd,
    AudioStart,
    Segment,
    Speak,
    Transcribe,
    Transcript,
    Word,
)
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.tts import Reference, TtsHandler, VoiceCloning
from silica_engine.modalities.tts_backends import KokoroBackend, Qwen3TtsBackend

WAV_HEAD = b"RIFF\x24\x00\x00\x00WAVEfmt "
RATE = 16000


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


def _audio(media: MediaDir, name: str = "a.wav", head: bytes = WAV_HEAD) -> str:
    path = media.root / name
    path.write_bytes(head + b"\x00" * 64)
    return str(path)


def make_features(**changes: Any) -> AsrFeatures:
    fields: dict[str, Any] = {
        "name": "mlx",
        "device": "gpu",
        "sample_rate": RATE,
        "languages": ("en", "de"),
        "language_detection": True,
        "timestamps": True,
        "word_timestamps": True,
        "tasks": ("transcribe", "translate"),
        "prompt": True,
    }
    fields.update(changes)
    return AsrFeatures(**fields)


class FakeAsr:
    def __init__(self, features: AsrFeatures | None = None) -> None:
        self.features = features or make_features()
        self.calls: list[tuple[int, AsrRequest]] = []

    def warm_up(self) -> None:
        pass

    def transcribe(
        self, audio: Any, request: AsrRequest, checkpoint: Callable[[], None]
    ) -> Transcription:
        self.calls.append((int(audio.shape[0]), request))
        checkpoint()
        words = [Word(0.0, 0.6, "Hello"), Word(0.7, 1.5, "world.")]
        segments = [
            Segment(0.0, 1.5, "Hello world.", words if request.word_timestamps else None),
            Segment(1.5, 2.0, "Bye."),
        ]
        return Transcription(" Hello world. Bye. ", "en", segments)


def _asr(
    media: MediaDir, asr: FakeAsr | None = None, samples: int = RATE * 2, **options: Any
) -> tuple[AsrHandler, FakeAsr]:
    backend = asr or FakeAsr()
    handler = AsrHandler(
        backend=backend,
        media=media,
        options=ModalityOptions(**options),
        model_bytes=1,
        read_audio=lambda path, rate, limit: np.zeros(samples, dtype=np.float32),
        formats=("wav", "mp3"),
    )
    return handler, backend


def _run(handler: AsrHandler, **fields: Any) -> tuple[Transcript, JobContext]:
    sink = Sink()
    ctx = sink.context()
    handler.execute(handler.prepare(Transcribe(id="a", **fields)), ctx)
    (frame,) = sink.frames
    assert isinstance(frame, Transcript)
    return frame, ctx


def test_transcript_with_and_without_segments(media: MediaDir) -> None:
    handler, asr = _asr(media)
    path = _audio(media)
    for timestamps in (False, True):
        frame, ctx = _run(handler, path=path, timestamps=timestamps)
        assert frame.text == "Hello world. Bye."
        assert frame.duration_s == 2.0
        assert frame.language == "en"
        assert [(s.start, s.end, s.text) for s in frame.segments] == (
            [(0.0, 1.5, "Hello world."), (1.5, 2.0, "Bye.")] if timestamps else []
        )
        assert all(s.words is None for s in frame.segments)
        assert (frame.timing.queue_ms, ctx.counters.audio_in_s) == (1.0, 2.0)
    assert asr.calls[0][0] == RATE * 2


def test_word_timestamps_imply_segments_and_fill_words(media: MediaDir) -> None:
    handler, asr = _asr(media)
    frame, _ = _run(handler, path=_audio(media), word_timestamps=True)
    assert [w.text for w in frame.segments[0].words or []] == ["Hello", "world."]
    assert asr.calls[0][1].timestamps is True


def test_task_prompt_and_language_reach_the_backend(media: MediaDir) -> None:
    handler, asr = _asr(media)
    _run(handler, path=_audio(media), task="translate", prompt="  Beograd  ", language="de_DE")
    request = asr.calls[0][1]
    assert (request.task, request.prompt, request.language) == ("translate", "Beograd", "de")


def test_asr_capabilities(media: MediaDir) -> None:
    caps = _asr(media)[0].describe().capabilities
    assert caps["operations"] == ["transcribe"]
    assert (caps["backend"], caps["device"]) == ("mlx", "gpu")
    assert caps["asr"]["sample_rate"] == RATE
    assert caps["asr"]["languages"] == ["en", "de"]
    assert caps["asr"]["formats"] == ["wav", "mp3"]
    assert caps["asr"]["timestamps"] is True
    assert caps["asr"]["word_timestamps"] is True
    assert caps["asr"]["tasks"] == ["transcribe", "translate"]
    assert caps["asr"]["prompt"] is True


@pytest.mark.parametrize("language", ["en", "EN", "de-DE", "en_US"])
def test_language_hint_is_normalised(media: MediaDir, language: str) -> None:
    handler, _ = _asr(media)
    handler.prepare(Transcribe(id="a", path=_audio(media), language=language))


def test_asr_validation(media: MediaDir) -> None:
    handler, _ = _asr(media, max_audio_bytes=70)
    ok = _audio(media)
    with pytest.raises(UnsupportedLanguage, match="supported: en, de"):
        handler.prepare(Transcribe(id="a", path=ok, language="xx"))
    (media.root / "b.bin").write_bytes(b"MZ\x90\x00" * 4)
    with pytest.raises(UnsupportedMedia, match="wav, mp3"):
        handler.prepare(Transcribe(id="a", path=str(media.root / "b.bin")))
    with pytest.raises(InvalidRequest, match="outside"):
        handler.prepare(Transcribe(id="a", path="/etc/hosts"))
    big = media.root / "big.wav"
    big.write_bytes(WAV_HEAD + b"\x00" * 100)
    with pytest.raises(AudioTooLarge):
        handler.prepare(Transcribe(id="a", path=str(big)))
    with pytest.raises(InvalidRequest, match="task"):
        handler.prepare(Transcribe(id="a", path=ok, task="dub"))
    with pytest.raises(InvalidRequest, match="1000"):
        handler.prepare(Transcribe(id="a", path=ok, prompt="x" * 1001))


@pytest.mark.parametrize(
    ("features", "fields", "needle"),
    [
        ({"timestamps": False, "word_timestamps": False}, {"timestamps": True}, "timestamps"),
        ({"word_timestamps": False}, {"word_timestamps": True}, "word timestamps"),
        ({"tasks": ("transcribe",)}, {"task": "translate"}, "translate"),
        ({"prompt": False}, {"prompt": "names"}, "prompt"),
    ],
)
def test_options_the_backend_cannot_honour_are_refused(
    media: MediaDir, features: dict[str, Any], fields: dict[str, Any], needle: str
) -> None:
    handler, _ = _asr(media, FakeAsr(make_features(**features)))
    with pytest.raises(UnsupportedFeature, match=needle):
        handler.prepare(Transcribe(id="a", path=_audio(media), **fields))


def test_overlong_and_empty_audio(media: MediaDir) -> None:
    handler, _ = _asr(media, samples=RATE * 11, max_audio_seconds=10)
    job = handler.prepare(Transcribe(id="a", path=_audio(media)))
    with pytest.raises(AudioTooLong, match="10 seconds"):
        handler.execute(job, Sink().context())
    exact, _ = _asr(media, samples=RATE * 10, max_audio_seconds=10)
    exact.execute(exact.prepare(Transcribe(id="a", path=_audio(media))), Sink().context())
    empty, _ = _asr(media, samples=0)
    with pytest.raises(InvalidMedia, match="no samples"):
        empty.execute(empty.prepare(Transcribe(id="a", path=_audio(media))), Sink().context())


def test_asr_can_be_cancelled_before_and_inside_the_backend(media: MediaDir) -> None:
    handler, _ = _asr(media)
    sink = Sink()
    ctx = sink.context()
    job = handler.prepare(Transcribe(id="a", path=_audio(media)))
    ctx.cancel.set()
    with pytest.raises(JobCancelled):
        handler.execute(job, ctx)
    assert sink.frames == []


# --- tts ---------------------------------------------------------------------------------------

TTS_RATE = 24000


class FakeBackend:
    sample_rate = TTS_RATE
    voices = ("af_heart", "bm_george")
    default_voice = "af_heart"
    languages = ("en", "fr")
    speed_range = (0.5, 2.0)
    voices_by_language: ClassVar[dict[str, list[str]]] = {"en": ["af_heart", "bm_george"]}
    instructions = False
    voice_cloning: VoiceCloning | None = None

    def __init__(self, pieces: int = 3, seconds: float = 0.5) -> None:
        self.pieces = pieces
        self.seconds = seconds
        self.calls: list[tuple[str, str, float, str]] = []
        self.extras: list[tuple[str | None, Reference | None]] = []

    def resolve_language(self, language: str | None, voice: str) -> str:
        if language is None:
            return "a"
        if language not in self.languages:
            raise UnsupportedLanguage(f"language {language!r} is not served")
        return language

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
        self.calls.append((text, voice, speed, language))
        self.extras.append((instruct, reference))
        for index in range(self.pieces):
            yield np.full(int(TTS_RATE * self.seconds), 0.1 * (index + 1), dtype=np.float32)


def _tts(media: MediaDir, backend: FakeBackend | None = None, **options: Any) -> TtsHandler:
    return TtsHandler(
        backend=backend or FakeBackend(),
        media=media,
        options=ModalityOptions(**options),
        model_bytes=1,
    )


def _speak(handler: TtsHandler, **fields: Any) -> tuple[list[Any], JobContext]:
    sink = Sink()
    ctx = sink.context()
    handler.execute(handler.prepare(Speak(id="s", **fields)), ctx)
    return sink.frames, ctx


def test_wav_reply_is_a_valid_file_with_totals(media: MediaDir) -> None:
    backend = FakeBackend()
    frames, ctx = _speak(_tts(media, backend), text=" Hello there. ", speed=1.5, voice="bm_george")
    (end,) = frames
    assert isinstance(end, AudioEnd)
    assert backend.calls == [("Hello there.", "bm_george", 1.5, "a")]
    assert (end.format, end.sample_rate, end.samples, end.chars) == ("wav", TTS_RATE, 36000, 12)
    assert end.duration_s == 1.5
    assert end.bytes == 44 + 72000 == Path(end.path).stat().st_size
    with wave.open(end.path, "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, TTS_RATE)
        assert wav.getnframes() == 36000
    assert (ctx.counters.items, ctx.counters.chars, ctx.counters.audio_out_s) == (1, 12, 1.5)
    assert ctx.outputs == []
    assert end.rtf >= 0


def test_pcm16_reply_has_no_header(media: MediaDir) -> None:
    frames, _ = _speak(_tts(media), text="Hi", format="pcm16")
    (end,) = frames
    assert end.format == "pcm16"
    data = Path(end.path).read_bytes()
    assert len(data) == end.bytes == 72000 * 1 * 1 == 36000 * 2
    assert np.frombuffer(data, dtype="<i2")[0] == int(0.1 * 32767)


def test_streaming_chunks_describe_an_append_only_file(media: MediaDir) -> None:
    frames, _ = _speak(_tts(media), text="Hi there", stream=True, format="pcm16")
    start, *chunks, end = frames
    assert isinstance(start, AudioStart)
    assert (start.sample_rate, start.channels, start.sample_format) == (TTS_RATE, 1, "pcm_s16le")
    assert all(isinstance(c, AudioChunk) for c in chunks)
    assert [(c.seq, c.offset, c.length, c.samples) for c in chunks] == [
        (0, 0, 24000, 12000),
        (1, 24000, 24000, 12000),
        (2, 48000, 24000, 12000),
    ]
    assert isinstance(end, AudioEnd)
    assert end.path == start.path
    assert end.format == "pcm16"
    assert end.bytes == 72000
    assert Path(end.path).stat().st_size == 72000


def test_cancelling_mid_stream_leaves_the_announced_file_to_the_gateway(media: MediaDir) -> None:
    handler = _tts(media)
    sink = Sink()
    ctx = sink.context()
    original = sink.frames.append

    def emit(frame: Any) -> None:
        original(frame)
        if isinstance(frame, AudioChunk):
            ctx.cancel.set()

    ctx.emit = emit
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(Speak(id="s", text="Hi", stream=True, format="pcm16")), ctx)
    start = next(f for f in sink.frames if isinstance(f, AudioStart))
    chunks = [f for f in sink.frames if isinstance(f, AudioChunk)]
    declared = sum(c.length for c in chunks)
    assert ctx.outputs == []
    assert Path(start.path).stat().st_size == declared > 0
    assert sum(isinstance(f, AudioEnd) for f in sink.frames) == 0


def test_cancelling_a_whole_file_request_writes_nothing(media: MediaDir) -> None:
    handler = _tts(media)
    sink = Sink()
    ctx = sink.context()
    ctx.cancel.set()
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(Speak(id="s", text="Hi")), ctx)
    assert list(media.root.iterdir()) == []


@pytest.mark.parametrize(
    ("fields", "error", "message"),
    [
        ({"text": "  "}, InvalidRequest, "empty"),
        ({"text": "x" * 11}, InputTooLong, "limit is 10"),
        ({"text": "hi", "voice": "nobody"}, UnknownVoice, "nobody"),
        ({"text": "hi", "speed": 0.1}, InvalidRequest, "speed"),
        ({"text": "hi", "speed": 2.5}, InvalidRequest, "speed"),
        ({"text": "hi", "format": "mp3"}, InvalidRequest, "format"),
        ({"text": "hi", "stream": True}, InvalidRequest, "only format pcm16"),
        ({"text": "hi", "language": "xx"}, UnsupportedLanguage, "not served"),
    ],
)
def test_speak_validation(
    media: MediaDir, fields: dict[str, Any], error: type[Exception], message: str
) -> None:
    handler = _tts(media, max_tts_chars=10)
    with pytest.raises(error, match=message):
        handler.prepare(Speak(id="s", **fields))


def test_text_that_produces_no_audio_is_an_error(media: MediaDir) -> None:
    handler = _tts(media, FakeBackend(pieces=0))
    with pytest.raises(InvalidRequest, match="no audio"):
        _speak(handler, text="...")
    with pytest.raises(InvalidRequest, match="no audio"):
        _speak(handler, text="...", stream=True, format="pcm16")


def test_tts_capabilities(media: MediaDir) -> None:
    caps = _tts(media, max_tts_chars=99).describe().capabilities
    assert caps["operations"] == ["speak"]
    assert caps["tts"] == {
        "sample_rate": TTS_RATE,
        "voices": ["af_heart", "bm_george"],
        "default_voice": "af_heart",
        "languages": ["en", "fr"],
        "max_input_chars": 99,
        "streaming": True,
        "formats": ["wav", "pcm16"],
        "speed_range": [0.5, 2.0],
        "voices_by_language": {"en": ["af_heart", "bm_george"]},
        "instructions": False,
        "voice_cloning": None,
    }
    assert (caps["backend"], caps["device"]) == ("mlx", "gpu")


# --- kokoro backend ----------------------------------------------------------------------------


class FakeKokoro:
    sample_rate = TTS_RATE

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, text: str, **kwargs: Any) -> Iterator[Any]:
        self.calls.append({"text": text, **kwargs})
        print("Creating new KokoroPipeline")  # noqa: T201 - mlx-audio does this
        yield SimpleNamespace(audio=np.zeros((1, 100), dtype=np.float32))
        yield SimpleNamespace(audio=np.ones(50, dtype=np.float32))


def test_kokoro_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("silica_engine.modalities.tts_backends._letter_available", lambda _: True)
    voices = tmp_path / "voices"
    voices.mkdir()
    for name in ("af_heart", "bm_george", "jf_alpha", "zf_xiaobei", "ff_siwis"):
        (voices / f"{name}.safetensors").write_bytes(b"x")
        (voices / f"{name}.pt").write_bytes(b"x")
    model = FakeKokoro()
    backend = KokoroBackend(model, voices)
    assert backend.voices == ("af_heart", "bm_george", "ff_siwis", "jf_alpha", "zf_xiaobei")
    assert backend.voices_by_language == {
        "en-us": ["af_heart"],
        "en-gb": ["bm_george"],
        "fr": ["ff_siwis"],
        "ja": ["jf_alpha"],
        "zh": ["zf_xiaobei"],
    }
    assert backend.default_voice == "af_heart"
    assert backend.resolve_language(None, "bm_george") == "b"
    assert backend.resolve_language("fr", "af_heart") == "f"
    assert backend.resolve_language("EN-GB", "af_heart") == "b"
    with pytest.raises(UnsupportedLanguage, match="supported: en"):
        backend.resolve_language("ko", "af_heart")
    pieces = list(backend.synthesize("hello", "af_heart", 1.2, "a"))
    assert [p.shape for p in pieces] == [(100,), (50,)]
    assert model.calls == [{"text": "hello", "voice": "af_heart", "speed": 1.2, "lang_code": "a"}]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Creating new KokoroPipeline" in captured.err


def test_kokoro_without_voices_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / "voices").mkdir()
    with pytest.raises(ValueError, match="no usable Kokoro voices"):
        KokoroBackend(FakeKokoro(), tmp_path / "voices")


class FakeQwen3:
    sample_rate = TTS_RATE

    def __init__(self, speakers: list[str]) -> None:
        self._speakers = speakers
        self.calls: list[dict[str, Any]] = []

    def get_supported_speakers(self) -> list[str]:
        return self._speakers

    def generate(self, **kwargs: Any) -> Iterator[Any]:
        self.calls.append(kwargs)
        yield SimpleNamespace(audio=np.zeros((1, 10), dtype=np.float32))


def test_qwen3_tts_backend() -> None:
    model = FakeQwen3(["Serena", "Ryan", "Eric"])
    backend = Qwen3TtsBackend(model, "custom_voice")
    assert backend.instructions is True
    assert backend.voice_cloning is None
    assert backend.voices == ("eric", "ryan", "serena")
    assert backend.default_voice == "ryan"
    assert backend.speed_range == (1.0, 1.0)
    assert backend.resolve_language(None, "ryan") == "auto"
    assert backend.resolve_language("de-DE", "ryan") == "german"
    with pytest.raises(UnsupportedLanguage):
        backend.resolve_language("sw", "ryan")
    (piece,) = backend.synthesize("hello", "ryan", 1.0, "english", instruct="calm")
    assert piece.shape == (10,)
    assert model.calls == [
        {
            "text": "hello",
            "voice": "ryan",
            "lang_code": "english",
            "instruct": "calm",
            "stream": True,
            "streaming_interval": 0.5,
        }
    ]


def test_qwen3_tts_without_preset_speakers_is_refused() -> None:
    with pytest.raises(ValueError, match="CustomVoice"):
        Qwen3TtsBackend(FakeQwen3([]), "custom_voice")


def test_tts_warm_up_synthesises_and_discards(media: MediaDir) -> None:
    backend = FakeBackend()
    _tts(media, backend).warm_up()
    assert backend.calls == [("Hello.", "af_heart", 1.0, "a")]
    assert list(media.root.iterdir()) == []

"""Each modality against its real model folder, through a real engine process.

Skipped unless SILICA_TEST_MODAL=1 and the folder exists under SILICA_MODELS_ROOT. The optional
stacks must be installed (`uv sync --extra vision --extra audio`).
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import re
import tempfile
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import pytest
from harness import EngineProcess, models_root

from silica_engine import protocol
from silica_engine.modalities import options as modality_options
from silica_engine.modalities import probe
from silica_engine.modalities.frames import (
    AudioChunk,
    AudioEnd,
    AudioStart,
    Embed,
    Embeddings,
    Rerank,
    Scores,
    Separate,
    Separated,
    Speak,
    Transcribe,
    Transcript,
)
from silica_engine.protocol import Generate

pytestmark = pytest.mark.modal

ROOT = models_root()
ENABLED = os.environ.get("SILICA_TEST_MODAL") == "1"
# The swap limit is system-wide, so other work on a shared machine would trip the default.
LIMITS = (
    "--hard-limit-bytes",
    str(6 * 1024**3),
    "--memory-limit-bytes",
    str(4 * 1024**3),
    "--swap-limit-bytes",
    str(8 * 1024**3),
)


def _need(folder: str) -> Path:
    path = ROOT / folder
    if not ENABLED:
        pytest.skip("set SILICA_TEST_MODAL=1 to run the live modality tests")
    if not path.is_dir():
        pytest.skip(f"model folder not found: {path}")
    return path


# Qwen4-35B-A3B at 4 bits holds 20.6 GB of weights and 0.5 GB of its MTP head, when one is
# installed; its n-gram table (11.5 GB) stays in the files.
QWEN4_LIMITS = (
    "--hard-limit-bytes",
    str(30 * 1024**3),
    "--memory-limit-bytes",
    str(28 * 1024**3),
    "--swap-limit-bytes",
    str(8 * 1024**3),
)
QWEN4_MAX_WEIGHTS = 21_500_000_000


class Client(EngineProcess):
    """A running engine plus helpers for the modality frames."""

    def __init__(
        self, model: Path, media: Path, *extra: str, limits: tuple[str, ...] = LIMITS
    ) -> None:
        super().__init__(model, *limits, "--media-dir", str(media), *extra)
        self.media = media
        try:
            self._check_probe(model, extra)
        except BaseException:
            self.close()
            raise

    def _check_probe(self, model: Path, extra: tuple[str, ...]) -> None:
        """What `--probe` said about the folder is what the engine announces."""
        parser = argparse.ArgumentParser()
        modality_options.add_arguments(parser)
        options = modality_options.from_args(parser.parse_known_args(list(extra))[0])
        probed = probe.probe_model(model, options)
        info = self.ready.model
        assert probed.supported
        assert probed.kind.value == info.kind
        assert probed.capabilities == info.capabilities

    def request(self, op: msgspec.Struct, request_id: str) -> list[Any]:
        """Send one op and collect every event of that request up to its terminal one."""
        self.send(op)
        seen: list[Any] = []
        while True:
            event = self.read()
            if isinstance(event, protocol.Stats):
                self.stats.append(event)
                continue
            if isinstance(event, protocol.Step):
                if not any(d.id == request_id for d in event.d):
                    continue
            elif getattr(event, "id", None) != request_id:
                continue
            seen.append(event)
            if isinstance(
                event,
                protocol.RequestError | Embeddings | Scores | Transcript | AudioEnd | Separated,
            ):
                return seen
            if isinstance(event, protocol.Step) and any(d.fin for d in event.d):
                return seen


@pytest.fixture
def media() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="silica-media-") as name:
        yield Path(name)


def _vectors(frame: Embeddings) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(frame.data), dtype="<f4")
    return raw.reshape(frame.count, frame.dimensions)


def test_embeddings(media: Path) -> None:
    folder = _need("Qwen3-Embedding-0.6B-4bit-DWQ")
    engine = Client(folder, media)
    try:
        info = engine.ready.model
        assert info.kind == "embedding"
        assert info.capabilities is not None
        assert info.capabilities["embedding"]["dimensions"] == 1024
        texts = [
            "The cat sat on the mat.",
            "A kitten is resting on a rug.",
            "Quarterly revenue grew twelve percent.",
        ]
        (frame,) = engine.request(Embed(id="e1", input=texts), "e1")
        assert isinstance(frame, Embeddings)
        vectors = _vectors(frame)
        assert vectors.shape == (3, 1024)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
        assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2] + 0.1
        (short,) = engine.request(Embed(id="e2", input=texts[:1], dimensions=256), "e2")
        cut = _vectors(short)[0]
        assert cut.shape == (256,)
        assert math.isclose(float(np.linalg.norm(cut)), 1.0, abs_tol=1e-3)
        (query,) = engine.request(
            Embed(id="e3", input=["what sits on a mat"], instruction="Retrieve relevant passages"),
            "e3",
        )
        assert float(_vectors(query)[0] @ vectors[0]) > float(_vectors(query)[0] @ vectors[2])
        (error,) = engine.request(Embed(id="e4", input=[]), "e4")
        assert isinstance(error, protocol.RequestError)
        assert error.code == "invalid_request"
        assert engine.shutdown() == 0
    finally:
        engine.close()


def test_rerank(media: Path) -> None:
    folder = _need("Qwen3-Reranker-0.6B-MLX-4bit")
    engine = Client(folder, media)
    try:
        assert engine.ready.model.kind == "rerank"
        docs = [
            "Berlin is the capital of Germany.",
            "Paris is the capital and largest city of France.",
            "Bananas are rich in potassium.",
        ]
        (frame,) = engine.request(
            Rerank(id="r1", query="What is the capital of France?", documents=docs), "r1"
        )
        assert isinstance(frame, Scores)
        assert all(0.0 <= s <= 1.0 for s in frame.scores)
        assert int(np.argmax(frame.scores)) == 1
        assert frame.scores[1] > 0.8
        assert frame.scores[2] < 0.5
        assert engine.shutdown() == 0
    finally:
        engine.close()


def _red_square(path: Path) -> None:
    from PIL import Image, ImageDraw  # noqa: PLC0415 - optional extra

    image = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(image).rectangle((112, 112, 336, 336), fill=(220, 0, 0))
    image.save(path)


def test_qwen4_answers_text_and_images_without_holding_its_ngram_table(media: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("mlx_vlm")
    folder = _need("Qwen4-35B-A3B-MLX-4bit")
    picture = media / "qwen4-red-square.png"
    _red_square(picture)
    engine = Client(folder, media, limits=QWEN4_LIMITS)
    questions: list[tuple[str, Any, tuple[str, ...]]] = [
        ("q1", "What is 17*23? Answer with the number only.", ("391",)),
        (
            "q2",
            [
                {"type": "image", "path": str(picture)},
                {"type": "text", "text": "What shape and what color is it? One sentence."},
            ],
            ("red", "square"),
        ),
    ]
    try:
        assert engine.ready.model.kind == "vision"
        assert engine.ready.model.model_bytes < QWEN4_MAX_WEIGHTS
        for request_id, content, expected in questions:
            events = engine.request(
                Generate(
                    id=request_id,
                    kind="chat",
                    messages=[{"role": "user", "content": content}],
                    max_tokens=48,
                    sampling=protocol.Sampling(temperature=0.0),
                    chat_template_kwargs={"enable_thinking": False},
                ),
                request_id,
            )
            text = "".join(d.t for e in events if isinstance(e, protocol.Step) for d in e.d)
            assert all(word in text.lower() for word in expected), text
        assert engine.shutdown() == 0
    finally:
        engine.close()


def test_vision_describes_a_generated_image(media: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("mlx_vlm")
    folder = _need("Qwen3-VL-4B-Instruct-4bit")
    picture = media / "red-square.png"
    _red_square(picture)
    engine = Client(folder, media, "--max-images", "2")
    try:
        assert engine.ready.model.kind == "vision"
        assert engine.ready.model.capabilities["vision"]["max_images"] == 2
        content = [
            {"type": "image", "path": str(picture)},
            {"type": "text", "text": "What shape and what color is the main object? One sentence."},
        ]
        events = engine.request(
            Generate(
                id="v1",
                kind="chat",
                messages=[{"role": "user", "content": content}],
                max_tokens=48,
                sampling=protocol.Sampling(temperature=0.0),
            ),
            "v1",
        )
        assert isinstance(events[0], protocol.Accepted)
        deltas = [d for e in events if isinstance(e, protocol.Step) for d in e.d]
        assert len(deltas) > 3, "the answer must stream token by token"
        text = "".join(d.t for d in deltas).lower()
        assert "red" in text, text
        assert "square" in text or "rectangle" in text, text
        assert deltas[-1].fin in ("stop", "length")
        assert deltas[-1].usage.prompt_tokens > 100
        too_many = [{"type": "image", "path": str(picture)}] * 3
        (error,) = engine.request(
            Generate(id="v2", kind="chat", messages=[{"role": "user", "content": too_many}]), "v2"
        )
        assert isinstance(error, protocol.RequestError)
        assert error.code == "too_many_images"
        assert engine.shutdown() == 0
    finally:
        engine.close()


@pytest.fixture(scope="module")
def speech(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A WAV the TTS model spoke; the engine process is gone before ASR starts."""
    folder = _need("Kokoro-82M-bf16")
    media = Path(tempfile.mkdtemp(prefix="silica-media-"))
    engine = Client(folder, media)
    try:
        info = engine.ready.model
        assert info.kind == "tts"
        caps = info.capabilities["tts"]
        assert "af_heart" in caps["voices"]
        (end,) = engine.request(
            Speak(id="s1", text="The quick brown fox jumps over the lazy dog.", voice="af_heart"),
            "s1",
        )
        assert isinstance(end, AudioEnd)
        target = tmp_path_factory.mktemp("speech") / "fox.wav"
        target.write_bytes(Path(end.path).read_bytes())
        with wave.open(str(target), "rb") as wav:
            seconds = wav.getnframes() / wav.getframerate()
            assert wav.getframerate() == caps["sample_rate"]
        assert 1.5 < seconds < 8.0
        assert end.duration_s == pytest.approx(seconds, abs=0.01)
        assert engine.shutdown() == 0
        return target
    finally:
        engine.close()


def test_tts_streaming_matches_the_whole_file(media: Path) -> None:
    folder = _need("Kokoro-82M-bf16")
    engine = Client(folder, media)
    try:
        text = "First sentence is short. Second sentence follows it.\nA third line ends it."
        events = engine.request(Speak(id="s2", text=text, stream=True, format="pcm16"), "s2")
        start, *chunks, end = events
        assert isinstance(start, AudioStart)
        assert isinstance(end, AudioEnd)
        assert len(chunks) >= 3  # one chunk per sentence, delivered as it is decoded
        assert all(isinstance(c, AudioChunk) for c in chunks)
        data = Path(end.path).read_bytes()
        assert len(data) == end.bytes == sum(c.length for c in chunks)
        assert [c.offset for c in chunks] == np.cumsum(
            [0, *[c.length for c in chunks[:-1]]]
        ).tolist()
        assert np.abs(np.frombuffer(data, dtype="<i2")).max() > 1000
        (whole,) = engine.request(Speak(id="s3", text=text, format="pcm16"), "s3")
        assert isinstance(whole, AudioEnd)
        same = np.frombuffer(Path(whole.path).read_bytes(), dtype="<i2").astype(np.int32)
        streamed = np.frombuffer(data, dtype="<i2").astype(np.int32)
        assert same.size == streamed.size
        # The vocoder draws random excitation noise, so the waveforms differ in detail only.
        rms = np.sqrt(np.mean(same.astype(np.float64) ** 2))
        assert np.sqrt(np.mean(streamed.astype(np.float64) ** 2)) == pytest.approx(rms, rel=0.05)
        assert np.abs(same - streamed).mean() < 0.1 * rms
        assert engine.shutdown() == 0
    finally:
        engine.close()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def test_asr_transcribes_what_tts_spoke(speech: Path, media: Path) -> None:
    folder = _need("parakeet-tdt-0.6b-v3")
    engine = Client(folder, media)
    try:
        info = engine.ready.model
        assert info.kind == "asr"
        assert info.capabilities["asr"]["timestamps"] is True
        copy = media / "speech.wav"
        copy.write_bytes(speech.read_bytes())
        (frame,) = engine.request(
            Transcribe(id="a1", path=str(copy), language="en", timestamps=True), "a1"
        )
        assert isinstance(frame, Transcript)
        expected = _words("The quick brown fox jumps over the lazy dog.")
        assert _words(frame.text) == expected, frame.text
        assert frame.segments
        assert 0.0 <= frame.segments[0].start < frame.segments[-1].end <= frame.duration_s + 0.5
        (error,) = engine.request(Transcribe(id="a2", path=str(copy), language="xx"), "a2")
        assert isinstance(error, protocol.RequestError)
        assert error.code == "unsupported_language"
        assert engine.shutdown() == 0
    finally:
        engine.close()


def test_separation_splits_two_overlapping_voices(media: Path) -> None:
    folder = _need("sepformer-whamr16k-mlx")
    data = Path(os.environ.get("SILICA_SEPARATION_DATA") or "<set SILICA_SEPARATION_DATA>")
    mixture = data / "data" / "p1_full_eq.wav"
    if not mixture.is_file():
        pytest.skip("set SILICA_SEPARATION_DATA to the sep-bench folder")
    engine = Client(folder, media)
    try:
        info = engine.ready.model
        assert info.kind == "separation"
        assert info.capabilities["separation"]["speakers"] == 2
        copy = media / "mixture.wav"
        copy.write_bytes(mixture.read_bytes())
        (frame,) = engine.request(Separate(id="s1", path=str(copy)), "s1")
        assert isinstance(frame, Separated)
        assert frame.overlap.detected is True
        assert [source.speaker for source in frame.sources] == [0, 1]
        for source in frame.sources:
            assert Path(source.path).parent == media.resolve()
            with wave.open(source.path, "rb") as stream:
                assert stream.getframerate() == frame.sample_rate == 16000
                assert stream.getnframes() == source.samples
        (error,) = engine.request(Separate(id="s2", path=str(copy), speakers=3), "s2")
        assert isinstance(error, protocol.RequestError)
        assert error.code == "unsupported_feature"
        assert engine.shutdown() == 0
    finally:
        engine.close()

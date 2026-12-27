"""Speech separation: the SepFormer network, windowing, the overlap gate, the handler and probe.

Unit tests run on a tiny random-weight SepFormer. The real-weight tests are skipped unless the
converted model exists under SILICA_MODELS_ROOT (sepformer-whamr16k-mlx) and, where they need
audio, SILICA_SEPARATION_DATA points at the sep-bench folder.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import mlx.core as mx
import msgspec
import numpy as np
import pytest
from harness import models_root
from mlx.utils import tree_flatten
from numpy.typing import NDArray
from test_modal_probe import run_probe

from silica_engine import protocol
from silica_engine.config import ConfigError, EngineConfig, parse_args
from silica_engine.modalities import probe, separation_gate, sepformer_backend
from silica_engine.modalities.base import Counters, JobCancelled, JobContext, Prepared
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    InvalidMedia,
    UnsupportedFeature,
    UnsupportedMedia,
)
from silica_engine.modalities.frames import (
    AudioUsage,
    Cancelled,
    ComputeTiming,
    OverlapReport,
    OverlapSpan,
    Separate,
    Separated,
    SeparatedSource,
)
from silica_engine.modalities.kinds import Kind, detect_kind
from silica_engine.modalities.loaders import build_handler
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.separation import (
    PEAK_CEILING,
    SeparationFeatures,
    SeparationHandler,
    level_gain,
    scratch_bytes,
)
from silica_engine.modalities.sepformer import (
    Sepformer,
    _overlap_add,
    _segment,
    load_sepformer,
    position_table,
)
from silica_engine.modalities.sepformer_backend import (
    Windowing,
    best_order,
    plan_windows,
)
from silica_engine.modalities.sepformer_config import (
    SCORE_BUDGET_BYTES,
    SepformerConfig,
    SepformerConfigError,
)

RATE = 16000
WAV_HEAD = b"RIFF\x24\x00\x00\x00WAVEfmt "
TINY: dict[str, Any] = {
    "model_type": "sepformer",
    "sample_rate": RATE,
    "num_speakers": 2,
    "encoder_kernel_size": 4,
    "channels": 16,
    "chunk_size": 8,
    "num_blocks": 2,
    "num_transformer_layers": 2,
    "num_heads": 2,
    "ffn_dim": 32,
    "max_positions": 64,
    "layer_norm_eps": 1e-6,
    "group_norm_eps": 1e-8,
    "torch_dtype": "float32",
}
MODEL_NAME = "sepformer-whamr16k-mlx"
Audio = NDArray[np.float32]


def tiny_folder(root: Path, **changes: Any) -> Path:
    """A SepFormer folder with random weights, written by the model itself."""
    folder = root / "tiny-sepformer"
    folder.mkdir(parents=True, exist_ok=True)
    config = {**TINY, **changes}
    (folder / "config.json").write_text(json.dumps(config))
    mx.random.seed(7)
    model = Sepformer(SepformerConfig.from_dict(config))
    model.save_weights(str(folder / "model.safetensors"))
    return folder


@pytest.fixture
def tiny(tmp_path: Path) -> Path:
    return tiny_folder(tmp_path)


@pytest.fixture
def media(tmp_path: Path) -> MediaDir:
    root = tmp_path / "media"
    root.mkdir(mode=0o700)
    return MediaDir(root)


def noise(seconds: float, seed: int, level: float = 0.1) -> Audio:
    rng = np.random.default_rng(seed)
    return (rng.normal(0.0, level, int(seconds * RATE))).astype(np.float32)


# --- configuration and memory arithmetic ----------------------------------------------------


def test_config_rejects_what_the_network_cannot_build() -> None:
    for change in (
        {"encoder_kernel_size": 5},
        {"chunk_size": 7},
        {"num_heads": 3},
        {"channels": 0},
    ):
        with pytest.raises(SepformerConfigError):
            SepformerConfig.from_dict({**TINY, **change})
    with pytest.raises(SepformerConfigError, match="incomplete"):
        SepformerConfig.from_dict({"model_type": "sepformer"})
    with pytest.raises(SepformerConfigError, match="not sepformer"):
        SepformerConfig.from_dict({**TINY, "model_type": "whisper"})
    with pytest.raises(SepformerConfigError, match="dtype"):
        SepformerConfig.from_dict({**TINY, "torch_dtype": "int8"})


def test_window_follows_the_budget_and_stops_at_the_positional_table() -> None:
    cfg = SepformerConfig.from_dict(
        {
            **TINY,
            "channels": 256,
            "num_heads": 8,
            "ffn_dim": 1024,
            "chunk_size": 250,
            "encoder_kernel_size": 16,
            "max_positions": 2500,
        }
    )
    gib = 1 << 30
    small, large = cfg.window_samples(gib // 2), cfg.window_samples(gib)
    assert small < large < cfg.window_samples(1 << 40) == cfg.max_samples - cfg.max_samples % 8
    assert cfg.working_bytes(large) <= gib
    assert cfg.working_bytes(large + 8 * 1000) > gib
    assert cfg.max_samples == (312374 - 1) * 8 + 16
    with pytest.raises(SepformerConfigError, match="less than one chunk"):
        cfg.window_samples(SCORE_BUDGET_BYTES)


def test_float16_halves_the_working_memory() -> None:
    wide = SepformerConfig.from_dict(TINY)
    narrow = SepformerConfig.from_dict({**TINY, "torch_dtype": "float16"})
    assert (
        narrow.working_bytes(10_000) - SCORE_BUDGET_BYTES
        == (wide.working_bytes(10_000) - SCORE_BUDGET_BYTES) // 2
    )


# --- the network -----------------------------------------------------------------------------


def test_position_table_is_sinusoidal() -> None:
    table = position_table(10, 8)
    assert table.shape == (10, 8)
    np.testing.assert_allclose(table[0], [0, 1, 0, 1, 0, 1, 0, 1])
    np.testing.assert_allclose(table[3, 0], np.sin(3.0), rtol=1e-6)
    np.testing.assert_allclose(table[3, 1], np.cos(3.0), rtol=1e-6)


@pytest.mark.parametrize("samples", [4, 5, 37, 100, 333, 500])
def test_output_keeps_the_length_of_the_input(tiny: Path, samples: int) -> None:
    model = load_sepformer(tiny)
    out = model(mx.array(noise(1.0, 1)[:samples])[None])
    mx.eval(out)
    assert out.shape == (1, 2, samples)
    assert bool(mx.all(mx.isfinite(out)))


def test_the_longest_pass_fits_the_positional_table_exactly(tiny: Path) -> None:
    model = load_sepformer(tiny)
    longest = model.config.max_samples
    for samples in (longest - model.config.stride, longest):
        out = model(mx.zeros((1, samples)))
        mx.eval(out)
        assert out.shape == (1, 2, samples)


def test_input_outside_what_one_pass_takes_is_refused(tiny: Path) -> None:
    model = load_sepformer(tiny)
    with pytest.raises(ValueError, match="at least"):
        model(mx.zeros((1, 3)))
    with pytest.raises(ValueError, match="one pass takes"):
        model(mx.zeros((1, model.config.max_samples + 1)))


def test_segmentation_and_overlap_add_cover_every_frame_twice() -> None:
    rng = np.random.default_rng(0)
    for length in (5, 8, 23, 64, 101):
        frames = mx.array(rng.normal(size=(1, length, 3)).astype(np.float32))
        chunks, gap = _segment(frames, 8)
        assert chunks.shape[2] == 8
        assert chunks.shape[1] % 2 == 0
        back = _overlap_add(chunks, length, 8, gap)
        np.testing.assert_allclose(np.array(back), 2 * np.array(frames), rtol=1e-6, atol=1e-6)


def test_decoder_overlap_equals_a_transposed_convolution(tiny: Path) -> None:
    model = load_sepformer(tiny)
    rng = np.random.default_rng(3)
    frames = rng.normal(size=(1, 9, model.config.kernel_size)).astype(np.float32)
    got = np.array(model._overlap_decode(mx.array(frames)))[0]
    stride, kernel = model.config.stride, model.config.kernel_size
    want = np.zeros((9 - 1) * stride + kernel, dtype=np.float32)
    for index in range(9):
        want[index * stride : index * stride + kernel] += frames[0, index]
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_the_transformer_does_not_see_past_its_positions(tiny: Path) -> None:
    model = load_sepformer(tiny)
    stack = model.masknet.blocks[0].intra
    with pytest.raises(ValueError, match="positions"):
        stack(mx.zeros((1, model.config.max_positions + 1, model.config.channels)))


def test_float16_folder_computes_in_half_precision(tmp_path: Path) -> None:
    folder = tiny_folder(tmp_path, torch_dtype="float16")
    model = load_sepformer(folder)
    assert model.compute_dtype == mx.float16
    assert model.encoder.weight.dtype == mx.float16
    out = model(mx.array(noise(0.02, 2))[None])
    mx.eval(out)
    assert out.dtype == mx.float16
    assert bool(mx.all(mx.isfinite(out)))


def test_loading_demands_every_weight(tmp_path: Path, tiny: Path) -> None:
    weights = mx.load(str(tiny / "model.safetensors"))
    del weights["decoder.weight"]
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text(json.dumps(TINY))
    mx.save_safetensors(str(broken / "model.safetensors"), weights)
    with pytest.raises(SepformerConfigError, match="does not match"):
        load_sepformer(broken)
    (broken / "model.safetensors").unlink()
    with pytest.raises(SepformerConfigError, match=r"no model\.safetensors"):
        load_sepformer(broken)


# --- windows ----------------------------------------------------------------------------------


def test_plan_windows_covers_the_audio_with_even_overlaps() -> None:
    assert plan_windows(100, 100, 20) == (0,)
    assert plan_windows(50, 100, 20) == (0,)
    for total in (101, 160, 400, 1001, 12345):
        starts = plan_windows(total, 100, 20)
        assert starts[0] == 0
        assert starts[-1] + 100 == total
        assert all(b - a <= 80 for a, b in itertools.pairwise(starts))
        assert all(a + 100 - b >= 20 for a, b in itertools.pairwise(starts))


def test_best_order_follows_the_correlation() -> None:
    a, b = noise(0.2, 1), noise(0.2, 2)
    reference = np.stack([a, b])
    assert best_order(reference, np.stack([a, b])) == (0, 1)
    assert best_order(reference, np.stack([b, a])) == (1, 0)
    assert best_order(reference, np.stack([-b, -a])) == (0, 1)  # sign is not a speaker
    assert best_order(np.stack([a, a]), np.stack([b, a])) == (0, 1)  # a tie keeps the order


def _backend(folder: Path, window_bytes: int = 1 << 30) -> sepformer_backend.SepformerBackend:
    return sepformer_backend.SepformerBackend.load(folder, window_bytes)


def test_backend_features_and_window_come_from_the_model(tiny: Path) -> None:
    backend = _backend(tiny)
    cfg = backend.features
    assert (cfg.sample_rate, cfg.speakers, cfg.device) == (RATE, 2, "gpu")
    size = SepformerConfig.from_dict(TINY).window_samples(1 << 30)
    assert backend.windowing == Windowing(size, min(RATE * 2, size // 4))
    assert cfg.window_seconds == pytest.approx(size / RATE)


def test_long_audio_is_processed_in_windows_and_keeps_its_length(tiny: Path) -> None:
    backend = _backend(tiny)
    size = backend.windowing.size
    audio = noise(4 * size / RATE, 5)
    seen: list[int] = []
    out = backend.separate(audio, lambda: seen.append(1))
    assert out.shape == (2, audio.size)
    assert len(seen) == len(plan_windows(audio.size, size, backend.windowing.overlap)) > 2
    assert np.isfinite(out).all()


def test_short_audio_below_the_kernel_is_padded_and_trimmed(tiny: Path) -> None:
    backend = _backend(tiny)
    out = backend.separate(noise(0.0005, 1), lambda: None)
    assert out.shape == (2, 8)


def test_windows_whose_outputs_swap_speakers_are_realigned(
    tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _backend(tiny)
    size, overlap = backend.windowing.size, backend.windowing.overlap
    total = 5 * size
    first, second = noise(total / RATE, 11), noise(total / RATE, 12, 0.2)
    starts = plan_windows(total, size, overlap)
    calls = iter(range(len(starts)))

    def forward(piece: Audio) -> Audio:
        index = next(calls)
        window = slice(starts[index], starts[index] + size)
        pair = (first[window], second[window])
        return np.stack(pair[::-1] if index % 2 else pair)

    monkeypatch.setattr(backend, "_forward", forward)
    out = backend.separate(first + second, lambda: None)
    np.testing.assert_allclose(out[0], first, atol=1e-5)
    np.testing.assert_allclose(out[1], second, atol=1e-5)


def test_blending_a_level_step_between_windows_is_smooth(
    tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _backend(tiny)
    size, overlap = backend.windowing.size, backend.windowing.overlap
    total = 3 * size
    starts = plan_windows(total, size, overlap)
    calls = iter(range(len(starts)))
    monkeypatch.setattr(
        backend,
        "_forward",
        lambda piece: (
            np.full((2, size), 1.0 + next(calls), dtype=np.float32)
            * np.array([[1.0], [-1.0]], dtype=np.float32)
        ),
    )
    out = backend.separate(np.zeros(total, dtype=np.float32), lambda: None)
    assert out[0].min() >= 1.0
    assert out[0].max() <= len(starts)
    assert np.abs(np.diff(out[0])).max() < 0.01  # no jump at a window edge


def test_cancelling_between_windows_stops_the_run(tiny: Path) -> None:
    backend = _backend(tiny)
    audio = noise(4 * backend.windowing.size / RATE, 5)
    budget = iter(range(2))

    def checkpoint() -> None:
        if next(budget, None) is None:
            raise JobCancelled

    with pytest.raises(JobCancelled):
        backend.separate(audio, checkpoint)


# --- the overlap gate --------------------------------------------------------------------------


def _two_voices(seconds: float, *, shared: float = 0.0, active_from: float = 0.0) -> Audio:
    """Two streams; `shared` is how much of the first one leaks into the second."""
    first = noise(seconds, 21)
    second = noise(seconds, 22) + shared * first
    first[: int(active_from * RATE)] = 0.0
    return np.stack([first, second])


def test_independent_streams_are_overlap() -> None:
    report = separation_gate.analyse_overlap(_two_voices(6.0), RATE)
    assert report.detected is True
    assert report.segments == ((0.0, 6.0),)
    assert report.overlap_seconds == 6.0
    assert report.median_correlation is not None
    assert report.median_correlation < 0.05
    assert report.active_seconds == (6.0, 6.0)


def test_streams_carrying_the_same_voice_are_not_overlap() -> None:
    report = separation_gate.analyse_overlap(_two_voices(6.0, shared=4.0), RATE)
    assert report.detected is False
    assert report.segments == ()
    assert report.median_correlation is not None
    assert report.median_correlation > 0.5


def test_one_silent_stream_is_not_overlap() -> None:
    streams = _two_voices(6.0)
    streams[1] *= 1e-4
    report = separation_gate.analyse_overlap(streams, RATE)
    assert report.detected is False
    assert report.active_seconds[0] == 6.0
    assert report.active_seconds[1] == 0.0
    assert report.both_active_seconds == 0.0
    assert report.median_correlation is None


def test_only_a_long_enough_run_of_independent_frames_counts() -> None:
    def overlap_of(seconds: float) -> separation_gate.OverlapAnalysis:
        streams = _two_voices(12.0, shared=4.0)
        stop = int((4.0 + seconds) * RATE)
        streams[1, 4 * RATE : stop] = noise(seconds, 33)  # independent only inside the run
        return separation_gate.analyse_overlap(streams, RATE)

    short = overlap_of(1.0)
    assert short.detected is False
    long = overlap_of(4.0)
    assert long.detected is True
    assert len(long.segments) == 1
    start, end = long.segments[0]
    assert 3.0 <= start <= 4.5
    assert 7.5 <= end <= 9.0


def test_silence_and_very_short_audio_have_no_verdict() -> None:
    silent = separation_gate.analyse_overlap(np.zeros((2, RATE * 3), dtype=np.float32), RATE)
    assert silent.detected is None
    assert silent.median_correlation is None
    short = separation_gate.analyse_overlap(_two_voices(0.4), RATE)
    assert short.detected is None


def test_three_speakers_use_every_pair() -> None:
    streams = np.stack([noise(6.0, 41), noise(6.0, 42), noise(6.0, 43)])
    assert separation_gate.analyse_overlap(streams, RATE).detected is True
    streams[2] = streams[0]  # a duplicate pair does not hide the independent ones
    assert separation_gate.analyse_overlap(streams, RATE).detected is True


# --- level -------------------------------------------------------------------------------------


def test_level_gain_restores_the_loudness_of_the_mixture() -> None:
    mixture = noise(2.0, 1, 0.1)
    estimates = np.stack([noise(2.0, 2, 4.0), noise(2.0, 3, 3.0)])
    gain = level_gain(mixture, estimates)
    summed = (estimates * gain).sum(axis=0)
    assert np.sqrt(np.mean(summed**2)) == pytest.approx(np.sqrt(np.mean(mixture**2)), rel=1e-3)


def test_level_gain_never_lets_pcm16_clip() -> None:
    mixture = noise(1.0, 1, 0.5)
    estimates = np.zeros((2, mixture.size), dtype=np.float32)
    estimates[0, 10] = 100.0
    estimates[1, 20] = 0.5
    assert level_gain(mixture, estimates) * 100.0 == pytest.approx(PEAK_CEILING)


def test_level_gain_without_signal_is_one() -> None:
    quiet = np.zeros((2, 100), dtype=np.float32)
    assert level_gain(np.zeros(100, dtype=np.float32), quiet) == 1.0
    assert level_gain(noise(0.1, 1), quiet) == 1.0


# --- the handler -------------------------------------------------------------------------------


class FakeSeparator:
    """Two known streams: the first is the input, the second its negative at half level."""

    def __init__(self, speakers: int = 2) -> None:
        self.features = SeparationFeatures("mlx", "gpu", RATE, speakers, 19.0)
        self.calls = 0
        self.warm = 0
        self.after: Callable[[], None] | None = None

    def warm_up(self) -> None:
        self.warm += 1

    def separate(self, audio: Audio, checkpoint: Callable[[], None]) -> Audio:
        self.calls += 1
        checkpoint()
        streams = [audio * 5.0, -audio * 2.5][: self.features.speakers]
        if self.after:
            self.after()
        return np.stack(streams + [audio] * (self.features.speakers - len(streams)))


def _wav(media: MediaDir, name: str = "in.wav") -> str:
    path = media.root / name
    path.write_bytes(WAV_HEAD + b"\x00" * 64)
    return str(path)


def _handler(
    media: MediaDir,
    backend: FakeSeparator | None = None,
    samples: Audio | None = None,
    **options: Any,
) -> tuple[SeparationHandler, FakeSeparator]:
    fake = backend or FakeSeparator()
    audio = samples if samples is not None else noise(6.0, 9)
    return (
        SeparationHandler(
            backend=fake,
            media=media,
            options=ModalityOptions(**options),
            model_bytes=123,
            read_audio=lambda path, rate, limit: audio,
            formats=("wav", "mp3"),
        ),
        fake,
    )


def _run(
    handler: SeparationHandler, media: MediaDir, **fields: Any
) -> tuple[Separated, JobContext]:
    frames: list[Any] = []
    ctx = JobContext(id="s", emit=frames.append, counters=Counters(), queue_ms=2.0)
    handler.execute(handler.prepare(Separate(id="s", path=_wav(media), **fields)), ctx)
    (frame,) = frames
    assert isinstance(frame, Separated)
    return frame, ctx


def _read(path: str) -> tuple[int, int, int, NDArray[np.int16]]:
    with wave.open(path, "rb") as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        return wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), pcm


def test_separation_frame_and_files(media: MediaDir) -> None:
    audio = noise(6.0, 9)
    handler, fake = _handler(media, samples=audio)
    frame, ctx = _run(handler, media)
    assert fake.calls == 1
    assert (frame.sample_rate, frame.format, frame.duration_s) == (RATE, "wav", 6.0)
    assert frame.usage.audio_seconds == 6.0
    assert frame.timing == ComputeTiming(queue_ms=2.0, compute_ms=frame.timing.compute_ms)
    assert [s.speaker for s in frame.sources] == [0, 1]
    for source in frame.sources:
        assert Path(source.path).parent == media.root
        assert source.path.endswith(".wav")
        rate, channels, width, pcm = _read(source.path)
        assert (rate, channels, width) == (RATE, 1, 2)
        assert pcm.size == source.samples == audio.size
        assert source.bytes == Path(source.path).stat().st_size
        assert source.rms == pytest.approx(np.sqrt(np.mean((pcm / 32767.0) ** 2)), rel=1e-3)
        assert source.active_seconds == 6.0
    # the streams are scaled together: their sum is as loud as the mixture, ratio kept at 2:1
    assert frame.gain == pytest.approx(level_gain(audio, np.stack([audio * 5, -audio * 2.5])))
    assert frame.sources[0].rms == pytest.approx(2 * frame.sources[1].rms, rel=1e-2)
    assert not ctx.outputs  # released: the gateway owns the files now
    assert (ctx.counters.items, ctx.counters.audio_in_s, ctx.counters.audio_out_s) == (1, 6.0, 12.0)


def test_the_overlap_report_is_the_gates_finding(media: MediaDir) -> None:
    # the fake's streams are exact opposites of each other: one voice twice, so no overlap
    frame, _ = _run(_handler(media)[0], media)
    assert frame.overlap.detected is False
    assert frame.overlap.basis == "stream_correlation"
    assert frame.overlap.segments == []
    assert frame.overlap.overlap_seconds == 0.0
    assert frame.overlap.median_correlation == pytest.approx(1.0, abs=1e-3)


def test_frames_survive_the_wire() -> None:
    frame = Separated(
        id="s",
        sources=[SeparatedSource(0, "/m/a.wav", 10, 64, 0.1, 1.5)],
        sample_rate=RATE,
        format="wav",
        duration_s=1.5,
        gain=0.25,
        overlap=OverlapReport(True, "stream_correlation", [OverlapSpan(0.5, 3.0)], 2.5, 3.0, 0.02),
        usage=AudioUsage(audio_seconds=1.5),
        timing=ComputeTiming(1.0, 2.0),
    )
    decoded = protocol.decode_event(protocol.encode_frame(frame)[4:])
    assert decoded == frame
    raw = json.loads(protocol.encode_frame(frame)[4:])
    assert raw["ev"] == "separated"
    assert raw["overlap"]["segments"] == [{"start": 0.5, "end": 3.0}]
    op = protocol.decode_op(b'{"op":"separate","id":"x","path":"/m/in.wav","speakers":2,"extra":1}')
    assert op == Separate(id="x", path="/m/in.wav", speakers=2)
    assert protocol.decode_op(b'{"op":"separate","id":"x","path":"/m/in.wav"}') == Separate(
        id="x", path="/m/in.wav"
    )


def test_describe_announces_the_capabilities(media: MediaDir) -> None:
    handler, _ = _handler(media, max_audio_seconds=120.0)
    described = handler.describe()
    assert described.model_bytes == 123
    caps = described.capabilities
    assert caps["operations"] == ["separate"]
    assert caps["max_concurrency"] == 1
    assert caps["separation"] == {
        "sample_rate": RATE,
        "speakers": 2,
        "max_audio_seconds": 120.0,
        "max_audio_bytes": ModalityOptions().max_audio_bytes,
        "formats": ["wav", "mp3"],
        "output_format": "wav",
        "window_seconds": 19.0,
        "overlap_gate": {
            "basis": "stream_correlation",
            "frame_seconds": separation_gate.FRAME_SECONDS,
            "active_db": separation_gate.ACTIVE_DB,
            "max_correlation": separation_gate.MAX_CORRELATION,
            "min_run_seconds": separation_gate.MIN_RUN_SECONDS,
        },
    }


def test_prepare_rejects_what_the_model_cannot_do(media: MediaDir) -> None:
    handler, _ = _handler(media)
    with pytest.raises(UnsupportedFeature, match="exactly 2 speakers"):
        handler.prepare(Separate(id="s", path=_wav(media), speakers=3))
    handler.prepare(Separate(id="s", path=_wav(media), speakers=2))
    with pytest.raises(UnsupportedMedia):
        handler.prepare(Separate(id="s", path=_not_audio(media)))
    with pytest.raises(AudioTooLarge):
        _handler(media, max_audio_bytes=10)[0].prepare(Separate(id="s", path=_wav(media)))


def _not_audio(media: MediaDir) -> str:
    path = media.root / "odd.bin"
    path.write_bytes(b"not audio at all, just bytes")
    return str(path)


def test_execute_rejects_empty_and_overlong_audio(media: MediaDir) -> None:
    empty, backend = _handler(media, samples=np.zeros(0, dtype=np.float32))
    with pytest.raises(InvalidMedia):
        _run(empty, media)
    assert backend.calls == 0
    long, backend = _handler(media, samples=noise(3.0, 1), max_audio_seconds=2.0)
    with pytest.raises(AudioTooLong):
        _run(long, media)
    assert backend.calls == 0


def test_a_cancelled_job_writes_nothing(media: MediaDir) -> None:
    handler, fake = _handler(media)
    ctx = JobContext(id="s", emit=lambda _: None, counters=Counters(), queue_ms=0.0)
    fake.after = ctx.cancel.set
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(Separate(id="s", path=_wav(media))), ctx)
    assert not ctx.outputs
    assert [p.name for p in media.root.iterdir()] == ["in.wav"]
    assert handler.cancelled(Prepared(id="s", data=None)) == Cancelled(id="s")


def test_cancelling_between_two_files_leaves_the_first_tracked_for_cleanup(
    media: MediaDir, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler, _ = _handler(media)
    ctx = JobContext(id="s", emit=lambda _: None, counters=Counters(), queue_ms=0.0)
    original = media.create_output

    def create(suffix: str) -> Any:
        made = original(suffix)
        ctx.cancel.set()
        return made

    monkeypatch.setattr(media, "create_output", create)
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(Separate(id="s", path=_wav(media))), ctx)
    assert len(ctx.outputs) == 1
    assert ctx.outputs[0].is_file()


def test_warm_up_runs_the_backend(media: MediaDir) -> None:
    handler, fake = _handler(media)
    handler.warm_up()
    assert fake.warm == 1


# --- kind, probe, loader -------------------------------------------------------------------------


def test_the_kind_comes_from_the_model_type(tmp_path: Path, tiny: Path) -> None:
    assert detect_kind(tiny) is Kind.SEPARATION
    assert detect_kind(tiny, "chat") is Kind.CHAT
    # a speech model card must not turn it into text-to-speech
    (tiny / "README.md").write_text("---\npipeline_tag: text-to-speech\n---\n")
    assert detect_kind(tiny) is Kind.SEPARATION


def test_separation_needs_a_media_directory(tiny: Path) -> None:
    with pytest.raises(ConfigError, match="--media-dir is required for kind separation"):
        parse_args(["--model", str(tiny), "--socket", str(tiny / "s")])


def test_probe_reports_capabilities_and_a_derived_scratch(
    tiny: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = run_probe(capsys, tiny)
    assert code == 0
    assert out["supported"] is True
    assert out["kind"] == "separation"
    caps = out["capabilities"]["separation"]
    cfg = SepformerConfig.from_dict(TINY)
    assert caps["speakers"] == 2
    assert caps["sample_rate"] == RATE
    assert caps["window_seconds"] == pytest.approx(
        cfg.window_samples(ModalityOptions().separation_window_bytes) / RATE, abs=1e-3
    )
    assert out["weights_bytes"] == (tiny / "model.safetensors").stat().st_size
    assert out["scratch_bytes"] == scratch_bytes(cfg, ModalityOptions())
    _, shorter = run_probe(capsys, tiny, "--max-audio-seconds", "60")
    assert 0 < shorter["scratch_bytes"] < out["scratch_bytes"]
    _, narrow = run_probe(capsys, tiny, "--separation-window-bytes", str(1 << 28))
    assert narrow["capabilities"]["separation"]["window_seconds"] <= caps["window_seconds"]


def test_probe_refuses_a_broken_config_and_missing_weights(
    tmp_path: Path, tiny: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tiny / "config.json").write_text(json.dumps({**TINY, "encoder_kernel_size": 5}))
    _, out = run_probe(capsys, tiny)
    assert out["supported"] is False
    assert "kernel_size" in out["reason"]
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "config.json").write_text(json.dumps(TINY))
    _, out = run_probe(capsys, empty)
    assert out["supported"] is False
    assert "safetensors" in out["reason"]


def test_probe_names_the_missing_extra(
    tiny: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(probe.importlib.util, "find_spec", lambda name: None)
    _, out = run_probe(capsys, tiny)
    assert out["supported"] is False
    assert "uv sync --extra audio" in out["reason"]


def test_probe_does_not_import_mlx(tiny: Path) -> None:
    code = (
        "import sys\n"
        "from silica_engine.cli import main\n"
        f"rc = main(['--probe', {str(tiny)!r}])\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in "
        "('mlx', 'mlx_lm', 'mlx_vlm', 'mlx_audio', 'torch', 'transformers')]\n"
        "sys.stderr.write('HEAVY=' + ','.join(heavy))\n"
        "sys.exit(rc)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr.strip() == "HEAVY="


def test_the_loader_builds_a_handler_from_a_folder(tiny: Path, media: MediaDir) -> None:
    cfg = EngineConfig(
        model=tiny, socket=tiny / "s", modality=ModalityOptions(media_dir=media.root)
    )
    handler = build_handler(cfg, Kind.SEPARATION)
    assert isinstance(handler, SeparationHandler)
    caps = handler.describe().capabilities["separation"]
    assert caps["speakers"] == 2
    assert handler.describe().model_bytes == (tiny / "model.safetensors").stat().st_size
    handler.warm_up()


# --- the converter -------------------------------------------------------------------------------


def _converter() -> ModuleType:
    path = Path(__file__).parent.parent / "tools" / "convert_sepformer.py"
    spec = importlib.util.spec_from_file_location("convert_sepformer", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _speechbrain_state(
    cfg: SepformerConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Random tensors under the names and shapes of SpeechBrain's three checkpoints."""
    rng = np.random.default_rng(0)

    def make(*shape: int) -> NDArray[np.float32]:
        return rng.normal(size=shape).astype(np.float32)

    n, f, k = cfg.channels, cfg.ffn_dim, cfg.kernel_size
    mask: dict[str, Any] = {
        "norm.weight": make(n),
        "norm.bias": make(n),
        "conv1d.weight": make(n, n, 1),
        "conv2d.weight": make(n * cfg.num_speakers, n, 1, 1),
        "conv2d.bias": make(n * cfg.num_speakers),
        "end_conv1x1.weight": make(n, n, 1),
        "prelu.weight": make(1),
        "output.0.weight": make(n, n, 1),
        "output.0.bias": make(n),
        "output_gate.0.weight": make(n, n, 1),
        "output_gate.0.bias": make(n),
    }
    for block in range(cfg.num_blocks):
        base = f"dual_mdl.{block}"
        for stack in ("intra", "inter"):
            mask[f"{base}.{stack}_norm.weight"] = make(n)
            mask[f"{base}.{stack}_norm.bias"] = make(n)
            mask[f"{base}.{stack}_mdl.pos_enc.pe"] = make(1, cfg.max_positions, n)
            mask[f"{base}.{stack}_mdl.mdl.norm.norm.weight"] = make(n)
            mask[f"{base}.{stack}_mdl.mdl.norm.norm.bias"] = make(n)
            for layer in range(cfg.num_layers):
                prefix = f"{base}.{stack}_mdl.mdl.layers.{layer}"
                shapes = {
                    "self_att.att.in_proj_weight": (3 * n, n),
                    "self_att.att.in_proj_bias": (3 * n,),
                    "self_att.att.out_proj.weight": (n, n),
                    "self_att.att.out_proj.bias": (n,),
                    "pos_ffn.ffn.0.weight": (f, n),
                    "pos_ffn.ffn.0.bias": (f,),
                    "pos_ffn.ffn.3.weight": (n, f),
                    "pos_ffn.ffn.3.bias": (n,),
                    "norm1.norm.weight": (n,),
                    "norm1.norm.bias": (n,),
                    "norm2.norm.weight": (n,),
                    "norm2.norm.bias": (n,),
                }
                for name, shape in shapes.items():
                    mask[f"{prefix}.{name}"] = make(*shape)
    return {"conv1d.weight": make(n, 1, k)}, mask, {"weight": make(n, 1, k)}


def test_converter_output_is_exactly_the_models_parameters() -> None:
    converter = _converter()
    cfg = SepformerConfig.from_dict(TINY)
    converted = converter.convert(*_speechbrain_state(cfg))
    model = Sepformer(cfg)
    expected = {name: tuple(value.shape) for name, value in tree_flatten(model.parameters())}
    assert {name: tuple(value.shape) for name, value in converted.items()} == expected


def test_converter_moves_tensors_into_the_mlx_layout() -> None:
    converter = _converter()
    cfg = SepformerConfig.from_dict(TINY)
    encoder, masknet, decoder = _speechbrain_state(cfg)
    out = converter.convert(encoder, masknet, decoder)
    np.testing.assert_array_equal(
        out["encoder.weight"], encoder["conv1d.weight"].transpose(0, 2, 1)
    )
    np.testing.assert_array_equal(out["decoder.weight"], decoder["weight"][:, 0, :].T)
    np.testing.assert_array_equal(out["masknet.proj.weight"], masknet["conv1d.weight"][:, :, 0])
    np.testing.assert_array_equal(
        out["masknet.blocks.1.inter.layers.1.qkv.weight"],
        masknet["dual_mdl.1.inter_mdl.mdl.layers.1.self_att.att.in_proj_weight"],
    )
    np.testing.assert_array_equal(
        out["masknet.blocks.0.intra.layers.0.ffn_out.weight"],
        masknet["dual_mdl.0.intra_mdl.mdl.layers.0.pos_ffn.ffn.3.weight"],
    )
    assert not any(".pe" in key for key in out)


def test_converter_refuses_tensors_it_does_not_know() -> None:
    converter = _converter()
    cfg = SepformerConfig.from_dict(TINY)
    encoder, masknet, decoder = _speechbrain_state(cfg)
    masknet["surprise.weight"] = np.zeros(1, dtype=np.float32)
    with pytest.raises(converter.ConversionError, match="surprise"):
        converter.convert(encoder, masknet, decoder)
    with pytest.raises(converter.ConversionError, match="one weight"):
        converter.convert({}, _speechbrain_state(cfg)[1], decoder)


HYPERPARAMS = """
sample_rate: 16000
num_spks: 2
Encoder: !new:speechbrain.lobes.models.dual_path.Encoder
  kernel_size: 4
  out_channels: 16
SBtfintra: !new:speechbrain.lobes.models.dual_path.SBTransformerBlock
  num_layers: 2
  d_model: 16
  nhead: 2
  d_ffn: 32
  dropout: 0
  use_positional_encoding: true
  norm_before: true
SBtfinter: !new:speechbrain.lobes.models.dual_path.SBTransformerBlock
  num_layers: 2
  d_model: 16
  nhead: 2
  d_ffn: 32
  dropout: 0
  use_positional_encoding: true
  norm_before: true
MaskNet: !new:speechbrain.lobes.models.dual_path.Dual_Path_Model
  num_spks: !ref <num_spks>
  in_channels: 16
  out_channels: 16
  num_layers: 2
  K: 8
  intra_model: !ref <SBtfintra>
  inter_model: !ref <SBtfinter>
  norm: ln
  linear_layer_after_inter_intra: false
  skip_around_intra: true
Decoder: !new:speechbrain.lobes.models.dual_path.Decoder
  in_channels: 16
  out_channels: 1
  kernel_size: 4
  stride: 2
  bias: false
"""


def test_converter_builds_the_config_the_runtime_reads(tmp_path: Path) -> None:
    converter = _converter()
    cfg = SepformerConfig.from_dict(TINY)
    converted = converter.convert(*_speechbrain_state(cfg))
    path = tmp_path / "hyperparams.yaml"
    path.write_text(HYPERPARAMS)
    config = converter.build_config(converter.read_hyperparams(path), converted)
    parsed = SepformerConfig.from_dict(config)
    assert parsed == SepformerConfig.from_dict(
        {**TINY, "max_positions": 2500, "license": "apache-2.0", "source": config["source"]}
    )
    path.write_text(HYPERPARAMS.replace("norm_before: true", "norm_before: false"))
    with pytest.raises(converter.ConversionError, match="norm_before"):
        converter.build_config(converter.read_hyperparams(path), converted)


def test_converter_writes_a_folder_the_runtime_loads(tmp_path: Path) -> None:
    converter = _converter()
    cfg = SepformerConfig.from_dict(TINY)
    converted = converter.convert(*_speechbrain_state(cfg))
    path = tmp_path / "hyperparams.yaml"
    path.write_text(HYPERPARAMS)
    config = converter.build_config(converter.read_hyperparams(path), converted)
    for dtype in ("float32", "float16"):
        dest = tmp_path / dtype
        size = converter.write_folder(dest, config, converted, dtype)
        assert size == (dest / "model.safetensors").stat().st_size
        model = load_sepformer(dest)
        assert model.compute_dtype == (mx.float32 if dtype == "float32" else mx.float16)
        assert detect_kind(dest) is Kind.SEPARATION
    float16 = (tmp_path / "float16" / "model.safetensors").stat().st_size
    assert float16 < (tmp_path / "float32" / "model.safetensors").stat().st_size * 0.6


# --- real weights --------------------------------------------------------------------------------


def _real_model() -> Path:
    path = models_root() / MODEL_NAME
    if not (path / "model.safetensors").is_file():
        pytest.skip(f"{path} is not present (set SILICA_MODELS_ROOT)")
    return path


def _bench() -> Path:
    path = Path(os.environ.get("SILICA_SEPARATION_DATA") or "<set SILICA_SEPARATION_DATA>")
    if not (path / "data").is_dir():
        pytest.skip("set SILICA_SEPARATION_DATA to the sep-bench folder")
    return path


def _wav_samples(path: Path) -> Audio:
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 1, 2)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return (pcm / 32768.0).astype(np.float32)


def _si_sdr(estimate: Audio, target: Audio) -> float:
    estimate = estimate - estimate.mean()
    target = target - target.mean()
    projection = (estimate @ target) / (target @ target) * target
    noise_part = estimate - projection
    return float(10 * np.log10((projection @ projection) / (noise_part @ noise_part)))


def test_real_probe_and_capabilities(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run_probe(capsys, _real_model())
    assert code == 0
    assert out["kind"] == "separation"
    assert out["supported"] is True
    caps = out["capabilities"]["separation"]
    assert (caps["sample_rate"], caps["speakers"]) == (RATE, 2)
    assert 10.0 < caps["window_seconds"] < 20.0
    assert out["scratch_bytes"] > 0


@pytest.mark.parametrize("clip", ["lib0", "p1_full_eq", "p1_partial3", "p2_full_m6_opus"])
def test_real_output_matches_the_pytorch_reference(clip: str) -> None:
    """The reference WAVs of sep-bench are SpeechBrain's own output (PyTorch, MPS) written as
    16-bit PCM, clipped at full scale: compare the samples that were not clipped."""
    bench = _bench()
    backend = sepformer_backend.SepformerBackend.load(_real_model(), 1 << 30)
    mixture = _wav_samples(bench / "data" / f"{clip}.wav")
    estimates = backend.separate(mixture, lambda: None)
    references = [
        _wav_samples(bench / "out" / "sepformer-whamr16k" / f"{clip}_{i}.wav") for i in (0, 1)
    ]
    for index, reference in enumerate(references):
        free = np.abs(reference) < 0.999
        assert free.mean() > 0.5
        assert _si_sdr(estimates[index][free], reference[free]) > 40.0


def test_real_gate_separates_overlap_from_turns() -> None:
    bench = _bench()
    backend = sepformer_backend.SepformerBackend.load(_real_model(), 1 << 30)
    expected = {
        "p1_full_eq": True,
        "p2_full_m6_opus": True,
        "lib3": True,
        "lib5_opus": True,
        "p1_partial3": True,
        "p2_partial3_opus": True,
        "p1_seq": False,
        "p2_seq_opus": False,
        "p1_daniel": False,
        "p2_samantha": False,
    }
    for clip, overlap in expected.items():
        mixture = _wav_samples(bench / "data" / f"{clip}.wav")
        report = separation_gate.analyse_overlap(backend.separate(mixture, lambda: None), RATE)
        assert report.detected is overlap, (clip, report)


def test_real_windows_agree_with_one_pass_and_keep_the_speakers_apart() -> None:
    bench = _bench()
    folder = _real_model()
    names = ["p1_daniel", "p2_daniel", "enr_daniel", "p1_daniel", "p2_daniel"]
    others = ["p1_samantha", "enr_samantha", "p2_samantha", "p1_samantha", "enr_samantha"]
    first = np.concatenate([_wav_samples(bench / "data" / f"{n}.wav") for n in names])
    second = np.concatenate([_wav_samples(bench / "data" / f"{n}.wav") for n in others])
    total = min(first.size, second.size)
    mixture = first[:total] + 0.7 * second[:total]
    whole = sepformer_backend.SepformerBackend.load(folder, 1 << 40).separate(mixture, lambda: None)
    windowed_backend = sepformer_backend.SepformerBackend.load(folder, int(0.4 * (1 << 30)))
    assert windowed_backend.windowing.size < total // 3
    windowed = windowed_backend.separate(mixture, lambda: None)
    for index in (0, 1):
        assert (
            _si_sdr(windowed[index], whole[index]) > 15.0
        )  # the same speaker, window after window
        assert _si_sdr(windowed[index], whole[1 - index]) < 0.0


def test_real_handler_end_to_end(tmp_path: Path) -> None:
    bench = _bench()
    root = tmp_path / "media"
    root.mkdir(mode=0o700)
    source = bench / "data" / "p1_full_eq.wav"
    (root / "in.wav").write_bytes(source.read_bytes())
    cfg = EngineConfig(
        model=_real_model(), socket=tmp_path / "s", modality=ModalityOptions(media_dir=root)
    )
    handler = build_handler(cfg, Kind.SEPARATION)
    handler.warm_up()
    frames: list[Any] = []
    ctx = JobContext(id="r", emit=frames.append, counters=Counters(), queue_ms=0.0)
    handler.execute(handler.prepare(Separate(id="r", path=str(root / "in.wav"))), ctx)
    (frame,) = frames
    assert isinstance(frame, Separated)
    assert frame.overlap.detected is True
    assert msgspec.json.decode(msgspec.json.encode(frame))["sources"][0]["speaker"] == 0
    for src in frame.sources:
        pcm = _wav_samples(Path(src.path))
        assert pcm.size == src.samples
        assert np.abs(pcm).max() < 1.0
        assert src.rms > 0.01

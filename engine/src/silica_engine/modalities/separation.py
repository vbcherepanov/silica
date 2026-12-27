"""Speech separation: decode the upload, split the mixture into one stream per speaker, report
whether the speakers really overlapped, and return each stream as a WAV file."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities import separation_gate
from silica_engine.modalities.base import Description, JobContext, Prepared
from silica_engine.modalities.capabilities import (
    OVERLAP_GATE_BASIS,
    accepted_audio_formats,
    separation_capabilities,
)
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    InvalidMedia,
    UnsupportedFeature,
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
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.media import (
    MediaDir,
    check_audio_bytes,
    require_format,
    sniff_audio,
    to_pcm16,
    write_wav,
)
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.sepformer_config import SepformerConfig

OUTPUT_FORMAT: Final = "wav"
# Samples stay below full scale after the level is restored, so 16-bit PCM never clips.
PEAK_CEILING: Final = 0.99
PCM_BYTES_PER_SAMPLE: Final = 2
FLOAT_BYTES_PER_SAMPLE: Final = 4
# Host-side copies of one sample of a long request: the decoded input, the stitched estimates
# (sum and weights, then the normalised result), and the float32 and int16 copies made while
# one stream becomes PCM.
PCM_COPY_BYTES: Final = 3 * FLOAT_BYTES_PER_SAMPLE
Samples = NDArray[np.float32]
Checkpoint = Callable[[], None]
AudioReader = Callable[[str, int, float], Samples]


@dataclass(frozen=True, slots=True)
class SeparationFeatures:
    """What a backend can do; becomes `capabilities.separation` plus `backend` and `device`."""

    name: str
    device: str
    sample_rate: int
    speakers: int
    window_seconds: float


class SeparationBackend(Protocol):
    features: SeparationFeatures

    def warm_up(self) -> None: ...

    def separate(self, audio: Samples, checkpoint: Checkpoint) -> Samples:
        """[speakers, samples] estimates, as long as `audio`. The scale of the estimates is the
        model's own. Raises whatever `checkpoint` raises (JobCancelled) when cancelled."""
        ...


def gate_capabilities() -> dict[str, Any]:
    return {
        "basis": OVERLAP_GATE_BASIS,
        "frame_seconds": separation_gate.FRAME_SECONDS,
        "active_db": separation_gate.ACTIVE_DB,
        "max_correlation": separation_gate.MAX_CORRELATION,
        "min_run_seconds": separation_gate.MIN_RUN_SECONDS,
    }


def sepformer_features(
    cfg: SepformerConfig, window_bytes: int, name: str, device: str
) -> SeparationFeatures:
    window = cfg.window_samples(window_bytes)
    return SeparationFeatures(
        name, device, cfg.sample_rate, cfg.num_speakers, window / cfg.sample_rate
    )


def separation_capabilities_of(
    features: SeparationFeatures, options: ModalityOptions, formats: tuple[str, ...]
) -> dict[str, Any]:
    return separation_capabilities(
        sample_rate=features.sample_rate,
        speakers=features.speakers,
        window_seconds=features.window_seconds,
        formats=formats,
        options=options,
        gate=gate_capabilities(),
        backend=features.name,
        device=features.device,
    )


def scratch_bytes(cfg: SepformerConfig, options: ModalityOptions) -> int:
    """Working memory of a request at the limits: host copies of the longest audio, plus the
    passes of the model, with their buffer cache, over windows of the size that fits the budget."""
    samples = int(options.max_audio_seconds * cfg.sample_rate)
    per_sample = (2 * cfg.num_speakers + 2) * FLOAT_BYTES_PER_SAMPLE + PCM_COPY_BYTES
    window = min(samples, cfg.window_samples(options.separation_window_bytes))
    return samples * per_sample + cfg.footprint_bytes(window)


def level_gain(mixture: Samples, estimates: Samples) -> float:
    """One gain for every stream. The model's output level is arbitrary (its loss ignores
    scale), so the streams are scaled until their sum is as loud as the mixture, which keeps
    their levels relative to each other; and never so loud that PCM16 would clip."""
    mixture_rms = float(np.sqrt(np.mean(np.square(mixture, dtype=np.float64))))
    summed_rms = float(np.sqrt(np.mean(np.square(estimates.sum(axis=0, dtype=np.float64)))))
    peak = float(np.abs(estimates).max())
    gain = mixture_rms / summed_rms if summed_rms > 0.0 and mixture_rms > 0.0 else 1.0
    return min(gain, PEAK_CEILING / peak) if peak > 0.0 else gain


@dataclass(frozen=True, slots=True)
class SeparateJob:
    path: str


class SeparationHandler:
    kind: ClassVar[Kind] = Kind.SEPARATION
    ops: ClassVar[tuple[type, ...]] = (Separate,)

    def __init__(
        self,
        *,
        backend: SeparationBackend,
        media: MediaDir,
        options: ModalityOptions,
        model_bytes: int,
        read_audio: AudioReader | None = None,
        formats: tuple[str, ...] | None = None,
    ) -> None:
        self._backend = backend
        self._media = media
        self._options = options
        self._model_bytes = model_bytes
        self._read_audio = read_audio or _decode
        self._formats = formats if formats is not None else accepted_audio_formats()

    def describe(self) -> Description:
        return Description(
            model_bytes=self._model_bytes,
            capabilities=separation_capabilities_of(
                self._backend.features, self._options, self._formats
            ),
        )

    def warm_up(self) -> None:
        """Run the model once on noise: the first real request is then fast."""
        self._backend.warm_up()

    def prepare(self, op: Separate) -> Prepared[SeparateJob]:
        speakers = self._backend.features.speakers
        if op.speakers is not None and op.speakers != speakers:
            raise UnsupportedFeature(f"this model separates exactly {speakers} speakers")
        file = self._media.open_input(
            op.path, too_large=AudioTooLarge, max_bytes=self._options.max_audio_bytes
        )
        check_audio_bytes(file, self._options.max_audio_bytes)
        require_format(sniff_audio(file.head), self._formats)
        return Prepared(id=op.id, data=SeparateJob(str(file.path)))

    def execute(self, job: Prepared[SeparateJob], ctx: JobContext) -> None:
        features = self._backend.features
        rate = features.sample_rate
        limit = self._options.max_audio_seconds
        # Decoding one second past the limit tells an overlong file from one exactly at it.
        audio = self._read_audio(job.data.path, rate, limit + 1.0)
        if audio.size == 0:
            raise InvalidMedia("the audio file holds no samples")
        duration = audio.size / rate
        if duration > limit:
            raise AudioTooLong(f"audio is longer than the limit of {limit:g} seconds")
        ctx.checkpoint()
        estimates = self._backend.separate(audio, ctx.checkpoint)
        if estimates.shape != (features.speakers, audio.size):
            raise RuntimeError(f"backend returned estimates of shape {estimates.shape}")
        analysis = separation_gate.analyse_overlap(estimates, rate)
        gain = level_gain(audio, estimates)
        written = self._write(estimates * np.float32(gain), analysis, rate, ctx)
        sources = [source for source, _ in written]
        ctx.counters.items += 1
        ctx.counters.audio_in_s += duration
        ctx.counters.audio_out_s += duration * features.speakers
        ctx.emit(
            Separated(
                id=job.id,
                sources=sources,
                sample_rate=rate,
                format=OUTPUT_FORMAT,
                duration_s=round(duration, 3),
                gain=gain,
                overlap=OverlapReport(
                    detected=analysis.detected,
                    basis=OVERLAP_GATE_BASIS,
                    segments=[OverlapSpan(start, end) for start, end in analysis.segments],
                    overlap_seconds=analysis.overlap_seconds,
                    both_active_seconds=analysis.both_active_seconds,
                    median_correlation=analysis.median_correlation,
                ),
                usage=AudioUsage(audio_seconds=round(duration, 3)),
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=ctx.elapsed_ms()),
            )
        )
        for _, path in written:
            ctx.release_output(path)

    def _write(
        self,
        streams: Samples,
        analysis: separation_gate.OverlapAnalysis,
        rate: int,
        ctx: JobContext,
    ) -> list[tuple[SeparatedSource, Path]]:
        written: list[tuple[SeparatedSource, Path]] = []
        for speaker, stream in enumerate(streams):
            ctx.checkpoint()
            pcm = to_pcm16(stream)
            path, fd = self._media.create_output(f".{OUTPUT_FORMAT}")
            ctx.track_output(path)
            write_wav(fd, pcm, rate)
            source = SeparatedSource(
                speaker=speaker,
                path=str(path),
                samples=len(pcm) // PCM_BYTES_PER_SAMPLE,
                bytes=path.stat().st_size,
                rms=float(np.sqrt(np.mean(np.square(np.clip(stream, -1.0, 1.0))))),
                active_seconds=analysis.active_seconds[speaker],
            )
            written.append((source, path))
        return written

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)


def _decode(path: str, sample_rate: int, max_seconds: float) -> Samples:
    from silica_engine.modalities.asr import read_audio_file  # noqa: PLC0415

    return read_audio_file(path, sample_rate, max_seconds)

"""Speech to text: decode the uploaded file, hand the samples to an ASR backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.base import Description, JobContext, Prepared
from silica_engine.modalities.capabilities import accepted_audio_formats, asr_capabilities
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    InvalidMedia,
    InvalidRequest,
    UnsupportedFeature,
    UnsupportedLanguage,
)
from silica_engine.modalities.frames import (
    Cancelled,
    ComputeTiming,
    Segment,
    Transcribe,
    Transcript,
)
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.media import MediaDir, check_audio_bytes, require_format, sniff_audio
from silica_engine.modalities.options import ModalityOptions

MAX_PROMPT_CHARS: Final = 1000
TASK_TRANSCRIBE: Final = "transcribe"
TASK_TRANSLATE: Final = "translate"
AudioReader = Callable[[str, int, float], NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class AsrFeatures:
    """What a backend can do; becomes `capabilities.asr` plus `backend` and `device`."""

    name: str
    device: str
    sample_rate: int
    languages: tuple[str, ...]
    language_detection: bool
    timestamps: bool
    word_timestamps: bool
    tasks: tuple[str, ...]
    prompt: bool


@dataclass(frozen=True, slots=True)
class AsrRequest:
    language: str | None
    task: str
    prompt: str | None
    timestamps: bool
    word_timestamps: bool


@dataclass(frozen=True, slots=True)
class Transcription:
    text: str
    language: str | None
    segments: list[Segment]


class AsrBackend(Protocol):
    features: AsrFeatures

    def warm_up(self) -> None: ...

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Callable[[], None]
    ) -> Transcription:
        """Raises whatever `checkpoint` raises (JobCancelled) when the job was cancelled."""
        ...


def read_audio_file(path: str, sample_rate: int, max_seconds: float) -> NDArray[np.float32]:
    """Decode to mono float32 at `sample_rate`, reading at most `max_seconds` of the file."""
    from mlx_audio.audio_io import read  # noqa: PLC0415 - optional extra

    try:
        samples, _ = read(
            path, dtype="float32", sample_rate=sample_rate, nchannels=1, duration=max_seconds
        )
    except Exception as exc:
        raise InvalidMedia(f"audio cannot be decoded: {type(exc).__name__}: {exc}") from exc
    return np.asarray(samples, dtype=np.float32).reshape(-1)


@dataclass(frozen=True, slots=True)
class AsrJob:
    path: str
    request: AsrRequest


class AsrHandler:
    kind: ClassVar[Kind] = Kind.ASR
    ops: ClassVar[tuple[type, ...]] = (Transcribe,)

    def __init__(
        self,
        *,
        backend: AsrBackend,
        media: MediaDir,
        options: ModalityOptions,
        model_bytes: int,
        read_audio: AudioReader = read_audio_file,
        formats: tuple[str, ...] | None = None,
    ) -> None:
        self._backend = backend
        self._media = media
        self._options = options
        self._model_bytes = model_bytes
        self._read_audio = read_audio
        self._formats = formats if formats is not None else accepted_audio_formats()

    def describe(self) -> Description:
        f = self._backend.features
        return Description(
            model_bytes=self._model_bytes,
            capabilities=asr_capabilities(
                sample_rate=f.sample_rate,
                languages=f.languages,
                language_detection=f.language_detection,
                timestamps=f.timestamps,
                word_timestamps=f.word_timestamps,
                tasks=f.tasks,
                prompt=f.prompt,
                formats=self._formats,
                options=self._options,
                backend=f.name,
                device=f.device,
            ),
        )

    def warm_up(self) -> None:
        """Run the backend once on silence: the first real request is then fast."""
        self._backend.warm_up()

    def prepare(self, op: Transcribe) -> Prepared[AsrJob]:
        f = self._backend.features
        word = op.word_timestamps
        if word and not f.word_timestamps:
            raise UnsupportedFeature("this model does not produce word timestamps")
        if op.timestamps and not f.timestamps:
            raise UnsupportedFeature("this model does not produce timestamps")
        if op.task not in (TASK_TRANSCRIBE, TASK_TRANSLATE):
            raise InvalidRequest(f"task must be {TASK_TRANSCRIBE!r} or {TASK_TRANSLATE!r}")
        if op.task not in f.tasks:
            raise UnsupportedFeature(
                f"this model cannot {op.task}; it supports: {', '.join(f.tasks)}"
            )
        prompt = op.prompt.strip() if op.prompt else None
        if prompt:
            if not f.prompt:
                raise UnsupportedFeature("this model does not accept a prompt")
            if len(prompt) > MAX_PROMPT_CHARS:
                raise InvalidRequest(f"prompt is longer than {MAX_PROMPT_CHARS} characters")
        language = (
            op.language.strip().lower().replace("_", "-").split("-")[0] if op.language else None
        )
        if language and f.languages and language not in f.languages:
            raise UnsupportedLanguage(
                f"language {op.language!r} is not served; supported: {', '.join(f.languages)}"
            )
        file = self._media.open_input(
            op.path, too_large=AudioTooLarge, max_bytes=self._options.max_audio_bytes
        )
        check_audio_bytes(file, self._options.max_audio_bytes)
        require_format(sniff_audio(file.head), self._formats)
        request = AsrRequest(
            language=language,
            task=op.task,
            prompt=prompt or None,
            timestamps=op.timestamps or word,
            word_timestamps=word,
        )
        return Prepared(id=op.id, data=AsrJob(str(file.path), request))

    def execute(self, job: Prepared[AsrJob], ctx: JobContext) -> None:
        request = job.data.request
        rate = self._backend.features.sample_rate
        limit = self._options.max_audio_seconds
        # Decoding one second past the limit tells an overlong file from one exactly at it.
        samples = self._read_audio(job.data.path, rate, limit + 1.0)
        if samples.size == 0:
            raise InvalidMedia("the audio file holds no samples")
        duration = samples.size / rate
        if duration > limit:
            raise AudioTooLong(f"audio is longer than the limit of {limit:g} seconds")
        ctx.checkpoint()
        result = self._backend.transcribe(samples, request, ctx.checkpoint)
        ctx.counters.items += 1
        ctx.counters.audio_in_s += duration
        ctx.emit(
            Transcript(
                id=job.id,
                text=result.text.strip(),
                language=result.language,
                duration_s=round(duration, 3),
                segments=result.segments if request.timestamps else [],
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=ctx.elapsed_ms()),
            )
        )

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)

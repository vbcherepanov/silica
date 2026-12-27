"""Speech to text: decode the uploaded file, hand the samples to an ASR backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.base import Description, JobContext, Prepared, RowDone
from silica_engine.modalities.capabilities import accepted_audio_formats, asr_capabilities
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    InvalidMedia,
    InvalidRequest,
    UnsupportedFeature,
    UnsupportedLanguage,
    UnsupportedSampleRate,
)
from silica_engine.modalities.frames import (
    LIVE_FOLLOW_UP_TYPES,
    Cancelled,
    ComputeTiming,
    Segment,
    Transcribe,
    TranscribeAppend,
    TranscribeClose,
    TranscribeCommit,
    TranscribeOpen,
    Transcript,
)
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.live import LiveBackend, LiveOpenJob, LiveOptions, LiveService
from silica_engine.modalities.live_features import LiveFeatures, live_features
from silica_engine.modalities.media import MediaDir, check_audio_bytes, require_format, sniff_audio
from silica_engine.modalities.options import ModalityOptions

MAX_PROMPT_CHARS: Final = 1000
TASK_TRANSCRIBE: Final = "transcribe"
TASK_TRANSLATE: Final = "translate"
LANGUAGE_AUTO: Final = "auto"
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
    ops: ClassVar[tuple[type, ...]] = (Transcribe, TranscribeOpen, *LIVE_FOLLOW_UP_TYPES)
    follow_ups: ClassVar[tuple[type, ...]] = LIVE_FOLLOW_UP_TYPES

    def __init__(
        self,
        *,
        backend: AsrBackend,
        media: MediaDir,
        options: ModalityOptions,
        model_bytes: int,
        read_audio: AudioReader = read_audio_file,
        formats: tuple[str, ...] | None = None,
        live: LiveBackend | None = None,
    ) -> None:
        self._backend = backend
        self._media = media
        self._options = options
        self._model_bytes = model_bytes
        self._read_audio = read_audio
        self._formats = formats if formats is not None else accepted_audio_formats()
        self._live: LiveService | None = None
        if live is not None:
            features = live_features(live.info, backend.features.sample_rate, options)
            self._live = LiveService(live, features)

    @property
    def live_features(self) -> LiveFeatures | None:
        return self._live.features if self._live is not None else None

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
                live=self.live_features,
            ),
        )

    def warm_up(self) -> None:
        """Run the backend once on silence: the first real request is then fast."""
        self._backend.warm_up()
        if self._live is not None:
            self._live.warm_up()

    def prepare(self, op: Transcribe | TranscribeOpen) -> Prepared[AsrJob | LiveOpenJob]:
        if isinstance(op, TranscribeOpen):
            return self._prepare_live(op)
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

    def _prepare_live(self, op: TranscribeOpen) -> Prepared[LiveOpenJob]:
        live = self._live
        if live is None:
            raise UnsupportedFeature("this model does not serve live transcription")
        features = live.features
        if op.sample_rate != features.sample_rate:
            raise UnsupportedSampleRate(
                f"sample_rate {op.sample_rate} is not supported; live input must be "
                f"{features.sample_rate} Hz mono PCM16"
            )
        language = self._live_language(op.language)
        delay = op.delay_ms if op.delay_ms is not None else features.default_delay_ms
        if op.delay_ms is not None and op.delay_ms not in features.delays_ms:
            choice = (
                f"one of {list(features.delays_ms)}"
                if features.delays_ms
                else "left out: this model has no selectable delay"
            )
            raise UnsupportedFeature(
                f"delay_ms {op.delay_ms} is not available; it must be {choice}"
            )
        return live.prepare(op, LiveOptions(language=language, delay_ms=delay))

    def _live_language(self, requested: str | None) -> str | None:
        """The language code of a live session; `auto` and no language both ask for detection."""
        if not requested or requested.strip().lower() == LANGUAGE_AUTO:
            return None
        code = requested.strip().lower().replace("_", "-").split("-")[0]
        languages = self._backend.features.languages
        if languages and code not in languages:
            raise UnsupportedLanguage(
                f"language {requested!r} is not served; supported: {', '.join(languages)}"
            )
        return code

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
        if isinstance(job.data, LiveOpenJob) and self._live is not None:
            self._live.forget(job.id)
        return Cancelled(id=job.id)

    # --- live sessions (SessionHandler) --------------------------------------------------------

    def bind_wake(self, wake: Callable[[], None]) -> None:
        if self._live is not None:
            self._live.bind_wake(wake)

    def follow_up(self, op: TranscribeAppend | TranscribeCommit | TranscribeClose) -> None:
        if self._live is None:
            raise UnsupportedFeature("this model does not serve live transcription")
        self._live.follow_up(op)

    def is_row(self, job: Prepared[Any]) -> bool:
        return isinstance(job.data, LiveOpenJob)

    def has_room(self) -> bool:
        return self._live is not None and self._live.has_room()

    def active(self) -> int:
        return self._live.active() if self._live is not None else 0

    def runnable(self) -> int:
        return self._live.runnable() if self._live is not None else 0

    def start(self, job: Prepared[Any], ctx: JobContext) -> bool:
        if self._live is None:
            raise UnsupportedFeature("this model does not serve live transcription")
        return self._live.start(job, ctx)

    def step(self) -> list[RowDone]:
        return self._live.step() if self._live is not None else []

    def abort(self) -> list[str]:
        return self._live.abort() if self._live is not None else []

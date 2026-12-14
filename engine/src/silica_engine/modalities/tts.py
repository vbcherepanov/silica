"""Text to speech: synthesise with a backend, deliver PCM16 as a file or as appended chunks."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.base import Description, JobContext, Prepared
from silica_engine.modalities.capabilities import TTS_FORMATS as FORMATS
from silica_engine.modalities.capabilities import (
    accepted_audio_formats,
    tts_capabilities,
    voice_cloning_capabilities,
)
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    InputTooLong,
    InvalidMedia,
    InvalidRequest,
    UnknownVoice,
    UnsupportedFeature,
)
from silica_engine.modalities.frames import (
    AudioChunk,
    AudioEnd,
    AudioStart,
    Cancelled,
    ComputeTiming,
    Speak,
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

FORMAT_WAV: Final = "wav"
FORMAT_PCM16: Final = "pcm16"
BYTES_PER_SAMPLE: Final = 2
WARMUP_TEXT: Final = "Hello."
WARMUP_SEED: Final = 0
WARMUP_NOISE: Final = 0.02
MAX_INSTRUCT_CHARS: Final = 500
MAX_REFERENCE_TEXT_CHARS: Final = 1000
HASH_BLOCK_BYTES: Final = 1 << 20
REFERENCE_OPTIONAL: Final = "optional"
REFERENCE_REQUIRED: Final = "required"
REFERENCE_IGNORED: Final = "ignored"
AudioReader = Callable[[str, int, float], NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class VoiceCloning:
    """How a backend uses a reference recording."""

    reference_text: str
    reference_required: bool = False


@dataclass(frozen=True, slots=True)
class Reference:
    """A decoded voice sample; `key` identifies its content so backends can cache by it."""

    samples: NDArray[np.float32]
    text: str | None
    key: str


class TtsBackend(Protocol):
    sample_rate: int
    voices: tuple[str, ...]
    default_voice: str
    languages: tuple[str, ...]
    speed_range: tuple[float, float]
    voices_by_language: dict[str, list[str]]
    instructions: bool
    voice_cloning: VoiceCloning | None

    def resolve_language(self, language: str | None, voice: str) -> str:
        """The backend's own code for the request; raises UnsupportedLanguage."""
        ...

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        language: str,
        *,
        instruct: str | None = None,
        reference: Reference | None = None,
    ) -> Iterator[NDArray[np.floating[Any]]]:
        """Mono float samples in [-1, 1] at `sample_rate`, one array per spoken piece.

        `reference` is decoded at `sample_rate`; `voice` is empty when a reference is given."""
        ...


@dataclass(frozen=True, slots=True)
class SpeakJob:
    text: str
    voice: str
    speed: float
    language: str
    stream: bool
    format: str
    instruct: str | None = None
    reference_path: str | None = None
    reference_text: str | None = None


class TtsHandler:
    kind: ClassVar[Kind] = Kind.TTS
    ops: ClassVar[tuple[type, ...]] = (Speak,)

    def __init__(
        self,
        *,
        backend: TtsBackend,
        media: MediaDir,
        options: ModalityOptions,
        model_bytes: int,
        read_audio: AudioReader | None = None,
    ) -> None:
        self._read_audio = read_audio or _decode_reference
        self._backend = backend
        self._media = media
        self._options = options
        self._model_bytes = model_bytes

    def describe(self) -> Description:
        backend = self._backend
        return Description(
            model_bytes=self._model_bytes,
            capabilities=tts_capabilities(
                sample_rate=backend.sample_rate,
                voices=backend.voices,
                default_voice=backend.default_voice,
                languages=backend.languages,
                speed_range=backend.speed_range,
                options=self._options,
                voices_by_language=backend.voices_by_language,
                instructions=backend.instructions,
                voice_cloning=(
                    voice_cloning_capabilities(
                        self._options,
                        reference_text=backend.voice_cloning.reference_text,
                        reference_required=backend.voice_cloning.reference_required,
                    )
                    if backend.voice_cloning
                    else None
                ),
            ),
        )

    def warm_up(self) -> None:
        """Synthesise one short phrase and drop it, so the first request does not pay for setup."""
        backend = self._backend
        voice = backend.default_voice
        language = backend.resolve_language(None, voice)
        reference = None
        cloning = backend.voice_cloning
        if cloning is not None and cloning.reference_required:
            reference = _warm_up_reference(backend.sample_rate, cloning)
        for _ in backend.synthesize(WARMUP_TEXT, voice, 1.0, language, reference=reference):
            pass

    def prepare(self, op: Speak) -> Prepared[SpeakJob]:
        backend = self._backend
        text = op.text.strip()
        if not text:
            raise InvalidRequest("text is empty")
        if len(text) > self._options.max_tts_chars:
            raise InputTooLong(
                f"text is {len(text)} characters; the limit is {self._options.max_tts_chars}"
            )
        cloning = backend.voice_cloning
        if op.reference_audio is not None and cloning is None:
            raise UnsupportedFeature("this model cannot clone a voice from a reference recording")
        if op.instruct and not backend.instructions:
            raise UnsupportedFeature("this model does not take style instructions")
        instruct = op.instruct.strip() if op.instruct else None
        if instruct and len(instruct) > MAX_INSTRUCT_CHARS:
            raise InvalidRequest(f"instruct is longer than {MAX_INSTRUCT_CHARS} characters")
        reference_text = op.reference_text.strip() if op.reference_text else None
        if reference_text and len(reference_text) > MAX_REFERENCE_TEXT_CHARS:
            raise InvalidRequest(
                f"reference_text is longer than {MAX_REFERENCE_TEXT_CHARS} characters"
            )
        reference_path = self._check_reference(op, cloning, reference_text)
        if reference_path is not None:
            voice = ""
        else:
            voice = op.voice or backend.default_voice
            if voice not in backend.voices:
                raise UnknownVoice(f"unknown voice {voice!r}")
        low, high = backend.speed_range
        speed = 1.0 if op.speed is None else op.speed
        if not low <= speed <= high:
            raise InvalidRequest(f"speed must be within {low:g}..{high:g}")
        if op.format not in FORMATS:
            raise InvalidRequest(f"format must be one of {', '.join(FORMATS)}")
        if op.stream and op.format != FORMAT_PCM16:
            raise InvalidRequest("streaming supports only format pcm16")
        language = backend.resolve_language(op.language, voice)
        job = SpeakJob(
            text,
            voice,
            speed,
            language,
            op.stream,
            op.format,
            instruct or None,
            reference_path,
            reference_text if cloning and cloning.reference_text != REFERENCE_IGNORED else None,
        )
        return Prepared(id=op.id, data=job)

    def _check_reference(
        self, op: Speak, cloning: VoiceCloning | None, reference_text: str | None
    ) -> str | None:
        if op.reference_audio is None:
            if cloning is not None and cloning.reference_required:
                raise InvalidRequest("this model needs reference_audio on every request")
            if op.reference_text:
                raise InvalidRequest("reference_text needs reference_audio")
            return None
        if cloning is None:
            raise UnsupportedFeature("this model cannot clone a voice from a reference recording")
        if op.voice:
            raise InvalidRequest("send either voice or reference_audio, not both")
        if cloning.reference_text == REFERENCE_REQUIRED and not reference_text:
            raise InvalidRequest("this model needs reference_text with reference_audio")
        file = self._media.open_input(
            op.reference_audio, too_large=AudioTooLarge, max_bytes=self._options.max_audio_bytes
        )
        check_audio_bytes(file, self._options.max_audio_bytes)
        require_format(sniff_audio(file.head), accepted_audio_formats())
        return str(file.path)

    def execute(self, job: Prepared[SpeakJob], ctx: JobContext) -> None:
        request = job.data
        started = time.perf_counter()
        reference = self._load_reference(request)
        pieces = self._backend.synthesize(
            request.text,
            request.voice,
            request.speed,
            request.language,
            instruct=request.instruct,
            reference=reference,
        )
        if request.stream:
            path, samples, size = self._stream(job.id, pieces, ctx)
        else:
            path, samples, size = self._whole(pieces, request.format, ctx)
        rate = self._backend.sample_rate
        duration = samples / rate
        compute_s = time.perf_counter() - started
        ctx.counters.items += 1
        ctx.counters.chars += len(request.text)
        ctx.counters.audio_out_s += duration
        ctx.release_output(path)
        ctx.emit(
            AudioEnd(
                id=job.id,
                path=str(path),
                format=FORMAT_PCM16 if request.stream else request.format,
                sample_rate=rate,
                samples=samples,
                bytes=size,
                duration_s=round(duration, 3),
                chars=len(request.text),
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=compute_s * 1000.0),
                rtf=round(compute_s / duration, 4) if duration > 0 else 0.0,
            )
        )

    def _load_reference(self, request: SpeakJob) -> Reference | None:
        if request.reference_path is None:
            return None
        o = self._options
        samples = self._read_audio(
            request.reference_path, self._backend.sample_rate, o.max_reference_seconds + 1.0
        )
        seconds = samples.size / self._backend.sample_rate
        if seconds > o.max_reference_seconds:
            raise AudioTooLong(
                f"reference_audio is longer than the limit of {o.max_reference_seconds:g} seconds"
            )
        if seconds < o.min_reference_seconds:
            raise InvalidMedia(
                f"reference_audio is shorter than the minimum of {o.min_reference_seconds:g} s"
            )
        return Reference(samples, request.reference_text, _file_key(request.reference_path))

    def _stream(
        self, request_id: str, pieces: Iterator[NDArray[np.floating[Any]]], ctx: JobContext
    ) -> tuple[Path, int, int]:
        path, fd = self._media.create_output(".pcm")
        ctx.track_output(path)
        samples = 0
        size = 0
        try:
            ctx.emit(
                AudioStart(id=request_id, path=str(path), sample_rate=self._backend.sample_rate)
            )
            ctx.release_output(path)  # announced: from here on the gateway owns the file
            for seq, piece in enumerate(pieces):
                ctx.checkpoint()
                pcm = to_pcm16(piece)
                _write_all(fd, pcm)
                ctx.emit(
                    AudioChunk(
                        id=request_id,
                        seq=seq,
                        offset=size,
                        length=len(pcm),
                        samples=len(pcm) // BYTES_PER_SAMPLE,
                    )
                )
                size += len(pcm)
                samples += len(pcm) // BYTES_PER_SAMPLE
        finally:
            os.close(fd)
        if samples == 0:
            raise InvalidRequest("the text produced no audio")
        return path, samples, size

    def _whole(
        self, pieces: Iterator[NDArray[np.floating[Any]]], fmt: str, ctx: JobContext
    ) -> tuple[Path, int, int]:
        chunks: list[bytes] = []
        for piece in pieces:
            ctx.checkpoint()
            chunks.append(to_pcm16(piece))
        pcm = b"".join(chunks)
        if not pcm:
            raise InvalidRequest("the text produced no audio")
        path, fd = self._media.create_output(".wav" if fmt == FORMAT_WAV else ".pcm")
        ctx.track_output(path)
        if fmt == FORMAT_WAV:
            write_wav(fd, pcm, self._backend.sample_rate)
        else:
            try:
                _write_all(fd, pcm)
            finally:
                os.close(fd)
        return path, len(pcm) // BYTES_PER_SAMPLE, path.stat().st_size

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)


def _warm_up_reference(sample_rate: int, cloning: VoiceCloning) -> Reference:
    """Two seconds of faint noise: enough to run the cloning path once, never sent to anyone."""
    noise = np.random.default_rng(WARMUP_SEED).normal(0.0, WARMUP_NOISE, sample_rate * 2)
    text = WARMUP_TEXT if cloning.reference_text == REFERENCE_REQUIRED else None
    return Reference(noise.astype(np.float32), text, "warm-up")


def _file_key(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def _decode_reference(path: str, sample_rate: int, max_seconds: float) -> NDArray[np.float32]:
    from silica_engine.modalities.asr import read_audio_file  # noqa: PLC0415

    return read_audio_file(path, sample_rate, max_seconds)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


__all__ = ["FORMATS", "SpeakJob", "TtsBackend", "TtsHandler"]

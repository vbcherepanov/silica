"""Files exchanged with the gateway: validated inputs, private outputs, WAV and PCM helpers."""

from __future__ import annotations

import contextlib
import os
import stat
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.errors import (
    AudioTooLarge,
    ImageTooLarge,
    InvalidMedia,
    InvalidRequest,
    UnsupportedMedia,
    VideoTooLarge,
)

PCM16_MAX: Final = 32767
OUTPUT_MODE: Final = 0o600
_SNIFF_BYTES: Final = 16
_AUDIO_MAGIC: Final = (
    (b"fLaC", "flac"),
    (b"OggS", "ogg"),
    (b"ID3", "mp3"),
    (b"\x1a\x45\xdf\xa3", "webm"),
)


@dataclass(frozen=True, slots=True)
class InputFile:
    path: Path
    size: int
    head: bytes


class MediaDir:
    """The directory shared with the gateway: reads inputs from it, creates outputs in it."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    @property
    def root(self) -> Path:
        return self._root

    def open_input(self, raw_path: str, *, too_large: type[Exception], max_bytes: int) -> InputFile:
        """Check that `raw_path` is a regular file directly inside the media directory."""
        path = Path(raw_path)
        if not path.is_absolute():
            raise InvalidRequest("media path must be absolute")
        if path.parent.resolve() != self._root:
            raise InvalidRequest("media path is outside the media directory")
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            raise InvalidRequest(f"media file cannot be opened: {exc.strerror}") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise InvalidRequest("media path is not a regular file")
            if info.st_size == 0:
                raise InvalidMedia("media file is empty")
            if info.st_size > max_bytes:
                raise too_large(f"media file is {info.st_size} bytes; the limit is {max_bytes}")
            head = os.read(fd, _SNIFF_BYTES)
        finally:
            os.close(fd)
        return InputFile(path=path, size=info.st_size, head=head)

    def create_output(self, suffix: str) -> tuple[Path, int]:
        """A new private file with a name the engine picks; the request id never reaches a path."""
        path = self._root / f"{uuid.uuid4().hex}{suffix}"
        fd = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, OUTPUT_MODE
        )
        return path, fd


def remove_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def sniff_image(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head.startswith(b"BM"):
        return "bmp"
    return None


def sniff_audio(head: bytes) -> str | None:
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    for magic, name in _AUDIO_MAGIC:
        if head.startswith(magic):
            return name
    if len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "mp3"  # bare MPEG frame sync
    return "m4a" if head[4:8] == b"ftyp" else None


def sniff_video(head: bytes) -> str | None:
    """Container of a video file; MP4 and QuickTime share a signature, Matroska and WebM another."""
    if head[4:8] == b"ftyp":
        return "mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    return None


def require_format(name: str | None, allowed: tuple[str, ...]) -> str:
    if name is None or name not in allowed:
        raise UnsupportedMedia(f"unsupported media content; accepted formats: {', '.join(allowed)}")
    return name


def check_audio_bytes(file: InputFile, max_bytes: int) -> None:
    if file.size > max_bytes:
        raise AudioTooLarge(f"audio file is {file.size} bytes; the limit is {max_bytes}")


def check_video_bytes(file: InputFile, max_bytes: int) -> None:
    if file.size > max_bytes:
        raise VideoTooLarge(f"video file is {file.size} bytes; the limit is {max_bytes}")


def check_image_bytes(file: InputFile, max_bytes: int) -> None:
    if file.size > max_bytes:
        raise ImageTooLarge(f"image file is {file.size} bytes; the limit is {max_bytes}")


def to_pcm16(samples: NDArray[np.floating]) -> bytes:
    """Float samples in [-1, 1] to signed 16-bit little-endian PCM, clipped."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return bytes((clipped * PCM16_MAX).astype("<i2").tobytes())


def write_wav(fd: int, pcm: bytes, sample_rate: int) -> None:
    """Write a complete mono PCM16 WAV file to the open descriptor and close it."""
    with os.fdopen(fd, "wb") as handle, wave.open(handle, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm)

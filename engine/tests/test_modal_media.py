from __future__ import annotations

import os
import stat
import wave
from pathlib import Path

import numpy as np
import pytest

from silica_engine.modalities.errors import (
    AudioTooLarge,
    InvalidMedia,
    InvalidRequest,
    UnsupportedMedia,
)
from silica_engine.modalities.media import (
    MediaDir,
    require_format,
    sniff_audio,
    sniff_image,
    to_pcm16,
    write_wav,
)


@pytest.fixture
def media(tmp_path: Path) -> MediaDir:
    root = tmp_path / "media"
    root.mkdir(mode=0o700)
    return MediaDir(root)


def _put(media: MediaDir, name: str, data: bytes) -> str:
    path = media.root / name
    path.write_bytes(data)
    return str(path)


def test_accepts_a_file_in_the_directory(media: MediaDir) -> None:
    path = _put(media, "a.wav", b"RIFF\x00\x00\x00\x00WAVEdata")
    file = media.open_input(path, too_large=AudioTooLarge, max_bytes=100)
    assert file.size == 16
    assert sniff_audio(file.head) == "wav"


def test_rejects_relative_outside_and_nested_paths(media: MediaDir, tmp_path: Path) -> None:
    outside = tmp_path / "other.wav"
    outside.write_bytes(b"x")
    with pytest.raises(InvalidRequest, match="absolute"):
        media.open_input("a.wav", too_large=AudioTooLarge, max_bytes=10)
    with pytest.raises(InvalidRequest, match="outside"):
        media.open_input(str(outside), too_large=AudioTooLarge, max_bytes=10)
    with pytest.raises(InvalidRequest, match="outside"):
        media.open_input(
            str(media.root / ".." / "other.wav"), too_large=AudioTooLarge, max_bytes=10
        )


def test_rejects_symlinks_even_inside_the_directory(media: MediaDir, tmp_path: Path) -> None:
    target = tmp_path / "secret.txt"
    target.write_bytes(b"secret")
    link = media.root / "link.wav"
    link.symlink_to(target)
    with pytest.raises(InvalidRequest, match="cannot be opened"):
        media.open_input(str(link), too_large=AudioTooLarge, max_bytes=100)


def test_rejects_missing_empty_directory_and_oversized(media: MediaDir) -> None:
    with pytest.raises(InvalidRequest, match="cannot be opened"):
        media.open_input(str(media.root / "none.wav"), too_large=AudioTooLarge, max_bytes=10)
    with pytest.raises(InvalidMedia, match="empty"):
        media.open_input(_put(media, "e.wav", b""), too_large=AudioTooLarge, max_bytes=10)
    (media.root / "sub").mkdir()
    with pytest.raises(InvalidRequest, match="not a regular file"):
        media.open_input(str(media.root / "sub"), too_large=AudioTooLarge, max_bytes=10)
    with pytest.raises(AudioTooLarge):
        media.open_input(_put(media, "big.wav", b"x" * 11), too_large=AudioTooLarge, max_bytes=10)


def test_outputs_are_private_unique_and_not_named_after_the_request(media: MediaDir) -> None:
    first, fd1 = media.create_output(".wav")
    second, fd2 = media.create_output(".wav")
    os.close(fd1)
    os.close(fd2)
    assert first != second
    assert first.parent == media.root
    assert stat.S_IMODE(first.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        (b"\x89PNG\r\n\x1a\n....", "png"),
        (b"\xff\xd8\xff\xe0....", "jpeg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "webp"),
        (b"GIF89a....", "gif"),
        (b"BM......", "bmp"),
        (b"%PDF-1.7", None),
    ],
)
def test_sniffs_images_by_content(head: bytes, expected: str | None) -> None:
    assert sniff_image(head) == expected


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", "wav"),
        (b"fLaC\x00\x00", "flac"),
        (b"OggS\x00\x02", "ogg"),
        (b"ID3\x04\x00", "mp3"),
        (b"\xff\xfb\x90\x00", "mp3"),
        (b"\x00\x00\x00\x18ftypM4A ", "m4a"),
        (b"\x1a\x45\xdf\xa3....", "webm"),
        (b"MZ\x90\x00", None),
    ],
)
def test_sniffs_audio_by_content(head: bytes, expected: str | None) -> None:
    assert sniff_audio(head) == expected


def test_require_format_names_the_accepted_ones() -> None:
    assert require_format("wav", ("wav", "mp3")) == "wav"
    with pytest.raises(UnsupportedMedia, match="wav, mp3"):
        require_format(None, ("wav", "mp3"))
    with pytest.raises(UnsupportedMedia):
        require_format("flac", ("wav",))


def test_pcm16_clips_and_scales() -> None:
    pcm = np.frombuffer(to_pcm16(np.array([0.0, 0.5, -0.5, 2.0, -2.0])), dtype="<i2")
    assert pcm.tolist() == [0, 16383, -16383, 32767, -32767]


def test_wav_file_is_valid(media: MediaDir) -> None:
    samples = to_pcm16(np.sin(np.linspace(0, 100, 24000)).astype(np.float32))
    path, fd = media.create_output(".wav")
    write_wav(fd, samples, 24000)
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
        assert wav.getnframes() == 24000
        assert wav.readframes(24000) == samples
    assert path.stat().st_size == 44 + len(samples)

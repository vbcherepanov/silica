"""Which speech-to-text runtime a model folder belongs to (file names and config only)."""

from __future__ import annotations

import struct
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

GGUF_MAGIC: Final = b"GGUF"
GGUF_STRING_TYPE: Final = 8
GGUF_KEY_LIMIT: Final = 1024
VAD_MARKERS: Final = ("silero", "vad")
WHISPER_MLX_KEYS: Final = frozenset({"n_mels", "n_audio_ctx", "n_text_ctx", "n_vocab"})
TRANSDUCER_KEYS: Final = frozenset({"encoder", "decoder", "joint", "preprocessor"})


class AsrFamily(StrEnum):
    PARAKEET = "parakeet"
    NEMOTRON = "nemotron"
    WHISPER_MLX = "whisper_mlx"
    WHISPER_CPP = "whisper_cpp"
    CTRANSLATE2 = "ctranslate2"


def whisper_cpp_weights(model_dir: Path) -> Path | None:
    """The ggml model file (the biggest `ggml-*.bin` that is not the VAD model)."""
    files = [
        p
        for p in model_dir.glob("ggml-*.bin")
        if not any(marker in p.name.lower() for marker in VAD_MARKERS)
    ]
    return max(files, key=lambda p: p.stat().st_size, default=None)


def whisper_cpp_vad_model(model_dir: Path) -> Path | None:
    files = [p for p in model_dir.glob("ggml-*.bin") if "silero" in p.name.lower()]
    return files[0] if files else None


def _is_hf_whisper(config: dict[str, Any]) -> bool:
    """A Hugging Face transformers Whisper checkpoint; mlx-audio reads that layout too."""
    return config.get("model_type") == "whisper" and "d_model" in config


def asr_family(model_dir: Path, config: dict[str, Any]) -> AsrFamily | None:
    """The family, or None when the folder is no speech-to-text model the engine can run."""
    if not config and whisper_cpp_weights(model_dir) is not None:
        return AsrFamily.WHISPER_CPP
    if (model_dir / "model.bin").is_file() and (model_dir / "vocabulary.json").is_file():
        return AsrFamily.CTRANSLATE2
    if config.get("model_type") == "nemotron_asr":
        return AsrFamily.NEMOTRON
    if config.keys() >= TRANSDUCER_KEYS:
        return AsrFamily.PARAKEET
    if config.keys() >= WHISPER_MLX_KEYS or _is_hf_whisper(config):
        return AsrFamily.WHISPER_MLX
    return None


def gguf_architecture(path: Path) -> str | None:
    """`general.architecture` of a GGUF file; it is the first key of every file we know of."""
    try:
        with path.open("rb") as handle:
            if handle.read(4) != GGUF_MAGIC:
                return None
            _version, _tensors, keys = struct.unpack("<IQQ", handle.read(20))
            for _ in range(min(keys, GGUF_KEY_LIMIT)):
                (length,) = struct.unpack("<Q", handle.read(8))
                key = handle.read(length).decode("utf-8", "replace")
                (kind,) = struct.unpack("<I", handle.read(4))
                if kind != GGUF_STRING_TYPE:
                    return None
                (size,) = struct.unpack("<Q", handle.read(8))
                value = handle.read(size).decode("utf-8", "replace")
                if key == "general.architecture":
                    return value
    except (OSError, struct.error):
        return None
    return None

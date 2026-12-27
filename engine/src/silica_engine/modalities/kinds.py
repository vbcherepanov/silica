"""What a model folder holds: chat, vision, embedding, rerank, asr, tts, image or separation."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from silica_engine.llamacpp.gguf import is_embedding_folder
from silica_engine.modalities.asr_families import asr_family, gguf_architecture
from silica_engine.modalities.omni.config import is_omni_config


class Kind(StrEnum):
    CHAT = "chat"
    VISION = "vision"
    EMBEDDING = "embedding"
    RERANK = "rerank"
    ASR = "asr"
    TTS = "tts"
    IMAGE = "image"
    SEPARATION = "separation"


AUTO: Final = "auto"
KIND_CHOICES: Final = (AUTO, *(k.value for k in Kind))
MEDIA_KINDS: Final = frozenset({Kind.VISION, Kind.ASR, Kind.TTS, Kind.IMAGE, Kind.SEPARATION})

_README_HEAD_BYTES: Final = 8192
_ASR_MODEL_TYPES: Final = frozenset({"whisper", "parakeet", "parakeet_tdt", "wav2vec2"})
_VISION_MODEL_TYPES: Final = frozenset(
    {"llava", "paligemma", "idefics3", "smolvlm", "pixtral", "mllama", "internvl_chat"}
)
# Text models with a vision tower that only mlx-vlm implements: they have no text path to run on.
_MLX_VLM_ONLY_MODEL_TYPES: Final = frozenset({"qwen4_moe"})
_TTS_MODEL_TYPES: Final = frozenset(
    {"chatterbox", "qwen3_tts", "csm", "bark", "dia", "orpheus", "kugelaudio"}
)
_SEPARATION_MODEL_TYPES: Final = frozenset({"sepformer"})
_TTS_CONFIG_KEYS: Final = frozenset({"istftnet", "plbert"})  # Kokoro has no model_type


class UnsupportedModel(ValueError):
    """The folder holds a model this engine has no MLX path for."""

    def __init__(self, message: str, kind: Kind | None = None) -> None:
        super().__init__(message)
        self.kind = kind


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _readme_head(model_dir: Path) -> str:
    try:
        with (model_dir / "README.md").open("rb") as handle:
            return handle.read(_README_HEAD_BYTES).decode("utf-8", errors="replace").lower()
    except OSError:
        return ""


def _pipeline_tag(readme: str) -> str | None:
    for line in readme.splitlines():
        if line.startswith("pipeline_tag:"):
            return line.partition(":")[2].strip()
    return None


def _gguf_is_asr(model_dir: Path) -> bool:
    return any(gguf_architecture(p) == "asr" for p in model_dir.glob("*.gguf"))


def _looks_like_image_pipeline(model_dir: Path) -> bool:
    """A diffusion pipeline folder: separate transformer, VAE and text encoder directories."""
    return all((model_dir / name).is_dir() for name in ("transformer", "vae", "text_encoder"))


def _is_separation(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    return str(config.get("model_type", "")).lower() in _SEPARATION_MODEL_TYPES


def _is_tts(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    return (
        str(config.get("model_type", "")).lower() in _TTS_MODEL_TYPES
        or config.keys() >= _TTS_CONFIG_KEYS
        or _pipeline_tag(readme) == "text-to-speech"
    )


def _is_asr(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    return (
        str(config.get("model_type", "")).lower() in _ASR_MODEL_TYPES
        or asr_family(model_dir, config) is not None
        or _pipeline_tag(readme) == "automatic-speech-recognition"
        or _gguf_is_asr(model_dir)
    )


def _is_vision(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    # Many text LLMs carry a vision_config (Qwen3.5 and 3.6 do) and run fine on the text path,
    # so only dedicated vision-language types and those mlx-lm lacks are routed here; others need
    # --kind vision.
    model_type = str(config.get("model_type", "")).lower()
    return (
        model_type.endswith("_vl")
        or model_type in _VISION_MODEL_TYPES
        or model_type in _MLX_VLM_ONLY_MODEL_TYPES
    )


def _is_rerank(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    return "rerank" in model_dir.name.lower() or "reranker" in readme[:2048]


def _is_embedding(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    return (
        is_omni_config(config)
        or "embedding" in model_dir.name.lower()
        or "feature-extraction" in readme
        or "sentence-transformers" in readme
        or is_embedding_folder(model_dir)
    )


def _is_image(model_dir: Path, config: dict[str, Any], readme: str) -> bool:
    return _looks_like_image_pipeline(model_dir)


_DETECTORS: Final = (
    (Kind.SEPARATION, _is_separation),
    (Kind.TTS, _is_tts),
    (Kind.ASR, _is_asr),
    (Kind.IMAGE, _is_image),
    (Kind.VISION, _is_vision),
    (Kind.RERANK, _is_rerank),
    (Kind.EMBEDDING, _is_embedding),
)


def detect_kind(model_dir: Path, override: str = AUTO) -> Kind:
    """Pick the kind from an explicit flag, else from the config and files in the folder."""
    if override != AUTO:
        return Kind(override)
    config = _read_json(model_dir / "config.json")
    readme = _readme_head(model_dir)
    return next((kind for kind, test in _DETECTORS if test(model_dir, config, readme)), Kind.CHAT)


def readme_languages(model_dir: Path) -> tuple[str, ...]:
    """The `language:` list of the model card's front matter (ISO 639-1 codes)."""
    try:
        text = (model_dir / "README.md").read_text(errors="replace")
    except OSError:
        return ()
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return ()
    codes: list[str] = []
    in_block = False
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("language:"):
            inline = line.partition(":")[2].strip()
            if inline:
                codes.append(inline.strip("[]'\" "))
            in_block = True
        elif in_block and line.lstrip().startswith("- "):
            codes.append(line.lstrip()[2:].strip().strip("'\""))
        elif in_block:
            in_block = False
    return tuple(c.lower() for c in codes if c)

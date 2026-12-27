"""Capability objects of the `ready` frame, built without loading a model.

The handlers and the `--probe` command both call these, so what the probe announces is exactly
what the running engine announces.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from typing import Any, Final

from silica_engine.modalities.live_features import LiveFeatures
from silica_engine.modalities.options import ModalityOptions

IMAGE_FORMATS: Final = ("png", "jpeg", "webp", "gif", "bmp")
NATIVE_AUDIO_FORMATS: Final = ("wav", "flac", "ogg", "mp3")
FFMPEG_AUDIO_FORMATS: Final = ("m4a", "webm")
TTS_FORMATS: Final = ("wav", "pcm16")
MIN_DIMENSIONS: Final = 1
BATCH_TOKEN_BUDGET: Final = 16384
# Tokens of requests from different clients that one merged run may hold (a few forwards' worth).
MERGE_TOKEN_CAP: Final = 4 * BATCH_TOKEN_BUDGET
VISION_DEFAULT_MAX_NEW_TOKENS: Final = 8192
DEFAULT_PATCH_SIZE: Final = 16
DEFAULT_MERGE_SIZE: Final = 2
IMAGE_TOKEN_SLACK: Final = 2


def tokens_per_image(vision_config: dict[str, Any], options: ModalityOptions) -> int:
    """Upper bound of image tokens one image costs after downscaling to the pixel budget."""
    side = int(vision_config.get("patch_size", DEFAULT_PATCH_SIZE)) * int(
        vision_config.get("spatial_merge_size", DEFAULT_MERGE_SIZE)
    )
    return options.vision_max_pixels // (side * side) + IMAGE_TOKEN_SLACK


def accepted_audio_formats() -> tuple[str, ...]:
    """Containers the decoder can open; ffmpeg adds the rest when it is installed."""
    return NATIVE_AUDIO_FORMATS + (FFMPEG_AUDIO_FORMATS if shutil.which("ffmpeg") else ())


LIVE_OPERATIONS: Final = (
    "transcribe_open",
    "transcribe_append",
    "transcribe_commit",
    "transcribe_close",
)
MLX: Final = "mlx"
LLAMA_CPP: Final = "llama.cpp"
GPU: Final = "gpu"
CPU: Final = "cpu"


def _base(
    operations: list[str], backend: str, device: str, max_concurrency: int = 1
) -> dict[str, Any]:
    return {
        "operations": operations,
        "max_concurrency": max_concurrency,
        "backend": backend,
        "device": device,
    }


def chat_capabilities(backend_version: str) -> dict[str, Any]:
    """Capabilities of a chat model served by llama.cpp; MLX chat models announce none."""
    return {
        "operations": ["generate", "tokenize", "detokenize"],
        "backend": LLAMA_CPP,
        "device": GPU,
        "backend_version": backend_version,
        # llama-server enforces these itself: response_format, GBNF grammars, tool_choice.
        "structured_output": ["json_object", "json_schema", "grammar"],
    }


def embedding_capabilities(hidden_size: int, options: ModalityOptions) -> dict[str, Any]:
    return {
        **_base(["embed"], MLX, GPU),
        "embedding": {
            "dimensions": hidden_size,
            "min_dimensions": MIN_DIMENSIONS,
            "max_batch": options.max_batch,
            "max_input_tokens": options.max_input_tokens,
            "normalized": True,
            "instruction": True,
        },
    }


def rerank_capabilities(options: ModalityOptions) -> dict[str, Any]:
    return {
        **_base(["rerank"], MLX, GPU),
        "rerank": {
            "max_documents": options.max_batch,
            "max_input_tokens": options.max_input_tokens,
        },
    }


# Model types whose batched generation was checked against their one-at-a-time output. Other
# models keep working, one request at a time, unless the operator asks for concurrency.
BATCH_VERIFIED_MODEL_TYPES: Final = frozenset({"qwen3_vl", "qwen4_moe"})
DEFAULT_VISION_CONCURRENCY: Final = 4


def vision_batched(options: ModalityOptions, model_type: str) -> bool:
    """Whether a vision model is decoded by the batch engine."""
    return vision_concurrency(options, model_type) > 1


def vision_concurrency(options: ModalityOptions, model_type: str) -> int:
    """How many vision requests are decoded together."""
    if options.vision_max_concurrency is not None:
        return options.vision_max_concurrency
    return DEFAULT_VISION_CONCURRENCY if model_type in BATCH_VERIFIED_MODEL_TYPES else 1


def vision_capabilities(
    options: ModalityOptions, structured_output: Sequence[str] = (), concurrency: int = 1
) -> dict[str, Any]:
    return {
        **_base(["generate", "tokenize", "detokenize"], MLX, GPU, concurrency),
        **({"structured_output": list(structured_output)} if structured_output else {}),
        "vision": {
            "max_images": options.max_images,
            "max_image_pixels": options.max_image_pixels,
            "max_image_bytes": options.max_image_bytes,
            "formats": list(IMAGE_FORMATS),
            "processor_max_pixels": options.vision_max_pixels,
        },
    }


def asr_capabilities(
    *,
    sample_rate: int,
    languages: Sequence[str],
    language_detection: bool,
    timestamps: bool,
    formats: Sequence[str],
    options: ModalityOptions,
    word_timestamps: bool = False,
    tasks: Sequence[str] = ("transcribe",),
    prompt: bool = False,
    backend: str = MLX,
    device: str = GPU,
    live: LiveFeatures | None = None,
) -> dict[str, Any]:
    return {
        **_base(["transcribe", *(LIVE_OPERATIONS if live is not None else ())], backend, device),
        "asr": {
            "sample_rate": sample_rate,
            "max_audio_seconds": options.max_audio_seconds,
            "max_audio_bytes": options.max_audio_bytes,
            "formats": list(formats),
            "languages": list(languages),
            "language_detection": language_detection,
            "timestamps": timestamps,
            "word_timestamps": word_timestamps,
            "tasks": list(tasks),
            "prompt": prompt,
            **({"live": live.capabilities()} if live is not None else {}),
        },
    }


OVERLAP_GATE_BASIS: Final = "stream_correlation"


def separation_capabilities(
    *,
    sample_rate: int,
    speakers: int,
    window_seconds: float,
    formats: Sequence[str],
    options: ModalityOptions,
    gate: dict[str, Any],
    backend: str = MLX,
    device: str = GPU,
) -> dict[str, Any]:
    return {
        **_base(["separate"], backend, device),
        "separation": {
            "sample_rate": sample_rate,
            "speakers": speakers,
            "max_audio_seconds": options.max_audio_seconds,
            "max_audio_bytes": options.max_audio_bytes,
            "formats": list(formats),
            "output_format": "wav",
            "window_seconds": round(window_seconds, 3),
            "overlap_gate": gate,
        },
    }


def tts_capabilities(
    *,
    sample_rate: int,
    voices: Sequence[str],
    default_voice: str,
    languages: Sequence[str],
    speed_range: tuple[float, float],
    options: ModalityOptions,
    voices_by_language: dict[str, list[str]] | None = None,
    instructions: bool = False,
    voice_cloning: dict[str, Any] | None = None,
    backend: str = MLX,
    device: str = GPU,
) -> dict[str, Any]:
    return {
        **_base(["speak"], backend, device),
        "tts": {
            "sample_rate": sample_rate,
            "voices": list(voices),
            "voices_by_language": voices_by_language or {},
            "default_voice": default_voice,
            "languages": list(languages),
            "max_input_chars": options.max_tts_chars,
            "streaming": True,
            "formats": list(TTS_FORMATS),
            "speed_range": list(speed_range),
            "instructions": instructions,
            "voice_cloning": voice_cloning,
        },
    }


def voice_cloning_capabilities(
    options: ModalityOptions, *, reference_text: str, reference_required: bool = False
) -> dict[str, Any]:
    return {
        "min_seconds": options.min_reference_seconds,
        "max_seconds": options.max_reference_seconds,
        "max_bytes": options.max_audio_bytes,
        "formats": list(accepted_audio_formats()),
        "reference_text": reference_text,
        "reference_required": reference_required,
    }


def image_capabilities(
    *,
    options: ModalityOptions,
    side_multiple: int,
    default_steps: int,
    max_steps: int,
    guidance: bool,
    negative_prompt: bool,
    backend: str = MLX,
    device: str = GPU,
) -> dict[str, Any]:
    return {
        **_base(["generate_image"], backend, device),
        "image": {
            "max_images": options.max_gen_images,
            "min_side": options.min_image_side,
            "max_side": options.max_image_side,
            "side_multiple": side_multiple,
            "max_pixels": options.max_gen_pixels,
            "default_width": options.default_image_side,
            "default_height": options.default_image_side,
            "default_steps": default_steps,
            "max_steps": max_steps,
            "guidance": guidance,
            "negative_prompt": negative_prompt,
            "formats": ["png"],
        },
    }

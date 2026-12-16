"""Capability objects of the WeMM-Embedding-Omni model, built without loading its weights.

The handler and the `--probe` command both call these, so what the probe announces is exactly
what the running engine announces. The module imports no MLX.
"""

from __future__ import annotations

from typing import Any, Final

from silica_engine.modalities.capabilities import (
    BATCH_TOKEN_BUDGET,
    FFMPEG_AUDIO_FORMATS,
    GPU,
    IMAGE_FORMATS,
    MLX,
    NATIVE_AUDIO_FORMATS,
    embedding_capabilities,
)
from silica_engine.modalities.omni.config import (
    ENCODER_WINDOW_BATCH,
    SEGMENT_TOKEN_BUDGET,
    OmniConfig,
)
from silica_engine.modalities.omni.media import IMAGE_MAX_TOKENS, MediaSupport
from silica_engine.modalities.options import ModalityOptions

VIDEO_FORMATS: Final = ("mp4", "webm", "avi")
TRUNCATE_ROUNDS: Final = 4


def audio_formats() -> tuple[str, ...]:
    return NATIVE_AUDIO_FORMATS + FFMPEG_AUDIO_FORMATS


def omni_capabilities(
    config: OmniConfig, options: ModalityOptions, support: MediaSupport
) -> dict[str, Any]:
    """The `capabilities` of `ready` and of the probe for this model; no weights are read."""
    capabilities = embedding_capabilities(config.text.hidden_size, options)
    capabilities.update(max_concurrency=1, backend=MLX, device=GPU)
    embedding = capabilities["embedding"]
    embedding["min_dimensions"] = min(config.matryoshka)
    embedding["instruction"] = False
    embedding["matryoshka_dimensions"] = list(config.matryoshka)
    inputs = ["text"]
    if support.images:
        inputs.append("image")
        embedding["image"] = {
            "max_images": options.max_images,
            "max_image_pixels": options.max_image_pixels,
            "max_image_bytes": options.max_image_bytes,
            "formats": list(IMAGE_FORMATS),
            "processor_max_pixels": image_token_limit(config, options) * _token_pixels(config),
        }
    if support.audio:
        inputs.append("audio")
        embedding["audio"] = {
            "max_audio_seconds": audio_limit_seconds(config, options),
            "max_audio_bytes": options.max_audio_bytes,
            "formats": list(audio_formats()),
        }
    if support.video:
        inputs.append("video")
        embedding["video"] = {
            "max_video_bytes": options.max_video_bytes,
            "max_frames": config.max_frames,
            "formats": list(VIDEO_FORMATS),
        }
    embedding["inputs"] = inputs
    return capabilities


def image_token_limit(config: OmniConfig, options: ModalityOptions) -> int:
    """Most tokens one image may take: the processor's cap, and what one input may hold."""
    return min(IMAGE_MAX_TOKENS, options.max_input_tokens)


def audio_limit_seconds(config: OmniConfig, options: ModalityOptions) -> float:
    return float(min(options.max_audio_seconds, config.max_audio_seconds))


def _token_pixels(config: OmniConfig) -> int:
    side = config.vision.patch_size * config.vision.merge_size
    return side * side


# Hidden-sized and intermediate-sized float16 tensors alive at once in the text tower, per token.
TEXT_ACTIVATION_WIDTHS: Final = 4
TEXT_MLP_WIDTHS: Final = 2
# Hidden-sized float16 tensors alive per patch (vision) or frame (audio) while a tower runs.
TOWER_ACTIVATION_WIDTHS: Final = 16
HALF_BYTES: Final = 2
# What the process holds besides weights and activations: the load alone peaks 3 GB above the
# weights. Measured with tests/test_modal_peaks.py, with 15 percent of headroom.
BASE_BYTES: Final = 1408 * 1024 * 1024


def omni_scratch_bytes(config: OmniConfig, options: ModalityOptions) -> int:
    """Working memory beyond the weights: the text tower over a full batch plus whichever of the
    vision and audio passes is larger (they never overlap)."""
    text = config.text
    per_token = (
        TEXT_ACTIVATION_WIDTHS * text.hidden_size + TEXT_MLP_WIDTHS * text.intermediate_size
    ) * HALF_BYTES
    vision = SEGMENT_TOKEN_BUDGET * config.vision.hidden_size * TOWER_ACTIVATION_WIDTHS * HALF_BYTES
    audio = (
        ENCODER_WINDOW_BATCH
        * config.audio.max_source_positions
        * config.audio.d_model
        * TOWER_ACTIVATION_WIDTHS
        * HALF_BYTES
    )
    return BATCH_TOKEN_BUDGET * per_token + max(vision, audio) + BASE_BYTES

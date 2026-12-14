"""Configuration of the WeMM-Embedding-Omni family, read from the checkpoint's config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

ARCHITECTURES: Final = ("WeMMEmbeddingOmniModel", "WeMMOmniEmbedding")
POOLING_BF16_PREFIX: Final = "bf16_prefix"
POOLING_BF16_FULL: Final = "bf16_full_then_fp32_mrl"
WHISPER_CHUNK_SECONDS: Final = 30
WHISPER_SAMPLE_RATE: Final = 16000
WHISPER_HOP_LENGTH: Final = 160
WHISPER_N_FFT: Final = 400
# Mel frames of one 30 second Whisper window.
WHISPER_CHUNK_FRAMES: Final = WHISPER_CHUNK_SECONDS * WHISPER_SAMPLE_RATE // WHISPER_HOP_LENGTH
# Padded patches one vision pass may hold; bounds the attention scores of a batch.
SEGMENT_TOKEN_BUDGET: Final = 32768
# Whisper windows one audio pass may hold; bounds the attention scores of the encoder.
ENCODER_WINDOW_BATCH: Final = 8


class OmniConfigError(ValueError):
    """config.json does not describe a WeMM-Embedding-Omni checkpoint."""


@dataclass(frozen=True, slots=True)
class TextTowerConfig:
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    full_attention_interval: int
    linear_conv_kernel: int
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, ...]
    max_positions: int


@dataclass(frozen=True, slots=True)
class VisionTowerConfig:
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    out_hidden_size: int
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    in_channels: int
    num_position_embeddings: int


@dataclass(frozen=True, slots=True)
class AudioTowerConfig:
    d_model: int
    layers: int
    heads: int
    ffn_dim: int
    mel_bins: int
    max_source_positions: int
    # Whisper frames pooled by one Q-Former query: window = round(positions * seconds / 30).
    window_frames: int
    stride_frames: int
    qformer_layers: int
    qformer_heads: int
    qformer_ffn: int
    qformer_queries: int
    qformer_eps: float
    out_hidden_size: int
    second_per_window: float


@dataclass(frozen=True, slots=True)
class OmniConfig:
    text: TextTowerConfig
    vision: VisionTowerConfig
    audio: AudioTowerConfig
    image_token_id: int
    video_token_id: int
    audio_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    embedding_token_id: int
    matryoshka: tuple[int, ...]
    dimension: int
    pooling_normalization: str
    max_frames: int
    max_tokens: int
    max_audio_seconds: int
    standalone_audio_group_seconds: int
    standalone_audio_text_token_limit: int
    raw: dict[str, Any]

    @property
    def tokens_per_audio_second(self) -> float:
        """Audio placeholders per second of sound (one Q-Former query per window)."""
        return 1.0 / self.audio.second_per_window


def is_omni_config(config: dict[str, Any]) -> bool:
    architectures = config.get("architectures") or []
    return any(name in ARCHITECTURES for name in architectures)


def read_omni_config(folder: Path) -> OmniConfig:
    try:
        raw = json.loads((folder / "config.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise OmniConfigError(f"{folder.name}: config.json cannot be read: {exc}") from exc
    return omni_config(raw)


def omni_config(raw: dict[str, Any]) -> OmniConfig:
    if not is_omni_config(raw):
        raise OmniConfigError("not a WeMM-Embedding-Omni checkpoint")
    try:
        return _build(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise OmniConfigError(f"config.json is incomplete or malformed: {exc!r}") from exc


def _build(raw: dict[str, Any]) -> OmniConfig:
    text, vision, audio = raw["text_config"], raw["vision_config"], raw["audio_config"]
    qformer = audio["qformer_config"]
    rope = text["rope_parameters"]
    inference = raw.get("embedding_inference", {})
    positions = int(audio["max_source_positions"])
    window = round(positions * float(audio["second_per_window"]) / WHISPER_CHUNK_SECONDS)
    stride = round(positions * float(audio["second_stride"]) / WHISPER_CHUNK_SECONDS)
    hidden = int(text["hidden_size"])
    dimension = int(raw.get("embedding_dimension", hidden))
    sizes = raw.get("matryoshka_dimensions", raw.get("mrl_dimensions", []))
    if not raw.get("is_matryoshka", True):
        sizes = []
    matryoshka = tuple(sorted({int(s) for s in sizes} | {dimension}))
    if any(not 1 <= s <= dimension for s in matryoshka):
        raise ValueError("matryoshka dimensions must lie within the embedding dimension")
    if window < 1 or stride < 1 or window != stride:
        raise ValueError("audio windows must be non-empty and non-overlapping")
    normalization = inference.get("pooling_normalization", POOLING_BF16_FULL)
    if normalization not in (POOLING_BF16_PREFIX, POOLING_BF16_FULL):
        raise ValueError(f"unsupported pooling normalization {normalization!r}")
    return OmniConfig(
        text=TextTowerConfig(
            hidden_size=hidden,
            intermediate_size=int(text["intermediate_size"]),
            num_layers=int(text["num_hidden_layers"]),
            num_heads=int(text["num_attention_heads"]),
            num_kv_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            rms_norm_eps=float(text["rms_norm_eps"]),
            vocab_size=int(text["vocab_size"]),
            full_attention_interval=int(text["full_attention_interval"]),
            linear_conv_kernel=int(text["linear_conv_kernel_dim"]),
            linear_key_heads=int(text["linear_num_key_heads"]),
            linear_value_heads=int(text["linear_num_value_heads"]),
            linear_key_dim=int(text["linear_key_head_dim"]),
            linear_value_dim=int(text["linear_value_head_dim"]),
            rope_theta=float(rope["rope_theta"]),
            partial_rotary_factor=float(rope["partial_rotary_factor"]),
            mrope_section=tuple(int(s) for s in rope["mrope_section"]),
            max_positions=int(text["max_position_embeddings"]),
        ),
        vision=VisionTowerConfig(
            depth=int(vision["depth"]),
            hidden_size=int(vision["hidden_size"]),
            intermediate_size=int(vision["intermediate_size"]),
            num_heads=int(vision["num_heads"]),
            out_hidden_size=int(vision["out_hidden_size"]),
            patch_size=int(vision["patch_size"]),
            temporal_patch_size=int(vision["temporal_patch_size"]),
            merge_size=int(vision["spatial_merge_size"]),
            in_channels=int(vision["in_channels"]),
            num_position_embeddings=int(vision["num_position_embeddings"]),
        ),
        audio=AudioTowerConfig(
            d_model=int(audio["d_model"]),
            layers=int(audio["encoder_layers"]),
            heads=int(audio["encoder_attention_heads"]),
            ffn_dim=int(audio["encoder_ffn_dim"]),
            mel_bins=int(audio["num_mel_bins"]),
            max_source_positions=positions,
            window_frames=window,
            stride_frames=stride,
            qformer_layers=int(qformer["num_hidden_layers"]),
            qformer_heads=int(qformer["num_attention_heads"]),
            qformer_ffn=int(qformer["intermediate_size"]),
            qformer_queries=int(qformer["query_length"]),
            qformer_eps=float(qformer["layer_norm_eps"]),
            out_hidden_size=int(qformer["out_hidden_size"]),
            second_per_window=float(audio["second_per_window"]),
        ),
        image_token_id=int(raw["image_token_id"]),
        video_token_id=int(raw["video_token_id"]),
        audio_token_id=int(raw["audio_token_id"]),
        vision_start_token_id=int(raw["vision_start_token_id"]),
        vision_end_token_id=int(raw["vision_end_token_id"]),
        embedding_token_id=int(raw["embedding_token_id"]),
        matryoshka=matryoshka,
        dimension=dimension,
        pooling_normalization=normalization,
        max_frames=int(inference.get("max_frames", 16)),
        max_tokens=int(inference.get("max_tokens", 8192)),
        max_audio_seconds=int(inference.get("max_audio_seconds", 360)),
        standalone_audio_group_seconds=int(inference.get("standalone_audio_group_seconds", 5)),
        standalone_audio_text_token_limit=int(
            inference.get("standalone_audio_text_token_limit", 1024)
        ),
        raw=raw,
    )

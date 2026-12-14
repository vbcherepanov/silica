"""WeMM-Embedding-Omni on MLX: weights from the original safetensors, one batched forward pass.

A batch of inputs of any mix of text, images, video and audio goes through the towers once per
kind (all images of the batch in one vision pass, all audio windows in one audio pass), their
features replace the placeholder tokens, and the text tower reads the batch right-padded; the
state at each input's final `<embedding>` token is the pooled output.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_map

from silica_engine import log
from silica_engine.fastpath import accelerate
from silica_engine.llamacpp.embedding import round_to_bf16
from silica_engine.modalities.lm_pool import HALF_TWIN_MAX_BYTES, PAD_ID, Bodies
from silica_engine.modalities.omni.audio import AudioTower
from silica_engine.modalities.omni.config import (
    POOLING_BF16_FULL,
    OmniConfig,
    read_omni_config,
)
from silica_engine.modalities.omni.prompt import OmniSequence
from silica_engine.modalities.omni.text import TextTrunk, rope_tables
from silica_engine.modalities.omni.vision import VisionTower

WEIGHTS_FILE: Final = "model.safetensors"
TEXT_PREFIX: Final = "model.language_model."
VISION_PREFIX: Final = "model.visual."
AUDIO_PREFIX: Final = "model.audio."
# Weights stored as the offset from one: the layers compute `x * (1 + w)`.
OFFSET_NORMS: Final = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)
FINAL_NORM: Final = "norm.weight"
IGNORED_AUDIO_KEYS: Final = ("qformer.bert.embeddings.position_ids",)
NORM_EPSILON: Final = 1e-12
WARMUP_TOKENS: Final = 8
TOWER_DTYPE: Final = mx.float16
LOG = log.get("omni")


class OmniWeightsError(ValueError):
    """The safetensors file does not match the architecture the config describes."""


class _Body(nn.Module):
    """The module the fast path walks and `Bodies.of` reads the transformer from."""

    def __init__(self, trunk: TextTrunk) -> None:
        super().__init__()
        self.model = trunk


@dataclass(frozen=True, slots=True)
class Pooling:
    """How a pooled state becomes the vector that is returned."""

    policy: str
    dimension: int


def _load(folder: Path) -> dict[str, mx.array]:
    path = folder / WEIGHTS_FILE
    if not path.is_file():
        raise OmniWeightsError(f"{folder.name} has no {WEIGHTS_FILE}")
    loaded = mx.load(str(path))
    if not isinstance(loaded, dict):
        raise OmniWeightsError(f"{path.name} is not a safetensors file")
    return loaded


def _strip(weights: dict[str, mx.array], prefix: str) -> dict[str, mx.array]:
    return {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}


def _apply(module: nn.Module, weights: dict[str, mx.array], name: str) -> None:
    try:
        module.load_weights(list(weights.items()), strict=True)
    except ValueError as exc:
        raise OmniWeightsError(f"{name} weights do not fit the model: {exc}") from exc


def _text_weights(weights: dict[str, mx.array]) -> tuple[dict[str, mx.array], mx.array]:
    text = _strip(weights, TEXT_PREFIX)
    try:
        table = text.pop("embed_tokens.weight")
    except KeyError as exc:
        raise OmniWeightsError("the embedding table is missing") from exc
    out: dict[str, mx.array] = {}
    for key, value in text.items():
        if "conv1d.weight" in key:
            out[key] = value.moveaxis(2, 1)
        elif key == FINAL_NORM or key.endswith(OFFSET_NORMS):
            out[key] = value + 1.0
        else:
            out[key] = value
    return out, table


def _vision_weights(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    vision = _strip(weights, VISION_PREFIX)
    patch = vision["patch_embed.proj.weight"]
    vision["patch_embed.proj.weight"] = patch.reshape(patch.shape[0], -1)
    return vision


def _audio_weights(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    audio = _strip(weights, AUDIO_PREFIX)
    for key in IGNORED_AUDIO_KEYS:
        audio.pop(key, None)
    for key in ("conv1.weight", "conv2.weight"):
        audio[key] = audio[key].transpose(0, 2, 1)
    return audio


def _all_finite(*arrays: mx.array) -> bool:
    flags = [mx.all(mx.isfinite(a)) for a in arrays]
    mx.eval(*flags)
    return all(bool(f.item()) for f in flags)


class OmniModel:
    """The loaded checkpoint: three towers, the embedding table and the pooling rule."""

    def __init__(
        self, folder: Path, config: OmniConfig | None = None, spare_bytes: int = HALF_TWIN_MAX_BYTES
    ) -> None:
        self.config = config or read_omni_config(folder)
        weights = _load(folder)
        text, table = _text_weights(weights)
        trunk = TextTrunk(self.config.text)
        _apply(trunk, text, "text")
        self.embed = nn.Embedding(*table.shape)
        self.embed.weight = table.astype(TOWER_DTYPE)
        body = _Body(trunk)
        self.fastpath = accelerate(body, generic=False)
        self.bodies = Bodies.of(body, spare_bytes)
        # Training mode makes the fused GatedDeltaNet run its slow ops recurrence, not the kernel.
        self.bodies.compact.eval()
        if self.bodies.half is not None:
            self.bodies.half.eval()
        self.visual = self._tower(
            lambda: VisionTower(self.config.vision), _vision_weights(weights), "vision"
        )
        self.audio = self._tower(
            lambda: AudioTower(self.config.audio), _audio_weights(weights), "audio"
        )
        mx.eval(self.embed.parameters())
        self._fallbacks: dict[str, nn.Module] = {}
        self._folder = folder
        self._factories: dict[str, Callable[[], nn.Module]] = {
            "vision": lambda: VisionTower(self.config.vision),
            "audio": lambda: AudioTower(self.config.audio),
        }
        self._prepared = {"vision": _vision_weights, "audio": _audio_weights}

    @staticmethod
    def _tower(factory: Callable[[], Any], weights: dict[str, mx.array], name: str) -> Any:
        tower = factory()
        _apply(tower, weights, name)
        tower.set_dtype(TOWER_DTYPE)
        tower.eval()
        mx.eval(tower.parameters())
        return tower

    @property
    def hidden_size(self) -> int:
        return self.config.text.hidden_size

    @property
    def extra_bytes(self) -> int:
        """Memory held beyond the stored weights: the float16 copy of the text layers."""
        return self.bodies.extra_bytes

    @property
    def trunk(self) -> TextTrunk:
        return self.bodies.compact

    def warm_up(self) -> None:
        ids = np.full(WARMUP_TOKENS, self.config.embedding_token_id, dtype=np.int32)
        positions = np.broadcast_to(np.arange(WARMUP_TOKENS, dtype=np.int32), (3, WARMUP_TOKENS))
        self.pooled([OmniSequence(ids=ids, positions=positions.copy())])

    # --- forward -----------------------------------------------------------------------------

    def pooled(self, batch: Sequence[OmniSequence]) -> np.ndarray:
        """(batch, hidden) float32 states at each input's final token."""
        states = self._states(batch, self.bodies.half or self.bodies.compact)
        if self.bodies.half is not None and not _all_finite(states):
            LOG.warning("half_precision_overflow", batch=len(batch))
            self.bodies.drop_half()
            states = self._states(batch, self.bodies.compact)
        mx.eval(states)
        return np.array(states.astype(mx.float32))

    def _states(self, batch: Sequence[OmniSequence], trunk: Any) -> mx.array:
        lengths = np.array([len(s) for s in batch])
        width = int(lengths.max())
        ids = np.full((len(batch), width), PAD_ID, dtype=np.int32)
        positions = np.zeros((3, len(batch), width), dtype=np.int32)
        for row, seq in enumerate(batch):
            ids[row, : len(seq)] = seq.ids
            positions[:, row, : len(seq)] = seq.positions
        hidden = self.embed(mx.array(ids))
        hidden = self._merge_media(hidden, ids, batch)
        rope = rope_tables(positions, self.config.text)
        return trunk(hidden, rope, mx.array(lengths - 1))

    def _merge_media(
        self, hidden: mx.array, ids: np.ndarray, batch: Sequence[OmniSequence]
    ) -> mx.array:
        """Replace the placeholder embeddings by the towers' features."""
        config = self.config
        flat_ids = ids.reshape(-1)
        slots: list[np.ndarray] = []
        features: list[mx.array] = []
        blocks = [(config.image_token_id, b) for s in batch for b in s.images]
        blocks += [(config.video_token_id, b) for s in batch for b in s.videos]
        if blocks:
            vision = self._encode_vision([b for _, b in blocks])
            by_kind = {
                token: [f for (t, _), f in zip(blocks, vision, strict=True) if t == token]
                for token in (config.image_token_id, config.video_token_id)
            }
            # Placeholder runs of one kind are filled in batch order, row by row.
            for token, parts in by_kind.items():
                if parts:
                    slots.append(np.flatnonzero(flat_ids == token))
                    features.append(mx.concatenate(parts, axis=0))
        mel = [s.mel for s in batch if s.mel is not None]
        if mel:
            slots.append(np.flatnonzero(flat_ids == config.audio_token_id))
            audio = self._encode_audio(np.concatenate(mel))
            features.append(audio.reshape(-1, audio.shape[-1]))
        if not slots:
            return hidden
        merged = hidden.reshape(-1, hidden.shape[-1])
        merged[mx.array(np.concatenate(slots))] = mx.concatenate(features, axis=0).astype(
            merged.dtype
        )
        return merged.reshape(hidden.shape)

    def _encode_vision(self, blocks: Sequence[Any]) -> list[mx.array]:
        patches = mx.array(np.concatenate([b.patches for b in blocks]))
        grids = [b.grid for b in blocks]
        out = self.visual(patches.astype(TOWER_DTYPE), grids)
        if _all_finite(*out):
            return out
        LOG.warning("vision_half_precision_overflow", blocks=len(blocks))
        return self._fallback("vision")(patches.astype(mx.float32), grids)

    def _encode_audio(self, mel: np.ndarray) -> mx.array:
        out = self.audio(mx.array(mel))
        if _all_finite(out):
            return out
        LOG.warning("audio_half_precision_overflow", windows=mel.shape[0])
        return self._fallback("audio")(mx.array(mel))

    def _fallback(self, name: str) -> nn.Module:
        """A float32 copy of a tower, built the first time float16 overflows."""
        if name not in self._fallbacks:
            tower = self._factories[name]()
            _apply(tower, self._prepared[name](_load(self._folder)), name)
            tower.update(tree_map(lambda a: a.astype(mx.float32), tower.parameters()))
            mx.eval(tower.parameters())
            self._fallbacks[name] = tower
        return self._fallbacks[name]


# --- pooling ---------------------------------------------------------------------------------


def _unit(values: np.ndarray) -> np.ndarray:
    norm = np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), NORM_EPSILON)
    return (values / norm).astype(np.float32)


def pool(states: np.ndarray, pooling: Pooling) -> np.ndarray:
    """Unit vectors of `states` cut to `pooling.dimension`, by the checkpoint's own rule.

    The state is rounded to bfloat16 first, as the reference does; the normalisation is done in
    float32, so the vectors are exactly unit length (the reference's bfloat16 division leaves
    their norm off by up to 0.4%).
    """
    rounded = round_to_bf16(np.asarray(states, dtype=np.float32))
    if pooling.policy == POOLING_BF16_FULL:
        return _unit(_unit(rounded)[:, : pooling.dimension])
    return _unit(rounded[:, : pooling.dimension])

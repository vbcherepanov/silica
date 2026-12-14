"""The text tower of WeMM-Embedding-Omni: Qwen3.5 layers fed with embeddings and 3-axis positions.

The stack is mlx-lm's own `Qwen3_5TextModel`, so the engine's fast path (which attaches by that
class and the stock layer classes) fuses its GatedDeltaNet and MLP modules. Only the full
attention layers differ: they rotate by multimodal rope (separate time, height and width
positions) where mlx-lm rotates by one running offset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx
import numpy as np
from mlx_lm.models import qwen3_5 as stock

from silica_engine.modalities.omni.config import TextTowerConfig

AXES: Final = 3
# mrope_section interleaves the axes as T H W T H W ... starting at these offsets.
INTERLEAVE_STEP: Final = 3
AXIS_OFFSETS: Final = (0, 1, 2)


@dataclass(frozen=True, slots=True)
class RopeTables:
    """cos and sin of every token position, shape (batch, 1, length, rotary_dim)."""

    cos: mx.array
    sin: mx.array


def rope_tables(positions: np.ndarray, config: TextTowerConfig) -> RopeTables:
    """Tables for `positions` of shape (3, batch, length): time, height, width per token."""
    rotary_dim = int(config.head_dim * config.partial_rotary_factor)
    inv_freq = 1.0 / (
        config.rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim)
    )
    freqs = positions[..., None].astype(np.float64) * inv_freq  # (3, batch, length, dim / 2)
    merged = freqs[0].copy()
    for axis in (1, 2):
        span = config.mrope_section[axis] * INTERLEAVE_STEP
        take = slice(AXIS_OFFSETS[axis], span, INTERLEAVE_STEP)
        merged[..., take] = freqs[axis][..., take]
    angles = np.concatenate([merged, merged], axis=-1)[:, None]
    return RopeTables(
        cos=mx.array(np.cos(angles).astype(np.float32)),
        sin=mx.array(np.sin(angles).astype(np.float32)),
    )


@dataclass(frozen=True, slots=True)
class AttentionInput:
    """What a full attention layer receives in place of the mask argument."""

    rope: RopeTables


class MRopeAttention(stock.Attention):
    """Gated grouped-query attention with partial multimodal rotary embedding.

    It is mlx-lm's attention with the same parameters; given an `AttentionInput` it rotates by
    the per-token positions of the input, given anything else it is the stock layer. That keeps
    the fast path's layer self-checks, which call a layer the stock way, valid.
    """

    def __init__(self, args: stock.TextModelArgs) -> None:
        super().__init__(args)
        self.rotary_dim = int(args.head_dim * args.partial_rotary_factor)

    def _rotate(self, x: mx.array, rope: RopeTables) -> mx.array:
        half = self.rotary_dim // 2
        head, tail = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        turned = mx.concatenate([-head[..., half:], head[..., :half]], axis=-1)
        cos, sin = rope.cos.astype(x.dtype), rope.sin.astype(x.dtype)
        return mx.concatenate([head * cos + turned * sin, tail], axis=-1)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any | None = None) -> mx.array:
        if not isinstance(mask, AttentionInput):
            return super().__call__(x, mask, cache)
        batch, length, _ = x.shape
        projected = self.q_proj(x).reshape(batch, length, self.num_attention_heads, -1)
        queries, gate = mx.split(projected, 2, axis=-1)
        gate = gate.reshape(batch, length, -1)
        keys = self.k_proj(x).reshape(batch, length, self.num_key_value_heads, -1)
        values = self.v_proj(x).reshape(batch, length, self.num_key_value_heads, -1)
        queries = self._rotate(self.q_norm(queries).transpose(0, 2, 1, 3), mask.rope)
        keys = self._rotate(self.k_norm(keys).transpose(0, 2, 1, 3), mask.rope)
        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values.transpose(0, 2, 1, 3), scale=self.scale, mask="causal"
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate))


def text_args(config: TextTowerConfig) -> stock.TextModelArgs:
    return stock.TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_layers,
        num_attention_heads=config.num_heads,
        rms_norm_eps=config.rms_norm_eps,
        vocab_size=config.vocab_size,
        num_key_value_heads=config.num_kv_heads,
        max_position_embeddings=config.max_positions,
        linear_num_value_heads=config.linear_value_heads,
        linear_num_key_heads=config.linear_key_heads,
        linear_key_head_dim=config.linear_key_dim,
        linear_value_head_dim=config.linear_value_dim,
        linear_conv_kernel_dim=config.linear_conv_kernel,
        tie_word_embeddings=True,
        head_dim=config.head_dim,
        full_attention_interval=config.full_attention_interval,
        rope_parameters={
            "type": "default",
            "mrope_section": list(config.mrope_section),
            "rope_theta": config.rope_theta,
            "partial_rotary_factor": config.partial_rotary_factor,
        },
    )


class TextTrunk(stock.Qwen3_5TextModel):
    """The decoder layers and final norm, without the embedding table.

    It is a `Qwen3_5TextModel`, which is what the fast path looks for; the table is dropped
    because the model embeds tokens itself (and merges image and audio features into them).
    """

    def __init__(self, config: TextTowerConfig) -> None:
        args = text_args(config)
        super().__init__(args)
        self.pop("embed_tokens")
        for layer in self.layers:
            if not layer.is_linear:
                layer.self_attn = MRopeAttention(args)

    def __call__(self, hidden: mx.array, rope: RopeTables, last: mx.array) -> mx.array:
        """States after the final norm at index `last[i]` of row i; rows are right-padded."""
        attention = AttentionInput(rope)
        for layer in self.layers:
            hidden = layer(hidden, mask=attention if not layer.is_linear else None, cache=None)
        rows = mx.arange(hidden.shape[0])
        return self.norm(hidden[rows, last])

"""SepFormer speech separation on MLX (SpeechBrain `sepformer-whamr16k`, Apache-2.0).

The network is the dual-path transformer of Subakan et al.: a strided convolution encodes the
waveform, a mask network cuts the encoded sequence into 50 percent overlapping chunks and
alternates transformers inside the chunks (intra) and across them (inter), and a transposed
convolution decodes each masked encoding. Everything here is channel-last, the MLX layout.

Layout differences from the SpeechBrain checkpoint, all done once by `tools/convert_sepformer.py`:
the 1x1 convolutions are plain linear layers, the attention input projection stays fused
(`qkv`), the decoder is a linear layer onto one kernel of samples that `_overlap_decode` adds up,
and the sinusoidal position tables are not stored (they are recomputed from `max_positions`).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Final

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from silica_engine.modalities.sepformer_config import (
    SCORE_BUDGET_BYTES,
    WEIGHTS_FILE,
    SepformerConfig,
    SepformerConfigError,
)

# The positional table of SpeechBrain's transformer block (`PositionalEncoding`).
POSITION_BASE: Final = 10000.0
COMPUTE_DTYPES: Final = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


@lru_cache(maxsize=4)
def position_table(length: int, width: int) -> NDArray[np.float32]:
    """Sinusoidal positions in float32 with the operation order of SpeechBrain's table."""
    positions = np.arange(length, dtype=np.float32)[:, None]
    rates = np.exp(
        np.arange(0, width, 2, dtype=np.float32) * np.float32(-(math.log(POSITION_BASE) / width))
    )
    table = np.zeros((length, width), dtype=np.float32)
    table[:, 0::2] = np.sin(positions * rates)
    table[:, 1::2] = np.cos(positions * rates)
    return table


class GlobalNorm(nn.Module):
    """GroupNorm with one group: mean and variance over every axis but the batch, then a
    per-channel scale and shift. Statistics are taken in float32 whatever the compute dtype."""

    def __init__(self, channels: int, eps: float, axes: tuple[int, ...]) -> None:
        super().__init__()
        self.weight = mx.ones((channels,))
        self.bias = mx.zeros((channels,))
        self._eps = eps
        self._axes = axes

    def __call__(self, x: mx.array) -> mx.array:
        wide = x.astype(mx.float32)
        mean = mx.mean(wide, axis=self._axes, keepdims=True)
        var = mx.mean(mx.square(wide - mean), axis=self._axes, keepdims=True)
        normed = (wide - mean) * mx.rsqrt(var + self._eps)
        return (normed * self.weight.astype(mx.float32) + self.bias.astype(mx.float32)).astype(
            x.dtype
        )


def _attend(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Attention over [B, heads, L, head_dim] with the score matrices held to a budget."""
    batch, heads, length, _ = q.shape
    per_sequence = heads * length * length * q.dtype.size
    group = max(1, SCORE_BUDGET_BYTES // per_sequence)
    if group >= batch:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    parts = []
    for start in range(0, batch, group):
        end = start + group
        part = mx.fast.scaled_dot_product_attention(
            q[start:end], k[start:end], v[start:end], scale=scale
        )
        mx.eval(part)
        parts.append(part)
    return mx.concatenate(parts, axis=0)


class TransformerLayer(nn.Module):
    """Pre-norm encoder layer: x + attention(norm1(x)), then x + feed-forward(norm2(x))."""

    def __init__(self, cfg: SepformerConfig) -> None:
        super().__init__()
        width = cfg.channels
        self._heads = cfg.num_heads
        self._scale = (width // cfg.num_heads) ** -0.5
        self.norm1 = nn.LayerNorm(width, eps=cfg.layer_norm_eps)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=cfg.layer_norm_eps)
        self.ffn_in = nn.Linear(width, cfg.ffn_dim)
        self.ffn_out = nn.Linear(cfg.ffn_dim, width)

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, self._heads, width // self._heads)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        attended = _attend(q, k, v, self._scale)
        x = x + self.out(attended.transpose(0, 2, 1, 3).reshape(batch, length, width))
        return x + self.ffn_out(nn.relu(self.ffn_in(self.norm2(x))))


class TransformerStack(nn.Module):
    """Positions are added once at the input, then the layers and a final LayerNorm."""

    def __init__(self, cfg: SepformerConfig) -> None:
        super().__init__()
        self._width = cfg.channels
        self._max_positions = cfg.max_positions
        self.layers = [TransformerLayer(cfg) for _ in range(cfg.num_layers)]
        self.norm = nn.LayerNorm(cfg.channels, eps=cfg.layer_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        length = x.shape[1]
        if length > self._max_positions:
            raise ValueError(f"sequence of {length} exceeds the {self._max_positions} positions")
        x = x + mx.array(position_table(self._max_positions, self._width)[:length], dtype=x.dtype)
        for layer in self.layers:
            # Evaluating per layer keeps one layer's intermediates alive, not all of them.
            x = layer(x)
            mx.eval(x)
        return self.norm(x)


class DualPathBlock(nn.Module):
    """Intra-chunk transformer, norm and skip; inter-chunk transformer, norm and skip."""

    def __init__(self, cfg: SepformerConfig) -> None:
        super().__init__()
        self.intra = TransformerStack(cfg)
        self.inter = TransformerStack(cfg)
        self.intra_norm = GlobalNorm(cfg.channels, cfg.group_norm_eps, axes=(1, 2, 3))
        self.inter_norm = GlobalNorm(cfg.channels, cfg.group_norm_eps, axes=(1, 2, 3))

    def __call__(self, x: mx.array) -> mx.array:
        batch, chunks, size, width = x.shape  # [B, S, K, N]
        intra = self.intra(x.reshape(batch * chunks, size, width)).reshape(x.shape)
        intra = self.intra_norm(intra) + x
        across = intra.transpose(0, 2, 1, 3).reshape(batch * size, chunks, width)
        inter = self.inter(across).reshape(batch, size, chunks, width).transpose(0, 2, 1, 3)
        return self.inter_norm(inter) + intra


class MaskNet(nn.Module):
    def __init__(self, cfg: SepformerConfig) -> None:
        super().__init__()
        width = cfg.channels
        self._cfg = cfg
        self.norm = GlobalNorm(width, cfg.group_norm_eps, axes=(1, 2))
        self.proj = nn.Linear(width, width, bias=False)
        self.blocks = [DualPathBlock(cfg) for _ in range(cfg.num_blocks)]
        self.prelu = nn.PReLU()
        self.spk_proj = nn.Linear(width, width * cfg.num_speakers)
        self.out = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.end_proj = nn.Linear(width, width, bias=False)

    def __call__(self, encoded: mx.array) -> mx.array:
        """[B, L, N] encoder output to one non-negative mask per speaker, [B, spk, L, N]."""
        cfg = self._cfg
        length = encoded.shape[1]
        chunks, padded = _segment(self.proj(self.norm(encoded)), cfg.chunk_size)
        for block in self.blocks:
            chunks = block(chunks)
        chunks = self.spk_proj(self.prelu(chunks))  # [B, S, K, spk * N]
        merged = _overlap_add(chunks, length, cfg.chunk_size, padded)
        batch = merged.shape[0]
        merged = merged.reshape(batch, length, cfg.num_speakers, cfg.channels)
        gated = mx.tanh(self.out(merged)) * mx.sigmoid(self.gate(merged))
        mask = nn.relu(self.end_proj(gated))
        return mask.transpose(0, 2, 1, 3)


def _segment(x: mx.array, chunk: int) -> tuple[mx.array, int]:
    """Cut [B, L, N] into [B, S, K, N] chunks that start every K/2 frames.

    The sequence gets K/2 zeros in front and enough behind to make S whole; the second return
    is the number of zero frames added at the end, which `_overlap_add` takes off again.
    """
    batch, length, width = x.shape
    half = chunk // 2
    gap = chunk - (half + length % chunk) % chunk
    zeros = mx.zeros((batch, half, width), dtype=x.dtype)
    tail = mx.zeros((batch, gap + half, width), dtype=x.dtype)
    padded = mx.concatenate([zeros, x, tail], axis=1)
    starts = mx.arange(0, padded.shape[1] - chunk + 1, half)
    index = starts[:, None] + mx.arange(chunk)[None, :]
    return padded[:, index], gap


def _overlap_add(chunks: mx.array, length: int, chunk: int, gap: int) -> mx.array:
    """Inverse of `_segment`: [B, S, K, C] back to [B, L, C], summing the overlapping halves."""
    batch, count, _, width = chunks.shape
    half = chunk // 2
    even = chunks[:, 0::2].reshape(batch, count // 2 * chunk, width)
    odd = chunks[:, 1::2].reshape(batch, count // 2 * chunk, width)
    pad = mx.zeros((batch, half, width), dtype=chunks.dtype)
    joined = mx.concatenate([even, pad], axis=1) + mx.concatenate([pad, odd], axis=1)
    start = half
    if start + length + gap + half != joined.shape[1]:
        raise ValueError("chunk grid does not match the sequence length")
    return joined[:, start : start + length]


class Sepformer(nn.Module):
    def __init__(self, cfg: SepformerConfig) -> None:
        super().__init__()
        self.config = cfg
        self.encoder = nn.Conv1d(1, cfg.channels, cfg.kernel_size, stride=cfg.stride, bias=False)
        self.masknet = MaskNet(cfg)
        # One kernel of samples per encoder frame; frames overlap by half a kernel.
        self.decoder = nn.Linear(cfg.channels, cfg.kernel_size, bias=False)

    @property
    def compute_dtype(self) -> mx.Dtype:
        return COMPUTE_DTYPES[self.config.dtype]

    def __call__(self, wave: mx.array) -> mx.array:
        """[B, T] samples to [B, spk, T] estimates (graph only: the caller evaluates it)."""
        cfg = self.config
        batch, samples = wave.shape
        if samples < cfg.kernel_size:
            raise ValueError(f"input holds {samples} samples; at least {cfg.kernel_size} needed")
        if samples > cfg.max_samples:
            raise ValueError(f"input holds {samples} samples; one pass takes {cfg.max_samples}")
        encoded = nn.relu(self.encoder(wave.astype(self.compute_dtype)[:, :, None]))
        mask = self.masknet(encoded)  # [B, spk, L, N]
        frames = self.decoder(mask * encoded[:, None])  # [B, spk, L, kernel]
        decoded = self._overlap_decode(
            frames.reshape(batch * cfg.num_speakers, -1, cfg.kernel_size)
        )
        decoded = decoded.reshape(batch, cfg.num_speakers, -1)
        if decoded.shape[-1] < samples:
            decoded = mx.pad(decoded, [(0, 0), (0, 0), (0, samples - decoded.shape[-1])])
        return decoded[:, :, :samples]

    def _overlap_decode(self, frames: mx.array) -> mx.array:
        """[B, L, kernel] frames to [B, (L - 1) * stride + kernel] samples (ConvTranspose1d)."""
        stride = self.config.stride
        batch, count, _ = frames.shape
        head = frames[:, :, :stride].reshape(batch, count * stride)
        tail = frames[:, :, stride:].reshape(batch, count * stride)
        pad = mx.zeros((batch, stride), dtype=frames.dtype)
        return mx.concatenate([head, pad], axis=1) + mx.concatenate([pad, tail], axis=1)


def load_sepformer(model_dir: Path) -> Sepformer:
    """Build the network from `config.json` and read `model.safetensors` (all keys required)."""
    cfg = SepformerConfig.from_folder(model_dir)
    weights = model_dir / WEIGHTS_FILE
    if not weights.is_file():
        raise SepformerConfigError(f"{model_dir} has no {WEIGHTS_FILE}")
    model = Sepformer(cfg)
    try:
        model.load_weights(str(weights), strict=True)
    except ValueError as exc:
        raise SepformerConfigError(f"{weights} does not match the configuration: {exc}") from exc
    model.set_dtype(model.compute_dtype)
    mx.eval(model.parameters())
    return model

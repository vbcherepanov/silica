"""The vision tower of WeMM-Embedding-Omni (Qwen3.5 ViT) for batches of images and video frames.

The checkpoint's parameter names are kept, so weights load without a remap. Every attention
domain (one image, or one temporal slab of a video) is a *segment* of `h x w` patches; segments
are sorted by size, padded to the longest of their group and run as one batch under a key mask,
so the Python cost of a call does not grow with the number of images.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import mlx.core as mx
import numpy as np
from mlx import nn

from silica_engine.modalities.omni.config import SEGMENT_TOKEN_BUDGET, VisionTowerConfig

LAYER_NORM_EPS: Final = 1e-6
ROPE_THETA: Final = 10000.0
# Interpolated position tables and rotary angles kept per (height, width).
GEOMETRY_CACHE_ENTRIES: Final = 32
MASK_FILL: Final = -1e9


@dataclass(frozen=True, slots=True)
class Geometry:
    """Position inputs of one segment of `h x w` patches, in the merged (2x2 block) order."""

    pos_ids: np.ndarray  # (h*w, 4) corner indexes into the learned table
    pos_weights: np.ndarray  # (h*w, 4) bilinear weights
    angles: np.ndarray  # (h*w, head_dim // 2) rotary angles


def segment_geometry(
    height: int, width: int, grid_side: int, merge: int, rotary_dim: int
) -> Geometry:
    """Bilinear position-table lookups and 2-D rotary angles of an `height x width` patch grid."""
    h_axis = np.linspace(0, grid_side - 1, height)
    w_axis = np.linspace(0, grid_side - 1, width)
    h_lo, w_lo = h_axis.astype(np.int64), w_axis.astype(np.int64)
    h_hi, w_hi = np.minimum(h_lo + 1, grid_side - 1), np.minimum(w_lo + 1, grid_side - 1)
    dh, dw = h_axis - h_lo, w_axis - w_lo
    ids = np.stack(
        [
            (h_lo[:, None] * grid_side + w_lo[None, :]).ravel(),
            (h_lo[:, None] * grid_side + w_hi[None, :]).ravel(),
            (h_hi[:, None] * grid_side + w_lo[None, :]).ravel(),
            (h_hi[:, None] * grid_side + w_hi[None, :]).ravel(),
        ],
        axis=1,
    )
    weights = np.stack(
        [
            ((1 - dh)[:, None] * (1 - dw)[None, :]).ravel(),
            ((1 - dh)[:, None] * dw[None, :]).ravel(),
            (dh[:, None] * (1 - dw)[None, :]).ravel(),
            (dh[:, None] * dw[None, :]).ravel(),
        ],
        axis=1,
    )

    def merged(flat: np.ndarray) -> np.ndarray:
        shaped = flat.reshape(height // merge, merge, width // merge, merge, *flat.shape[1:])
        return shaped.transpose(0, 2, 1, 3, *range(4, shaped.ndim)).reshape(
            height * width, *flat.shape[1:]
        )

    rows = np.repeat(np.arange(height), width)
    cols = np.tile(np.arange(width), height)
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    table = np.outer(np.arange(max(height, width)), inv_freq)
    angles = np.concatenate([table[merged(rows)], table[merged(cols)]], axis=-1)
    return Geometry(merged(ids), merged(weights), angles.astype(np.float32))


class PatchEmbed(nn.Module):
    """The Conv3d patch embedding as a matmul: stride equals kernel, so it is one."""

    def __init__(self, config: VisionTowerConfig) -> None:
        super().__init__()
        width = config.in_channels * config.temporal_patch_size * config.patch_size**2
        self.proj = nn.Linear(width, config.hidden_size, bias=True)

    def __call__(self, patches: mx.array) -> mx.array:
        return self.proj(patches)


class VisionAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def __call__(
        self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array | None
    ) -> mx.array:
        batch, length, _ = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
        return self.proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


def _rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    rotated = mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x.astype(mx.float32) * cos + rotated.astype(mx.float32) * sin).astype(x.dtype)


class VisionMLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(dim, hidden, bias=True)
        self.linear_fc2 = nn.Linear(hidden, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, config: VisionTowerConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=LAYER_NORM_EPS)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=LAYER_NORM_EPS)
        self.attn = VisionAttention(config.hidden_size, config.num_heads)
        self.mlp = VisionMLP(config.hidden_size, config.intermediate_size)

    def __call__(
        self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array | None
    ) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    def __init__(self, config: VisionTowerConfig) -> None:
        super().__init__()
        self.merged = config.hidden_size * config.merge_size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=LAYER_NORM_EPS)
        self.linear_fc1 = nn.Linear(self.merged, self.merged, bias=True)
        self.linear_fc2 = nn.Linear(self.merged, config.out_hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x).reshape(*x.shape[:-2], -1, self.merged)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class VisionTower(nn.Module):
    def __init__(self, config: VisionTowerConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.blocks = [VisionBlock(config) for _ in range(config.depth)]
        self.merger = PatchMerger(config)
        self._grid_side = math.isqrt(config.num_position_embeddings)
        self._geometry: OrderedDict[tuple[int, int], tuple[mx.array, mx.array, mx.array]] = (
            OrderedDict()
        )

    @property
    def tokens_per_patch(self) -> float:
        return 1.0 / self.config.merge_size**2

    def _tables(self, height: int, width: int) -> tuple[mx.array, mx.array, mx.array]:
        """Position embeddings, cos and sin of a segment; cached, as grids repeat in practice."""
        key = (height, width)
        hit = self._geometry.get(key)
        if hit is not None:
            self._geometry.move_to_end(key)
            return hit
        config = self.config
        head_dim = config.hidden_size // config.num_heads
        geometry = segment_geometry(
            height, width, self._grid_side, config.merge_size, head_dim // 2
        )
        corners = self.pos_embed(mx.array(geometry.pos_ids))  # (n, 4, dim)
        weights = mx.array(geometry.pos_weights.astype(np.float32))[..., None]
        position = (corners.astype(mx.float32) * weights).sum(axis=1)
        angles = mx.array(np.concatenate([geometry.angles, geometry.angles], axis=-1))
        built = (position, mx.cos(angles), mx.sin(angles))
        mx.eval(built)
        self._geometry[key] = built
        if len(self._geometry) > GEOMETRY_CACHE_ENTRIES:
            self._geometry.popitem(last=False)
        return built

    def __call__(self, patches: mx.array, grids: Sequence[tuple[int, int, int]]) -> list[mx.array]:
        """Merged features of every grid, in input order: one (t*h*w/4, out) array per grid.

        `patches` holds the flattened patches of all grids, one after another, each in the
        merged block order.
        """
        merge = self.config.merge_size
        segments: list[tuple[int, int, int, int]] = []  # (grid index, frame, offset, h*w)
        start = 0
        for index, (frames, height, width) in enumerate(grids):
            for frame in range(frames):
                segments.append((index, frame, start, height * width))
                start += height * width
        order = sorted(range(len(segments)), key=lambda i: segments[i][3], reverse=True)
        features: dict[tuple[int, int], mx.array] = {}
        for group in _groups(order, [s[3] for s in segments]):
            members = [segments[i] for i in group]
            width_max = members[0][3]
            index_rows = np.zeros((len(members), width_max), dtype=np.int32)
            valid = np.zeros((len(members), width_max), dtype=bool)
            for row, (_, _, offset, count) in enumerate(members):
                index_rows[row, :count] = np.arange(offset, offset + count)
                valid[row, :count] = True
            x = self.patch_embed(patches[mx.array(index_rows.reshape(-1))])
            x = x.reshape(len(members), width_max, -1)
            tables = [self._tables(grids[m[0]][1], grids[m[0]][2]) for m in members]
            position = mx.stack([_pad_rows(t[0], width_max) for t in tables])
            cos = mx.stack([_pad_rows(t[1], width_max) for t in tables])[:, None]
            sin = mx.stack([_pad_rows(t[2], width_max) for t in tables])[:, None]
            x = x + position.astype(x.dtype)
            mask = None
            if not valid.all():
                keys = mx.array(valid)[:, None, None, :]
                mask = mx.where(keys, 0.0, MASK_FILL).astype(x.dtype)
            for block in self.blocks:
                x = block(x, cos, sin, mask)
            merged = self.merger(x.reshape(len(members), width_max // 1, -1))
            for row, (index, frame, _, count) in enumerate(members):
                features[(index, frame)] = merged[row, : count // (merge * merge)]
        return [
            mx.concatenate([features[(i, f)] for f in range(frames)], axis=0)
            for i, (frames, _, _) in enumerate(grids)
        ]


def _pad_rows(x: mx.array, rows: int) -> mx.array:
    if x.shape[0] == rows:
        return x
    return mx.pad(x, [(0, rows - x.shape[0]), (0, 0)])


def _groups(order: Sequence[int], sizes: Sequence[int]) -> list[list[int]]:
    """Consecutive runs of `order` (largest first) that fit one padded batch."""
    groups: list[list[int]] = []
    current: list[int] = []
    for index in order:
        if current and (len(current) + 1) * sizes[current[0]] > SEGMENT_TOKEN_BUDGET:
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups

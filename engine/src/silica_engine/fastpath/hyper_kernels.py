"""Two Metal kernels for the hyper-connection of a Qwen4 decode step or verify pass.

Stock, a connection is eight kernels one after the other (group norm, 8-bit down projection,
activation, 8-bit up projection, stream mix, injection projection, its gate, and later the
injection), each of them tiny: a pass runs 80 connections, and what they cost is the launch and
the wait between dependent kernels, not the bytes (about 4 MB of weights per connection). Here the
norm, the down projection, the activation, the dense injection projection and its gate are one
kernel, and the up projection and the stream mix are another.

Every row (token) is computed on its own with the same reduction order, so a verify pass of any
width gives each position what a one-token step would. The weights are read where they are: no
copy, no merge. The rounding differs from the stock ops a little (float accumulation order), which
is what the load-time self-check of the decode forward bounds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any, Final

import mlx.core as mx
from mlx import nn

from silica_engine.fastpath.kernels import KERNEL_DTYPES, SIMD_WIDTH, _metal, metal_ready

THREADS: Final = 256
SIMDGROUPS: Final = THREADS // SIMD_WIDTH
# Mix kernel: one simdgroup per output column, this many to a threadgroup.
MIX_GROUPS: Final = 4
QUANT_BITS: Final = 8
PACK: Final = 32 // QUANT_BITS

# Norm, down projection and its activation (outputs 0..R-1 of the grid), injection projection and
# its gate (the last NS outputs). One threadgroup per output and row; each thread owns E
# consecutive elements, so a normalisation group is a whole number of simdgroups.
_PROJECT_SOURCE = """
    uint output = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    const device T* xr = x + row * K + t * E;
    float xv[E];
    float square = 0.0f;
    for (int i = 0; i < E; ++i) {
        xv[i] = static_cast<float>(xr[i]);
        square += xv[i] * xv[i];
    }
    threadgroup float partial[SGS];
    threadgroup float reduced[SGS];
    square = simd_sum(square);
    if (lane == 0) {
        partial[sg] = square;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint PER_GROUP = G / (E * 32);
    uint first = (sg / PER_GROUP) * PER_GROUP;
    float total = 0.0f;
    for (uint s = 0; s < PER_GROUP; ++s) {
        total += partial[first + s];
    }
    float inverse = metal::precise::rsqrt(total / G + consts[0]);

    float nv[E];
    for (int i = 0; i < E; ++i) {
        float scaled = xv[i] * inverse;
        nv[i] = static_cast<float>(static_cast<T>(
            scaled * (1.0f + static_cast<float>(norm_w[t * E + i]))));
    }
    if (output == 0) {
        for (int i = 0; i < E; ++i) {
            normed[row * K + t * E + i] = static_cast<T>(nv[i]);
        }
    }

    float value = 0.0f;
    if (output < R) {
        const device uint* words = down_w + output * (K / 4) + t * (E / 4);
        float dot = 0.0f;
        float sum = 0.0f;
        for (int q = 0; q < E / 4; ++q) {
            uint word = words[q];
            for (int b = 0; b < 4; ++b) {
                dot += static_cast<float>((word >> (8 * b)) & 0xFFu) * nv[q * 4 + b];
                sum += nv[q * 4 + b];
            }
        }
        uint at = output * (K / GS) + (t * E) / GS;
        value = static_cast<float>(down_s[at]) * dot + static_cast<float>(down_b[at]) * sum;
    } else {
        const device T* weights = inject_w + (output - R) * K + t * E;
        for (int i = 0; i < E; ++i) {
            value += static_cast<float>(weights[i]) * nv[i];
        }
    }
    value = simd_sum(value);
    if (lane == 0) {
        reduced[sg] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float result = reduced[0];
        for (uint s = 1; s < SGS; ++s) {
            result += reduced[s];
        }
        // As the stock pointwise ops: the sigmoid is evaluated in float and rounded to T, the
        // products and sums are T arithmetic.
        T projected = static_cast<T>(result) / static_cast<T>(NS);
        float wide = static_cast<float>(projected);
        T sigmoid = static_cast<T>(1.0f / (1.0f + metal::precise::exp(-wide)));
        if (output < R) {
            activated[row * R + output] = projected * sigmoid;
        } else {
            gate[row * NS + (output - R)] = 2 * sigmoid;
        }
    }
"""

# Up projection of the activated low-rank vector and the mix of the streams: one simdgroup per
# column j of the mixed row; a lane multiplies LE of the R values, the simdgroup adds them up.
_MIX_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint j = thread_position_in_grid.x / 32;
    uint row = thread_position_in_grid.y;

    float a[LE];
    float a_sum = 0.0f;
    for (int i = 0; i < LE; ++i) {
        a[i] = static_cast<float>(activated[row * R + lane * LE + i]);
        a_sum += a[i];
    }
    T total = 0;
    for (int s = 0; s < NS; ++s) {
        uint r = s * H + j;
        const device uint* words = up_w + r * (R / 4) + lane * (LE / 4);
        float dot = 0.0f;
        for (int q = 0; q < LE / 4; ++q) {
            uint word = words[q];
            for (int b = 0; b < 4; ++b) {
                dot += static_cast<float>((word >> (8 * b)) & 0xFFu) * a[q * 4 + b];
            }
        }
        uint at = r * (R / GS) + (lane * LE) / GS;
        float projected = simd_sum(
            static_cast<float>(up_s[at]) * dot + static_cast<float>(up_b[at]) * a_sum);
        T u = static_cast<T>(projected);
        T weight = static_cast<T>(
            1.0f / (1.0f + metal::precise::exp(-static_cast<float>(u))));
        T product = weight * normed[row * K + r];
        total = (s == 0) ? product : total + product;
    }
    if (lane == 0) {
        mixed[row * H + j] = total / static_cast<T>(NS);
    }
"""


@cache
def _project_kernel() -> Callable[..., Any]:
    return _metal(
        "silica_hyper_project",
        ["x", "norm_w", "down_w", "down_s", "down_b", "inject_w", "consts"],
        ["activated", "gate", "normed"],
        _PROJECT_SOURCE,
    )


@cache
def _mix_kernel() -> Callable[..., Any]:
    return _metal(
        "silica_hyper_mix",
        ["activated", "normed", "up_w", "up_s", "up_b"],
        ["mixed"],
        _MIX_SOURCE,
    )


@dataclass(frozen=True, slots=True)
class HyperShape:
    """Geometry of one hyper-connection: `streams` residual streams of `hidden` values, a
    low-rank mixing vector of `rank`, quantization groups of `group_size`, and the dtype of its
    weights, which the rows must have too."""

    streams: int
    hidden: int
    rank: int
    group_size: int
    eps: float
    dtype: mx.Dtype

    @property
    def width(self) -> int:
        return self.streams * self.hidden

    @property
    def per_thread(self) -> int:
        """Values of a row one thread of the projection kernel owns."""
        return self.width // THREADS

    @property
    def per_lane(self) -> int:
        """Values of the low-rank vector one lane of the mix kernel multiplies."""
        return self.rank // SIMD_WIDTH


def _is_quantized(linear: Any, group_size: int) -> bool:
    return (
        isinstance(linear, nn.QuantizedLinear)
        and (linear.bits, linear.group_size, linear.mode) == (QUANT_BITS, group_size, "affine")
        and "biases" in linear
        and "bias" not in linear
    )


def plan(module: Any) -> HyperShape | None:
    """What the kernels need to know of `module`, or None when they cannot run it: anything but
    a hyper-connection with 8-bit affine projections and a dense injection of one dtype, in
    sizes the two kernels tile exactly (see their sources)."""
    if not metal_ready() or "block_inject_weight" not in module:
        return None
    down, up = module.input_mix_weight_down, module.input_mix_weight_up
    if not isinstance(down, nn.QuantizedLinear):
        return None
    shape = HyperShape(
        streams=int(module.hc_count),
        hidden=int(module.hidden_size),
        rank=int(down.weight.shape[0]),
        group_size=int(down.group_size),
        eps=float(module.hc_norm.eps),
        dtype=module.hc_norm.weight.dtype,
    )
    each, lane = shape.per_thread, shape.per_lane
    tiles = (
        shape.dtype in KERNEL_DTYPES
        and shape.width % THREADS == 0
        and each % PACK == 0
        and shape.group_size % each == 0
        and (shape.hidden // each) % SIMD_WIDTH == 0
        and shape.rank % (SIMD_WIDTH * PACK) == 0
        and shape.group_size % lane == 0
        and shape.hidden % MIX_GROUPS == 0
    )
    layout = (
        _is_quantized(down, shape.group_size)
        and _is_quantized(up, shape.group_size)
        and down.weight.shape == (shape.rank, shape.width // PACK)
        and up.weight.shape == (shape.width, shape.rank // PACK)
        and module.block_inject_weight.weight.shape == (shape.streams, shape.width)
        and "bias" not in module.block_inject_weight
        and module.block_inject_weight.weight.dtype == shape.dtype
        and down.scales.dtype == shape.dtype
        and up.scales.dtype == shape.dtype
        and down.biases.dtype == shape.dtype
        and up.biases.dtype == shape.dtype
    )
    return shape if tiles and layout else None


@cache
def _consts(eps: float) -> mx.array:
    return mx.array([eps], dtype=mx.float32)


def hyper_connection(
    module: Any, shape: HyperShape, hidden: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    """`(mixed, hidden, injection gate)` of the connection, as the stock forward returns them;
    `hidden` has the dtype and width `shape` was made for."""
    *lead, width = hidden.shape
    rows = hidden.size // width
    flat = mx.contiguous(hidden.reshape(rows, width))
    down, up = module.input_mix_weight_down, module.input_mix_weight_up
    outputs = shape.rank + shape.streams
    activated, gate, normed = _project_kernel()(
        inputs=[
            flat,
            module.hc_norm.weight,
            down.weight,
            down.scales,
            down.biases,
            module.block_inject_weight.weight,
            _consts(shape.eps),
        ],
        template=[
            ("T", hidden.dtype),
            ("K", width),
            ("E", shape.per_thread),
            ("G", shape.hidden),
            ("GS", shape.group_size),
            ("R", shape.rank),
            ("NS", shape.streams),
            ("SGS", SIMDGROUPS),
        ],
        grid=(THREADS * outputs, rows, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(rows, shape.rank), (rows, shape.streams), (rows, width)],
        output_dtypes=[hidden.dtype, hidden.dtype, hidden.dtype],
    )
    (mixed,) = _mix_kernel()(
        inputs=[activated, normed, up.weight, up.scales, up.biases],
        template=[
            ("T", hidden.dtype),
            ("K", width),
            ("H", shape.hidden),
            ("GS", shape.group_size),
            ("R", shape.rank),
            ("NS", shape.streams),
            ("LE", shape.per_lane),
        ],
        grid=(SIMD_WIDTH * shape.hidden, rows, 1),
        threadgroup=(SIMD_WIDTH * MIX_GROUPS, 1, 1),
        output_shapes=[(rows, shape.hidden)],
        output_dtypes=[hidden.dtype],
    )
    return (
        mixed.reshape(*lead, shape.hidden),
        hidden,
        gate.reshape(*lead, shape.streams),
    )

"""Fused expert kernels for decode: gate+up+SwiGLU in one launch, down+combine in one launch.

The dot products follow the lane partition and the add order of MLX's `qmv_fast`
(mlx/backend/metal/kernels/quantized.h, MIT licence, Copyright Apple Inc.), so each routed row
comes out bit for bit as the gather matmul produces it. The epilogues repeat the rounding steps
of the ops they absorb: the compiled SwiGLU and the combine kernel in `kernels.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any, Final, cast

import mlx.core as mx

from silica_engine.fastpath.kernels import SIMD_WIDTH, metal_ready

# MLX picks its fast quantized matvec when K is a multiple of this and N of ROWS_PER_GROUP.
FAST_K_MULTIPLE: Final = 512
ROWS_PER_GROUP: Final = 8
SUPPORTED_BITS: Final = (4, 5, 6, 8)
AFFINE: Final = "affine"
# Each simdgroup produces this many output rows of one expert.
UNITS_PER_SIMDGROUP: Final = 2
SIMDGROUPS_GATE_UP: Final = 2
UNITS_PER_GROUP: Final = UNITS_PER_SIMDGROUP * SIMDGROUPS_GATE_UP
DOWN_ROWS_PER_SIMDGROUP: Final = 4

_HEADER = """
template <int bits> inline constexpr short pack_factor() { return (bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits); }
template <int bits> inline constexpr short bytes_per_pack() { return ((bits & (bits - 1)) == 0) ? 4 : (bits == 5 ? 5 : 3); }

template <typename T, int VPT, int bits>
inline float load_vector(const device T* x, thread float* xt) {
  float sum = 0;
  if (bits == 4) {
    for (int i = 0; i < VPT; i += 4) {
      sum += float(x[i]) + float(x[i+1]) + float(x[i+2]) + float(x[i+3]);
      xt[i] = x[i]; xt[i+1] = x[i+1] / 16.0f; xt[i+2] = x[i+2] / 256.0f; xt[i+3] = x[i+3] / 4096.0f;
    }
  } else if (bits == 5) {
    for (int i = 0; i < VPT; i += 8) {
      sum += float(x[i]) + float(x[i+1]) + float(x[i+2]) + float(x[i+3]) + float(x[i+4]) + float(x[i+5]) + float(x[i+6]) + float(x[i+7]);
      xt[i] = x[i]; xt[i+1] = x[i+1] / 32.0f; xt[i+2] = x[i+2] / 4.0f; xt[i+3] = x[i+3] / 128.0f;
      xt[i+4] = x[i+4] / 16.0f; xt[i+5] = x[i+5] / 2.0f; xt[i+6] = x[i+6] / 64.0f; xt[i+7] = x[i+7] / 8.0f;
    }
  } else if (bits == 6) {
    for (int i = 0; i < VPT; i += 4) {
      sum += float(x[i]) + float(x[i+1]) + float(x[i+2]) + float(x[i+3]);
      xt[i] = x[i]; xt[i+1] = x[i+1] / 64.0f; xt[i+2] = x[i+2] / 16.0f; xt[i+3] = x[i+3] / 4.0f;
    }
  } else {
    for (int i = 0; i < VPT; i++) { sum += x[i]; xt[i] = x[i]; }
  }
  return sum;
}

template <int VPT, int bits>
inline float qdot(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
  float accum = 0;
  if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < VPT / 4; i++) {
      accum += (xt[4*i] * (ws[i] & 0x000f) + xt[4*i+1] * (ws[i] & 0x00f0) + xt[4*i+2] * (ws[i] & 0x0f00) + xt[4*i+3] * (ws[i] & 0xf000));
    }
  } else if (bits == 5) {
    for (int i = 0; i < VPT / 8; i++) {
      xt += 8 * i; w += 5 * i;
      accum += (w[0] & 0x1f) * xt[0];
      accum += (w[0] & 0xe0) * xt[1];
      accum += (w[1] & 0x3) * (xt[1] * 256.0f);
      accum += (w[1] & 0x7c) * xt[2];
      accum += (w[1] & 0x80) * xt[3];
      accum += (w[2] & 0xf) * (xt[3] * 256.0f);
      accum += (w[2] & 0xf0) * xt[4];
      accum += (w[3] & 0x1) * (xt[4] * 256.0f);
      accum += (w[3] & 0x3e) * xt[5];
      accum += (w[3] & 0xc0) * xt[6];
      accum += (w[4] & 0x7) * (xt[6] * 256.0f);
      accum += (w[4] & 0xf8) * xt[7];
    }
  } else if (bits == 6) {
    for (int i = 0; i < VPT / 4; i++) {
      xt += 4 * i; w += 3 * i;
      accum += (w[0] & 0x3f) * xt[0];
      accum += (w[0] & 0xc0) * xt[1];
      accum += (w[1] & 0x0f) * (xt[1] * 256.0f);
      accum += (w[1] & 0xf0) * xt[2];
      accum += (w[2] & 0x03) * (xt[2] * 256.0f);
      accum += (w[2] & 0xfc) * xt[3];
    }
  } else {
    for (int i = 0; i < VPT; i++) accum += xt[i] * w[i];
  }
  return scale * accum + sum * bias;
}

#pragma METAL fp contract(off)
"""

# One threadgroup per (4 hidden units, expert slot, token). Each simdgroup owns two hidden units:
# their gate rows and their up rows. `inds` holds the slot's expert, the shared expert last.
_GATE_UP_SOURCE = """
    constexpr int PPT = 2;
    constexpr int PF = pack_factor<BITS>();
    constexpr int BPP = bytes_per_pack<BITS>();
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int STEP = GS / VPT;
    constexpr int ROWB = K * BPP / PF;
    constexpr int NG = K / GS;

    uint3 tid = threadgroup_position_in_grid;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int token = tid.z;
    int slot = tid.y;
    long expert = inds[token * S + slot];
    int unit = tid.x * UNITS_PER_GROUP + sg * UNITS_PER_SIMDGROUP;
    int rows[4] = {unit, unit + 1, I + unit, I + unit + 1};
    long base = expert * (2 * I);

    const device T* xp = x + (long)token * K + lane * VPT;
    float result[4] = {0, 0, 0, 0};
    for (int k = 0; k < K; k += BLOCK) {
        float xt[VPT];
        float sum = load_vector<T, VPT, BITS>(xp + k, xt);
        for (int j = 0; j < 4; j++) {
            long row = base + rows[j];
            const device uint8_t* wl = (const device uint8_t*)w + row * ROWB + (k / PF) * BPP + lane * PPT * BPP;
            const device T* sc = scales + row * NG + k / GS + lane / STEP;
            const device T* bi = biases + row * NG + k / GS + lane / STEP;
            result[j] += qdot<VPT, BITS>(wl, xt, float(*sc), float(*bi), sum);
        }
    }
    for (int j = 0; j < 4; j++) {
        result[j] = simd_sum(result[j]);
    }
    if (lane == 0) {
        for (int j = 0; j < UNITS_PER_SIMDGROUP; j++) {
            T gate_value = static_cast<T>(result[j]);
            T up_value = static_cast<T>(result[UNITS_PER_SIMDGROUP + j]);
            T sigmoid_y = 1 / (1 + metal::precise::exp(metal::abs(gate_value)));
            T sigmoid_g = (gate_value < 0) ? sigmoid_y : 1 - sigmoid_y;
            T silu = gate_value * sigmoid_g;
            h[((long)token * S + slot) * I + unit + j] = silu * up_value;
        }
    }
"""

# One threadgroup per (4 output columns, token); simdgroup j runs slot j's down projection.
# Slot S-1 is the shared expert. The weighted sum then follows the stock order.
_DOWN_SOURCE = """
    constexpr int PPT = 2;
    constexpr int PF = pack_factor<BITS>();
    constexpr int BPP = bytes_per_pack<BITS>();
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int STEP = GS / VPT;
    constexpr int ROWB = K * BPP / PF;
    constexpr int NG = K / GS;

    uint3 tid = threadgroup_position_in_grid;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int token = tid.z;
    int column0 = tid.x * ROWS_PER_SG;
    long expert = inds[token * S + sg];
    long base = expert * H;

    const device T* xp = h + ((long)token * S + sg) * K + lane * VPT;
    float result[ROWS_PER_SG] = {0, 0, 0, 0};
    for (int k = 0; k < K; k += BLOCK) {
        float xt[VPT];
        float sum = load_vector<T, VPT, BITS>(xp + k, xt);
        for (int j = 0; j < ROWS_PER_SG; j++) {
            long row = base + column0 + j;
            const device uint8_t* wl = (const device uint8_t*)w + row * ROWB + (k / PF) * BPP + lane * PPT * BPP;
            const device T* sc = scales + row * NG + k / GS + lane / STEP;
            const device T* bi = biases + row * NG + k / GS + lane / STEP;
            result[j] += qdot<VPT, BITS>(wl, xt, float(*sc), float(*bi), sum);
        }
    }
    threadgroup T parts[S][ROWS_PER_SG];
    for (int j = 0; j < ROWS_PER_SG; j++) {
        float total = simd_sum(result[j]);
        if (lane == 0) {
            parts[sg][j] = static_cast<T>(total);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < ROWS_PER_SG) {
        int column = column0 + lane;
        T mixed = parts[0][lane] * scores[token * KTOP];
        for (int j = 1; j < KTOP; ++j) {
            mixed = mixed + parts[j][lane] * scores[token * KTOP + j];
        }
        T logit = router_out[token * STRIDE + E];
        T sigmoid_y = 1 / (1 + metal::precise::exp(metal::abs(logit)));
        T gate = (logit < 0) ? sigmoid_y : 1 - sigmoid_y;
        T shared_part = gate * parts[KTOP][lane];
        T result_value = mixed + shared_part;
        out[token * H + column] = ADD_RESIDUAL;
    }
"""

# Checked in these dtypes only; float16 is not among them.
FUSED_MOE_DTYPES: Final = (mx.float32, mx.bfloat16)


def _build(name: str, inputs: list[str], outputs: list[str], source: str) -> Callable[..., Any]:
    return cast(
        Callable[..., Any],
        mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, header=_HEADER, source=source
        ),
    )


@cache
def _gate_up_kernel() -> Callable[..., Any]:
    return _build(
        "silica_moe_gate_up_swiglu",
        ["x", "inds", "w", "scales", "biases"],
        ["h"],
        _GATE_UP_SOURCE,
    )


@cache
def _down_kernel(with_residual: bool) -> Callable[..., Any]:
    names = ["h", "inds", "scores", "router_out", "w", "scales", "biases"]
    if with_residual:
        names.append("residual")
    source = _DOWN_SOURCE.replace(
        "ADD_RESIDUAL",
        "residual[token * H + column] + result_value" if with_residual else "result_value",
    )
    return _build(f"silica_moe_down_combine_{int(with_residual)}", names, ["out"], source)


def supported(
    *,
    dtype: mx.Dtype,
    bits: int,
    group_size: int,
    mode: str,
    hidden: int,
    inter: int,
    has_biases: bool,
    slots: int,
) -> bool:
    """Whether both kernels reproduce the stock matmuls for these shapes."""
    pack = 8 if bits == 5 else 32 // bits if bits != 6 else 4
    block = pack * 2 * SIMD_WIDTH
    return (
        metal_ready()
        and dtype in FUSED_MOE_DTYPES
        and mode == AFFINE
        and has_biases
        and bits in SUPPORTED_BITS
        and hidden % FAST_K_MULTIPLE == 0
        and inter % FAST_K_MULTIPLE == 0
        and hidden % block == 0
        and inter % block == 0
        and hidden % group_size == 0
        and inter % group_size == 0
        and group_size % (pack * 2) == 0
        and inter % UNITS_PER_GROUP == 0
        and (2 * inter) % ROWS_PER_GROUP == 0
        and hidden % DOWN_ROWS_PER_SIMDGROUP == 0
        and MIN_SLOTS <= slots <= MAX_SLOTS
    )


# One threadgroup of this many simdgroups runs a down projection, one slot each.
MAX_SLOTS: Final = 32
MIN_SLOTS: Final = 2


def gate_up_swiglu(
    x: mx.array,
    inds: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group_size: int,
    inter: int,
) -> mx.array:
    """`swiglu(gate, up)` of every selected expert: `[tokens, slots, inter]`.

    `x` is `[tokens, hidden]`, `inds` `[tokens, slots]` with the shared expert in the last slot.
    """
    tokens, hidden = x.shape
    slots = inds.shape[-1]
    (h,) = _gate_up_kernel()(
        inputs=[x, inds, weight, scales, biases],
        template=[
            ("T", x.dtype),
            ("BITS", bits),
            ("GS", group_size),
            ("K", hidden),
            ("I", inter),
            ("S", slots),
            ("UNITS_PER_GROUP", UNITS_PER_GROUP),
            ("UNITS_PER_SIMDGROUP", UNITS_PER_SIMDGROUP),
        ],
        grid=(SIMD_WIDTH * SIMDGROUPS_GATE_UP * (inter // UNITS_PER_GROUP), slots, tokens),
        threadgroup=(SIMD_WIDTH * SIMDGROUPS_GATE_UP, 1, 1),
        output_shapes=[(tokens, slots, inter)],
        output_dtypes=[x.dtype],
    )
    return cast(mx.array, h)


def down_combine(
    h: mx.array,
    *,
    inds: mx.array,
    scores: mx.array,
    router_out: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    residual: mx.array | None,
    bits: int,
    group_size: int,
    num_experts: int,
) -> mx.array:
    """`residual + sum_k(down_k * score_k) + sigmoid(gate) * down_shared`, `[tokens, hidden]`.

    `h` is the output of :func:`gate_up_swiglu`; `residual` is `[tokens, hidden]` or None.
    """
    tokens, slots, inter = h.shape
    hidden = weight.shape[1]
    inputs = [h, inds, scores, router_out, weight, scales, biases]
    if residual is not None:
        inputs.append(residual)
    (out,) = _down_kernel(residual is not None)(
        inputs=inputs,
        template=[
            ("T", h.dtype),
            ("BITS", bits),
            ("GS", group_size),
            ("K", inter),
            ("H", hidden),
            ("S", slots),
            ("KTOP", slots - 1),
            ("E", num_experts),
            ("STRIDE", num_experts + 1),
            ("ROWS_PER_SG", DOWN_ROWS_PER_SIMDGROUP),
        ],
        grid=(SIMD_WIDTH * (hidden // DOWN_ROWS_PER_SIMDGROUP), slots, tokens),
        threadgroup=(SIMD_WIDTH, slots, 1),
        output_shapes=[(tokens, hidden)],
        output_dtypes=[h.dtype],
    )
    return cast(mx.array, out)

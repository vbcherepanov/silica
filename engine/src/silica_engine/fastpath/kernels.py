"""Metal kernels for the glue between the matmuls, numerically identical to the ops they replace."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any, Final, cast

import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel_unpacked

SIMD_WIDTH: Final = 32
MAX_THREADGROUP: Final = 256
MAX_TOP_K: Final = 16
RMS_READS: Final = 4
KERNEL_DTYPES: Final = (mx.float32, mx.float16, mx.bfloat16)


def metal_ready() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


# The stock ops round after every multiply and add; fused multiply-add would skip that rounding.
_NO_CONTRACTION = "#pragma METAL fp contract(off)\n"


def _metal(name: str, inputs: list[str], outputs: list[str], source: str) -> Callable[..., Any]:
    kernel: Callable[..., Any] = cast(
        Callable[..., Any],
        mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            header=_NO_CONTRACTION,
            source=source,
        ),
    )
    return kernel


# One simdgroup per token: softmax over the experts, then the k largest by repeated argmax.
# Ties go to the larger expert index, which is what the stable sort behind argpartition does.
# Sums accumulate in the input dtype in storage order, exactly as the stock reductions do.
_ROUTE_SOURCE = """
    constexpr int PER_LANE = E / 32;
    uint row = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    const device T* in = logits + row * STRIDE;

    float value[PER_LANE];
    float peak = -INFINITY;
    for (int i = 0; i < PER_LANE; ++i) {
        value[i] = static_cast<float>(in[lane + 32 * i]);
        peak = max(peak, value[i]);
    }
    peak = simd_max(peak);
    float total = 0.0f;
    for (int i = 0; i < PER_LANE; ++i) {
        value[i] = fast::exp(value[i] - peak);
        total += value[i];
    }
    float inverse = 1.0f / simd_sum(total);
    for (int i = 0; i < PER_LANE; ++i) {
        value[i] = static_cast<float>(static_cast<T>(value[i] * inverse));
    }

    float best_value[K];
    uint best_index[K];
    for (int round = 0; round < K; ++round) {
        float local_value = -1.0f;
        uint local_index = 0;
        for (int i = 0; i < PER_LANE; ++i) {
            uint index = lane + 32 * i;
            if (value[i] > local_value || (value[i] == local_value && index > local_index)) {
                local_value = value[i];
                local_index = index;
            }
        }
        float winner = simd_max(local_value);
        uint index = simd_max(local_value == winner ? local_index : 0u);
        for (int i = 0; i < PER_LANE; ++i) {
            if (lane + 32 * i == index) {
                value[i] = -2.0f;
            }
        }
        best_value[round] = winner;
        best_index[round] = index;
    }

    if (lane == 0) {
        T normalizer = static_cast<T>(best_value[K - 1]);
        for (int round = K - 2; round >= 0; --round) {
            normalizer = normalizer + static_cast<T>(best_value[round]);
        }
        for (int round = 0; round < K; ++round) {
            T score = static_cast<T>(best_value[round]);
            if (NORM) {
                score = score / normalizer;
            }
            inds[row * KO + (K - 1 - round)] = best_index[round];
            scores[row * K + (K - 1 - round)] = score;
        }
        if (KO > K) {
            inds[row * KO + K] = SHARED;
        }
    }
"""

# One thread per output element: weighted sum over the experts, gated shared expert, residual.
_COMBINE_SOURCE = """
    uint column = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;

    T mixed = routed[row * KR * H + column] * scores[row * K];
    for (int j = 1; j < K; ++j) {
        mixed = mixed + routed[(row * KR + j) * H + column] * scores[row * K + j];
    }

    T logit = router_out[row * STRIDE + E];
    T sigmoid_y = 1 / (1 + metal::precise::exp(metal::abs(logit)));
    T gate = (logit < 0) ? sigmoid_y : 1 - sigmoid_y;
    T shared_part = gate * SHARED_VALUE;
    T result = mixed + shared_part;
    out[row * H + column] = ADD_RESIDUAL;
"""


# Decode front of GatedDeltaNet, one simdgroup per head and sequence: depthwise conv over the
# window, SiLU, the q/k L2 normalisation (as two rms norms plus a scale, like normalize_qk), the
# shifted conv window, and the decay and update gates. Layout of `proj`: qkv | z | b | a.
# Each lane owns READS consecutive channels, which is how the stock rms norm splits a row, so the
# sum of squares is accumulated in the same order.
_GDN_FRONT_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint group = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;

    T act[READS];
    float square = 0.0f;
    for (int i = 0; i < READS; ++i) {
        uint t = lane * READS + i;
        uint c = group * D + t;
        if (t < D) {
            const device T* window = conv_state + b * (KS - 1) * CD + c;
            T taps[KS];
            for (int j = 0; j < KS - 1; ++j) {
                taps[j] = window[j * CD];
            }
            taps[KS - 1] = LAST_TAP;
            float acc = 0.0f;
            for (int j = 0; j < KS; ++j) {
                acc += static_cast<float>(taps[j]) * static_cast<float>(conv_w[c * KS + j]);
            }
            T conv = static_cast<T>(acc);
            T sig = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            sig = (conv < 0) ? sig : 1 - sig;
            act[i] = conv * sig;
            square += static_cast<float>(act[i]) * static_cast<float>(act[i]);
            for (int j = 0; j < KS - 1; ++j) {
                new_state[(b * (KS - 1) + j) * CD + c] = taps[j + 1];
            }
        }
    }

    if (group < 2 * HK) {
        float inverse = metal::precise::rsqrt(simd_sum(square) / D + consts[0]);
        for (int i = 0; i < READS; ++i) {
            uint t = lane * READS + i;
            if (t < D) {
                T normed = static_cast<T>(static_cast<float>(act[i]) * inverse);
                if (group < HK) {
                    q[(b * HK + group) * D + t] = normed * static_cast<T>(consts[1]);
                } else {
                    k[(b * HK + group - HK) * D + t] = normed * static_cast<T>(consts[2]);
                }
            }
        }
    } else {
        uint head = group - 2 * HK;
        for (int i = 0; i < READS; ++i) {
            uint t = lane * READS + i;
            if (t < D) {
                v[(b * HV + head) * D + t] = act[i];
            }
        }
        if (lane == 0) {
            T beta_logit = proj[b * N + CD + VD + head];
            T beta_sig = 1 / (1 + metal::precise::exp(metal::abs(beta_logit)));
            beta[b * HV + head] = BETA_VALUE;

            T shifted = proj[b * N + CD + VD + HV + head] + dt_bias[head];
            T zero = 0;
            T peak = metal::max(shifted, zero);
            T lower = metal::min(shifted, zero);
            constexpr T inf = metal::numeric_limits<T>::infinity();
            T softplus = (lower == -inf || peak == inf)
                ? peak
                : (peak + log1p(metal::exp(lower - peak)));
            float decay = metal::precise::exp(
                -metal::precise::exp(a_log[head]) * static_cast<float>(softplus));
            g[b * HV + head] = G_VALUE;
        }
    }
"""

# Decode back of GatedDeltaNet: rms norm of the recurrence output, gated by SiLU(z) in float.
_GDN_BACK_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint head = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;

    T value[READS];
    float square = 0.0f;
    for (int i = 0; i < READS; ++i) {
        uint t = lane * READS + i;
        if (t < D) {
            value[i] = DELTA_VALUE;
            square += static_cast<float>(value[i]) * static_cast<float>(value[i]);
        }
    }
    float inverse = metal::precise::rsqrt(simd_sum(square) / D + consts[0]);
    for (int i = 0; i < READS; ++i) {
        uint t = lane * READS + i;
        if (t < D) {
            T normed = norm_w[t] * static_cast<T>(static_cast<float>(value[i]) * inverse);
            float gate = static_cast<float>(proj[b * N + CD + head * D + t]);
            float sigmoid_y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
            float silu = gate * ((gate < 0) ? sigmoid_y : 1 - sigmoid_y);
            out[(b * HV + head) * D + t] = static_cast<T>(silu * static_cast<float>(normed));
        }
    }
"""


@cache
def _route_kernel() -> Callable[..., Any]:
    return _metal("silica_moe_route", ["logits"], ["inds", "scores"], _ROUTE_SOURCE)


@cache
def _combine_kernel(with_residual: bool, shared_inline: bool) -> Callable[..., Any]:
    names = ["routed", "scores", "router_out"]
    if not shared_inline:
        names.append("shared")
    if with_residual:
        names.append("residual")
    source = _COMBINE_SOURCE.replace(
        "ADD_RESIDUAL", "residual[row * H + column] + result" if with_residual else "result"
    ).replace(
        "SHARED_VALUE",
        "routed[(row * KR + K) * H + column]" if shared_inline else "shared[row * H + column]",
    )
    return _metal(
        f"silica_moe_combine_{int(with_residual)}{int(shared_inline)}", names, ["out"], source
    )


@cache
def _gdn_front_kernel(masked: bool) -> Callable[..., Any]:
    names = ["proj", "conv_state", "conv_w", "a_log", "dt_bias", "consts"]
    # A masked-out token enters the convolution as zero, as in the stock layer, and leaves the
    # recurrence state alone: decay 1 and update rate 0 keep it bit for bit.
    last_tap = "(mask[b] ? proj[b * N + c] : T(0))" if masked else "proj[b * N + c]"
    beta = "(beta_logit < 0) ? beta_sig : 1 - beta_sig"
    source = (
        _GDN_FRONT_SOURCE.replace("LAST_TAP", last_tap)
        .replace("BETA_VALUE", f"(mask[b] ? ({beta}) : T(0))" if masked else beta)
        .replace("G_VALUE", "(mask[b] ? decay : 1.0f)" if masked else "decay")
    )
    return _metal(
        f"silica_gdn_front_{int(masked)}",
        [*names, "mask"] if masked else names,
        ["q", "k", "v", "g", "beta", "new_state"],
        source,
    )


@cache
def _gdn_back_kernel(masked: bool) -> Callable[..., Any]:
    names = ["delta_out", "proj", "norm_w", "consts"]
    plain = "delta_out[(b * HV + head) * D + t]"
    # The recurrence of a masked-out token produces zeros in the stock layer.
    value = f"(mask[b] ? {plain} : T(0))" if masked else plain
    return _metal(
        f"silica_gdn_back_{int(masked)}",
        [*names, "mask"] if masked else names,
        ["out"],
        _GDN_BACK_SOURCE.replace("DELTA_VALUE", value),
    )


def route_supported(router_out: mx.array, num_experts: int, top_k: int) -> bool:
    return (
        metal_ready()
        and router_out.dtype in KERNEL_DTYPES
        and num_experts % SIMD_WIDTH == 0
        and 0 < top_k <= min(num_experts, MAX_TOP_K)
    )


def moe_route(
    router_out: mx.array,
    *,
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    shared_slot: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Expert indices (ascending by gate) and their scores from `[..., num_experts + 1]` logits.

    The last column is the shared-expert gate and is ignored here. With `shared_slot` the indices
    get one more entry holding that value, the shared expert's row in a stacked weight.
    """
    lead = router_out.shape[:-1]
    slots = top_k + (shared_slot is not None)
    if not route_supported(router_out, num_experts, top_k):
        gates = mx.softmax(router_out[..., :num_experts], axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        if shared_slot is not None:
            tail = mx.full((*lead, 1), shared_slot, dtype=inds.dtype)
            inds = mx.concatenate([inds, tail], axis=-1)
        return inds, scores
    rows = router_out.size // router_out.shape[-1]
    inds, scores = _route_kernel()(
        inputs=[router_out],
        template=[
            ("T", router_out.dtype),
            ("E", num_experts),
            ("K", top_k),
            ("KO", slots),
            ("SHARED", shared_slot or 0),
            ("STRIDE", num_experts + 1),
            ("NORM", norm_topk_prob),
        ],
        grid=(SIMD_WIDTH, rows, 1),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[(rows, slots), (rows, top_k)],
        output_dtypes=[mx.uint32, router_out.dtype],
    )
    return inds.reshape(*lead, slots), scores.reshape(*lead, top_k)


def combine_supported(routed: mx.array) -> bool:
    return metal_ready() and routed.dtype in KERNEL_DTYPES


def moe_combine(
    routed: mx.array,
    scores: mx.array,
    shared: mx.array | None,
    router_out: mx.array,
    residual: mx.array | None,
    *,
    num_experts: int,
) -> mx.array:
    """`residual + sum_k(routed_k * score_k) + sigmoid(shared gate) * shared`, in one kernel.

    Without `shared`, the shared expert's output is the row after the routed ones in `routed`.
    """
    top_k = scores.shape[-1]
    if not combine_supported(routed):
        if shared is None:
            routed, shared = routed[..., :top_k, :], routed[..., top_k, :]
        mixed = (routed * scores[..., None]).sum(axis=-2)
        mixed = mixed + mx.sigmoid(router_out[..., num_experts:]) * shared
        return mixed if residual is None else residual + mixed
    *lead, slots, hidden = routed.shape
    rows = routed.size // (slots * hidden)
    inputs = [routed, scores, router_out]
    if shared is not None:
        inputs.append(shared)
    if residual is not None:
        inputs.append(residual)
    (out,) = _combine_kernel(residual is not None, shared is None)(
        inputs=inputs,
        template=[
            ("T", routed.dtype),
            ("E", num_experts),
            ("K", top_k),
            ("KR", slots),
            ("H", hidden),
            ("STRIDE", num_experts + 1),
        ],
        grid=(hidden, rows, 1),
        threadgroup=(min(hidden, MAX_THREADGROUP), 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[routed.dtype],
    )
    return out.reshape(*lead, hidden)


@dataclass(frozen=True, slots=True)
class GdnShape:
    """Geometry of one GatedDeltaNet layer as the decode kernels need it."""

    key_heads: int
    value_heads: int
    head_dim: int
    conv_kernel: int
    eps: float

    @property
    def key_dim(self) -> int:
        return self.key_heads * self.head_dim

    @property
    def value_dim(self) -> int:
        return self.value_heads * self.head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def proj_width(self) -> int:
        return self.conv_dim + self.value_dim + 2 * self.value_heads


def gdn_decode_supported(
    shape: GdnShape, dtype: mx.Dtype, *, dt_bias: mx.array, norm_weight: mx.array
) -> bool:
    return (
        metal_ready()
        and dtype in KERNEL_DTYPES
        and dt_bias.dtype == dtype
        and norm_weight.dtype == dtype
        and shape.head_dim % RMS_READS == 0
        and shape.head_dim <= RMS_READS * SIMD_WIDTH
        and shape.value_heads % shape.key_heads == 0
    )


@cache
def _front_consts(shape: GdnShape, dtype: mx.Dtype) -> mx.array:
    """Epsilon of the q/k rms norms and the two scales, rounded to `dtype` as the stock ops do."""
    inv_scale = shape.head_dim**-0.5
    return mx.array(
        [
            shape.eps * inv_scale**2,
            mx.array(inv_scale**2).astype(dtype).item(),
            mx.array(inv_scale).astype(dtype).item(),
        ],
        dtype=mx.float32,
    )


@cache
def _back_consts(shape: GdnShape) -> mx.array:
    return mx.array([shape.eps], dtype=mx.float32)


def gdn_front(
    proj: mx.array,
    conv_state: mx.array,
    *,
    conv_weight: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    shape: GdnShape,
    mask: mx.array | None = None,
) -> tuple[mx.array, ...]:
    """q, k, v, decay, beta and the next conv window for one decoded token per sequence.

    `mask` is `[batch, 1]`; a False entry replaces that sequence's token by zero.
    """
    batch = proj.shape[0]
    dtype = proj.dtype
    consts = _front_consts(shape, dtype)
    groups = 2 * shape.key_heads + shape.value_heads
    return tuple(
        _gdn_front_kernel(mask is not None)(
            inputs=[proj, conv_state, conv_weight, a_log, dt_bias, consts]
            + ([] if mask is None else [mask]),
            template=[
                ("T", dtype),
                ("D", shape.head_dim),
                ("HK", shape.key_heads),
                ("HV", shape.value_heads),
                ("KS", shape.conv_kernel),
                ("CD", shape.conv_dim),
                ("VD", shape.value_dim),
                ("N", shape.proj_width),
                ("READS", RMS_READS),
            ],
            grid=(groups * SIMD_WIDTH, batch, 1),
            threadgroup=(SIMD_WIDTH, 1, 1),
            output_shapes=[
                (batch, shape.key_heads, shape.head_dim),
                (batch, shape.key_heads, shape.head_dim),
                (batch, shape.value_heads, shape.head_dim),
                (batch, shape.value_heads),
                (batch, shape.value_heads),
                (batch, shape.conv_kernel - 1, shape.conv_dim),
            ],
            output_dtypes=[dtype, dtype, dtype, mx.float32, dtype, dtype],
        )
    )


def gdn_back(
    delta_out: mx.array,
    proj: mx.array,
    norm_weight: mx.array,
    shape: GdnShape,
    mask: mx.array | None = None,
) -> mx.array:
    """RMS norm of the recurrence output gated by SiLU(z), laid out for the output projection."""
    batch = proj.shape[0]
    consts = _back_consts(shape)
    (out,) = _gdn_back_kernel(mask is not None)(
        inputs=[delta_out, proj, norm_weight, consts] + ([] if mask is None else [mask]),
        template=[
            ("T", proj.dtype),
            ("D", shape.head_dim),
            ("HV", shape.value_heads),
            ("CD", shape.conv_dim),
            ("N", shape.proj_width),
            ("READS", RMS_READS),
        ],
        grid=(shape.value_heads * SIMD_WIDTH, batch, 1),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[(batch, 1, shape.value_dim)],
        output_dtypes=[proj.dtype],
    )
    return out


def delta_step(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
) -> tuple[mx.array, mx.array]:
    """One recurrence step. The stock default kernel is laid out for long prefills and runs
    three times slower on a single token; this one gives the same result to float rounding."""
    native = getattr(mx.fast, "gated_delta_update", None)
    if native is not None:
        y, new_state = native(q, k, v, g, beta, state)
        return y, new_state
    return gated_delta_kernel_unpacked(q, k, v, g, beta, state)

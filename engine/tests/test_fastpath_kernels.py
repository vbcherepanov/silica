from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache
from tiny_qwen import build_model

from silica_engine.fastpath import kernels
from silica_engine.fastpath.check import cache_arrays, probe_input
from silica_engine.fastpath.qwen3_5 import modules

EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
DTYPES = [mx.bfloat16, mx.float16, mx.float32]
F32_RTOL = 1e-4
F32_ATOL = 1e-4
# One float16 ulp is about 1e-3 of the value; the kernel and the stock ops round the sums apart.
F16_RTOL = 2e-3
F16_ATOL = 2e-3


@pytest.fixture
def ops_only(monkeypatch: pytest.MonkeyPatch) -> Any:
    def disable() -> None:
        monkeypatch.setattr(kernels, "metal_ready", lambda: False)

    return disable


def _router_logits(rows: int, dtype: mx.Dtype, seed: int, scale: float = 1.0) -> mx.array:
    logits = mx.random.normal((rows, EXPERTS + 1), key=mx.random.key(seed)) * scale
    logits[:, 5] = logits[:, 200]
    return logits.astype(dtype)


def _equal(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and bool(mx.array_equal(a, b).item())


def _assert_same(a: mx.array, b: mx.array, dtype: mx.Dtype) -> None:
    """Bit for bit in bfloat16, the dtype of the models; the others only to rounding of the sums."""
    if dtype == mx.bfloat16:
        assert _equal(a, b)
        return
    rtol, atol = (F16_RTOL, F16_ATOL) if dtype == mx.float16 else (F32_RTOL, F32_ATOL)
    assert a.shape == b.shape
    assert bool(mx.allclose(a, b, rtol=rtol, atol=atol).item())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [1, 7, 64])
@pytest.mark.parametrize("scale", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("normalize", [True, False])
def test_route_matches_the_stock_ops_bit_for_bit(
    dtype: mx.Dtype, rows: int, scale: float, normalize: bool, ops_only: Any
) -> None:
    logits = _router_logits(rows, dtype, seed=rows, scale=scale)
    kwargs = {"num_experts": EXPERTS, "top_k": TOP_K, "norm_topk_prob": normalize}
    inds, scores = kernels.moe_route(logits, **kwargs)
    ops_only()
    ref_inds, ref_scores = kernels.moe_route(logits, **kwargs)
    assert _equal(inds, ref_inds)
    _assert_same(scores, ref_scores, dtype)


def test_route_appends_the_shared_slot(ops_only: Any) -> None:
    logits = _router_logits(5, mx.bfloat16, seed=3)
    inds, scores = kernels.moe_route(
        logits, num_experts=EXPERTS, top_k=TOP_K, norm_topk_prob=True, shared_slot=EXPERTS
    )
    ops_only()
    ref_inds, ref_scores = kernels.moe_route(
        logits, num_experts=EXPERTS, top_k=TOP_K, norm_topk_prob=True, shared_slot=EXPERTS
    )
    assert inds.shape == (5, TOP_K + 1)
    assert bool((inds[:, -1] == EXPERTS).all().item())
    assert _equal(inds, ref_inds)
    assert _equal(scores, ref_scores)


def test_route_leaves_batch_dimensions_alone() -> None:
    logits = _router_logits(6, mx.bfloat16, seed=4).reshape(2, 3, EXPERTS + 1)
    inds, scores = kernels.moe_route(logits, num_experts=EXPERTS, top_k=TOP_K, norm_topk_prob=True)
    assert inds.shape == (2, 3, TOP_K)
    assert scores.shape == (2, 3, TOP_K)


def test_route_falls_back_when_experts_are_not_a_multiple_of_the_simd_width(
    ops_only: Any,
) -> None:
    logits = mx.random.normal((3, 49), key=mx.random.key(1)).astype(mx.bfloat16)
    inds, scores = kernels.moe_route(logits, num_experts=48, top_k=4, norm_topk_prob=True)
    assert inds.shape == (3, 4)
    assert scores.shape == (3, 4)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [1, 5, 16])
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_combine_matches_the_stock_ops_bit_for_bit(
    dtype: mx.Dtype, rows: int, inline: bool, with_residual: bool, ops_only: Any
) -> None:
    keys = [mx.random.key(rows * 10 + i) for i in range(4)]
    slots = TOP_K + inline
    routed = mx.random.normal((rows, slots, HIDDEN), key=keys[0]).astype(dtype)
    scores = mx.softmax(mx.random.normal((rows, TOP_K), key=keys[1]), axis=-1).astype(dtype)
    router_out = (mx.random.normal((rows, EXPERTS + 1), key=keys[2]) * 2).astype(dtype)
    other = mx.random.normal((rows, HIDDEN), key=keys[3]).astype(dtype)
    shared = None if inline else other
    residual = other if with_residual else None
    got = kernels.moe_combine(routed, scores, shared, router_out, residual, num_experts=EXPERTS)
    ops_only()
    ref = kernels.moe_combine(routed, scores, shared, router_out, residual, num_experts=EXPERTS)
    _assert_same(got, ref, dtype)


def _gated_delta_net(dtype: mx.Dtype) -> Any:
    model = build_model("qwen3_5_moe", dtype=dtype)
    layer = model.layers[0]
    assert layer.is_linear
    return layer.linear_attn


def _decode(
    module: Any, batch: int, dtype: mx.Dtype, mask: mx.array | None = None
) -> tuple[list[mx.array], list[mx.array]]:
    cache = ArraysCache(2)
    module(probe_input((batch, 6, module.in_proj.input_dims), dtype, 1), None, cache)
    outputs = [
        module(probe_input((batch, 1, module.in_proj.input_dims), dtype, 10 + step), mask, cache)
        for step in range(3)
    ]
    return outputs, cache_arrays([cache])


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_gated_delta_net_decode_kernels_match_the_ops_path(
    batch: int, masked: bool, ops_only: Any
) -> None:
    mask = mx.array([[i != 1] for i in range(batch)]) if masked else None
    dtype = mx.bfloat16
    module = modules.FusedGatedDeltaNet.build(_gated_delta_net(dtype))
    assert module is not None
    module.eval()
    assert kernels.gdn_decode_supported(
        module._shape, dtype, dt_bias=module.dt_bias, norm_weight=module.norm.weight
    )
    got = _decode(module, batch, dtype, mask)
    ops_only()
    ref = _decode(module, batch, dtype, mask)
    for a, b in zip(got[0], ref[0], strict=True):
        assert _equal(a, b)
    conv_got, state_got = got[1]
    conv_ref, state_ref = ref[1]
    assert _equal(conv_got, conv_ref)
    assert bool(mx.allclose(state_got, state_ref, rtol=F32_RTOL, atol=F32_ATOL).item())


def test_decode_kernels_are_skipped_when_the_weights_are_not_in_the_input_dtype() -> None:
    module = modules.FusedGatedDeltaNet.build(_gated_delta_net(mx.float32))
    assert module is not None
    assert not kernels.gdn_decode_supported(
        module._shape, mx.bfloat16, dt_bias=module.dt_bias, norm_weight=module.norm.weight
    )


def test_delta_step_without_the_native_op(monkeypatch: pytest.MonkeyPatch) -> None:
    key = mx.random.key(2)
    q = mx.random.normal((2, 1, 2, 128), key=key).astype(mx.bfloat16)
    v = mx.random.normal((2, 1, 4, 128), key=key).astype(mx.bfloat16)
    g = mx.random.uniform(0.5, 1.0, shape=(2, 1, 4), key=key)
    beta = mx.random.uniform(shape=(2, 1, 4), key=key).astype(mx.bfloat16)
    state = mx.random.normal((2, 4, 128, 128), key=key)
    native = kernels.delta_step(q, q, v, g=g, beta=beta, state=state)
    monkeypatch.delattr(mx.fast, "gated_delta_update")
    fallback = kernels.delta_step(q, q, v, g=g, beta=beta, state=state)
    assert bool(mx.allclose(native[0], fallback[0], rtol=F32_RTOL, atol=F32_ATOL).item())
    assert bool(mx.allclose(native[1], fallback[1], rtol=F32_RTOL, atol=F32_ATOL).item())

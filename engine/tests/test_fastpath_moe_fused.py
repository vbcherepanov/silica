"""The fused expert kernels give the same bits as the matmuls and combine they replace."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models.activations import swiglu
from mlx_lm.models.cache import make_prompt_cache
from tiny_qwen import build_model, new_pair

from silica_engine import fastpath
from silica_engine.fastpath import kernels, moe_fused

EXPERTS = 32
TOP_K = 4
HIDDEN = 1024
INTER = 512
GROUP = 64
PROMPT_LENGTH = 8
BITS = (4, 5, 6, 8)
DTYPES = (mx.bfloat16, mx.float32)

pytestmark = pytest.mark.skipif(not kernels.metal_ready(), reason="needs a Metal device")


def _quantized(shape: tuple[int, ...], bits: int, dtype: mx.Dtype) -> tuple[mx.array, ...]:
    weight, scales, biases = mx.quantize(mx.random.normal(shape) * 0.1, group_size=GROUP, bits=bits)
    return weight, scales.astype(dtype), biases.astype(dtype)


def _reference(
    x: mx.array,
    *,
    inds: mx.array,
    scores: mx.array,
    router: mx.array,
    residual: mx.array | None,
    gate_up: tuple[mx.array, ...],
    down: tuple[mx.array, ...],
    bits: int,
) -> mx.array:
    tokens = x.shape[0]
    rows = mx.arange(tokens * (TOP_K + 1)).reshape(tokens, TOP_K + 1)
    lhs = mx.arange(tokens).reshape(tokens, 1)
    projected = mx.gather_qmm(
        mx.expand_dims(x, (-2, -3)),
        *gate_up,
        lhs_indices=lhs,
        rhs_indices=inds,
        transpose=True,
        group_size=GROUP,
        bits=bits,
    )
    hidden = swiglu(projected[..., :INTER], projected[..., INTER:])
    routed = mx.gather_qmm(
        hidden,
        *down,
        lhs_indices=rows,
        rhs_indices=inds,
        transpose=True,
        group_size=GROUP,
        bits=bits,
    ).squeeze(-2)
    return kernels.moe_combine(routed, scores, None, router, residual, num_experts=EXPERTS)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens", [1, 3, 5])
@pytest.mark.parametrize("with_residual", [True, False])
def test_kernels_match_the_stock_chain_bit_for_bit(
    bits: int, dtype: mx.Dtype, tokens: int, with_residual: bool
) -> None:
    mx.random.seed(bits * 100 + tokens)
    gate_up = _quantized((EXPERTS + 1, 2 * INTER, HIDDEN), bits, dtype)
    down = _quantized((EXPERTS + 1, HIDDEN, INTER), bits, dtype)
    x = mx.random.normal((tokens, HIDDEN)).astype(dtype)
    router = mx.random.normal((tokens, EXPERTS + 1)).astype(dtype)
    residual = mx.random.normal((tokens, HIDDEN)).astype(dtype) if with_residual else None
    inds, scores = kernels.moe_route(
        router, num_experts=EXPERTS, top_k=TOP_K, norm_topk_prob=True, shared_slot=EXPERTS
    )
    expected = _reference(
        x,
        inds=inds,
        scores=scores,
        router=router,
        residual=residual,
        gate_up=gate_up,
        down=down,
        bits=bits,
    )
    hidden = moe_fused.gate_up_swiglu(x, inds, *gate_up, bits=bits, group_size=GROUP, inter=INTER)
    got = moe_fused.down_combine(
        hidden,
        inds=inds,
        scores=scores,
        router_out=router,
        weight=down[0],
        scales=down[1],
        biases=down[2],
        residual=residual,
        bits=bits,
        group_size=GROUP,
        num_experts=EXPERTS,
    )
    assert got.dtype == expected.dtype
    assert mx.array_equal(got, expected).item()


def _supported(**overrides: Any) -> bool:
    args: dict[str, Any] = {
        "dtype": mx.bfloat16,
        "bits": 5,
        "group_size": 64,
        "mode": "affine",
        "hidden": 2048,
        "inter": 512,
        "has_biases": True,
        "slots": 9,
    }
    args.update(overrides)
    return moe_fused.supported(**args)


def test_supported_accepts_the_qwen_shape() -> None:
    assert _supported()


@pytest.mark.parametrize(
    "override",
    [
        {"dtype": mx.float16},
        {"bits": 3},
        {"mode": "mxfp4"},
        {"has_biases": False},
        {"hidden": 128},
        {"inter": 64},
        {"hidden": 1000},
        {"slots": 1},
        {"slots": moe_fused.MAX_SLOTS + 1},
    ],
)
def test_supported_rejects_shapes_the_stock_kernels_treat_differently(
    override: dict[str, Any],
) -> None:
    assert not _supported(**override)


def _count_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = moe_fused.gate_up_swiglu

    def counting(*args: Any, **kwargs: Any) -> mx.array:
        calls.append(args[0].shape[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(moe_fused, "gate_up_swiglu", counting)
    return calls


def _decode(model: Any, batch: int, steps: int = 4) -> tuple[list[mx.array], list[int]]:
    cache = make_prompt_cache(model)
    prompt = mx.array([[5, 9, 11, 3, 77, 100, 2, 8][:PROMPT_LENGTH]] * batch)
    logits = [model(prompt, cache=cache)[:, -1]]
    tokens = []
    token = mx.argmax(logits[0], axis=-1)[:, None]
    for _ in range(steps):
        tokens.append(int(token[0, 0].item()))
        logits.append(model(token, cache=cache)[:, -1])
        token = mx.argmax(logits[-1], axis=-1)[:, None]
    mx.eval(logits)
    return logits, tokens


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 3])
def test_model_decode_uses_the_fused_kernels_and_keeps_every_logit(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, batch: int
) -> None:
    stock, fast = new_pair(
        "qwen3_5_moe", hidden=HIDDEN // 2, expert_dim=INTER, experts=EXPERTS, dtype=dtype
    )
    report = fastpath.accelerate(fast, fused_moe=True)
    assert report.applied["moe"] > 0
    calls = _count_calls(monkeypatch)
    expected, expected_tokens = _decode(stock, batch)
    got, tokens = _decode(fast, batch)
    assert tokens == expected_tokens
    assert calls
    assert batch in calls
    assert set(calls) <= {batch, PROMPT_LENGTH * batch}
    if dtype == mx.bfloat16:
        assert all(mx.array_equal(a, b).item() for a, b in zip(expected, got, strict=True))
    else:
        assert max(mx.abs(a - b).max().item() for a, b in zip(expected, got, strict=True)) < 1e-4


def test_many_rows_keep_the_sorted_expert_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _, fast = new_pair(
        "qwen3_5_moe", hidden=HIDDEN // 2, expert_dim=INTER, experts=EXPERTS, dtype=mx.bfloat16
    )
    fastpath.accelerate(fast, fused_moe=True)
    calls = _count_calls(monkeypatch)
    _decode(fast, 20, steps=2)
    assert calls == []


def test_models_with_other_shapes_run_unfused(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_model("qwen3_5_moe", experts=EXPERTS, dtype=mx.bfloat16)
    fastpath.accelerate(model, fused_moe=True)
    calls = _count_calls(monkeypatch)
    _decode(model, 1, steps=2)
    assert calls == []


def test_fused_kernels_are_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    _, fast = new_pair(
        "qwen3_5_moe", hidden=HIDDEN // 2, expert_dim=INTER, experts=EXPERTS, dtype=mx.bfloat16
    )
    fastpath.accelerate(fast)
    calls = _count_calls(monkeypatch)
    _decode(fast, 1, steps=2)
    assert calls == []

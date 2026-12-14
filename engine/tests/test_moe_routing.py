from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from tiny_qwen import NUM_EXPERTS, TOP_K, VOCAB, build_model, new_pair

from silica_engine import fastpath, moe_routing
from silica_engine.app import cache_variant
from silica_engine.config import ConfigError, EngineConfig

TOKENS = 6
MORE_EXPERTS = 2 * TOP_K


def _model_dir(tmp_path: Path, config: dict[str, Any]) -> Path:
    folder = tmp_path / "model"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def _logits(model: Any) -> mx.array:
    ids = mx.arange(TOKENS).reshape(1, TOKENS) % VOCAB
    out = model(ids)
    mx.eval(out)
    return out


def test_the_alpha_of_a_tiny_tensor() -> None:
    raw = mx.array([[0.1, 0.2, 0.3, 0.4], [0.05, 0.05, 0.1, 0.8]])
    scores = moe_routing.token_alpha_scores(raw, trained_top_k=2)
    # Row 0: top-2 mass 0.7, all four 1.0: weights are renormalised (sum 1) times 1 / 0.7.
    # Row 1: top-2 mass 0.9.
    expected = mx.array(
        [
            [0.1 / 0.7, 0.2 / 0.7, 0.3 / 0.7, 0.4 / 0.7],
            [0.05 / 0.9, 0.05 / 0.9, 0.1 / 0.9, 0.8 / 0.9],
        ]
    )
    assert bool(mx.allclose(scores, expected, rtol=1e-6).item())
    alpha = scores.sum(axis=-1)
    assert bool(mx.allclose(alpha, mx.array([1 / 0.7, 1 / 0.9]), rtol=1e-6).item())


def test_alpha_is_one_when_the_active_experts_are_the_trained_ones() -> None:
    raw = mx.array([[0.1, 0.2, 0.3, 0.4]])
    scores = moe_routing.token_alpha_scores(raw, trained_top_k=4)
    assert bool(mx.allclose(scores.sum(axis=-1), mx.array([1.0]), rtol=1e-6).item())


def test_the_alpha_keeps_the_dtype() -> None:
    raw = mx.array([[0.1, 0.2, 0.3, 0.4]]).astype(mx.bfloat16)
    assert moe_routing.token_alpha_scores(raw, 2).dtype == mx.bfloat16


def test_expert_counts_come_from_the_config(tmp_path: Path) -> None:
    flat = _model_dir(tmp_path, {"num_experts": 64, "num_experts_per_tok": 6})
    assert moe_routing.read_experts(flat) == moe_routing.Experts(64, 6)
    nested = _model_dir(tmp_path, {"text_config": {"num_experts": 256, "num_experts_per_tok": 8}})
    assert moe_routing.read_experts(nested) == moe_routing.Experts(256, 8)
    dense = _model_dir(tmp_path, {"hidden_size": 8})
    assert moe_routing.read_experts(dense) is None
    assert moe_routing.read_experts(tmp_path / "missing") is None


def test_the_options_are_validated(tmp_path: Path) -> None:
    folder = _model_dir(tmp_path, {"num_experts": 64, "num_experts_per_tok": 6})
    moe_routing.validate(folder, None, "none")
    moe_routing.validate(folder, 64, "token-alpha")
    for bad in (0, 65, -1):
        with pytest.raises(moe_routing.MoeRoutingError, match="within"):
            moe_routing.validate(folder, bad, "none")
    with pytest.raises(moe_routing.MoeRoutingError, match="moe_rescale"):
        moe_routing.validate(folder, None, "alpha")
    dense = _model_dir(tmp_path / "d", {"hidden_size": 8})
    moe_routing.validate(dense, None, "none")
    for active, rescale in ((4, "none"), (None, "token-alpha")):
        with pytest.raises(moe_routing.MoeRoutingError, match="mixture-of-experts"):
            moe_routing.validate(dense, active, rescale)


def test_the_cache_tag_is_empty_for_the_trained_routing(tmp_path: Path) -> None:
    folder = _model_dir(tmp_path, {"num_experts": 64, "num_experts_per_tok": 6})
    assert moe_routing.cache_tag(folder, None, "none") == ""
    assert moe_routing.cache_tag(folder, 6, "none") == ""
    assert moe_routing.cache_tag(folder, 8, "none") == "-moe8"
    assert moe_routing.cache_tag(folder, 8, "token-alpha") == "-moe8a2"
    assert moe_routing.cache_tag(folder, None, "token-alpha") == "-moe6a2"
    assert moe_routing.cache_tag(tmp_path / "missing", None, "none") == ""


def test_the_engine_config_rejects_what_does_not_fit(tmp_path: Path) -> None:
    moe = _model_dir(tmp_path / "m", {"num_experts": 16, "num_experts_per_tok": 4})
    socket = tmp_path / "s"
    assert EngineConfig(model=moe, socket=socket).moe_active_experts is None
    EngineConfig(model=moe, socket=socket, moe_active_experts=8, moe_rescale="token-alpha")
    with pytest.raises(ConfigError, match="within"):
        EngineConfig(model=moe, socket=socket, moe_active_experts=17)
    with pytest.raises(ConfigError, match="moe_rescale"):
        EngineConfig(model=moe, socket=socket, moe_rescale="x")
    dense = _model_dir(tmp_path / "d", {"hidden_size": 8})
    with pytest.raises(ConfigError, match="mixture-of-experts"):
        EngineConfig(model=dense, socket=socket, moe_active_experts=2)


def test_the_cache_variant_separates_routings(tmp_path: Path) -> None:
    moe = _model_dir(tmp_path, {"num_experts": 16, "num_experts_per_tok": 4})
    socket = tmp_path / "s"
    base = EngineConfig(model=moe, socket=socket, compute_dtype="native")
    assert cache_variant(base) == ""
    assert (
        cache_variant(
            EngineConfig(model=moe, socket=socket, compute_dtype="native", moe_active_experts=8)
        )
        == "-moe8"
    )
    half = EngineConfig(model=moe, socket=socket, compute_dtype="float16", moe_active_experts=8)
    assert cache_variant(half) == "-fp16-moe8"


@pytest.mark.parametrize("accelerated", [False, True])
def test_the_trained_number_with_no_rescale_is_bit_identical(accelerated: bool) -> None:
    reference, changed = new_pair("qwen3_5_moe")
    assert moe_routing.apply_active_experts(changed, TOP_K) == TOP_K
    if accelerated:
        fastpath.accelerate(reference)
        fastpath.accelerate(changed)
    assert bool(mx.array_equal(_logits(reference), _logits(changed)).item())


def test_more_experts_change_the_output_and_stay_finite() -> None:
    reference, changed = new_pair("qwen3_5_moe")
    moe_routing.apply_active_experts(changed, MORE_EXPERTS)
    fastpath.accelerate(changed)
    out = _logits(changed)
    assert bool(mx.isfinite(out).all().item())
    assert not bool(mx.array_equal(_logits(reference), out).item())


def test_the_fast_path_follows_the_stock_blocks_at_another_number() -> None:
    stock, other = new_pair("qwen3_5_moe")
    moe_routing.apply_active_experts(stock, MORE_EXPERTS)
    moe_routing.apply_active_experts(other, MORE_EXPERTS)
    report = fastpath.accelerate(other)
    assert report.kept_stock == {}
    assert bool(mx.allclose(_logits(stock), _logits(other), rtol=1e-3, atol=1e-3).item())


def test_rescale_at_the_trained_number_changes_nothing_but_rounding() -> None:
    reference, rescaled = new_pair("qwen3_5_moe")
    fastpath.accelerate(reference)
    fastpath.accelerate(rescaled)
    moe_routing.apply_rescale(rescaled, "token-alpha", TOP_K)
    assert bool(mx.allclose(_logits(reference), _logits(rescaled), rtol=1e-3, atol=1e-3).item())


def test_rescale_with_more_experts_is_finite_and_differs_from_none() -> None:
    plain, rescaled = new_pair("qwen3_5_moe")
    for model in (plain, rescaled):
        moe_routing.apply_active_experts(model, MORE_EXPERTS)
        fastpath.accelerate(model)
    moe_routing.apply_rescale(rescaled, "token-alpha", TOP_K)
    out = _logits(rescaled)
    assert bool(mx.isfinite(out).all().item())
    assert not bool(mx.array_equal(_logits(plain), out).item())


def test_rescale_needs_the_fast_path_blocks() -> None:
    model = build_model("qwen3_5_moe")
    with pytest.raises(moe_routing.MoeRoutingError, match="fast path"):
        moe_routing.apply_rescale(model, "token-alpha", TOP_K)
    moe_routing.apply_rescale(model, "none", TOP_K)


def test_a_model_without_experts_is_refused() -> None:
    dense = build_model("qwen3_5")
    assert moe_routing.apply_active_experts(dense, None) is None
    with pytest.raises(moe_routing.MoeRoutingError, match="no sparse"):
        moe_routing.apply_active_experts(dense, 2)
    with pytest.raises(moe_routing.MoeRoutingError, match="no sparse"):
        moe_routing.apply_rescale(dense, "token-alpha", 2)


def test_the_number_must_fit_the_blocks() -> None:
    model = build_model("qwen3_5_moe")
    with pytest.raises(moe_routing.MoeRoutingError, match="within"):
        moe_routing.apply_active_experts(model, NUM_EXPERTS + 1)


def test_the_cache_variant_separates_stock_from_rewritten_kernels(tmp_path: Path) -> None:
    moe = _model_dir(tmp_path, {"num_experts": 16, "num_experts_per_tok": 4})

    def variant(**fields: Any) -> str:
        return cache_variant(
            EngineConfig(model=moe, socket=tmp_path / "s", compute_dtype="native", **fields)
        )

    assert variant() == ""
    assert variant(fast_path=False) == "-stock"
    assert variant(fast_path=False, fast_path_generic=True) == "-stock"
    assert variant(fast_path_generic=True) == "-generic"
    assert variant(fast_path_fused_moe=True) == "-fusedmoe"
    assert variant(fast_path_generic=True, fast_path_fused_moe=True) == "-generic-fusedmoe"


def test_fewer_routed_experts_than_trained_scale_the_weights_down() -> None:
    gates = mx.array([[0.1, 0.2, 0.3, 0.4]])
    routed = mx.array([[0.4]])
    # Alone the one routed expert would get weight 1 (alpha 1); the trained top-2 hold 0.7 of the
    # mass and the routed one 0.4 of it.
    assert bool(mx.allclose(moe_routing.token_alpha_scores(routed, 2), mx.array([[1.0]])).item())
    scaled = moe_routing.token_alpha_scores(routed, 2, gates)
    assert bool(mx.allclose(scaled, mx.array([[0.4 / 0.7]]), rtol=1e-6).item())


def test_the_full_softmax_agrees_when_at_least_the_trained_experts_are_routed() -> None:
    gates = mx.array([[0.1, 0.2, 0.3, 0.4]])
    routed = mx.array([[0.2, 0.3, 0.4]])
    assert bool(
        mx.allclose(
            moe_routing.token_alpha_scores(routed, 2),
            moe_routing.token_alpha_scores(routed, 2, gates),
            rtol=1e-6,
        ).item()
    )

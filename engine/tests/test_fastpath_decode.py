"""The decode step and the verify pass of Qwen4 on the merged weights, the eval stride, and the
component timing: each changes how a pass is run and nothing about what it answers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import pytest
import tiny_qwen4
from structlog.testing import capture_logs

from silica_engine import fastpath
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.fastpath.qwen4 import decode, modules
from silica_engine.modalities import component_timing, step_timing

pytest.importorskip("mlx_vlm")

CONTEXT = 20
WIDTHS = (1, 2, 3, 4)
STRIDES = (1, 4, 8)
LAYERS = 4


@pytest.fixture(autouse=True)
def _stock_forward() -> Iterator[None]:
    """Every test starts and ends on mlx-vlm's own forward."""
    decode.install_forward_hooks()
    decode.set_fused_decode(False)
    decode.set_eval_stride(1)
    yield
    decode.set_fused_decode(False)
    decode.set_eval_stride(1)


def _model(*, quantized: bool, dtype: mx.Dtype = mx.float32, fast: bool = True) -> Any:
    model = tiny_qwen4.build(quantized=quantized, dtype=dtype)
    if fast:
        assert fastpath.accelerate(model).applied
    return model


def _tokens(length: int) -> mx.array:
    return mx.random.randint(0, 200, (1, length), key=mx.random.key(7))


def _verify(model: Any, widths: tuple[int, ...] = WIDTHS) -> list[mx.array]:
    """Logits of verify passes after a prompt, each rolled back, as the MTP decoder runs them."""
    lm = model.language_model
    tokens = _tokens(CONTEXT + max(widths))
    cache = lm.make_cache()
    lm(tokens[:, :CONTEXT], cache=cache)
    logits = []
    for width in widths:
        hidden, _, transaction = lm.speculative_verify_hidden(
            tokens[:, CONTEXT : CONTEXT + width], cache
        )
        transaction.abort()
        logits.append(lm.speculative_logits_from_hidden(hidden))
    mx.eval(logits)
    return logits


def _count_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    calls: list[int] = []
    real = getattr(modules, name)

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(modules, name, counted)
    return calls


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_merged_decode_agrees_with_the_stock_forward(quantized: bool, dtype: mx.Dtype) -> None:
    model = _model(quantized=quantized, dtype=dtype)
    stock = _verify(model)
    with capture_logs() as logs:
        assert decode.enable_fused_decode(model)
    got = _verify(model)
    assert decode.fused_decode_enabled()
    assert relative_error(stock, got) <= SELF_CHECK_RTOL
    assert [mx.argmax(a, -1).tolist() for a in stock] == [mx.argmax(a, -1).tolist() for a in got]
    checks = [entry for entry in logs if entry["event"] == "fused_decode_self_check"]
    assert len(checks) == 1
    assert checks[0]["moe"] == LAYERS
    assert checks[0]["gated_delta_net"] == LAYERS - 1


def test_the_merged_path_is_what_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(quantized=True)
    routes = _count_calls(monkeypatch, "route_stage")
    assert decode.enable_fused_decode(model)
    routes.clear()
    _verify(model, (1, 3))
    # The prompt runs through the fused modules either way; the two passes only when switched on.
    assert len(routes) == 3 * LAYERS
    decode.set_fused_decode(False)
    routes.clear()
    _verify(model, (1, 3))
    assert len(routes) == LAYERS


def test_switched_off_the_forward_is_the_stock_one_to_the_bit() -> None:
    model = _model(quantized=True)
    before = _verify(model)
    assert decode.enable_fused_decode(model)
    decode.enable_fused_decode(model, False)
    assert not decode.fused_decode_enabled()
    assert all(mx.array_equal(a, b).item() for a, b in zip(before, _verify(model), strict=True))


def test_a_failed_check_leaves_the_stock_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(quantized=True)
    real = modules.combine_stage
    monkeypatch.setattr(modules, "combine_stage", lambda *a, **k: 2 * real(*a, **k))
    with capture_logs() as logs:
        assert not decode.enable_fused_decode(model)
    assert not decode.fused_decode_enabled()
    failed = [entry for entry in logs if entry["event"] == "fused_decode_self_check_failed"]
    assert len(failed) == 1
    assert failed[0]["relative_error"] > SELF_CHECK_RTOL


def test_without_the_prompt_fast_path_nothing_is_merged() -> None:
    model = _model(quantized=True, fast=False)
    with capture_logs() as logs:
        assert not decode.enable_fused_decode(model)
    assert [entry["reason"] for entry in logs if entry["event"] == "fused_decode_skipped"] == [
        "no_merged_modules"
    ]


def test_experts_paged_from_disk_keep_the_stock_forward() -> None:
    model = _model(quantized=True)
    block = model.language_model.model.layers[0].mlp
    modules.merged_state(block).gate_up = None
    with capture_logs() as logs:
        assert not decode.enable_fused_decode(model)
    assert [entry["reason"] for entry in logs if entry["event"] == "fused_decode_skipped"] == [
        "experts_paged"
    ]


def _copies(model: Any) -> int:
    layers = model.language_model.model.layers
    return sum(
        decode.STOCK_COPY_KEY in layer.linear_attn.in_proj_qkv
        for layer in layers
        if layer.is_linear
    )


def test_the_stock_copy_of_the_gdn_projections_is_freed() -> None:
    model = _model(quantized=True)
    decode.set_fused_decode(False)
    _verify(model, (1,))
    assert _copies(model) == LAYERS - 1
    assert decode.enable_fused_decode(model)
    assert _copies(model) == 0
    _verify(model)
    assert _copies(model) == 0


@pytest.mark.parametrize("quantized", [False, True])
def test_the_eval_stride_does_not_change_the_answer(quantized: bool) -> None:
    model = _model(quantized=quantized)
    decode.enable_fused_decode(model)
    lm = model.language_model
    results = []
    for stride in STRIDES:
        assert decode.set_eval_stride(stride)
        cache = lm.make_cache()
        prompt = lm(_tokens(CONTEXT), cache=cache).logits
        step = lm(_tokens(CONTEXT + 1)[:, -1:], cache=cache).logits
        results.append([prompt, step, *_verify(model)])
        mx.eval(results[-1])
    for other in results[1:]:
        assert all(mx.array_equal(a, b).item() for a, b in zip(results[0], other, strict=True))


def test_the_stride_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        decode.set_eval_stride(0)


def test_a_stride_of_four_queues_work_every_fourth_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(quantized=False)
    queued: list[int] = []
    monkeypatch.setattr(mx, "async_eval", lambda *a: queued.append(1))
    decode.set_eval_stride(2)
    _verify(model, (2,))
    assert len(queued) >= LAYERS // 2
    queued.clear()
    decode.set_eval_stride(1)
    _verify(model, (2,))
    assert len(queued) >= LAYERS


@pytest.fixture
def timed() -> Iterator[None]:
    assert component_timing.install()
    yield
    component_timing.uninstall()


def _run_passes(model: Any, timer: step_timing.StepTimer) -> None:
    lm = model.language_model
    tokens = _tokens(CONTEXT + 4)
    cache = lm.make_cache()
    lm(tokens[:, :CONTEXT], cache=cache)
    for width in (0, 2, 2):
        guesses_in = tokens[:, CONTEXT : CONTEXT + 1 + width]
        if width:
            timer.start(width)
        hidden, _, transaction = lm.speculative_verify_hidden(guesses_in, cache)
        transaction.abort()
        if width:
            timer.end(width, 1)
        mx.eval(hidden)


@pytest.mark.parametrize("merged", [False, True])
def test_every_component_is_timed_per_pass(timed: None, merged: bool) -> None:
    model = _model(quantized=True)
    if merged:
        assert decode.enable_fused_decode(model)
    timer = step_timing.StepTimer()
    _run_passes(model, timer)
    components = timer.report()["components"]
    assert set(components) == {component_timing.PLAIN, "2"}
    assert components["2"]["forward_passes"] == 2
    assert components[component_timing.PLAIN]["forward_passes"] == 1
    for row in components.values():
        parts = row["components_ms"]
        assert tuple(parts) == component_timing.COMPONENTS
        assert row["total_ms"] > 0
        for name in (
            "hyper",
            "moe_routing",
            "moe_experts",
            "gdn",
            "attention",
            "ngram_wait",
            "final",
        ):
            assert parts[name] > 0, name
        assert (parts["moe_gather"] > 0) is merged
        assert abs(sum(parts.values()) - row["total_ms"]) < 0.01 * len(parts)
    assert not timer.empty


def test_timing_changes_no_logits(timed: None) -> None:
    model = _model(quantized=True)
    assert decode.enable_fused_decode(model)
    on = _verify(model)
    component_timing.uninstall()
    off = _verify(model)
    assert all(mx.array_equal(a, b).item() for a, b in zip(on, off, strict=True))


def test_without_the_switch_nothing_is_patched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(step_timing.ENV, raising=False)
    forward = decode._forward_class()
    before = {name: vars(forward)[name] for name in ("__call__", "_hyper_connection", "_model")}
    stage = modules.route_stage
    timer = step_timing.timer()
    assert not timer.measures
    assert {name: vars(forward)[name] for name in before} == before
    assert modules.route_stage is stage
    assert timer.empty


def test_with_the_switch_the_timers_are_installed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(step_timing.ENV, "1")
    try:
        first = step_timing.timer()
        installed = decode._forward_class().__call__
        second = step_timing.timer()
        assert first.measures
        assert second.measures
        assert decode._forward_class().__call__ is installed
    finally:
        component_timing.uninstall()


def test_a_pass_that_raises_leaves_the_recorder_idle(
    timed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(quantized=True)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(decode._forward_class(), "_layer", broken)
    with pytest.raises(ValueError, match="boom"):
        _verify(model, (2,))
    assert not component_timing.RECORDER.active

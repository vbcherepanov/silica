"""The hyper-connection kernels of the decode forward: same numbers as mlx-vlm's ops to rounding,
the switch off is the stock forward to the bit, a failed load-time check leaves the stock ops."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import pytest
import tiny_qwen4
from mlx import nn
from structlog.testing import capture_logs

from silica_engine.fastpath import hyper_kernels, kernels
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.fastpath.qwen4 import decode

pytest.importorskip("mlx_vlm")
pytestmark = pytest.mark.skipif(not kernels.metal_ready(), reason="needs the Metal GPU")

CONTEXT = 20
WIDTHS = (1, 2, 3, 4)
STREAMS = 4
HIDDEN = 256
RANK = 128
GROUP = 64
PROMPTS = [[(7 * i + 3) % 200 for i in range(30)], [(11 * i + 5) % 200 for i in range(24)]]
BITS = 8


@pytest.fixture(autouse=True)
def _stock_forward() -> Iterator[None]:
    decode.install_forward_hooks()
    decode.set_fused_decode(False)
    decode.set_fused_hyper(False)
    yield
    decode.set_fused_decode(False)
    decode.set_fused_hyper(False)


def _requantize(module: Any, bits: int) -> None:
    for name in ("input_mix_weight_down", "input_mix_weight_up"):
        module[name] = nn.QuantizedLinear.from_linear(module[name], GROUP, bits)


def _model(dtype: mx.Dtype = mx.float32, *, bits: int = BITS) -> Any:
    """A tiny Qwen4 whose hyper-connections look like the checkpoints': 8-bit affine low-rank
    projections and a dense injection gate."""
    model = tiny_qwen4.build(
        quantized=False,
        dtype=dtype,
        hidden_size=HIDDEN,
        hc_count=STREAMS,
        hc_lowrank=RANK,
    )
    for module in decode._hyper_modules(model):
        _requantize(module, bits)
    mx.eval(model.parameters())
    return model


def _connections(model: Any) -> list[Any]:
    return decode._hyper_modules(model)


def _hidden(model: Any, width: int, seed: int = 3) -> mx.array:
    dtype = _connections(model)[0].hc_norm.weight.dtype
    key = mx.random.key(seed)
    return (mx.random.normal((1, width, STREAMS * HIDDEN), key=key) * 0.7).astype(dtype)


def _tokens(length: int) -> mx.array:
    return mx.random.randint(0, 200, (1, length), key=mx.random.key(7))


def _verify(model: Any, widths: tuple[int, ...] = WIDTHS) -> list[mx.array]:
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


def _stock(module: Any, hidden: mx.array) -> tuple[mx.array, ...]:
    """What mlx-vlm's ops give: the forward's own method, the switch being off."""
    assert not decode.fused_hyper_enabled()
    forward = decode._forward_class()
    out = forward._hyper_connection(forward(), module, hidden)
    mx.eval(out)
    return tuple(out)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("width", WIDTHS)
def test_a_connection_matches_the_stock_ops(dtype: mx.Dtype, width: int) -> None:
    model = _model(dtype)
    for module in _connections(model):
        shape = hyper_kernels.plan(module)
        assert shape is not None
        hidden = _hidden(model, width)
        want = _stock(module, hidden)
        got = hyper_kernels.hyper_connection(module, shape, hidden)
        mx.eval(got)
        assert [t.shape for t in got] == [t.shape for t in want]
        assert [t.dtype for t in got] == [t.dtype for t in want]
        assert mx.array_equal(got[1], want[1]).item()
        assert relative_error([want[0], want[2]], [got[0], got[2]]) <= SELF_CHECK_RTOL


def test_every_row_is_computed_on_its_own() -> None:
    model = _model(mx.float16)
    module = _connections(model)[2]
    shape = hyper_kernels.plan(module)
    assert shape is not None
    wide = _hidden(model, 4)
    whole = hyper_kernels.hyper_connection(module, shape, wide)
    for row in range(4):
        one = hyper_kernels.hyper_connection(module, shape, wide[:, row : row + 1])
        mx.eval(whole, one)
        assert mx.array_equal(whole[0][:, row : row + 1], one[0]).item()
        assert mx.array_equal(whole[2][:, row : row + 1], one[2]).item()


def test_the_kernels_are_what_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(mx.float16)
    calls: list[int] = []
    real = hyper_kernels.hyper_connection

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(hyper_kernels, "hyper_connection", counted)
    with capture_logs() as logs:
        assert decode.enable_fused_hyper(model, PROMPTS)
    assert decode.fused_hyper_enabled()
    checks = [entry for entry in logs if entry["event"] == "fused_hyper_self_check"]
    assert len(checks) == 1
    assert checks[0]["hyper_connections"] == len(_connections(model))
    assert checks[0]["worst_error"] <= decode.HYPER_MAX_ERROR
    calls.clear()
    _verify(model, (1, 3))
    # Two passes, each through every connection of the layers; the mixer before the head is stock.
    assert len(calls) == 2 * len(_connections(model))
    decode.set_fused_hyper(False)
    calls.clear()
    _verify(model, (1, 3))
    assert not calls


def test_the_forward_agrees_with_the_stock_one() -> None:
    model = _model(mx.float16)
    stock = _verify(model)
    assert decode.enable_fused_hyper(model, PROMPTS)
    got = _verify(model)
    assert relative_error(stock, got) <= SELF_CHECK_RTOL
    assert [mx.argmax(a, -1).tolist() for a in stock] == [mx.argmax(a, -1).tolist() for a in got]


def test_switched_off_the_forward_is_the_stock_one_to_the_bit() -> None:
    model = _model(mx.float16)
    before = _verify(model)
    assert decode.enable_fused_hyper(model, PROMPTS)
    decode.enable_fused_hyper(model, PROMPTS, False)
    assert not decode.fused_hyper_enabled()
    assert all(mx.array_equal(a, b).item() for a, b in zip(before, _verify(model), strict=True))


def _corrupt(monkeypatch: pytest.MonkeyPatch, only: Any = None) -> None:
    real = hyper_kernels.hyper_connection

    def wrong(module: Any, shape: Any, hidden: mx.array) -> Any:
        mixed, kept, gate = real(module, shape, hidden)
        if only is not None and module is not only:
            return mixed, kept, gate
        return 1.5 * mixed, kept, gate

    monkeypatch.setattr(hyper_kernels, "hyper_connection", wrong)


def test_a_failed_check_leaves_the_stock_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(mx.float16)
    _corrupt(monkeypatch)
    with capture_logs() as logs:
        assert not decode.enable_fused_hyper(model, PROMPTS)
    assert not decode.fused_hyper_enabled()
    failed = [entry for entry in logs if entry["event"] == "fused_hyper_self_check_failed"]
    assert len(failed) == 1
    assert failed[0]["worst_error"] > decode.HYPER_MAX_ERROR


def test_one_bad_connection_keeps_every_one_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(mx.float16)
    _corrupt(monkeypatch, only=_connections(model)[5])
    with capture_logs() as logs:
        assert not decode.enable_fused_hyper(model, PROMPTS)
    assert not decode.fused_hyper_enabled()
    failed = [entry for entry in logs if entry["event"] == "fused_hyper_self_check_failed"]
    assert [entry["worst_at"] for entry in failed] == ["layer 2 mlp"]
    assert failed[0]["hyper_connections"] == len(_connections(model))


def test_the_check_measures_every_connection_on_real_inputs() -> None:
    model = _model(mx.float16)
    decode.plan_hyper(model)
    result = decode.hyper_check(model, PROMPTS)
    assert result.connections == len(_connections(model))
    assert result.passed
    assert result.worst_error <= decode.HYPER_MAX_ERROR / 4
    assert result.least_equal >= decode.HYPER_MIN_EQUAL


def test_without_check_texts_nothing_is_switched_on() -> None:
    model = _model(mx.float16)
    with capture_logs() as logs:
        assert not decode.enable_fused_hyper(model, [])
    assert [e["reason"] for e in logs if e["event"] == "fused_hyper_skipped"] == [
        "no_check_prompts"
    ]


def test_other_layouts_keep_the_stock_ops() -> None:
    model = _model(mx.float16, bits=4)
    assert all(hyper_kernels.plan(module) is None for module in _connections(model))
    with capture_logs() as logs:
        assert not decode.enable_fused_hyper(model, PROMPTS)
    skipped = [entry for entry in logs if entry["event"] == "fused_hyper_skipped"]
    assert [entry["reason"] for entry in skipped] == ["unsupported_layout"]


def test_a_row_of_another_dtype_takes_the_stock_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(mx.float16)
    assert decode.enable_fused_hyper(model, PROMPTS)
    calls: list[int] = []
    monkeypatch.setattr(hyper_kernels, "hyper_connection", lambda *a, **k: calls.append(1))
    module = _connections(model)[0]
    forward = decode._forward_class()
    out = forward._hyper_connection(forward(), module, _hidden(model, 1).astype(mx.float32))
    mx.eval(out)
    assert not calls


def test_the_final_mixer_has_no_plan() -> None:
    model = _model(mx.float16)
    mixer = model.language_model.model.hyper_connection_mixer
    assert hyper_kernels.plan(mixer) is None


def test_the_switch_is_off_until_enabled() -> None:
    assert not decode.fused_hyper_enabled()
    decode.enable_fused_hyper(_model(mx.float16), False)
    assert not decode.fused_hyper_enabled()


def test_configure_applies_the_hyper_switch_on_its_own() -> None:
    model = _model(mx.float16)
    decode.configure(model, fused=False, hyper=True, eval_stride=None, check_prompts=PROMPTS)
    assert decode.fused_hyper_enabled()
    decode.configure(model, fused=True, hyper=False, eval_stride=None, check_prompts=PROMPTS)
    assert not decode.fused_hyper_enabled()

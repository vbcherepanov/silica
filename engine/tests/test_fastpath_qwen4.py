"""The fast path of the Qwen4 classes of mlx-vlm changes the speed of a prompt and nothing else."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
import tiny_qwen4
from mlx.utils import tree_flatten
from structlog.testing import capture_logs
from test_mtp import Always, Oracle, _with_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt

from silica_engine import fastpath
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.modalities.vision_backend import MlxVlmBackend

pytest.importorskip("mlx_vlm")

CHUNK = 40
DECODE_STEPS = 6
LAYERS = 4
APPLIED = {"moe": LAYERS, "gated_delta_net": LAYERS - 1, "hyper_connection": 2 * LAYERS}
BIG_EXPERT_DIM = 1024


def _tokens(length: int, rows: int = 1) -> mx.array:
    return mx.array([_prompt(length, row + 1) for row in range(rows)])


def _read(model: Any, rows: int, steps: list[mx.array]) -> list[mx.array]:
    """Logits of a prompt read in two chunks and then answered one token at a time."""
    language = model.language_model
    cache = language.make_cache()
    prompt = _tokens(2 * CHUNK, rows)
    logits = [
        language(prompt[:, :CHUNK], cache=cache).logits,
        language(prompt[:, CHUNK:], cache=cache).logits,
    ]
    for step in steps:
        logits.append(language(step, cache=cache).logits)
    return logits


def _greedy(logits: list[mx.array]) -> list[list[int]]:
    return [mx.argmax(piece, axis=-1).reshape(-1).tolist() for piece in logits]


def _answer_tokens(rows: int) -> list[mx.array]:
    return [mx.array([[7 + step]] * rows) for step in range(DECODE_STEPS)]


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("rows", [1, 2])
def test_prompt_and_answer_logits_match_the_stock_model(quantized: bool, rows: int) -> None:
    stock = tiny_qwen4.build(quantized=quantized)
    fast = tiny_qwen4.build(quantized=quantized)
    report = fastpath.accelerate(fast)
    assert dict(report.applied) == APPLIED
    assert not report.kept_stock
    assert report.self_checked
    expected = _read(stock, rows, _answer_tokens(rows))
    got = _read(fast, rows, _answer_tokens(rows))
    mx.eval(expected, got)
    assert relative_error(expected, got) < SELF_CHECK_RTOL
    assert _greedy(got) == _greedy(expected)


@pytest.mark.parametrize("quantized", [False, True])
def test_the_merged_weights_are_not_parameters(quantized: bool) -> None:
    fast = tiny_qwen4.build(quantized=quantized)
    before = dict(tree_flatten(fast.parameters()))
    fastpath.accelerate(fast)
    after = dict(tree_flatten(fast.parameters()))
    assert sorted(after) == sorted(before)
    assert all(after[name].shape == before[name].shape for name in before)
    assert all(mx.array_equal(after[name], before[name]).item() for name in before)


def test_unmerged_weights_are_freed() -> None:
    model = tiny_qwen4.build(quantized=False, moe_intermediate_size=BIG_EXPERT_DIM)
    gate_up = sum(
        layer.mlp.switch_mlp.gate_proj.weight.nbytes + layer.mlp.switch_mlp.up_proj.weight.nbytes
        for layer in model.language_model.model.layers
    )
    mx.clear_cache()
    before = mx.get_active_memory()
    fastpath.accelerate(model)
    mx.eval(model.parameters())
    mx.clear_cache()
    assert mx.get_active_memory() - before < gate_up * 0.1


def test_a_second_pass_changes_nothing() -> None:
    model = tiny_qwen4.build(quantized=True)
    fastpath.accelerate(model)
    again = fastpath.accelerate(model)
    assert not again.changed


def test_a_failed_self_check_keeps_the_stock_module(monkeypatch: pytest.MonkeyPatch) -> None:
    from silica_engine.fastpath import kernels  # noqa: PLC0415

    real = kernels.moe_combine
    monkeypatch.setattr(kernels, "moe_combine", lambda *a, **k: 2 * real(*a, **k))
    model = tiny_qwen4.build(quantized=True)
    stock_class = type(model.language_model.model.layers[0].mlp)
    with capture_logs() as logs:
        report = fastpath.accelerate(model)
    assert dict(report.kept_stock) == {"moe:self_check": LAYERS}
    assert "moe" not in report.applied
    assert report.applied["gated_delta_net"] == LAYERS - 1
    assert all(type(layer.mlp) is stock_class for layer in model.language_model.model.layers)
    failed = [entry for entry in logs if entry["event"] == "self_check_failed"]
    assert len(failed) == LAYERS
    assert {entry["component"] for entry in failed} == {"moe"}


def test_without_the_qwen4_classes_nothing_is_touched() -> None:
    from mlx import nn  # noqa: PLC0415

    report = fastpath.accelerate(nn.Sequential(nn.Linear(4, 4)))
    assert not report.changed
    assert report.accelerator is None


def _backend(*, fast: bool) -> MlxVlmBackend:
    from mlx_vlm.utils import StoppingCriteria  # noqa: PLC0415

    model = tiny_qwen4.build(quantized=True)
    if fast:
        assert fastpath.accelerate(model).changed
    tokenizer = SimpleNamespace(stopping_criteria=StoppingCriteria([]))
    return MlxVlmBackend(model, SimpleNamespace(tokenizer=tokenizer))


def test_a_batch_of_rows_answers_as_without_the_fast_path() -> None:
    prompts = [_prompt(length, length) for length in (70, 9, 33)]
    expected = _generate(_backend(fast=False), prompts, 3)[0]
    assert _generate(_backend(fast=True), prompts, 3)[0] == expected


@pytest.mark.parametrize("count", [1, 3])
def test_verifying_guesses_still_works_and_answers_the_same(count: int) -> None:
    prompt = _prompt(70, 1)
    expected = _generate(_backend(fast=False), [prompt], 1)[0][0]
    backend = _backend(fast=True)
    head = Oracle(expected, {4})
    head.sent = 2
    decoder = _with_head(backend, head, Always(count))
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert decoder.stats.passes > 0
    assert len(expected) == ANSWER_TOKENS


def test_the_vision_loader_reports_what_it_rewrote() -> None:
    from silica_engine.modalities import loaders  # noqa: PLC0415

    model = tiny_qwen4.build(quantized=True)
    with capture_logs() as logs:
        loaders._accelerate_vision(model)
    (entry,) = [entry for entry in logs if entry["event"] == "fast_path"]
    assert entry["accelerator"] == "qwen4"
    assert entry["applied"] == APPLIED

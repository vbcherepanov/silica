from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
import structlog
from mlx import nn
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import BatchKVCache, KVCache, make_prompt_cache
from tiny_qwen import HIDDEN, TOP_K, VOCAB, build_model, new_pair, parameter_bytes

from silica_engine import fastpath
from silica_engine.fastpath.check import SELF_CHECK_RTOL, cache_arrays, relative_error
from silica_engine.fastpath.qwen3_5 import accelerator, modules

TOLERANCE = 1e-4
LAYERS = 4
MODEL_TYPES = ["qwen3_5_moe", "qwen3_5"]


def _tokens(batch: int, length: int, seed: int = 7) -> mx.array:
    return mx.random.randint(0, VOCAB, (batch, length), key=mx.random.key(seed))


def _assert_close(reference: list[mx.array], candidate: list[mx.array]) -> None:
    assert relative_error(reference, candidate) < TOLERANCE


def _logits_and_cache(model: Any, steps: list[mx.array]) -> tuple[list[mx.array], list[mx.array]]:
    cache = make_prompt_cache(model)
    logits = [model(step, cache=cache) for step in steps]
    return logits, cache_arrays(cache)


def _accelerated_pair(model_type: str, **kwargs: Any) -> tuple[Any, Any, fastpath.Report]:
    stock, other = new_pair(model_type, **kwargs)
    return stock, other, fastpath.accelerate(other)


def _fused_layers(model: Any) -> int:
    return sum(
        type(layer.get(name)).__module__ == modules.__name__
        for layer in model.layers
        for name in ("linear_attn", "self_attn", "mlp")
    )


@pytest.fixture(params=MODEL_TYPES)
def pair(request: pytest.FixtureRequest) -> tuple[Any, Any, fastpath.Report]:
    return _accelerated_pair(request.param)


def test_every_component_is_replaced(pair: tuple[Any, Any, fastpath.Report]) -> None:
    _, fast, report = pair
    assert report.accelerator == "qwen3_5"
    assert report.kept_stock == {}
    assert report.applied["gated_delta_net"] == 3
    assert report.applied["attention"] == 1
    assert report.applied.get("moe", 0) + report.applied.get("mlp", 0) == LAYERS
    assert _fused_layers(fast) == 2 * LAYERS


def test_decode_with_cache(pair: tuple[Any, Any, fastpath.Report]) -> None:
    stock, fast, _ = pair
    steps = [_tokens(1, 9), _tokens(1, 1, 8), _tokens(1, 1, 9), _tokens(1, 1, 10)]
    _assert_close(*_logits_and_cache_pair(stock, fast, steps))


def _logits_and_cache_pair(
    stock: Any, fast: Any, steps: list[mx.array]
) -> tuple[list[mx.array], list[mx.array]]:
    ref_logits, ref_cache = _logits_and_cache(stock, steps)
    got_logits, got_cache = _logits_and_cache(fast, steps)
    return ref_logits + ref_cache, got_logits + got_cache


def test_multi_token_prefill(pair: tuple[Any, Any, fastpath.Report]) -> None:
    stock, fast, _ = pair
    _assert_close(*_logits_and_cache_pair(stock, fast, [_tokens(2, 33)]))


def test_decode_without_cache(pair: tuple[Any, Any, fastpath.Report]) -> None:
    stock, fast, _ = pair
    tokens = _tokens(3, 11)
    _assert_close([stock(tokens)], [fast(tokens)])


def test_batched_decode_takes_the_sort_path(pair: tuple[Any, Any, fastpath.Report]) -> None:
    stock, fast, _ = pair
    batch = 16
    assert batch * TOP_K >= modules.SWITCH_SORT_THRESHOLD
    steps = [_tokens(batch, 6), _tokens(batch, 1, 8), _tokens(batch, 1, 9)]
    _assert_close(*_logits_and_cache_pair(stock, fast, steps))


def _generate(model: Any, prompts: list[list[int]], max_tokens: int) -> dict[int, Any]:
    generator = BatchGenerator(model, max_tokens=max_tokens)
    try:
        uids = generator.insert(prompts)
        tokens: dict[int, list[int]] = {uid: [] for uid in uids}
        logprobs: dict[int, list[mx.array]] = {uid: [] for uid in uids}
        finished = 0
        while finished < len(uids):
            _, responses = generator.next()
            for response in responses:
                tokens[response.uid].append(int(response.token))
                logprobs[response.uid].append(response.logprobs)
                finished += response.finish_reason is not None
    finally:
        generator.close()
    return {uid: (tokens[uid], logprobs[uid]) for uid in uids}


def test_batch_generator_with_different_prompt_lengths(
    pair: tuple[Any, Any, fastpath.Report],
) -> None:
    stock, fast, _ = pair
    prompts = [_tokens(1, length, seed).tolist()[0] for length, seed in ((17, 1), (5, 2), (11, 3))]
    reference = _generate(stock, prompts, max_tokens=6)
    candidate = _generate(fast, prompts, max_tokens=6)
    assert reference.keys() == candidate.keys()
    for uid, (ref_tokens, ref_logprobs) in reference.items():
        got_tokens, got_logprobs = candidate[uid]
        assert ref_tokens == got_tokens
        _assert_close(ref_logprobs, got_logprobs)


def _generate_staggered(model: Any, first: list[int], second: list[int], max_tokens: int) -> Any:
    """The second prompt joins the running batch after a few steps, as a new request does."""
    generator = BatchGenerator(model, max_tokens=max_tokens)
    tokens: dict[int, list[int]] = {}
    logprobs: dict[int, list[mx.array]] = {}
    try:
        (uid,) = generator.insert([first])
        tokens[uid], logprobs[uid] = [], []
        steps = 0
        while len(tokens) < 2 or any(len(t) < max_tokens for t in tokens.values()):
            if steps == 4 and len(tokens) == 1:
                (other,) = generator.insert([second])
                tokens[other], logprobs[other] = [], []
            _, responses = generator.next()
            steps += 1
            for response in responses:
                tokens[response.uid].append(int(response.token))
                logprobs[response.uid].append(response.logprobs)
    finally:
        generator.close()
    return tokens, logprobs


@pytest.mark.parametrize("lengths", [(9,), (9, 9), (6, 14)])
def test_batch_generator_without_padding_matches_stock(
    pair: tuple[Any, Any, fastpath.Report], lengths: tuple[int, ...]
) -> None:
    stock, fast, _ = pair
    prompts = [_tokens(1, length, seed).tolist()[0] for seed, length in enumerate(lengths, 1)]
    reference = _generate(stock, prompts, max_tokens=8)
    candidate = _generate(fast, prompts, max_tokens=8)
    for uid, (ref_tokens, ref_logprobs) in reference.items():
        got_tokens, got_logprobs = candidate[uid]
        assert ref_tokens == got_tokens
        _assert_close(ref_logprobs, got_logprobs)


def test_a_sequence_joining_a_running_batch_matches_stock(
    pair: tuple[Any, Any, fastpath.Report],
) -> None:
    stock, fast, _ = pair
    first = _tokens(1, 11, 5).tolist()[0]
    second = _tokens(1, 4, 6).tolist()[0]
    ref_tokens, ref_logprobs = _generate_staggered(stock, first, second, max_tokens=8)
    got_tokens, got_logprobs = _generate_staggered(fast, first, second, max_tokens=8)
    assert list(ref_tokens.values()) == list(got_tokens.values())
    for ref, got in zip(ref_logprobs.values(), got_logprobs.values(), strict=True):
        _assert_close(ref, got)


def test_unpadded_batches_skip_the_mask_and_the_position_array() -> None:
    cache = BatchKVCache(left_padding=[0, 0])
    assert modules._unpadded(cache)
    assert modules._unpadded(cache)
    assert not modules._unpadded(BatchKVCache(left_padding=[0, 2]))
    assert not modules._unpadded(KVCache())


def test_parameter_bytes_are_unchanged() -> None:
    stock, fast, report = _accelerated_pair("qwen3_5_moe")
    assert report.changed
    assert parameter_bytes(fast) == parameter_bytes(stock)


def test_unquantized_weights_are_merged_too() -> None:
    stock, fast, report = _accelerated_pair("qwen3_5_moe", quantize=False)
    assert report.kept_stock == {}
    _assert_close(*_logits_and_cache_pair(stock, fast, [_tokens(2, 12), _tokens(2, 1, 5)]))


def test_bfloat16_stays_within_rounding() -> None:
    stock, fast, _ = _accelerated_pair("qwen3_5_moe", dtype=mx.bfloat16)
    steps = [_tokens(1, 10), _tokens(1, 1, 5)]
    ref, got = _logits_and_cache_pair(stock, fast, steps)
    assert relative_error(ref, got) < SELF_CHECK_RTOL


def test_layer_failing_the_self_check_stays_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    stock, other = new_pair("qwen3_5_moe")
    seen = {"calls": 0}

    def probe(original: Any, fused: Any) -> float:
        seen["calls"] += 1
        return float("inf") if seen["calls"] == 1 else 0.0

    monkeypatch.setattr(
        accelerator,
        "FUSIONS",
        tuple(
            dataclasses.replace(fusion, probe=probe) if fusion.name == "gated_delta_net" else fusion
            for fusion in accelerator.FUSIONS
        ),
    )
    with structlog.testing.capture_logs() as logs:
        report = fastpath.accelerate(other)

    assert report.kept_stock == {"gated_delta_net:self_check": 1}
    assert report.applied["gated_delta_net"] == 2
    assert type(other.layers[0].linear_attn) is type(stock.layers[0].linear_attn)
    assert type(other.layers[1].linear_attn).__module__ == modules.__name__
    warnings = [entry for entry in logs if entry["event"] == "self_check_failed"]
    assert [(entry["layer"], entry["component"]) for entry in warnings] == [(0, "gated_delta_net")]
    _assert_close(*_logits_and_cache_pair(stock, other, [_tokens(1, 7), _tokens(1, 1, 3)]))


def test_replacements_keep_the_inference_mode() -> None:
    _, fast, _ = _accelerated_pair("qwen3_5_moe")
    assert not any(layer.linear_attn.training for layer in fast.layers if layer.is_linear)
    assert not any(layer.mlp.training for layer in fast.layers)


def test_the_model_type_label_does_not_decide_anything() -> None:
    model = build_model("qwen3_5_moe")
    model.model_type = "something_else"
    report = fastpath.accelerate(model)
    assert report.accelerator == "qwen3_5"
    assert report.changed


def test_object_that_is_not_a_model_is_untouched() -> None:
    report = fastpath.accelerate(SimpleNamespace())
    assert report.accelerator is None
    assert report.model_type == ""


def test_second_pass_changes_nothing() -> None:
    _, fast, first = _accelerated_pair("qwen3_5_moe")
    second = fastpath.accelerate(fast)
    assert first.changed
    assert not second.changed
    assert second.kept_stock == {}


def test_mixed_quantization_keeps_the_stock_module() -> None:
    _, other = new_pair("qwen3_5_moe")
    gate = other.layers[0].mlp.shared_expert_gate
    other.layers[0].mlp.shared_expert_gate = nn.QuantizedLinear(
        HIDDEN, 1, bias=False, group_size=gate.group_size, bits=4
    )
    report = fastpath.accelerate(other)
    assert report.kept_stock["moe:unsupported_weights"] == 1
    assert report.applied["moe"] == LAYERS - 1

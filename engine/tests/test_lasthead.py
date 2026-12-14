"""The last position of a prompt pass is projected alone, and the first token is delivered early."""

from __future__ import annotations

import importlib
from typing import Any

import mlx.core as mx
import pytest
import tiny_generic
import tiny_qwen
from mlx_lm.models.cache import make_prompt_cache

from silica_engine.batching import PhasedBatchGenerator
from silica_engine.lasthead import last_logits_of

ROWS = [list(range(5, 5 + length)) for length in (9, 14, 6)]


def _tied_llama() -> Any:
    module = importlib.import_module("mlx_lm.models.llama")
    config = {
        "model_type": "llama",
        **tiny_generic._COMMON,
        "num_hidden_layers": tiny_generic.LAYERS,
        "tie_word_embeddings": True,
    }
    mx.random.seed(3)
    model = module.Model(module.ModelArgs.from_dict(config))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    model.eval()
    return model


@pytest.mark.parametrize("tied", [False, True])
def test_last_logits_equal_those_of_the_whole_pass(tied: bool) -> None:
    model = (
        _tied_llama() if tied else tiny_generic.build_model("llama", bits=None, dtype=mx.float32)
    )
    head = last_logits_of(model)
    assert head is not None
    for row in ROWS:
        tokens = mx.array([row])
        expected = model(tokens, cache=make_prompt_cache(model))[:, -1, :]
        got = head(tokens, make_prompt_cache(model), mx.array([len(row) - 1]))
        assert mx.allclose(got, expected, atol=1e-5).item()


def test_an_architecture_that_is_not_known_keeps_the_separate_step() -> None:
    assert last_logits_of(tiny_qwen.build_model("qwen3_5", dtype=mx.float32)) is None


STEPS_LIMIT = 40


def _tokens(generator: PhasedBatchGenerator, early: list[Any] | None) -> list[int]:
    """The tokens of the first row, from the early delivery and from the steps together."""
    generator.early_sink = None if early is None else early.extend
    produced: list[int] = []
    seen = 0
    for _ in range(STEPS_LIMIT):
        _, responses = generator.next()
        fresh = [] if early is None else early[seen:]
        seen += len(fresh)
        batch = [*fresh, *responses]
        produced += [int(r.token) for r in batch if r.uid == 0]
        if any(r.uid == 0 and r.finish_reason is not None for r in batch):
            return produced
    raise AssertionError("the first row did not finish")


@pytest.mark.parametrize("new_tokens", [1, 6])
@pytest.mark.parametrize("prompts", [ROWS[:1], ROWS])
def test_the_first_token_is_delivered_before_the_step_that_follows_it(
    prompts: list[list[int]], new_tokens: int
) -> None:
    model = tiny_generic.build_model("llama", bits=None, dtype=mx.float32)
    outcomes: dict[str, list[int]] = {}
    delivered: list[Any] = []
    for mode in ("separate", "fused", "early"):
        generator = PhasedBatchGenerator(model, prefill_batch_size=4, prefill_step_size=32)
        if mode == "separate":
            generator._head = None
        generator.insert(
            prompts,
            max_tokens=[new_tokens] * len(prompts),
            all_tokens=[[] for _ in prompts],
        )
        outcomes[mode] = _tokens(generator, delivered if mode == "early" else None)
        generator.close()
    assert outcomes["fused"] == outcomes["separate"]
    assert outcomes["early"] == outcomes["separate"]
    assert len(outcomes["early"]) == new_tokens
    assert delivered
    assert {r.uid for r in delivered} == set(range(len(prompts)))

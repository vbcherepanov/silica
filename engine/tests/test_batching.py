"""PhasedBatchGenerator: the same tokens as mlx-lm's BatchGenerator, delivered earlier."""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
import tiny_generic
import tiny_qwen
from mlx_lm.generate import BatchGenerator

from silica_engine.batching import PhasedBatchGenerator
from silica_engine.config import EngineConfig
from silica_engine.prefix_cache import BLOCK_TOKENS, PrefixCache
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.scheduler import Scheduler, Submission

PROMPTS = [list(range(3, 3 + length)) for length in (9, 40, 17, 25, 6)]
NEW_TOKENS = 12
STEP_SIZE = 16


def greedy_sampler(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


MODELS: dict[str, Callable[[], Any]] = {
    "llama": lambda: tiny_generic.build_model("llama", bits=None, dtype=mx.float32),
    "qwen3_5": lambda: tiny_qwen.build_model("qwen3_5", dtype=mx.float32),
}


@pytest.fixture(scope="module", params=sorted(MODELS))
def model(request: pytest.FixtureRequest) -> Any:
    return MODELS[request.param]()


def _insert(generator: BatchGenerator, prompts: list[list[int]]) -> list[int]:
    return list(
        generator.insert(
            prompts,
            max_tokens=[NEW_TOKENS] * len(prompts),
            samplers=[greedy_sampler] * len(prompts),
            all_tokens=[[] for _ in prompts],
            logits_processors=[[] for _ in prompts],
        )
    )


def _drain(generator: BatchGenerator, uids: list[int]) -> dict[int, list[int]]:
    tokens: dict[int, list[int]] = {uid: [] for uid in uids}
    finished = 0
    while finished < len(uids):
        _, produced = generator.next()
        for response in produced:
            tokens[response.uid].append(int(response.token))
            finished += response.finish_reason is not None
    return tokens


@pytest.mark.parametrize("prefill_batch", [1, 2, 8])
def test_same_tokens_as_the_stock_generator(model: Any, prefill_batch: int) -> None:
    results = []
    for factory in (BatchGenerator, PhasedBatchGenerator):
        generator = factory(model, prefill_batch_size=prefill_batch, prefill_step_size=STEP_SIZE)
        results.append(_drain(generator, _insert(generator, PROMPTS)))
        generator.close()
    assert results[0] == results[1]


def test_a_finished_prompt_decodes_in_the_same_call_that_ends_it(model: Any) -> None:
    generator = PhasedBatchGenerator(model, prefill_batch_size=4, prefill_step_size=64)
    uids = _insert(generator, PROMPTS[:3])
    assert generator.decode() == []
    responses = generator.prefill()
    assert {r.uid for r in responses if r.end_of_prompt} == set(uids)
    first = generator.decode()
    assert {r.uid for r in first} == set(uids)
    generator.close()


def test_decode_before_prompts_keeps_streams_moving(model: Any) -> None:
    generator = PhasedBatchGenerator(model, prefill_batch_size=1, prefill_step_size=64)
    (first,) = _insert(generator, PROMPTS[:1])
    generator.prefill()
    (second,) = _insert(generator, PROMPTS[1:2])
    produced = generator.decode()
    assert [r.uid for r in produced] == [first]
    progress = generator.prefill()
    assert second in {r.uid for r in progress}
    generator.close()


# --- admission gathering -------------------------------------------------------------------------


@pytest.fixture
def idle_scheduler(model_path: Path, tokenizer: Any) -> Callable[[float], Any]:
    def build(gather_ms: float) -> Any:
        config = EngineConfig(
            model=model_path, socket=Path("unused.sock"), admission_gather_ms=gather_ms
        )
        return Scheduler(
            model=None,
            tokenizer=tokenizer,
            config=config,
            governor=None,  # type: ignore[arg-type]
            cache=PrefixCache(
                ram_cap_bytes=0, min_tokens=BLOCK_TOKENS, disk_dir=None, disk_cap_bytes=0
            ),
            samplers=SamplerFactory(SamplingDefaults(), len(tokenizer)),
            emit=lambda _: None,
            prefill_tokens_per_s=1000.0,
        )

    return build


def _submission(index: int) -> Any:
    return Submission(
        id=f"r{index}",
        tokens=[1, 2, 3],
        max_tokens=4,
        initial_state="normal",
        parse_markers=False,
        echo_text=None,
        sampling=None,
        stop=[],
        tools=None,
        logprobs=False,
        top_logprobs=0,
        priority=0,
        arrived=time.monotonic(),
    )


@pytest.mark.model
def test_an_idle_engine_gathers_a_burst_before_it_starts(idle_scheduler: Any) -> None:
    scheduler = idle_scheduler(50.0)
    scheduler.submit(_submission(0))

    def later() -> None:
        for index in (1, 2, 3):
            time.sleep(0.005)
            scheduler.submit(_submission(index))

    thread = threading.Thread(target=later)
    thread.start()
    started = time.monotonic()
    scheduler._drain_inbox()
    thread.join()
    assert len(scheduler._waiting) == 4
    assert time.monotonic() - started < 0.4


@pytest.mark.model
def test_gathering_can_be_switched_off(idle_scheduler: Any) -> None:
    scheduler = idle_scheduler(0.0)
    scheduler.submit(_submission(0))
    started = time.monotonic()
    scheduler._drain_inbox()
    assert len(scheduler._waiting) == 1
    assert time.monotonic() - started < 0.05


@pytest.mark.model
def test_a_busy_engine_does_not_wait(idle_scheduler: Any) -> None:
    scheduler = idle_scheduler(50.0)
    scheduler._running["x"] = object()
    scheduler.submit(_submission(0))
    started = time.monotonic()
    scheduler._drain_inbox()
    assert len(scheduler._waiting) == 1
    assert time.monotonic() - started < 0.04


# --- checkpoints: the state kept after a shared part of the prompt ------------------------------

CHECKPOINT_PROMPT = list(range(3, 43))
HELD_BACK = 2


def _first_state(generator: Any, prompt: list[int], at: int) -> list[Any]:
    """The state of a row at the end of the first segment of its prompt."""
    (uid,) = generator.insert_segments(
        [[prompt[:at], prompt[at:]]],
        max_tokens=[NEW_TOKENS],
        all_tokens=[[]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
    )
    for _ in range(8):
        if any(r.uid == uid and r.end_of_segment for r in generator.prefill()):
            return list(generator.extract_cache([uid])[uid][0])
    raise AssertionError("the end of the segment was never reached")


def _tokens_in(layers: list[Any]) -> int:
    return next(int(layer.offset) for layer in layers if hasattr(layer, "offset"))


def test_the_state_at_a_checkpoint_holds_exactly_the_tokens_before_it(model: Any) -> None:
    at = len(CHECKPOINT_PROMPT) - HELD_BACK
    generator = PhasedBatchGenerator(model, prefill_batch_size=4, prefill_step_size=64)
    layers = _first_state(generator, CHECKPOINT_PROMPT, at)
    if any(hasattr(layer, "offset") for layer in layers):
        assert _tokens_in(layers) == at
    generator.close()


def test_a_checkpoint_right_before_the_last_token_has_no_state_of_its_own(model: Any) -> None:
    """Why the scheduler leaves two tokens behind a checkpoint: with one, the prompt is processed
    in a single pass, and the row already holds every token when the segment ends."""
    at = len(CHECKPOINT_PROMPT) - 1
    generator = PhasedBatchGenerator(model, prefill_batch_size=4, prefill_step_size=64)
    layers = _first_state(generator, CHECKPOINT_PROMPT, at)
    if any(hasattr(layer, "offset") for layer in layers) and generator._head is not None:
        assert _tokens_in(layers) == len(CHECKPOINT_PROMPT)
    generator.close()


def test_identical_prompts_that_share_a_checkpoint_answer_like_one_alone(model: Any) -> None:
    prompt = CHECKPOINT_PROMPT
    at = len(prompt) - HELD_BACK
    alone = PhasedBatchGenerator(model, prefill_batch_size=4, prefill_step_size=64)
    (uid,) = _insert(alone, [prompt])
    expected = _drain(alone, [uid])[uid]
    alone.close()

    generator = PhasedBatchGenerator(model, prefill_batch_size=4, prefill_step_size=64)
    (leader,) = generator.insert_segments(
        [[prompt[:at], prompt[at:]]],
        max_tokens=[NEW_TOKENS],
        all_tokens=[[]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
    )
    state = None
    while state is None:
        if any(r.uid == leader and r.end_of_segment for r in generator.prefill()):
            state = generator.extract_cache([leader])[leader][0]
    followers = [
        generator.insert(
            [prompt[at:]],
            max_tokens=[NEW_TOKENS],
            caches=[copy.deepcopy(state)],
            all_tokens=[prompt[:at]],
            samplers=[greedy_sampler],
            logits_processors=[[]],
        )[0]
        for _ in range(2)
    ]
    tokens = _drain(generator, [leader, *followers])
    generator.close()
    assert all(tokens[uid] == expected for uid in (leader, *followers))

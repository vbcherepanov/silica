"""Batch operations rebuild the KV of a lane one layer at a time: the lane plus a layer at most."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import pytest
import tiny_generic
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ArraysCache, BatchKVCache

from silica_engine.batch_memory import (
    detach,
    extend_layers,
    filter_layers,
    settle,
    settled_finalize,
    split_layers,
)
from silica_engine.batching import PhasedBatchGenerator
from silica_engine.guided.batch import MAX_STATE_DEFER_STEPS

LAYERS = 24
HEADS = 4
HEAD_DIM = 64
TOKENS = 512
ROWS = 8
# One layer being rebuilt next to the one it replaces, and some slack for scalars and masks.
STREAM_LAYERS_BOUND = 3


def _layers(rows: int, tokens: int = TOKENS, count: int = LAYERS) -> list[BatchKVCache]:
    layers = []
    for _ in range(count):
        layer = BatchKVCache([0] * rows)
        layer.keys = mx.random.normal((rows, HEADS, tokens, HEAD_DIM)).astype(mx.bfloat16)
        layer.values = mx.random.normal((rows, HEADS, tokens, HEAD_DIM)).astype(mx.bfloat16)
        layer._idx = tokens
        layer.offset = mx.array([tokens] * rows)
        layers.append(layer)
    mx.eval([layer.state for layer in layers])
    return layers


def _nbytes(layers: list[BatchKVCache]) -> int:
    return sum(int(layer.keys.nbytes + layer.values.nbytes) for layer in layers)


NAIVE_TRIES = 5


def _growth(operation: Callable[[], Any]) -> int:
    """Highest memory use during `operation`, over what was in use before it."""
    mx.clear_cache()
    base = int(mx.get_active_memory())
    mx.reset_peak_memory()
    operation()
    return int(mx.get_peak_memory()) - base


def _layer_bytes(rows: int) -> int:
    return rows * HEADS * TOKENS * HEAD_DIM * 2 * 2


def test_leaving_rows_cost_a_layer_not_a_copy_of_the_lane() -> None:
    layers = _layers(ROWS)
    keep = list(range(ROWS - 2))
    streamed = _growth(lambda: filter_layers(layers, keep))
    assert streamed <= STREAM_LAYERS_BOUND * _layer_bytes(ROWS)
    assert layers[0].keys.shape[0] == ROWS - 2


def test_joining_rows_cost_a_layer_beyond_the_rows_themselves() -> None:
    layers, other = _layers(ROWS), _layers(4)
    layers_again, other_again = _layers(ROWS), _layers(4)

    def lazy() -> None:
        for layer, incoming in zip(layers, other, strict=True):
            layer.extend(incoming)
        mx.eval([layer.state for layer in layers])

    naive = _growth(lazy)
    streamed = _growth(lambda: extend_layers(layers_again, other_again))
    assert naive > 0.5 * _nbytes(layers_again)
    assert streamed <= STREAM_LAYERS_BOUND * _layer_bytes(ROWS + 4)
    assert layers_again[0].keys.shape[0] == ROWS + 4


def test_extending_an_empty_lane_takes_the_rows_over_without_a_copy() -> None:
    incoming = _layers(ROWS)
    keys = incoming[0].keys
    assert extend_layers([], incoming)[0].keys is keys


def test_cutting_rows_out_keeps_both_halves_within_a_layer_of_the_lane() -> None:
    layers = _layers(ROWS)
    take, keep = [1, 3, 5], [0, 2, 4, 6, 7]
    streamed = _growth(lambda: split_layers(layers, keep, take))
    assert streamed <= STREAM_LAYERS_BOUND * _layer_bytes(ROWS)


def test_cut_rows_keep_their_content() -> None:
    layers = _layers(ROWS)
    reference = [layer.keys[2:4] for layer in layers]
    stay, taken = split_layers(layers, keep=[0, 1, 4, 5, 6, 7], take=[2, 3])
    assert [layer.keys.shape[0] for layer in stay] == [ROWS - 2] * LAYERS
    for layer, expected in zip(taken, reference, strict=True):
        assert mx.array_equal(layer.keys, expected).item()


def test_right_padding_is_rolled_in_place_layer_by_layer() -> None:
    def padded() -> list[BatchKVCache]:
        layers = _layers(ROWS)
        for layer in layers:
            layer.prepare(lengths=[TOKENS] * ROWS, right_padding=[0, 3, 0, 5, 0, 0, 1, 0])
        return layers

    def lazy() -> None:
        for layer in layers:
            layer.finalize()
        mx.eval([layer.state for layer in layers])

    # How early the allocator gets buffers back depends on how fast the GPU retires work, which
    # varies with other processes on it: the unstreamed cost is the worst of a few tries.
    naive = 0
    for _ in range(NAIVE_TRIES):
        layers = padded()
        naive = max(naive, _growth(lazy))
    layers = padded()
    restore = settled_finalize(layers)

    def streamed_finalize() -> None:
        for layer in layers:
            layer.finalize()

    streamed = _growth(streamed_finalize)
    restore()
    assert naive > 0.5 * _nbytes(layers)
    assert streamed <= STREAM_LAYERS_BOUND * _layer_bytes(ROWS)
    assert "finalize" not in vars(layers[0])


# --- the generators -----------------------------------------------------------------------------

PROMPT_LENGTHS = [40 + 7 * row for row in range(6)]


def _prompts(lengths: list[int] | None = None) -> list[list[int]]:
    sizes = lengths if lengths is not None else PROMPT_LENGTHS
    return [[3 + (row * 5 + i) % 200 for i in range(n)] for row, n in enumerate(sizes)]


def _drain(generator: Any, wanted: int) -> list[Any]:
    finished: list[Any] = []
    while len(finished) < wanted:
        _, produced = generator.next()
        finished += [r for r in produced if r.finish_reason is not None]
    return finished


@pytest.fixture(scope="module")
def model() -> Any:
    return tiny_generic.build_model("llama", bits=None, dtype=mx.float32, layers=4)


def _generator(
    model: Any, factory: Any = PhasedBatchGenerator, lengths: list[int] | None = None
) -> Any:
    generator = factory(model, prefill_batch_size=8, completion_batch_size=8, prefill_step_size=16)
    prompts = _prompts(lengths)
    generator.insert(
        prompts,
        max_tokens=[4 + row for row in range(len(prompts))],
        all_tokens=[[] for _ in prompts],
    )
    return generator


def test_a_finished_prompt_batch_becomes_the_decoding_batch_without_being_cut(model: Any) -> None:
    generator = _generator(model, lengths=[48] * 6)
    batch_layers = None
    while not len(generator._generation_batch):
        generator.prefill()
        if len(generator._prompt_batch):
            batch_layers = list(generator._prompt_batch.prompt_cache)
    assert batch_layers is not None
    handed_over = generator._generation_batch.prompt_cache
    assert all(a is b for a, b in zip(batch_layers, handed_over, strict=True))
    generator.close()


def test_rows_nobody_wants_are_not_copied_out_of_the_batch(model: Any) -> None:
    asked: list[int] = []

    def gate(tokens: int) -> bool:
        asked.append(tokens)
        return tokens % 2 == 0

    generator = _generator(model)
    generator.state_gate = gate
    finished = _drain(generator, len(PROMPT_LENGTHS))
    kept = {r.uid: bool(r.prompt_cache) for r in finished}
    assert sorted(asked) == sorted(len(r.all_tokens) for r in finished)
    assert all(kept[r.uid] == (len(r.all_tokens) % 2 == 0) for r in finished)
    generator.close()


def test_without_a_gate_every_finished_row_keeps_its_state(model: Any) -> None:
    generator = _generator(model)
    finished = _drain(generator, len(PROMPT_LENGTHS))
    assert all(r.prompt_cache for r in finished)
    generator.close()


ROW_COUNT_TOGETHER = 6
TOGETHER_LENGTH = 24
TOGETHER_NEW_TOKENS = 4


def _together(model: Any) -> Any:
    """Rows of the same length and budget: they all finish in the same decode step."""
    generator = PhasedBatchGenerator(
        model, prefill_batch_size=8, completion_batch_size=8, prefill_step_size=16
    )
    prompts = _prompts([TOGETHER_LENGTH] * ROW_COUNT_TOGETHER)
    generator.insert(
        prompts,
        max_tokens=[TOGETHER_NEW_TOKENS] * len(prompts),
        all_tokens=[[] for _ in prompts],
    )
    return generator


def _states(generator: Any, steps: int, waiting: list[int] | None = None) -> dict[int, Any]:
    """The state each row handed out, whenever it did, over `steps` decode steps; `waiting`
    collects how many finished rows were still in the batch after each step."""
    handed: dict[int, Any] = {}
    for _ in range(steps):
        _, produced = generator.next()
        if waiting is not None:
            waiting.append(generator.lingering)
        for response in produced:
            if response.finish_reason is not None and response.prompt_cache:
                handed[response.uid] = response
    return handed


def _one_per_step(generator: Any) -> None:
    room = [1]
    stock = generator.decode

    def decode() -> Any:
        room[0] = 1
        return stock()

    def gate(_: int) -> bool:
        taken = room[0] > 0
        room[0] = 0
        return taken

    generator.decode = decode
    generator.state_gate = gate
    generator.state_wait = lambda _: True


def test_rows_that_finish_together_are_copied_out_as_the_room_allows(model: Any) -> None:
    control = _together(model)
    reference = _states(control, 12)
    control.close()
    generator = _together(model)
    _one_per_step(generator)
    waiting: list[int] = []
    handed = _states(generator, 12, waiting)
    assert max(waiting) == ROW_COUNT_TOGETHER - 1
    assert sorted(handed) == sorted(reference)
    for uid, response in handed.items():
        expected = reference[uid]
        assert list(response.all_tokens) == list(expected.all_tokens)
        for late, on_time in zip(response.prompt_cache, expected.prompt_cache, strict=True):
            keys, _ = late.keys_and_values()
            wanted, _ = on_time.keys_and_values()
            assert keys.shape == wanted.shape
            assert mx.allclose(keys, wanted, atol=1e-4).item()
    assert generator.lingering == 0
    generator.close()


def test_a_row_that_never_gets_room_is_given_up_after_the_step_limit(model: Any) -> None:
    generator = _together(model)
    generator.state_gate = lambda _: False
    generator.state_wait = lambda _: True
    handed = _states(generator, MAX_STATE_DEFER_STEPS + TOGETHER_NEW_TOKENS + 4)
    assert handed == {}
    assert generator.lingering == 0
    assert len(generator._generation_batch) == 0
    generator.close()


def test_rows_waiting_for_room_are_released_when_the_memory_is_needed(model: Any) -> None:
    generator = _together(model)
    generator.state_gate = lambda _: False
    generator.state_wait = lambda _: True
    steps = 0
    while generator.lingering < ROW_COUNT_TOGETHER and steps < TOGETHER_NEW_TOKENS + 4:
        generator.next()
        steps += 1
    assert generator.lingering == ROW_COUNT_TOGETHER
    assert generator.release_lingering() == ROW_COUNT_TOGETHER
    assert generator.lingering == 0
    assert len(generator._generation_batch) == 0
    assert generator.release_lingering() == 0
    generator.close()


def test_rows_wait_only_when_their_state_is_worth_waiting_for(model: Any) -> None:
    generator = _together(model)
    generator.state_gate = lambda _: False
    generator.state_wait = lambda _: False
    for _ in range(TOGETHER_NEW_TOKENS + 4):
        generator.next()
    assert generator.lingering == 0
    assert len(generator._generation_batch) == 0
    generator.close()


def test_the_extracted_state_does_not_keep_the_batch_alive(model: Any) -> None:
    generator = _generator(model)
    finished = _drain(generator, 1)
    for layer in finished[0].prompt_cache:
        keys, _ = layer.keys_and_values()
        assert keys.shape[0] == 1
    generator.close()


def test_the_phased_generator_decodes_what_the_stock_one_does(model: Any) -> None:
    results = []
    for factory in (BatchGenerator, PhasedBatchGenerator):
        generator = _generator(model, factory)
        tokens: dict[int, list[int]] = {}
        done = 0
        while done < len(PROMPT_LENGTHS):
            _, produced = generator.next()
            for response in produced:
                tokens.setdefault(response.uid, []).append(int(response.token))
                done += response.finish_reason is not None
        results.append(tokens)
        generator.close()
    assert results[0] == results[1]


# --- rows cut out of a lane -----------------------------------------------------------------------

STATE_SHAPE = (ROWS, 32, 128, 128)


def _recurrent(count: int = LAYERS) -> list[ArraysCache]:
    layers = []
    for _ in range(count):
        layer = ArraysCache(2)
        layer.cache = [mx.random.normal(STATE_SHAPE), mx.random.normal((ROWS, 3, 256))]
        layers.append(layer)
    mx.eval([layer.state for layer in layers])
    return layers


def _held_by_a_cut_out_row(*, detached: bool) -> tuple[int, int]:
    """Change in memory once the lane is dropped and only the row cut out of it is kept, and what
    the row itself needs: the lane's memory comes back only if the row does not hold on to it."""
    layers = _recurrent()
    mx.clear_cache()
    base = int(mx.get_active_memory())
    cut = [layer.extract(ROWS - 1) for layer in layers]
    for layer in cut:
        if detached:
            detach(layer)
        else:
            settle(layer)
    del layers
    mx.clear_cache()
    held = int(mx.get_active_memory()) - base
    row = sum(int(a.nbytes) for layer in cut for a in layer.cache)
    return held, row


def test_a_row_cut_out_of_recurrent_state_does_not_keep_the_lane_alive() -> None:
    pinned, row = _held_by_a_cut_out_row(detached=False)
    owned, _ = _held_by_a_cut_out_row(detached=True)
    assert pinned - owned > ROWS * row // 2
    assert owned <= row - ROWS * row // 2


def test_a_full_lane_gives_up_waiting_rows_when_a_prompt_needs_the_slot(model: Any) -> None:
    generator = PhasedBatchGenerator(
        model,
        prefill_batch_size=ROW_COUNT_TOGETHER,
        completion_batch_size=ROW_COUNT_TOGETHER,
        prefill_step_size=16,
    )
    prompts = _prompts([TOGETHER_LENGTH] * ROW_COUNT_TOGETHER)
    generator.insert(
        prompts,
        max_tokens=[TOGETHER_NEW_TOKENS] * len(prompts),
        all_tokens=[[] for _ in prompts],
    )
    generator.state_gate = lambda _: False
    generator.state_wait = lambda _: True
    steps = 0
    while generator.lingering < ROW_COUNT_TOGETHER and steps < TOGETHER_NEW_TOKENS + 4:
        generator.next()
        steps += 1
    assert generator.lingering == ROW_COUNT_TOGETHER
    # Nothing waits for the slot yet: the finished rows keep it.
    assert generator.prefill() == []
    assert generator.lingering == ROW_COUNT_TOGETHER
    generator.insert(_prompts([TOGETHER_LENGTH])[:1], max_tokens=[2], all_tokens=[[]])
    assert generator.prefill() != []
    assert generator.lingering == 0
    generator.close()


def test_a_row_removed_while_its_first_token_is_delivered_does_not_wait_for_room(
    model: Any,
) -> None:
    generator = PhasedBatchGenerator(
        model, prefill_batch_size=4, completion_batch_size=4, prefill_step_size=64
    )
    (uid,) = generator.insert(_prompts([24])[:1], max_tokens=[8], all_tokens=[[]])
    generator.state_gate = lambda _: False
    generator.state_wait = lambda _: True
    handed: dict[int, Any] = {}

    def deliver(_: list[Any]) -> None:
        # What the scheduler does for a stop string in the first token.
        handed.update(generator.remove([uid], return_prompt_caches=True))

    generator.early_sink = deliver
    generator.prefill()
    generator.decode()
    assert handed[uid][0]
    assert generator.lingering == 0
    assert len(generator._generation_batch) == 0
    generator.close()

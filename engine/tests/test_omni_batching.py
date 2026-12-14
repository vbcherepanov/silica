"""The omni embedding handler's batching: merged requests, length buckets, order and cancellation.

The model is replaced by a stub whose state for a sequence is a function of its ids, so every
vector shows which sequence it was computed from, whatever batch it travelled in.
"""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from silica_engine.modalities.base import Counters, JobContext, Prepared
from silica_engine.modalities.capabilities import BATCH_TOKEN_BUDGET
from silica_engine.modalities.frames import Embeddings
from silica_engine.modalities.omni.config import POOLING_BF16_PREFIX
from silica_engine.modalities.omni.handler import OmniEmbeddingHandler, OmniJob
from silica_engine.modalities.omni.prompt import OmniSequence
from silica_engine.modalities.options import ModalityOptions

HIDDEN = 16
MAX_BATCH = 8


class StubModel:
    """`pooled` returns, per sequence, a one-hot-ish row keyed by its first id and length."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(
            dimension=HIDDEN,
            pooling_normalization=POOLING_BF16_PREFIX,
            vision=SimpleNamespace(merge_size=2),
            matryoshka=(4, HIDDEN),
        )
        self.extra_bytes = 0
        self.hidden_size = HIDDEN
        self.batches: list[list[int]] = []

    def pooled(self, batch: list[OmniSequence]) -> np.ndarray:
        self.batches.append([len(s) for s in batch])
        rows = np.zeros((len(batch), HIDDEN), dtype=np.float32)
        for row, seq in enumerate(batch):
            rows[row, int(seq.ids[0]) % HIDDEN] = 1.0
            rows[row, (len(seq) + 3) % HIDDEN] += 0.5
        return rows

    def warm_up(self) -> None:
        return None


def sequence(first: int, length: int) -> OmniSequence:
    ids = np.full(length, first, dtype=np.int32)
    return OmniSequence(ids=ids, positions=np.broadcast_to(np.arange(length), (3, length)).copy())


def handler(model: StubModel, **options: Any) -> OmniEmbeddingHandler:
    return OmniEmbeddingHandler(
        model=model,  # type: ignore[arg-type]
        tokenizer=SimpleNamespace(get_vocab_size=lambda: 10),
        media=None,
        options=ModalityOptions(max_batch=MAX_BATCH, **options),
        model_bytes=1,
    )


def entry(
    name: str, sequences: list[OmniSequence], sink: list[Embeddings]
) -> tuple[Prepared[OmniJob], JobContext]:
    job = Prepared(id=name, data=OmniJob(sequences, None, 0, 0.0))
    ctx = JobContext(id=name, emit=sink.append, counters=Counters(), queue_ms=0)
    return job, ctx


def rows_of(frame: Embeddings) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(frame.data), dtype="<f4")
    return raw.reshape(frame.count, frame.dimensions)


def expected(model: StubModel, seqs: list[OmniSequence]) -> np.ndarray:
    states = model.pooled(seqs)
    model.batches.clear()
    return states / np.linalg.norm(states, axis=1, keepdims=True)


def test_vectors_come_back_in_input_order_whatever_the_length_order() -> None:
    model = StubModel()
    seqs = [sequence(i, length) for i, length in enumerate([5, 40, 7, 40, 3, 22, 9, 1, 30, 12])]
    sink: list[Embeddings] = []
    assert handler(model).execute_many([entry("a", seqs, sink)]) == {}
    assert len(sink) == 1
    assert sink[0].count == len(seqs)
    assert np.allclose(rows_of(sink[0]), expected(model, seqs), atol=1e-6)


def test_batches_are_sorted_by_length_and_capped_in_items() -> None:
    model = StubModel()
    seqs = [sequence(i, 10 + (i * 7) % 23) for i in range(20)]
    sink: list[Embeddings] = []
    handler(model).execute_many([entry("a", seqs, sink)])
    assert all(len(batch) <= MAX_BATCH for batch in model.batches)
    assert sum(len(b) for b in model.batches) == len(seqs)
    heads = [batch[0] for batch in model.batches]
    assert heads == sorted(heads, reverse=True)
    for batch in model.batches:
        assert batch == sorted(batch, reverse=True)


def test_a_batch_never_exceeds_the_padded_token_budget() -> None:
    model = StubModel()
    long = BATCH_TOKEN_BUDGET // 3
    seqs = [sequence(i, long) for i in range(7)] + [sequence(9, 4) for _ in range(5)]
    handler(model).execute_many([entry("a", seqs, [])])
    for batch in model.batches:
        assert len(batch) * max(batch) <= BATCH_TOKEN_BUDGET


def test_requests_are_merged_into_shared_batches_and_answered_separately() -> None:
    model = StubModel()
    first = [sequence(1, 6), sequence(2, 6)]
    second = [sequence(3, 6), sequence(4, 7), sequence(5, 6)]
    sink_a: list[Embeddings] = []
    sink_b: list[Embeddings] = []
    failed = handler(model).execute_many([entry("a", first, sink_a), entry("b", second, sink_b)])
    assert failed == {}
    assert len(model.batches) == 1
    assert len(model.batches[0]) == 5
    assert np.allclose(rows_of(sink_a[0]), expected(model, first), atol=1e-6)
    assert np.allclose(rows_of(sink_b[0]), expected(model, second), atol=1e-6)
    assert sink_a[0].id == "a"
    assert sink_b[0].id == "b"


def test_a_cancelled_request_costs_no_forward_pass_and_spares_the_others() -> None:
    model = StubModel()
    dead = [sequence(1, 50) for _ in range(3)]
    alive = [sequence(2, 5), sequence(3, 5)]
    sink_dead: list[Embeddings] = []
    sink_alive: list[Embeddings] = []
    gone = entry("gone", dead, sink_dead)
    gone[1].cancel.set()
    failed = handler(model).execute_many([gone, entry("ok", alive, sink_alive)])
    assert set(failed) == {"gone"}
    assert not sink_dead
    assert model.batches == [[5, 5]]
    assert np.allclose(rows_of(sink_alive[0]), expected(model, alive), atol=1e-6)


def test_counters_and_usage_follow_each_request() -> None:
    model = StubModel()
    seqs = [sequence(1, 6), sequence(2, 9)]
    sink: list[Embeddings] = []
    job, ctx = entry("a", seqs, sink)
    handler(model).execute_many([(job, ctx)])
    assert ctx.counters.items == 2
    assert ctx.counters.input_tokens == 15
    assert sink[0].usage.prompt_tokens == 15


def test_dimensions_cut_each_vector_and_keep_it_unit_length() -> None:
    model = StubModel()
    sink: list[Embeddings] = []
    job = Prepared(id="a", data=OmniJob([sequence(1, 6), sequence(2, 9)], 4, 0, 0.0))
    ctx = JobContext(id="a", emit=sink.append, counters=Counters(), queue_ms=0)
    handler(model).execute_many([(job, ctx)])
    rows = rows_of(sink[0])
    assert rows.shape == (2, 4)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("count", [1, MAX_BATCH, MAX_BATCH + 1, 3 * MAX_BATCH + 2])
def test_any_item_count_gives_one_vector_per_item(count: int) -> None:
    model = StubModel()
    seqs = [sequence(i, 3 + i % 5) for i in range(count)]
    sink: list[Embeddings] = []
    handler(model).execute_many([entry("a", seqs, sink)])
    assert np.allclose(rows_of(sink[0]), expected(model, seqs), atol=1e-6)

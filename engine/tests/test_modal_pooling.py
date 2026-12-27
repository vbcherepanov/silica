"""Embedding and rerank handlers on a tiny random Qwen3 and a character tokenizer."""

from __future__ import annotations

import base64
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from tiny_generic import HIDDEN, VOCAB, build_model

from silica_engine.modalities import lm_pool
from silica_engine.modalities.base import BoundsPass, Counters, JobCancelled, JobContext
from silica_engine.modalities.embedding import QUERY_TEMPLATE, EmbeddingHandler
from silica_engine.modalities.errors import InputTooLong, InvalidRequest, TooManyItems
from silica_engine.modalities.frames import Embed, Embeddings, Rerank, Scores
from silica_engine.modalities.lm_pool import (
    PASS_SAMPLE_DIVISOR,
    Bodies,
    PassBudget,
    body_of,
    last_hidden,
    live_batches,
    plan_batches,
    pooled_states,
)
from silica_engine.modalities.options import ModalityOptions, OptionsError
from silica_engine.modalities.rerank import (
    DEFAULT_INSTRUCTION,
    PAIR_TEMPLATE,
    RerankHandler,
)

EOS = 1
YES, NO = 7, 9


class CharTokenizer:
    """One token per character (ids 10..), so lengths are predictable."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.seen.append(text)
        return [10 + ord(c) % (VOCAB - 10) for c in text]

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"yes": YES, "no": NO}[token]


class Collector:
    def __init__(self) -> None:
        self.frames: list[Any] = []

    def context(self, request_id: str = "r") -> JobContext:
        return JobContext(id=request_id, emit=self.frames.append, counters=Counters(), queue_ms=0.5)


@pytest.fixture(scope="module")
def model() -> Any:
    return build_model("qwen3", bits=None, dtype=mx.float32)


def _embedder(model: Any, tokenizer: CharTokenizer, **options: Any) -> EmbeddingHandler:
    return EmbeddingHandler(
        model=model,
        tokenizer=tokenizer,
        eos_id=EOS,
        hidden_size=HIDDEN,
        model_bytes=10,
        options=ModalityOptions(**options),
    )


def _run_embed(handler: EmbeddingHandler, op: Embed) -> tuple[Embeddings, JobContext]:
    sink = Collector()
    ctx = sink.context(op.id)
    handler.execute(handler.prepare(op), ctx)
    (frame,) = sink.frames
    assert isinstance(frame, Embeddings)
    return frame, ctx


def _vectors(frame: Embeddings) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(frame.data), dtype="<f4")
    return raw.reshape(frame.count, frame.dimensions)


def test_vectors_are_unit_length_float32_in_input_order(model: Any) -> None:
    handler = _embedder(model, CharTokenizer())
    frame, ctx = _run_embed(handler, Embed(id="e", input=["a", "longer text", "mid"]))
    vectors = _vectors(frame)
    assert (frame.count, frame.dimensions, frame.encoding) == (3, HIDDEN, "float32le_base64")
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert ctx.counters.items == 3
    assert frame.usage.prompt_tokens == (1 + 1) + (11 + 1) + (3 + 1)
    assert ctx.counters.input_tokens == frame.usage.prompt_tokens


def test_batching_does_not_change_the_vectors(model: Any) -> None:
    handler = _embedder(model, CharTokenizer())
    texts = ["alpha", "a much longer sentence than the others", "mid size"]
    together = _vectors(_run_embed(handler, Embed(id="e", input=texts))[0])
    for index, text in enumerate(texts):
        alone = _vectors(_run_embed(handler, Embed(id="e", input=[text]))[0])
        assert np.allclose(alone[0], together[index], atol=1e-4)


def test_dimensions_truncate_then_renormalise(model: Any) -> None:
    handler = _embedder(model, CharTokenizer())
    full = _vectors(_run_embed(handler, Embed(id="e", input=["hello"]))[0])[0]
    frame, _ = _run_embed(handler, Embed(id="e", input=["hello"], dimensions=16))
    cut = _vectors(frame)[0]
    assert frame.dimensions == 16
    assert np.isclose(np.linalg.norm(cut), 1.0, atol=1e-5)
    expected = full[:16] / np.linalg.norm(full[:16])
    assert np.allclose(cut, expected, atol=1e-4)


def test_instruction_wraps_every_item_and_counts_tokens(model: Any) -> None:
    tokenizer = CharTokenizer()
    handler = _embedder(model, tokenizer)
    frame, _ = _run_embed(handler, Embed(id="e", input=["q1", "q2"], instruction="find it"))
    assert tokenizer.seen == [
        QUERY_TEMPLATE.format(instruction="find it", text="q1"),
        QUERY_TEMPLATE.format(instruction="find it", text="q2"),
    ]
    assert frame.usage.prompt_tokens == 2 * (len(tokenizer.seen[0]) + 1)


def test_an_end_token_already_present_is_not_doubled(model: Any) -> None:
    class Closing(CharTokenizer):
        def encode(self, text: str) -> list[int]:
            return [*super().encode(text), EOS]

    frame, _ = _run_embed(_embedder(model, Closing()), Embed(id="e", input=["abc"]))
    assert frame.usage.prompt_tokens == 4


def test_long_input_is_refused_or_truncated_with_the_end_token_kept(model: Any) -> None:
    tokenizer = CharTokenizer()
    handler = _embedder(model, tokenizer, max_input_tokens=8)
    with pytest.raises(InputTooLong, match=r"input\[1\] is 21 tokens"):
        _run_embed(handler, Embed(id="e", input=["short", "x" * 20]))
    frame, _ = _run_embed(handler, Embed(id="e", input=["x" * 20], truncate=True))
    assert frame.usage.prompt_tokens == 8


@pytest.mark.parametrize(
    ("op", "error", "message"),
    [
        (Embed(id="e", input=[]), InvalidRequest, "non-empty"),
        (Embed(id="e", input=["ok", "  "]), InvalidRequest, r"input\[1\] is empty"),
        (Embed(id="e", input=["a", "b", "c"]), TooManyItems, "batch limit of 2"),
        (Embed(id="e", input=["a"], dimensions=0), InvalidRequest, "dimensions"),
        (Embed(id="e", input=["a"], dimensions=HIDDEN + 1), InvalidRequest, "dimensions"),
        (Embed(id="e", input=["a"], instruction=" "), InvalidRequest, "instruction"),
    ],
)
def test_embed_validation(model: Any, op: Embed, error: type[Exception], message: str) -> None:
    handler = _embedder(model, CharTokenizer(), max_batch=2)
    with pytest.raises(error, match=message):
        handler.prepare(op)


def test_embedding_capabilities(model: Any) -> None:
    caps = _embedder(model, CharTokenizer(), max_batch=4).describe().capabilities
    assert caps["operations"] == ["embed"]
    assert caps["embedding"] == {
        "dimensions": HIDDEN,
        "min_dimensions": 1,
        "max_batch": 4,
        "max_input_tokens": 8192,
        "normalized": True,
        "instruction": True,
    }


def test_cancel_between_batches_stops_the_work(model: Any) -> None:
    handler = _embedder(model, CharTokenizer())
    sink = Collector()
    ctx = sink.context()
    ctx.cancel.set()
    with pytest.raises(JobCancelled):
        handler.execute(handler.prepare(Embed(id="e", input=["a", "b"])), ctx)
    assert sink.frames == []


def test_plan_batches_groups_by_length_within_budget() -> None:
    lengths = [5, 100, 7, 98, 6, 99]
    batches = plan_batches(lengths, max_items=8, token_budget=300)
    assert sorted(i for b in batches for i in b) == list(range(6))
    assert batches[0] == [1, 5, 3]
    assert all(len(b) * lengths[b[0]] <= 300 or len(b) == 1 for b in batches)
    assert plan_batches(lengths, max_items=2, token_budget=10_000)[0] == [1, 5]
    assert plan_batches([], 4, 100) == []


def test_last_hidden_ignores_right_padding(model: Any) -> None:
    short, long = [3, 4, 5], [3, 4, 5, 6, 7, 8, 9]
    alone = last_hidden(model, [short])
    padded = last_hidden(model, [long, short])
    assert mx.allclose(alone[0], padded[1], atol=1e-4).item()


# --- rerank ------------------------------------------------------------------------------------


def _reranker(model: Any, **options: Any) -> RerankHandler:
    return RerankHandler(
        model=model, tokenizer=CharTokenizer(), model_bytes=10, options=ModalityOptions(**options)
    )


def _run_rerank(handler: RerankHandler, op: Rerank) -> Scores:
    sink = Collector()
    handler.execute(handler.prepare(op), sink.context(op.id))
    (frame,) = sink.frames
    assert isinstance(frame, Scores)
    return frame


def test_scores_are_probabilities_in_input_order_and_batch_invariant(model: Any) -> None:
    handler = _reranker(model)
    docs = ["short", "a considerably longer document body", "medium length"]
    together = _run_rerank(handler, Rerank(id="r", query="q", documents=docs))
    assert len(together.scores) == 3
    assert all(0.0 <= s <= 1.0 for s in together.scores)
    for index, doc in enumerate(docs):
        alone = _run_rerank(handler, Rerank(id="r", query="q", documents=[doc]))
        assert alone.scores[0] == pytest.approx(together.scores[index], abs=1e-3)
    assert together.usage.prompt_tokens > 0


def test_rerank_uses_the_template_and_default_instruction(model: Any) -> None:
    handler = _reranker(model)
    tokenizer = handler._tokenizer
    _run_rerank(handler, Rerank(id="r", query="what", documents=["doc"]))
    assert PAIR_TEMPLATE.format(instruction=DEFAULT_INSTRUCTION, query="what", document="doc") in (
        tokenizer.seen
    )
    _run_rerank(handler, Rerank(id="r", query="what", documents=["doc"], instruction="custom"))
    assert "<Instruct>: custom\n<Query>: what\n<Document>: doc" in tokenizer.seen


def test_rerank_truncation_keeps_the_template_around_the_pair(model: Any) -> None:
    handler = _reranker(model, max_input_tokens=300)
    prefix, suffix = len(handler._prefix), len(handler._suffix)
    assert prefix + suffix < 300
    with pytest.raises(InputTooLong, match="pass truncate"):
        _run_rerank(handler, Rerank(id="r", query="q", documents=["x" * 400]))
    frame = _run_rerank(handler, Rerank(id="r", query="q", documents=["x" * 400], truncate=True))
    assert frame.usage.prompt_tokens == 300


@pytest.mark.parametrize(
    ("op", "error", "message"),
    [
        (Rerank(id="r", query=" ", documents=["d"]), InvalidRequest, "query is empty"),
        (Rerank(id="r", query="q", documents=[]), InvalidRequest, "non-empty"),
        (Rerank(id="r", query="q", documents=["d", ""]), InvalidRequest, r"documents\[1\]"),
        (Rerank(id="r", query="q", documents=["a", "b", "c"]), TooManyItems, "limit of 2"),
        (Rerank(id="r", query="q", documents=["d"], instruction=""), InvalidRequest, "instruction"),
    ],
)
def test_rerank_validation(model: Any, op: Rerank, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        _reranker(model, max_batch=2).prepare(op)


def test_warm_up_runs_a_forward_pass_without_a_tokenizer_call(model: Any) -> None:
    embedder = _embedder(model, CharTokenizer())
    embedder.warm_up()
    reranker = _reranker(model)
    seen_before = len(reranker._tokenizer.seen)
    reranker.warm_up()
    assert len(reranker._tokenizer.seen) == seen_before


# --- merged runs -------------------------------------------------------------------------------


def _entries(handler: Any, ops: list[Any]) -> tuple[list[tuple[Any, JobContext]], Collector]:
    sink = Collector()
    return [(handler.prepare(op), sink.context(op.id)) for op in ops], sink


def test_merged_embeddings_equal_separate_runs_and_keep_dimensions_per_request(model: Any) -> None:
    handler = _embedder(model, CharTokenizer())
    ops = [
        Embed(id="a", input=["alpha", "a much longer sentence than the others"]),
        Embed(id="b", input=["mid size"], dimensions=16),
        Embed(id="c", input=["x" * 90, "y" * 5]),
    ]
    entries, sink = _entries(handler, ops)
    assert handler.execute_many(entries) == {}
    merged = {f.id: _vectors(f) for f in sink.frames}
    assert [f.id for f in sink.frames] == ["a", "b", "c"]
    for op in ops:
        alone = _vectors(_run_embed(handler, op)[0])
        assert merged[op.id].shape == alone.shape
        assert np.allclose(merged[op.id], alone, atol=1e-4)
    assert [ctx.counters.items for _, ctx in entries] == [2, 1, 2]


def test_a_cancelled_request_is_dropped_from_a_merged_run_and_the_rest_is_answered(
    model: Any,
) -> None:
    handler = _embedder(model, CharTokenizer())
    entries, sink = _entries(
        handler, [Embed(id="a", input=["one", "two"]), Embed(id="b", input=["three"])]
    )
    entries[0][1].cancel.set()
    failed = handler.execute_many(entries)
    assert list(failed) == ["a"]
    assert isinstance(failed["a"], JobCancelled)
    assert [f.id for f in sink.frames] == ["b"]


def test_merged_rerank_scores_equal_separate_runs(model: Any) -> None:
    handler = _reranker(model)
    ops = [
        Rerank(id="a", query="cats", documents=["tiny", "a document that is quite a bit longer"]),
        Rerank(id="b", query="dogs", documents=["bone"], instruction="be strict"),
    ]
    entries, sink = _entries(handler, ops)
    assert handler.execute_many(entries) == {}
    merged = {f.id: f.scores for f in sink.frames}
    for op in ops:
        assert np.allclose(merged[op.id], _run_rerank(handler, op).scores, atol=1e-4)


def test_merge_policy_and_size_follow_the_options(model: Any) -> None:
    handler = _embedder(model, CharTokenizer(), max_batch=7, merge_wait_ms=3.0)
    policy = handler.merge_policy
    assert (policy.max_items, policy.wait_s) == (7, 0.003)
    job = handler.prepare(Embed(id="e", input=["ab", "cde"]))
    assert handler.size(job) == (2, 2 + 1 + 3 + 1)
    assert _reranker(model).merge_policy.wait_s == 0.0


def test_a_negative_merge_wait_is_refused() -> None:
    with pytest.raises(OptionsError, match="merge_wait_ms"):
        ModalityOptions(merge_wait_ms=-1.0)


def test_a_long_item_does_not_make_short_ones_pay_for_its_padding() -> None:
    lengths = [500, 480, 40, 36, 30]
    batches = plan_batches(lengths, max_items=8, token_budget=100_000)
    assert batches == [[0, 1], [2, 3, 4]]
    assert plan_batches([20, 5, 3], max_items=8, token_budget=100_000) == [[0, 1, 2]]


def test_live_batches_skip_items_of_dead_owners() -> None:
    dead = {1}
    batches = list(live_batches([5, 4, 3, 2], [0, 1, 0, 1], lambda o: o in dead, 2, 1000))
    assert batches == [[0], [2]]


# --- float16 twin ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def quantized_model() -> Any:
    return build_model("qwen3", bits=4, dtype=mx.bfloat16)


def _first_layer(body: Any) -> Any:
    return body.layers[0].self_attn.q_proj


def test_a_bfloat16_body_gets_a_float16_twin_that_shares_the_quantized_weights(
    quantized_model: Any,
) -> None:
    bodies = Bodies.of(quantized_model)
    assert bodies.half is not None
    assert bodies.extra_bytes > 0
    compact, half = _first_layer(bodies.compact), _first_layer(bodies.half)
    assert compact.scales.dtype == mx.bfloat16
    assert half.scales.dtype == mx.float16
    assert half.weight is compact.weight
    assert bodies.native_dtype == mx.bfloat16


def test_the_twin_computes_the_same_states_and_leaves_the_original_alone(
    quantized_model: Any,
) -> None:
    bodies = Bodies.of(quantized_model)
    sequences = [[3 + i % 20 for i in range(40)], [5, 6, 7]]
    states = last_hidden(quantized_model, sequences, bodies).astype(mx.float32)
    reference = last_hidden(quantized_model, sequences).astype(mx.float32)
    cosine = mx.sum(states * reference, axis=-1) / (
        mx.linalg.norm(states, axis=-1) * mx.linalg.norm(reference, axis=-1)
    )
    assert states.dtype == mx.float32
    assert float(mx.min(cosine)) > 0.99
    assert _first_layer(quantized_model.model).scales.dtype == mx.bfloat16


def test_no_twin_for_a_body_without_bfloat16_or_over_the_memory_cap(
    model: Any, quantized_model: Any
) -> None:
    assert Bodies.of(model).half is None
    capped = Bodies.of(quantized_model, max_extra_bytes=1)
    assert (capped.half, capped.extra_bytes) == (None, 0)


def test_overflowing_float16_states_are_recomputed_on_the_original_body_and_drop_the_twin(
    quantized_model: Any,
) -> None:
    compact = body_of(quantized_model)

    def overflowing(ids: mx.array) -> mx.array:
        return mx.full((*ids.shape, HIDDEN), mx.inf, dtype=mx.float16)

    bodies = Bodies(compact, overflowing, extra_bytes=7)
    states = pooled_states(quantized_model, [[3, 4, 5], [6, 7]], bodies)
    assert bool(mx.all(mx.isfinite(states)).item())
    assert (bodies.half, bodies.extra_bytes) == (None, 0)
    again = pooled_states(quantized_model, [[3, 4, 5]], bodies)
    assert bool(mx.all(mx.isfinite(again)).item())


def test_the_handlers_count_the_twin_in_their_memory_and_serve_through_it(
    quantized_model: Any,
) -> None:
    handler = _embedder(quantized_model, CharTokenizer())
    assert handler.describe().model_bytes > 10
    frame, _ = _run_embed(handler, Embed(id="e", input=["some text", "another"]))
    assert np.allclose(np.linalg.norm(_vectors(frame), axis=1), 1.0, atol=1e-5)
    handler.warm_up()
    ranker = _reranker(quantized_model)
    scores = _run_rerank(ranker, Rerank(id="r", query="q", documents=["a", "bb"])).scores
    assert all(0.0 <= score <= 1.0 for score in scores)
    ranker.warm_up()


def test_pass_budget_follows_the_cost_of_a_token() -> None:
    budget = PassBudget(16384, max_rows=128, max_width=8192)
    seen: list[list[list[int]]] = []

    def run(batch: list[list[int]]) -> None:
        seen.append(batch)
        mx.eval(mx.zeros((len(batch) * len(batch[0]), 256), dtype=mx.float32) + 1)

    full = budget.measure(run, token_id=3)
    sizes = [len(batch) * len(batch[0]) for batch in seen]
    assert sizes == sorted(sizes)
    assert sizes[-1] == 16384 // PASS_SAMPLE_DIVISOR
    assert not budget.capped
    assert budget.bytes_per_token >= 256 * 2
    assert full >= budget.bytes_per_token * sizes[-1]
    assert budget.tokens == 16384
    budget.bind(budget.bytes_per_token * 4096)
    assert budget.tokens == 4096
    budget.bind(0)
    assert budget.tokens == 4096
    budget.bind(1)
    assert budget.tokens == 1


class _Peak:
    """Stands in for PassPeak: a pass costs a fixed part plus a part per token."""

    fixed = 0
    per_token = 0
    batch_tokens = 0

    def __enter__(self) -> _Peak:
        return self

    def __exit__(self, *exc: object) -> None:
        self.growth_bytes = self.fixed + self.per_token * _Peak.batch_tokens


def _synthetic_budget(
    monkeypatch: pytest.MonkeyPatch, fixed: int, per_token: int
) -> tuple[PassBudget, Any]:
    monkeypatch.setattr(lm_pool, "PassPeak", _Peak)
    _Peak.fixed, _Peak.per_token = fixed, per_token

    def run(batch: list[list[int]]) -> None:
        _Peak.batch_tokens = len(batch) * len(batch[0])

    return PassBudget(16384, max_rows=128, max_width=8192), run


def test_pass_budget_separates_the_fixed_cost_from_the_cost_of_a_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget, run = _synthetic_budget(monkeypatch, fixed=400 << 20, per_token=100_000)
    full = budget.measure(run, token_id=3)
    assert abs(full - ((400 << 20) + 100_000 * 16384)) < 1 << 20
    # Charging the fixed part to every token of the sample would ask for several times that.
    assert full < budget.bytes_per_token * 16384 // 2


def test_pass_budget_capped_by_headroom_demands_no_memory_and_only_bounds_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget, run = _synthetic_budget(monkeypatch, fixed=400 << 20, per_token=100_000)
    assert budget.measure(run, token_id=3, headroom_bytes=500 << 20) == 0
    assert budget.capped
    assert budget.bytes_per_token > 0
    budget.bind(100 << 20)
    assert 1 <= budget.tokens < 16384


def test_pass_budget_under_a_ceiling_never_runs_a_sample_the_headroom_cannot_hold() -> None:
    row_bytes = 256 * 4
    budget = PassBudget(16384, max_rows=128, max_width=8192)
    seen: list[list[list[int]]] = []

    def run(batch: list[list[int]]) -> None:
        seen.append(batch)
        mx.eval(mx.zeros((len(batch) * len(batch[0]), 256), dtype=mx.float32) + 1)

    headroom = 600 * row_bytes
    full = budget.measure(run, token_id=3, headroom_bytes=headroom)
    sizes = [len(batch) * len(batch[0]) for batch in seen]
    assert sizes == sorted(sizes)
    assert len(seen) > 1
    assert sizes[-1] < 16384 // PASS_SAMPLE_DIVISOR
    assert sizes[-1] * row_bytes <= headroom
    assert budget.bytes_per_token > 0
    assert budget.capped
    assert full == 0


def test_pass_budget_under_a_roomy_ceiling_measures_the_whole_sample() -> None:
    budget = PassBudget(16384, max_rows=128, max_width=8192)
    seen: list[int] = []

    def run(batch: list[list[int]]) -> None:
        seen.append(len(batch) * len(batch[0]))
        mx.eval(mx.zeros((len(batch) * len(batch[0]), 256), dtype=mx.float32) + 1)

    budget.measure(run, token_id=3, headroom_bytes=1 << 40)
    assert seen[-1] == 16384 // PASS_SAMPLE_DIVISOR


def test_pass_budget_does_not_bind_before_it_is_measured() -> None:
    budget = PassBudget(16384, max_rows=4, max_width=8192)
    budget.bind(1 << 20)
    assert budget.tokens == 16384


def test_a_rerank_pass_is_measured_and_held_to_its_memory(model: Any) -> None:
    handler = _reranker(model)
    assert isinstance(handler, BoundsPass)
    pass_bytes = handler.measure_pass()
    assert pass_bytes > 0
    handler.bind_pass_memory(pass_bytes // 64)
    pairs = [[10 + i % 5] * 40 for i in range(32)]
    lengths = [len(p) for p in pairs]
    batches = plan_batches(lengths, 128, handler._pass.tokens)
    assert len(batches) > 1
    assert all(len(b) * 40 <= max(handler._pass.tokens, 40) for b in batches)


def test_an_embedding_pass_is_measured_and_scores_stay_equal_when_held(model: Any) -> None:
    handler = _embedder(model, CharTokenizer())
    texts = [f"text number {i} " * 3 for i in range(24)]
    free = _vectors(_run_embed(handler, Embed(id="e", input=texts))[0])
    pass_bytes = handler.measure_pass()
    assert pass_bytes > 0
    handler.bind_pass_memory(pass_bytes // 128)
    held = _vectors(_run_embed(handler, Embed(id="e", input=texts))[0])
    assert np.allclose(free, held, atol=1e-4)

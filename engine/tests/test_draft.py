"""Draft-and-verify decoding: sources, policy, cache rollback, acceptance and exactness."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import mlx.core as mx
import pytest
import tiny_generic
import tiny_qwen
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
from mlx_lm.sample_utils import make_logits_processors

from silica_engine import fastpath
from silica_engine.draft import (
    CandidateView,
    DraftingGenerator,
    DraftPlan,
    DraftPolicy,
    DraftStats,
    PromptLookup,
    state,
)
from silica_engine.draft.policy import (
    MAX_BACKOFF_TOKENS,
    MAX_DRAFT_TOKENS,
    MIN_BACKOFF_TOKENS,
    PLAIN_WARMUP_STEPS,
    PROBE_DRAFT_TOKENS,
)
from silica_engine.draft.sampled import accept_greedy, accept_sampled, tie_threshold
from silica_engine.protocol import Sampling
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.thinking import Budget, BudgetProcessor, Markers

GREEDY = CandidateView(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0)
PROMPT = list(range(1, 40))
NEW_TOKENS = 100


def greedy_sampler(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


# --- sources -----------------------------------------------------------------------------------


def test_lookup_continues_a_repeated_ngram() -> None:
    source = PromptLookup([1, 2, 3, 4, 5, 9, 1, 2, 3])
    assert source.propose([], 4) == [4, 5, 9, 1]


def test_lookup_never_matches_the_suffix_against_itself() -> None:
    source = PromptLookup([7, 8, 9])
    assert source.propose([], 4) == []
    assert not source.has_candidate()


def test_lookup_prefers_the_longest_ngram() -> None:
    source = PromptLookup([5, 6, 1, 1, 2, 3, 0, 5, 6, 2, 3, 8, 5, 6, 2, 3])
    assert source.propose([], 2) == [8, 5]


def test_lookup_uses_the_tail_as_part_of_the_context() -> None:
    source = PromptLookup([1, 2, 3, 4, 5, 1, 2])
    assert source.propose([3], 3) == [4, 5, 1]
    assert source.propose([9], 3) == []


def test_lookup_follows_new_tokens_and_respects_the_limit() -> None:
    source = PromptLookup([1, 2, 3, 4, 5, 6])
    assert not source.has_candidate()
    source.observe([1, 2])
    assert source.has_candidate()
    assert source.propose([], 2) == [3, 4]
    assert source.propose([], 0) == []


def test_lookup_stops_at_the_end_of_the_text() -> None:
    source = PromptLookup([1, 2, 3, 1, 2])
    assert source.propose([], 8) == [3, 1, 2]


def test_lookup_rejects_bad_ngram_sizes() -> None:
    with pytest.raises(ValueError, match="n-gram"):
        PromptLookup(min_ngram=3, max_ngram=2)


# --- policy ------------------------------------------------------------------------------------


def _warmed_policy(plain_s: float = 0.01) -> DraftPolicy:
    policy = DraftPolicy()
    for _ in range(PLAIN_WARMUP_STEPS):
        policy.record_plain(plain_s)
    return policy


def test_policy_waits_for_a_plain_step_estimate() -> None:
    policy = DraftPolicy()
    assert not policy.ready()
    for _ in range(PLAIN_WARMUP_STEPS):
        policy.record_plain(0.01)
    assert policy.ready()
    assert policy.plain_step_s == pytest.approx(0.01)


def test_policy_backs_off_exponentially_up_to_a_ceiling() -> None:
    policy = _warmed_policy()
    waits = []
    for _ in range(10):
        policy.record_verify(emitted=1, drafted=4, accepted=0, elapsed_s=0.012)
        assert not policy.ready()
        waits.append(policy._cooldown)
        policy.tick(10_000)
        assert policy.ready()
    assert waits[0] == MIN_BACKOFF_TOKENS
    assert waits[1] == 2 * MIN_BACKOFF_TOKENS
    assert waits[-1] == MAX_BACKOFF_TOKENS
    assert waits == sorted(waits)


def test_policy_resets_after_a_pass_that_pays() -> None:
    policy = _warmed_policy()
    policy.record_verify(emitted=1, drafted=4, accepted=0, elapsed_s=0.012)
    policy.record_verify(emitted=1, drafted=4, accepted=0, elapsed_s=0.012)
    policy.tick(10_000)
    policy.record_verify(emitted=5, drafted=4, accepted=4, elapsed_s=0.015)
    assert policy.ready()
    assert policy.backoff == MIN_BACKOFF_TOKENS


def test_policy_does_not_count_a_break_even_pass_as_paying() -> None:
    policy = _warmed_policy()
    policy.record_verify(emitted=2, drafted=1, accepted=1, elapsed_s=0.02)
    assert not policy.ready()


def test_policy_draft_length_follows_acceptance() -> None:
    policy = _warmed_policy()
    for _ in range(30):
        policy.record_verify(emitted=16, drafted=15, accepted=15, elapsed_s=0.011)
    assert policy.limit() == MAX_DRAFT_TOKENS
    for _ in range(60):
        policy.record_verify(emitted=1, drafted=4, accepted=0, elapsed_s=0.011)
    assert policy.limit() == PROBE_DRAFT_TOKENS


# --- cache rollback ----------------------------------------------------------------------------


def _filled_kv(length: int) -> KVCache:
    cache = KVCache()
    cache.update_and_fetch(mx.zeros((1, 2, length, 4)), mx.zeros((1, 2, length, 4)))
    return cache


def test_state_trims_key_value_layers_and_restores_recurrent_ones() -> None:
    kv = _filled_kv(10)
    recurrent = ArraysCache(2)
    recurrent[0] = mx.ones((1, 3))
    recurrent[1] = mx.ones((1, 2))
    cache: list[Any] = [kv, recurrent]
    assert state.supported(cache)
    assert state.has_recurrent(cache)
    saved = state.snapshot(cache)

    kv.update_and_fetch(mx.zeros((1, 2, 4, 4)), mx.zeros((1, 2, 4, 4)))
    recurrent[0] = mx.zeros((1, 3))
    recurrent[1] = mx.zeros((1, 2))
    state.restore(cache, saved)
    state.trim(cache, 4)

    assert kv.offset == 10
    assert recurrent[0].sum().item() == 3
    assert recurrent[1].sum().item() == 2


def test_state_refuses_caches_it_cannot_roll_back() -> None:
    wrapped = RotatingKVCache(max_size=4)
    wrapped.update_and_fetch(mx.zeros((1, 2, 6, 4)), mx.zeros((1, 2, 6, 4)))
    assert not state.supported([wrapped])
    assert not state.can_trim([_filled_kv(3), wrapped])
    assert state.can_trim([_filled_kv(3), ArraysCache(2)])


def test_a_verify_pass_may_not_run_past_the_window_of_a_sliding_cache() -> None:
    window = RotatingKVCache(max_size=8)
    window.update_and_fetch(mx.zeros((1, 2, 6, 4)), mx.zeros((1, 2, 6, 4)))
    assert state.can_trim([window])
    assert state.can_trim([window], 2)
    assert not state.can_trim([window], 3)
    assert not state.can_trim([_filled_kv(3), window], 5)


# --- acceptance --------------------------------------------------------------------------------


def test_greedy_accepts_the_matching_prefix() -> None:
    logits = mx.array([[0.0, 9.0, 1.0], [0.0, 1.0, 9.0], [9.0, 0.0, 1.0]])
    assert accept_greedy(logits, [1, 2]) == (2, 0)
    assert accept_greedy(logits, [1, 0]) == (1, 2)
    assert accept_greedy(logits, [2, 2]) == (0, 1)


def test_greedy_leaves_a_numerical_tie_to_the_plain_step() -> None:
    logits = mx.array([[0.0, 9.0, 1.0], [0.0, 5.0, 5.0], [9.0, 0.0, 1.0]], dtype=mx.bfloat16)
    assert accept_greedy(logits, [1, 1]) == (1, None)
    assert accept_greedy(logits, [2, 1]) == (0, 1)
    assert tie_threshold(logits).shape == (3,)


def _exact_probabilities(view: CandidateView, logprobs: mx.array) -> mx.array:
    ids, logits = view.filtered(logprobs)
    probs = mx.softmax(logits, axis=-1)
    if ids is None:
        return probs
    full = mx.zeros(logprobs.shape)
    return mx.put_along_axis(full, ids, probs, axis=-1)


VIEWS = [
    CandidateView(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0),
    CandidateView(temperature=0.7, top_p=1.0, top_k=5, min_p=0.0),
    CandidateView(temperature=1.3, top_p=0.8, top_k=0, min_p=0.0),
    CandidateView(temperature=1.0, top_p=1.0, top_k=0, min_p=0.1),
    CandidateView(temperature=0.9, top_p=0.9, top_k=8, min_p=0.05),
]


@pytest.mark.parametrize("view", VIEWS)
def test_candidate_view_matches_the_plain_sampler(view: CandidateView) -> None:
    """The distribution the acceptance rule works with is the one the sampler draws from."""
    vocab = 64
    mx.random.seed(3)
    logprobs = mx.log(mx.softmax(mx.random.normal((1, vocab)) * 2.0, axis=-1))
    factory = SamplerFactory(SamplingDefaults(), vocab)
    sampler = factory.sampler(
        Sampling(temperature=view.temperature, top_p=view.top_p, top_k=view.top_k, min_p=view.min_p)
    )
    draws = 40_000
    sampled = sampler(mx.broadcast_to(logprobs, (draws, vocab)))
    counts = mx.zeros(vocab).at[sampled].add(1.0) / draws
    expected = _exact_probabilities(view, logprobs)[0]
    sigma = mx.sqrt(expected * (1 - expected) / draws)
    assert (mx.abs(counts - expected) <= 5 * sigma + 1e-4).all().item()


def _row_distribution(view: CandidateView, logprobs: mx.array, row: int) -> list[float]:
    return cast(list[float], _exact_probabilities(view, logprobs[row : row + 1])[0].tolist())


def _frequencies(tokens: Sequence[int], vocab: int) -> list[float]:
    counts = [0] * vocab
    for token in tokens:
        counts[token] += 1
    return [count / max(len(tokens), 1) for count in counts]


@pytest.mark.parametrize("view", VIEWS[:2] + VIEWS[3:4])
def test_speculative_sampling_keeps_the_plain_distribution(view: CandidateView) -> None:
    """Whatever is drafted, the emitted tokens follow the distribution plain sampling has.

    Three positions share one set of logits. The first emitted token must follow row 0; given
    that the first draft was kept, the second must follow row 1.
    """
    vocab = 24
    mx.random.seed(11)
    logprobs = mx.log(mx.softmax(mx.random.normal((3, vocab)) * 1.5, axis=-1))
    p0 = _row_distribution(view, logprobs, 0)
    p1 = _row_distribution(view, logprobs, 1)
    likely = max(range(vocab), key=p0.__getitem__)
    drafts = [likely, max(range(vocab), key=p1.__getitem__)]

    first: list[int] = []
    second: list[int] = []
    runs = 6000
    for _ in range(runs):
        kept, token = accept_sampled(view, logprobs, drafts)
        emitted = [*drafts[:kept], token]
        first.append(emitted[0])
        if len(emitted) > 1:
            second.append(emitted[1])
    assert second, "the first draft should be kept sometimes"

    for observed, expected, count in (
        (_frequencies(first, vocab), p0, len(first)),
        (_frequencies(second, vocab), p1, len(second)),
    ):
        for token in range(vocab):
            sigma = math.sqrt(max(expected[token] * (1 - expected[token]), 1e-9) / count)
            assert abs(observed[token] - expected[token]) <= 5 * sigma + 2e-3


def test_speculative_sampling_with_a_draft_outside_the_support() -> None:
    view = CandidateView(temperature=1.0, top_p=1.0, top_k=3, min_p=0.0)
    logprobs = mx.log(mx.softmax(mx.broadcast_to(mx.arange(10.0)[None, :], (2, 10)), axis=-1))
    for _ in range(50):
        kept, token = accept_sampled(view, logprobs, [0])
        assert kept == 0
        assert token in {7, 8, 9}


# --- the generator -----------------------------------------------------------------------------


class Oracle:
    """Proposes the true continuation, wrong at every `bad`-th position when asked to."""

    def __init__(self, truth: list[int], known: Sequence[int], bad: int = 0) -> None:
        self._truth = truth
        self._seen = len(known)
        self._bad = bad

    def observe(self, tokens: Sequence[int]) -> None:
        self._seen += len(tokens)

    def has_candidate(self) -> bool:
        return True

    def propose(self, tail: Sequence[int], limit: int) -> list[int]:
        position = self._seen + len(tail)
        drafts = list(self._truth[position : position + limit])
        if self._bad:
            for offset in range(len(drafts)):
                if (position + offset) % self._bad == 0:
                    drafts[offset] = (drafts[offset] + 1) % tiny_generic.VOCAB
        return drafts


Run = tuple[list[int], list[str | None], DraftStats]
LOGPROBS: dict[str, list[float]] = {}


def plain_run(
    model: Any,
    prompt: list[int],
    new: int,
    stop: list[list[int]],
    processors: list[Any] | None = None,
    *,
    sampler: Callable[[mx.array], mx.array] = greedy_sampler,
) -> Run:
    generator = BatchGenerator(model, stop_tokens=stop or None)
    generator.insert(
        [prompt],
        max_tokens=[new],
        samplers=[sampler],
        all_tokens=[[]],
        logits_processors=[processors or []],
    )
    tokens: list[int] = []
    reasons: list[str | None] = []
    LOGPROBS["plain"] = []
    while True:
        _, produced = generator.next()
        for response in produced:
            tokens.append(int(response.token))
            LOGPROBS["plain"].append(float(response.logprobs[int(response.token)].item()))
            reasons.append(response.finish_reason)
            if response.finish_reason:
                return tokens, reasons, DraftStats()


def drafted_run(
    model: Any,
    prompt: list[int],
    new: int,
    sources: Callable[[Sequence[int]], Any],
    *,
    stop: list[list[int]] | None = None,
    busy: Callable[[int], int] | None = None,
    processors: list[Any] | None = None,
    sampler: Callable[[mx.array], mx.array] = greedy_sampler,
    view: CandidateView = GREEDY,
) -> Run:
    stats = DraftStats()
    calls = 0

    def busy_elsewhere() -> int:
        return busy(calls) if busy is not None else 0

    generator = DraftingGenerator(
        model,
        stop_tokens=stop or [],
        completion_batch_size=4,
        prefill_batch_size=2,
        sources=sources,
        busy_elsewhere=busy_elsewhere,
        stats=stats,
    )
    generator.insert(
        [prompt],
        max_tokens=[new],
        caches=None,
        all_tokens=[[]],
        samplers=[sampler],
        logits_processors=[processors or []],
        plans=[DraftPlan(view)],
    )
    tokens: list[int] = []
    reasons: list[str | None] = []
    LOGPROBS["drafted"] = []
    while True:
        calls += 1
        _, produced = generator.next()
        for response in produced:
            tokens.append(int(response.token))
            LOGPROBS["drafted"].append(float(response.logprobs[int(response.token)].item()))
            reasons.append(response.finish_reason)
            if response.finish_reason:
                return tokens, reasons, stats


def _accelerated(model_type: str, **kwargs: Any) -> Any:
    model = tiny_qwen.build_model(model_type, dtype=mx.float32, **kwargs)
    fastpath.accelerate(model)
    return model


MODELS: dict[str, Callable[[], Any]] = {
    "qwen3_5_fast": lambda: _accelerated("qwen3_5"),
    "qwen3_5_moe_fast": lambda: _accelerated("qwen3_5_moe", hidden=512, expert_dim=512, experts=32),
    "llama": lambda: tiny_generic.build_model("llama", bits=None, dtype=mx.float32),
    "qwen3": lambda: tiny_generic.build_model("qwen3", bits=4, dtype=mx.float32),
    "qwen3_5": lambda: tiny_qwen.build_model("qwen3_5", dtype=mx.float32),
    "qwen3_5_moe": lambda: tiny_qwen.build_model(
        "qwen3_5_moe", dtype=mx.float32, hidden=512, expert_dim=512, experts=32
    ),
}


@pytest.fixture(scope="module", params=sorted(MODELS))
def model(request: pytest.FixtureRequest) -> Any:
    return MODELS[request.param]()


@pytest.mark.parametrize("bad", [0, 4, 3])
def test_drafting_is_token_identical_to_plain_decoding(model: Any, bad: int) -> None:
    reference, reasons, _ = plain_run(model, PROMPT, NEW_TOKENS, [])
    truth = PROMPT + reference
    tokens, drafted_reasons, stats = drafted_run(
        model, PROMPT, NEW_TOKENS, lambda known: Oracle(truth, known, bad)
    )
    assert tokens == reference
    assert drafted_reasons == reasons
    assert stats.passes > 0
    assert stats.accepted > 0
    assert stats.accepted <= stats.drafted
    if bad == 3:
        assert stats.accepted < stats.drafted


def test_drafting_with_prompt_lookup_on_repetitive_text(model: Any) -> None:
    prompt = [5, 6, 7, 8, 9, 10] * 8
    reference, _, _ = plain_run(model, prompt, NEW_TOKENS, [])
    tokens, _, stats = drafted_run(model, prompt, NEW_TOKENS, PromptLookup)
    assert tokens == reference
    assert stats.passes >= 0


def test_a_stop_token_inside_an_accepted_run_cuts_it(model: Any) -> None:
    reference, _, _ = plain_run(model, PROMPT, NEW_TOKENS, [])
    first = next(i for i in range(20, NEW_TOKENS) if reference[i] not in reference[:i])
    stop = [[reference[first]]]
    expected, expected_reasons, _ = plain_run(model, PROMPT, NEW_TOKENS, stop)
    assert len(expected) == first + 1
    tokens, reasons, stats = drafted_run(
        model, PROMPT, NEW_TOKENS, lambda known: Oracle(PROMPT + reference, known), stop=stop
    )
    assert tokens == expected
    assert reasons == expected_reasons
    assert reasons[-1] == "stop"
    assert stats.accepted > 0


@pytest.mark.parametrize("new", [1, 2, 7, 23])
def test_max_tokens_inside_an_accepted_run_cuts_it(model: Any, new: int) -> None:
    reference, reasons, _ = plain_run(model, PROMPT, new, [])
    tokens, drafted_reasons, _ = drafted_run(
        model, PROMPT, new, lambda known: Oracle(PROMPT + reference, known)
    )
    assert tokens == reference
    assert drafted_reasons == reasons
    assert drafted_reasons[-1] == "length"


def test_leaving_solo_mode_midway_keeps_the_stream(model: Any) -> None:
    """Another request arrives while drafting: the sequence moves to the batch generator."""
    reference, reasons, _ = plain_run(model, PROMPT, NEW_TOKENS, [])
    truth = PROMPT + reference
    tokens, drafted_reasons, stats = drafted_run(
        model,
        PROMPT,
        NEW_TOKENS,
        lambda known: Oracle(truth, known),
        busy=lambda calls: 1 if calls > 14 else 0,
    )
    assert tokens == reference
    assert drafted_reasons == reasons
    assert stats.passes > 0


def test_a_second_sequence_takes_the_first_into_the_batch(model: Any) -> None:
    reference, _, _ = plain_run(model, PROMPT, 60, [])
    other_prompt = list(range(100, 130))
    other_reference, _, _ = plain_run(model, other_prompt, 40, [])
    stats = DraftStats()
    generator = DraftingGenerator(
        model,
        stop_tokens=[],
        completion_batch_size=4,
        prefill_batch_size=2,
        sources=lambda known: Oracle(PROMPT + reference, known),
        busy_elsewhere=lambda: 0,
        stats=stats,
    )
    options: dict[str, Any] = {
        "caches": None,
        "all_tokens": [[]],
        "samplers": [greedy_sampler],
        "logits_processors": [[]],
    }
    (first,) = generator.insert([PROMPT], max_tokens=[60], plans=[DraftPlan(GREEDY)], **options)
    produced: dict[int, list[int]] = {first: []}
    steps = 0
    second = -1
    finished = 0
    while finished < 2:
        steps += 1
        if steps == 14:
            (second,) = generator.insert([other_prompt], max_tokens=[40], plans=[None], **options)
            produced[second] = []
        _, responses = generator.next()
        for response in responses:
            produced[response.uid].append(int(response.token))
            if response.finish_reason:
                finished += 1
    assert produced[first] == reference
    assert produced[second] == other_reference
    assert generator.active == 0


def test_removing_a_drafted_sequence_returns_its_cache(model: Any) -> None:
    reference, _, _ = plain_run(model, PROMPT, 60, [])
    stats = DraftStats()
    generator = DraftingGenerator(
        model,
        stop_tokens=[],
        completion_batch_size=4,
        prefill_batch_size=2,
        sources=lambda known: Oracle(PROMPT + reference, known),
        busy_elsewhere=lambda: 0,
        stats=stats,
    )
    (uid,) = generator.insert(
        [PROMPT],
        max_tokens=[60],
        caches=None,
        all_tokens=[[]],
        samplers=[greedy_sampler],
        logits_processors=[[]],
        plans=[DraftPlan(GREEDY)],
    )
    emitted: list[int] = []
    while len(emitted) < 20:
        _, responses = generator.next()
        emitted += [int(r.token) for r in responses]
    assert generator.active == 1
    removed = generator.remove([uid], return_prompt_caches=True)
    cache, fed = removed[uid]
    assert fed == (PROMPT + emitted)[: len(fed)]
    assert len(fed) >= len(PROMPT) + len(emitted) - 1
    assert generator.active == 0
    assert generator.prompt_cache_nbytes == 0
    assert all(entry.nbytes > 0 for entry in cache)


def test_junk_drafts_are_dropped_after_a_few_attempts(model: Any) -> None:
    class Junk:
        def observe(self, tokens: Sequence[int]) -> None:
            return None

        def has_candidate(self) -> bool:
            return True

        def propose(self, tail: Sequence[int], limit: int) -> list[int]:
            return [3] * limit

    reference, _, _ = plain_run(model, PROMPT, 200, [])
    tokens, _, stats = drafted_run(model, PROMPT, 200, lambda known: Junk())
    assert tokens == reference
    assert stats.accepted == 0
    assert stats.passes <= 6


def test_logprobs_and_processors_match_plain_decoding(model: Any) -> None:
    processors = make_logits_processors(repetition_penalty=1.4, logit_bias={5: -3.0})
    reference, _, _ = plain_run(model, PROMPT, NEW_TOKENS, [], processors)
    plain_logprobs = list(LOGPROBS["plain"])
    tokens, _, stats = drafted_run(
        model,
        PROMPT,
        NEW_TOKENS,
        lambda known: Oracle(PROMPT + reference, known, 5),
        processors=processors,
    )
    assert tokens == reference
    assert stats.accepted > 0
    assert LOGPROBS["drafted"] == pytest.approx(plain_logprobs, abs=2e-3)


def test_recurrent_layers_of_the_fast_path_rewind_without_a_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _accelerated("qwen3_5_moe", hidden=512, expert_dim=512, experts=32)
    reference, _, _ = plain_run(model, PROMPT, NEW_TOKENS, [])
    restores = []
    monkeypatch.setattr(state, "restore", lambda *args: restores.append(args))
    tokens, _, stats = drafted_run(
        model, PROMPT, NEW_TOKENS, lambda known: Oracle(PROMPT + reference, known, 3)
    )
    assert tokens == reference
    assert stats.accepted < stats.drafted
    assert restores == []


def test_a_finished_row_waiting_for_room_is_counted_out_once(model: Any) -> None:
    generator = DraftingGenerator(
        model,
        stop_tokens=[],
        completion_batch_size=4,
        prefill_batch_size=4,
        sources=lambda known: Oracle(PROMPT, known),
        busy_elsewhere=lambda: 0,
        stats=DraftStats(),
    )
    for extra in range(3):
        generator.insert(
            [PROMPT[: 20 + extra]],
            max_tokens=[3],
            caches=None,
            all_tokens=[[]],
            samplers=[greedy_sampler],
            logits_processors=[[]],
            plans=[None],
        )
    generator.state_gate = lambda _: False
    generator.state_wait = lambda _: True
    for _ in range(8):
        generator.next()
        # A row that waits finishes again at every step; it must not be subtracted each time.
        assert generator.active >= 0
    assert generator.active == 0
    generator.close()


# --- a reasoning budget under drafts ---------------------------------------------------------

BUDGET_NEW_TOKENS = 48
# Reasoning tokens allowed before the marker is forced: every alignment of the boundary with the
# verify passes of a run turns up in this range.
BUDGET_LIMITS = range(0, 30)


def _budget_markers(avoid: Sequence[int]) -> Markers:
    """Markers made of tokens the model does not produce by itself in the reference run."""
    free = [token for token in range(tiny_generic.VOCAB) if token not in set(avoid)]
    return Markers(start=free[0], end=(free[1],), suffix=(free[2], free[2]))


def _budget(limit: int, markers: Markers) -> list[Any]:
    return [BudgetProcessor(limit, markers, inside=True)]


class Recording:
    """A draft source that notes which positions of the text each proposal covered."""

    def __init__(self, inner: Oracle, known: Sequence[int], spans: list[tuple[int, int]]) -> None:
        self._inner = inner
        self._seen = len(known)
        self._spans = spans

    def observe(self, tokens: Sequence[int]) -> None:
        self._seen += len(tokens)
        self._inner.observe(tokens)

    def has_candidate(self) -> bool:
        return self._inner.has_candidate()

    def propose(self, tail: Sequence[int], limit: int) -> list[int]:
        drafts = self._inner.propose(tail, limit)
        if drafts:
            start = self._seen + len(tail)
            self._spans.append((start, start + len(drafts) - 1))
        return drafts


def test_a_budget_cuts_a_draft_run_exactly_where_plain_decoding_forces_the_marker(
    model: Any,
) -> None:
    free, _, _ = plain_run(model, PROMPT, BUDGET_NEW_TOKENS, [])
    markers = _budget_markers(PROMPT + free)
    where: set[str] = set()
    for limit in BUDGET_LIMITS:
        reference, reasons, _ = plain_run(
            model, PROMPT, BUDGET_NEW_TOKENS, [], _budget(limit, markers)
        )
        assert reference[limit : limit + 3] == list(markers.forced)
        spans: list[tuple[int, int]] = []
        # The drafts are what the model writes with no budget: right up to the boundary and
        # wrong from it on, where the marker must come instead.
        truth = PROMPT + free

        def sources(
            known: Sequence[int], truth: list[int] = truth, spans: list[tuple[int, int]] = spans
        ) -> Recording:
            return Recording(Oracle(truth, known), known, spans)

        tokens, drafted_reasons, stats = drafted_run(
            model, PROMPT, BUDGET_NEW_TOKENS, sources, processors=_budget(limit, markers)
        )
        assert tokens == reference, f"budget {limit}"
        assert drafted_reasons == reasons
        boundary = len(PROMPT) + limit
        for first, last in spans:
            if first == boundary:
                where.add("first")
            elif last == boundary:
                where.add("last")
            elif first < boundary < last:
                where.add("inside")
        if limit >= 8:
            assert stats.accepted > 0
    assert where == {"first", "last", "inside"}


@pytest.mark.parametrize("bad", [0, 3])
def test_drafts_that_carry_the_forced_marker_are_accepted_across_the_boundary(
    model: Any, bad: int
) -> None:
    free, _, _ = plain_run(model, PROMPT, BUDGET_NEW_TOKENS, [])
    markers = _budget_markers(PROMPT + free)
    for limit in (0, 1, 5, 12, 20):
        reference, reasons, _ = plain_run(
            model, PROMPT, BUDGET_NEW_TOKENS, [], _budget(limit, markers)
        )
        truth = PROMPT + reference
        tokens, drafted_reasons, stats = drafted_run(
            model,
            PROMPT,
            BUDGET_NEW_TOKENS,
            lambda known, truth=truth: Oracle(truth, known, bad),  # type: ignore[misc]
            processors=_budget(limit, markers),
        )
        assert tokens == reference, f"budget {limit}"
        assert drafted_reasons == reasons
        assert stats.accepted > 0


def test_drafts_are_accepted_while_the_sequence_is_still_reasoning(model: Any) -> None:
    free, _, _ = plain_run(model, PROMPT, BUDGET_NEW_TOKENS, [])
    markers = _budget_markers(PROMPT + free)
    # The run ends before the budget does: every token of it is reasoning.
    limit = BUDGET_NEW_TOKENS + 10
    tokens, _, stats = drafted_run(
        model,
        PROMPT,
        BUDGET_NEW_TOKENS,
        lambda known: Oracle(PROMPT + free, known),
        processors=_budget(limit, markers),
    )
    assert tokens == free
    assert stats.passes > 0
    assert stats.accepted > 0


def test_a_block_the_model_closes_inside_a_draft_run_is_not_closed_again(model: Any) -> None:
    free, _, _ = plain_run(model, PROMPT, BUDGET_NEW_TOKENS, [])
    closes_at = 9
    closer = free[closes_at]
    first = free.index(closer)
    unused = [token for token in range(tiny_generic.VOCAB) if token not in set(PROMPT + free)]
    markers = Markers(start=unused[0], end=(closer,), suffix=(unused[1],))
    # Budgets past the model's own end of the block never fire; smaller ones fire before it.
    for limit in (first + 1, first + 2, first + 6, BUDGET_NEW_TOKENS, max(first - 2, 0), first):
        reference, reasons, _ = plain_run(
            model, PROMPT, BUDGET_NEW_TOKENS, [], _budget(limit, markers)
        )
        if limit > first:
            assert reference == free
        tokens, drafted_reasons, stats = drafted_run(
            model,
            PROMPT,
            BUDGET_NEW_TOKENS,
            lambda known: Oracle(PROMPT + free, known),
            processors=_budget(limit, markers),
        )
        assert tokens == reference, f"budget {limit}"
        assert drafted_reasons == reasons
        if limit > first:
            assert stats.accepted > 0


def test_sampled_drafts_meet_the_marker_at_the_boundary_and_repeat_under_a_seed(
    model: Any,
) -> None:
    free, _, _ = plain_run(model, PROMPT, BUDGET_NEW_TOKENS, [])
    markers = _budget_markers(PROMPT + free)
    factory = SamplerFactory(SamplingDefaults(), tiny_generic.VOCAB)
    sampling = Sampling(temperature=0.8, top_k=20)
    view = CandidateView(temperature=0.8, top_p=1.0, top_k=20, min_p=0.0)

    def run(seed: int, limit: int) -> tuple[list[int], DraftStats]:
        mx.random.seed(seed)
        tokens, _, stats = drafted_run(
            model,
            PROMPT,
            BUDGET_NEW_TOKENS,
            lambda known: Oracle(PROMPT + free, known),
            processors=_budget(limit, markers),
            sampler=factory.sampler(sampling),
            view=view,
        )
        return tokens, stats

    for limit in (0, 1, 4, 9, 17):
        for seed in (1, 2, 3):
            tokens, _ = run(seed, limit)
            # Whatever was sampled (the model may close or reopen the block itself), the stream
            # obeys the budget at every position: where the rules demand a token, it is there.
            rules = Budget(limit, markers, inside=True)
            due = rules.first()
            for position, token in enumerate(tokens):
                assert due is None or token == due, f"budget {limit} seed {seed} at {position}"
                due = rules.observe(token)
            if limit == 0:
                assert tokens[:3] == list(markers.forced)
            again, _ = run(seed, limit)
            assert again == tokens


def test_the_budget_processor_forgets_the_tokens_after_a_checkpoint() -> None:
    markers = Markers(start=5, end=(6,), suffix=(7,))
    logits = mx.zeros((1, 16))

    def forced(processor: BudgetProcessor, token: int) -> int | None:
        row = processor(mx.array([token]), logits)
        return int(mx.argmax(row, axis=-1).item()) if bool(mx.isinf(row).any().item()) else None

    processor = BudgetProcessor(2, markers, inside=True)
    assert forced(processor, 1) is None  # the prompt
    assert forced(processor, 9) is None
    saved = processor.checkpoint()
    assert forced(processor, 9) == 6
    assert forced(processor, 6) == 7
    processor.restore(saved)
    # Back to one token of reasoning: the next one fills the budget again.
    assert forced(processor, 3) == 6
    assert forced(processor, 6) == 7
    assert forced(processor, 7) is None

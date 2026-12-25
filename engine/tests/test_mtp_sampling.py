"""Speculative sampling keeps the distribution of the model, whatever the head guesses."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from test_mtp import Always, _with_head
from test_ngram_table import _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities.mtp import (
    PRIOR_ACCEPTANCE,
    SAMPLED_PRIOR_ACCEPTANCE,
    MtpDecoder,
    MtpPolicy,
)
from silica_engine.modalities.mtp_options import SAMPLING_MATCH
from silica_engine.modalities.mtp_sampling import DraftRecorder, verify_guesses
from silica_engine.modalities.vision_backend import MlxVlmBackend
from silica_engine.protocol import Sampling
from silica_engine.sampling import (
    Resolved,
    SamplerFactory,
    SamplingDefaults,
    Transform,
    TransformSampler,
)

TRIALS = 200_000
# Five standard deviations of a frequency near one half at TRIALS draws.
TOLERANCE = 0.006
P = [0.40, 0.25, 0.20, 0.10, 0.05, 0.00]
Q_CLOSE = [0.30, 0.30, 0.10, 0.20, 0.05, 0.05]
Q_FAR = [0.00, 0.05, 0.05, 0.05, 0.05, 0.80]
Q_POINT = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def _rows(values: list[float], trials: int, *, steps: int = 1) -> mx.array:
    return mx.broadcast_to(mx.array(values, dtype=mx.float32), (trials, steps, len(values)))


def _guesses(q: mx.array) -> mx.array:
    return mx.random.categorical(mx.log(q)).astype(mx.int32)


def _frequencies(tokens: mx.array, width: int) -> np.ndarray:
    counts = np.bincount(np.asarray(tokens).reshape(-1), minlength=width)
    return counts / counts.sum()


@pytest.mark.parametrize(
    "q_values", [Q_CLOSE, Q_FAR, Q_POINT, P], ids=["close", "far", "point", "same"]
)
def test_the_token_of_a_checked_guess_follows_the_model(q_values: list[float]) -> None:
    mx.random.seed(11)
    p, q = _rows(P, TRIALS, steps=2), _rows(q_values, TRIALS)
    tokens, stays = verify_guesses(p, q, _guesses(q))
    mx.eval(tokens, stays)
    assert np.abs(_frequencies(tokens[:, 0], len(P)) - np.array(P)).max() < TOLERANCE
    expected_stays = sum(min(a, b) for a, b in zip(P, q_values, strict=True))
    assert abs(float(stays.mean()) - expected_stays) < TOLERANCE


def test_a_position_after_a_kept_guess_follows_the_model_too() -> None:
    mx.random.seed(5)
    follow = [0.1, 0.1, 0.1, 0.1, 0.3, 0.3]
    p = mx.concatenate([_rows(P, TRIALS), _rows(P, TRIALS), _rows(follow, TRIALS)], axis=1)
    q = _rows(Q_CLOSE, TRIALS, steps=2)
    tokens, stays = verify_guesses(p, q, _guesses(q))
    mx.eval(tokens, stays)
    kept_first = np.asarray(stays[:, 0])
    second = np.asarray(tokens[:, 1])[kept_first]
    reached = np.asarray(stays[:, 1])[kept_first]
    assert np.abs(_frequencies(np.asarray(tokens[:, 0]), len(P)) - np.array(P)).max() < TOLERANCE
    # The second position is read only when the first guess stayed.
    assert np.abs(_frequencies(second, len(P)) - np.array(P)).max() < 2 * TOLERANCE
    third = np.asarray(tokens[:, 2])[kept_first & np.asarray(stays[:, 1])]
    assert np.abs(_frequencies(third, len(P)) - np.array(follow)).max() < 3 * TOLERANCE
    assert reached.mean() > 0


def test_a_guess_the_model_never_says_never_stays() -> None:
    mx.random.seed(3)
    p, q = _rows(P, 5000), _rows(Q_FAR, 5000)
    guesses = mx.full((5000, 1), 5, dtype=mx.int32)
    tokens, stays = verify_guesses(p, q, guesses)
    assert not bool(stays.any())
    assert 5 not in np.asarray(tokens)


def test_a_guess_the_model_prefers_always_stays() -> None:
    mx.random.seed(4)
    p, q = _rows(P, 5000), _rows([0.1, 0.1, 0.1, 0.1, 0.1, 0.5], 5000)
    guesses = mx.zeros((5000, 1), dtype=mx.int32)
    tokens, stays = verify_guesses(p, q, guesses)
    assert bool(stays.all())
    assert bool((tokens[:, 0] == 0).all())


def test_a_head_that_agrees_with_the_model_is_never_overruled() -> None:
    mx.random.seed(6)
    p, q = _rows(P, 20_000), _rows(P, 20_000)
    guesses = _guesses(q)
    _, stays = verify_guesses(p, q, guesses)
    assert bool(stays.all())


def test_a_pass_of_one_row_keeps_its_shapes() -> None:
    p = mx.array([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
    q = mx.array([[0.5, 0.5], [0.5, 0.5]])
    tokens, stays = verify_guesses(p, q, mx.array([0, 1], dtype=mx.int32))
    assert tokens.shape == (3,)
    assert stays.shape == (2,)
    assert int(tokens[2]) == 1


# --- the transform of a request -----------------------------------------------------------------


@pytest.mark.parametrize(
    "resolved",
    [
        Resolved(1.0, 1.0, 0, 0.0),
        Resolved(0.7, 1.0, 3, 0.0),
        Resolved(1.0, 0.8, 0, 0.0),
        Resolved(1.3, 0.9, 5, 0.05),
        Resolved(1.0, 1.0, 0, 0.2),
    ],
)
def test_the_distribution_is_the_one_the_sampler_draws_from(resolved: Resolved) -> None:
    mx.random.seed(2)
    vocab = 12
    logits = mx.random.normal((1, vocab)) * 2.0
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    transform = Transform(resolved)
    probs = np.asarray(transform.distribution(logprobs))[0]
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)
    sampler = TransformSampler(transform, mx.random.categorical)
    draws = sampler(mx.broadcast_to(logprobs, (50_000, vocab)))
    frequencies = _frequencies(draws, vocab)
    assert np.abs(frequencies - probs).max() < 0.01
    assert frequencies[probs == 0].sum() == 0


def test_the_recorder_keeps_the_distribution_each_guess_was_drawn_from() -> None:
    mx.random.seed(9)
    vocab = 20
    transform = Transform(Resolved(0.8, 0.9, 5, 0.0))
    recorder = DraftRecorder(transform)
    logits = mx.random.normal((1, 1, vocab)) * 3.0
    tokens = [recorder(logits) for _ in range(3)]
    assert all(token.shape == (1, 1) for token in tokens)
    stacked = recorder.stacked(3)
    assert stacked.shape == (3, vocab)
    logprobs = logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True)
    expected = transform.distribution(logprobs)[0]
    assert all(bool(mx.allclose(row, expected).item()) for row in stacked)
    assert all(float(stacked[i, int(tokens[i][0, 0])]) > 0 for i in range(3))
    with pytest.raises(RuntimeError, match="drew 3"):
        recorder.stacked(2)
    recorder.clear()
    assert recorder.distributions == []


# --- the decoder ---------------------------------------------------------------------------------

SAMPLED_TOP_K = 2
SAMPLED_TOKENS = 4
RUNS = 400
MARGINAL_TOLERANCE = 0.12
VOCAB = 256


class SamplingHead:
    """A head with fixed logits that draws its guesses with the sampler it is given."""

    def __init__(self, logits: mx.array) -> None:
        self.logits = logits
        self._next_position = 0
        self._seed: mx.array | None = None

    def reset(self, target: Any) -> None:
        self._seed = None

    def accept_verified_tokens(
        self,
        hidden: mx.array,
        proposals: Any,
        accepted: int,
        following: Any,
        sampler: Any,
        *_: Any,
        **__: Any,
    ) -> None:
        self._seed = sampler(self.logits)

    def draft_block(
        self, last: Any, hidden: Any, cache: Any, block: int, sampler: Any, *_: Any, **__: Any
    ) -> mx.array:
        assert self._seed is not None
        tokens = [self._seed]
        while len(tokens) < block - 1:
            tokens.append(sampler(self.logits))
        self._seed = None
        return mx.concatenate(tokens, axis=1)


def _sampled_answers(backend: MlxVlmBackend, prompt: list[int], runs: int) -> list[list[int]]:
    sampler = SamplerFactory(SamplingDefaults(), VOCAB).sampler(
        Sampling(temperature=1.0, top_k=SAMPLED_TOP_K)
    )
    answers = []
    for _ in range(runs):
        runner = backend.runner(sampler, greedy=False, capacity=1)
        embedded = backend.embed_ids(prompt)
        runner.insert(
            embedded.ids, max_tokens=SAMPLED_TOKENS, kwargs=embedded.kwargs, processors=[]
        )
        tokens: list[int] = []
        while runner.has_work:
            tokens += [response.token for response in runner.decode_step()]
            runner.prefill_step()
        runner.close()
        answers.append(tokens)
    return answers


def _exact_marginal(
    backend: MlxVlmBackend, prompt: list[int], transform: Transform, depth: int
) -> np.ndarray:
    """The probability of each token `depth` places after the prompt, summed over every path."""
    paths: list[tuple[list[int], float]] = [([], 1.0)]
    for _ in range(depth):
        paths = [
            ([*path, int(token)], weight * float(p[token]))
            for path, weight in paths
            for p in [_next_distribution(backend, [*prompt, *path], transform)]
            for token in np.flatnonzero(p)
        ]
    marginal = np.zeros(VOCAB)
    for path, weight in paths:
        marginal += weight * _next_distribution(backend, [*prompt, *path], transform)
    return marginal


def _next_distribution(backend: MlxVlmBackend, ids: list[int], transform: Transform) -> np.ndarray:
    logits = backend._model.language_model(mx.array([ids])).logits[:, -1, :].astype(mx.float32)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return np.asarray(transform.distribution(logprobs))[0]


def test_sampled_answers_keep_their_distribution_with_guesses(backend: MlxVlmBackend) -> None:
    prompt = _prompt(30, 8)
    sampling = Sampling(temperature=1.0, top_k=SAMPLED_TOP_K)
    transform = Transform(SamplerFactory(SamplingDefaults(), VOCAB).resolve(sampling))
    exact = {depth: _exact_marginal(backend, prompt, transform, depth) for depth in (2, 3)}
    # A head that knows how the last token will look on average and nothing about its path; that
    # token is the only one a guess decides: the first goes out by itself, the second waits.
    guess = mx.array(np.log(exact[3] + 1e-9), dtype=mx.float32)[None, None, :]
    decoder = _with_head(backend, SamplingHead(guess), Always(2))
    mx.random.seed(22)
    answers = _sampled_answers(backend, prompt, RUNS)
    assert decoder.stats.passes > 0
    assert 0 < decoder.stats.accepted < decoder.stats.drafted
    assert all(len(answer) == SAMPLED_TOKENS for answer in answers)
    for depth, expected in exact.items():
        seen = np.bincount([answer[depth] for answer in answers], minlength=VOCAB) / RUNS
        assert np.abs(seen - expected).sum() / 2 < MARGINAL_TOLERANCE
        assert seen[expected == 0].sum() == 0


class GreedyOnly:
    """A head that always guesses token 0 and notes how it was asked to guess."""

    def __init__(self) -> None:
        self.asked: list[bool] = []

    def reset(self, target: Any) -> None:
        return None

    def accept_verified_tokens(self, *args: Any, **kwargs: Any) -> None:
        self.asked.append(kwargs["greedy"])

    def draft_block(self, *args: Any, greedy: bool) -> mx.array:
        self.asked.append(greedy)
        return mx.zeros((1, args[3] - 1), dtype=mx.int32)


def test_match_mode_guesses_the_best_token_and_keeps_the_old_rule(backend: MlxVlmBackend) -> None:
    prompt = _prompt(30, 8)
    head = GreedyOnly()
    decoder = MtpDecoder(backend._model, head, Always(2), sampling=SAMPLING_MATCH)
    backend._mtp = decoder
    mx.random.seed(1)
    answers = _sampled_answers(backend, prompt, 3)
    assert all(len(answer) == SAMPLED_TOKENS for answer in answers)
    assert head.asked
    assert set(head.asked) == {True}


def test_sampled_and_greedy_passes_learn_their_own_acceptance() -> None:
    policy = MtpPolicy()
    policy.use(True)
    for _ in range(40):
        policy.record_pass(guesses=1, accepted=0, elapsed_s=None)
    sampled = policy.acceptance
    assert sampled[0] < SAMPLED_PRIOR_ACCEPTANCE[0]
    policy.use(False)
    assert policy.acceptance == PRIOR_ACCEPTANCE
    policy.use(True)
    assert policy.acceptance == sampled
    policy.begin()
    assert policy.acceptance == SAMPLED_PRIOR_ACCEPTANCE

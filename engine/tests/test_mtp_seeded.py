"""A request with a seed keeps the MTP head, and its answer is the same in every run."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from test_mtp import Always
from test_mtp_sampling import VOCAB, GreedyOnly, SamplingHead
from test_ngram_table import _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities.mtp import MtpDecoder, MtpPolicy
from silica_engine.modalities.mtp_options import SAMPLING_MATCH
from silica_engine.modalities.mtp_sampling import DraftRecorder, verify_guesses
from silica_engine.modalities.vision_backend import MlxVlmBackend
from silica_engine.protocol import Sampling
from silica_engine.sampling import (
    Resolved,
    SamplerFactory,
    SamplingDefaults,
    SeededSampler,
    Transform,
)

ANSWER = 24
GUESSES = 2


def _decoder(backend: MlxVlmBackend, head: object, **options: str) -> MtpDecoder:
    decoder = MtpDecoder(
        backend._model, head, Always(GUESSES), seeded_policy=Always(GUESSES), **options
    )
    backend._mtp = decoder
    return decoder


def _answer(backend: MlxVlmBackend, prompt: list[int], sampling: Sampling) -> list[int]:
    sampler = SamplerFactory(SamplingDefaults(), VOCAB).sampler(sampling)
    runner = backend.runner(sampler, greedy=False, capacity=1)
    embedded = backend.embed_ids(prompt)
    runner.insert(embedded.ids, max_tokens=ANSWER, kwargs=embedded.kwargs, processors=[])
    tokens: list[int] = []
    while runner.has_work:
        tokens += [response.token for response in runner.decode_step()]
        runner.prefill_step()
    runner.close()
    return tokens


def _uniform_head() -> SamplingHead:
    return SamplingHead(mx.zeros((1, 1, VOCAB)))


def test_a_seeded_answer_is_the_same_in_every_run_with_the_head_at_work(
    backend: MlxVlmBackend,
) -> None:
    prompt = _prompt(30, 8)
    sampling = Sampling(temperature=1.0, seed=11)
    decoder = _decoder(backend, _uniform_head())
    first = _answer(backend, prompt, sampling)
    first_stats = (decoder.stats.passes, decoder.stats.drafted, decoder.stats.accepted)
    second = _answer(backend, prompt, sampling)
    assert len(first) == ANSWER
    assert first == second
    assert first_stats[0] > 0
    assert 0 < first_stats[2] < first_stats[1]
    assert (decoder.stats.passes, decoder.stats.drafted, decoder.stats.accepted) == tuple(
        2 * value for value in first_stats
    )


def test_other_seeds_give_other_answers(backend: MlxVlmBackend) -> None:
    prompt = _prompt(30, 8)
    decoder = _decoder(backend, _uniform_head())
    answers = {
        tuple(_answer(backend, prompt, Sampling(temperature=1.0, seed=s))) for s in (1, 2, 3)
    }
    assert len(answers) == 3
    assert decoder.stats.accepted > 0


def test_a_seeded_answer_does_not_depend_on_the_global_stream(backend: MlxVlmBackend) -> None:
    prompt = _prompt(30, 8)
    sampling = Sampling(temperature=1.0, seed=5)
    _decoder(backend, _uniform_head())
    mx.random.seed(1)
    first = _answer(backend, prompt, sampling)
    mx.random.seed(2)
    assert _answer(backend, prompt, sampling) == first


def test_the_default_policy_of_a_seeded_answer_ignores_the_clock(backend: MlxVlmBackend) -> None:
    prompt = _prompt(30, 8)
    sampling = Sampling(temperature=1.0, seed=9)
    decoder = MtpDecoder(backend._model, _uniform_head())
    backend._mtp = decoder
    first = _answer(backend, prompt, sampling)
    decoder.stats.passes = 0
    # Slow and fast clocks in the other policy do not matter to a seeded row.
    decoder._policy.record_plain(10.0)
    assert _answer(backend, prompt, sampling) == first
    assert decoder.stats.passes > 0


def test_match_mode_with_a_seed_is_deterministic_too(backend: MlxVlmBackend) -> None:
    prompt = _prompt(30, 8)
    sampling = Sampling(temperature=1.0, seed=4)
    head = GreedyOnly()
    decoder = _decoder(backend, head, sampling=SAMPLING_MATCH)
    first = _answer(backend, prompt, sampling)
    second = _answer(backend, prompt, sampling)
    assert first == second
    assert decoder.stats.passes > 0
    assert set(head.asked) == {True}


def test_a_seeded_sampler_hands_out_the_keys_of_its_own_chain() -> None:
    resolved = SamplerFactory(SamplingDefaults(), VOCAB).resolve(Sampling(temperature=1.0, seed=3))
    one, two = SeededSampler(resolved, 3), SeededSampler(resolved, 3)
    assert isinstance(one.transform, Transform)
    keys = [one.next_key() for _ in range(3)]
    assert one.draws == 3
    assert all(
        bool(mx.array_equal(a, b))
        for a, b in zip(keys, [two.next_key() for _ in keys], strict=True)
    )
    assert not bool(mx.array_equal(keys[0], keys[1]))
    drawn = SeededSampler(resolved, 3)
    logits = mx.zeros((1, VOCAB))
    token = drawn(logits)
    other = SeededSampler(resolved, 3)
    assert int(token.item()) == int(mx.random.categorical(logits, key=other.next_key()).item())


# --- the draws -----------------------------------------------------------------------------------

P = mx.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
Q = mx.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
GUESS = mx.array([2, 0], dtype=mx.int32)


def _chain(seed: int):  # type: ignore[no-untyped-def]
    sampler = SeededSampler(Resolved(1.0, 1.0, 0, 0.0), seed)
    return sampler.next_key


def test_without_keys_the_checks_draw_from_the_global_stream_in_the_old_order() -> None:
    mx.random.seed(7)
    tokens, stays = verify_guesses(P, Q, GUESS)
    mx.random.seed(7)
    uniform = mx.random.uniform(shape=(2,))
    p_guess = mx.array([P[0, 2], P[1, 0]])
    q_guess = mx.array([Q[0, 2], Q[1, 0]])
    assert np.array_equal(np.asarray(stays), np.asarray(uniform * q_guess < p_guess))
    excess = mx.maximum(P[:2] - Q, 0.0)
    weights = mx.concatenate([excess, P[2:]], axis=-2)
    drawn = mx.random.categorical(mx.log(weights)).astype(GUESS.dtype)
    expected = mx.where(
        mx.concatenate([stays, mx.array([False])]),
        mx.concatenate([GUESS, mx.zeros(1, GUESS.dtype)]),
        drawn,
    )
    assert np.array_equal(np.asarray(tokens), np.asarray(expected))


def test_with_keys_the_checks_repeat_and_follow_the_keys() -> None:
    runs = [verify_guesses(P, Q, GUESS, _chain(seed)) for seed in (1, 1, 2)]
    assert np.array_equal(np.asarray(runs[0][0]), np.asarray(runs[1][0]))
    assert np.array_equal(np.asarray(runs[0][1]), np.asarray(runs[1][1]))
    spread = {
        tuple(np.asarray(verify_guesses(P, Q, GUESS, _chain(seed))[0]).tolist())
        for seed in range(12)
    }
    assert len(spread) > 1


def test_the_recorder_draws_with_the_keys_it_is_given() -> None:
    transform = Transform(Resolved(1.0, 1.0, 0, 0.0))
    logits = mx.zeros((1, 1, VOCAB))
    first = [int(DraftRecorder(transform, _chain(6))(logits).item()) for _ in range(2)]
    assert first == [int(DraftRecorder(transform, _chain(6))(logits).item()) for _ in range(2)]
    recorder = DraftRecorder(transform, _chain(6))
    drawn = [int(recorder(logits).item()) for _ in range(8)]
    assert len(set(drawn)) > 1


def test_an_untimed_policy_chooses_by_the_tokens_alone() -> None:
    def run(elapsed_s: float) -> list[int]:
        policy = MtpPolicy(timed=False)
        chosen = []
        for step in range(300):
            count = policy.guesses()
            chosen.append(count)
            if count:
                policy.record_pass(guesses=count, accepted=count // 2, elapsed_s=elapsed_s)
            else:
                policy.record_plain(elapsed_s)
            assert step >= 0
        return chosen

    assert run(0.001) == run(5.0)
    assert any(run(0.001))


@pytest.mark.parametrize("seed", [0, 123])
def test_seeded_runs_with_other_prompts_stay_apart(backend: MlxVlmBackend, seed: int) -> None:
    _decoder(backend, _uniform_head())
    sampling = Sampling(temperature=1.0, seed=seed)
    one = _answer(backend, _prompt(30, 8), sampling)
    two = _answer(backend, _prompt(31, 9), sampling)
    assert one != two

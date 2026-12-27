"""Guessing with the MTP head changes the speed of an answer and nothing else."""

from __future__ import annotations

import dataclasses
import json
import random
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities import mtp, mtp_head
from silica_engine.modalities.mtp import MAX_GUESSES, MtpDecoder, MtpPolicy
from silica_engine.modalities.mtp_head import HeadSource
from silica_engine.modalities.mtp_options import DEPTH_COST_LEGACY, DEPTH_COST_PER_WIDTH
from silica_engine.modalities.vision_backend import MlxVlmBackend

PLAIN_S = 0.018


class Always(MtpPolicy):
    """Guesses the same number of tokens at every pass, whatever it costs."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self.count = count

    def guesses(self) -> int:
        return self.count


class Oracle:
    """A head that knows the answer and is wrong at the positions it is told to miss."""

    def __init__(self, answer: list[int], misses: set[int]) -> None:
        self.answer = answer
        self.misses = misses
        self.at = 0
        self.resets = 0
        self._next_position = 0

    def reset(self, target: Any) -> None:
        self.resets += 1

    def accept_verified_tokens(
        self,
        hidden: mx.array,
        proposals: Any,
        accepted: int,
        following: list[int],
        *_: Any,
        **__: Any,
    ) -> None:
        self.at = self.sent + 1 if proposals is None else self.at + accepted + 1
        assert self.answer[self.at - 1] == following[0]

    sent = 1

    def draft_block(self, *args: Any, greedy: bool) -> mx.array:
        block = args[3]
        guesses = [
            (self.answer[i] + (i in self.misses)) % 256 if i < len(self.answer) else 0
            for i in range(self.at, self.at + block - 1)
        ]
        return mx.array([guesses])


def _with_head(backend: MlxVlmBackend, head: Any, policy: MtpPolicy) -> MtpDecoder:
    decoder = MtpDecoder(backend._model, head, policy)
    backend._mtp = decoder
    return decoder


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("misses", [set(), {3, 4, 11}, set(range(ANSWER_TOKENS))])
def test_answers_do_not_depend_on_the_guesses(
    backend: MlxVlmBackend, count: int, misses: set[int]
) -> None:
    prompt = _prompt(70, 1)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = Oracle(expected, misses)
    head.sent = 2
    decoder = _with_head(backend, head, Always(count))
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert decoder.stats.passes > 0
    if not misses:
        assert decoder.stats.accepted == decoder.stats.drafted
        assert decoder.stats.passes <= ANSWER_TOKENS // (count + 1) + 1
    if len(misses) == ANSWER_TOKENS:
        assert decoder.stats.accepted == 0


def test_an_answer_ends_at_its_stop_token_inside_a_pass(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    stop = next(i for i in range(6, ANSWER_TOKENS) if expected[i] not in expected[:i])
    criteria = backend._processor.tokenizer.stopping_criteria
    criteria.eos_token_ids = [expected[stop]]
    head = Oracle(expected, set())
    head.sent = 2
    _with_head(backend, head, Always(4))
    backend.configure_prefix_cache(64 << 20, 1024)
    runner = backend.runner(lambda x: mx.argmax(x, axis=-1), greedy=True, capacity=1)
    embedded = backend.embed_ids(prompt)
    runner.insert(embedded.ids, max_tokens=ANSWER_TOKENS, kwargs=embedded.kwargs, processors=[])
    tokens: list[int] = []
    reasons: list[str | None] = []
    while runner.has_work:
        for response in runner.decode_step():
            tokens.append(response.token)
            reasons.append(response.finish_reason)
        runner.prefill_step()
    runner.close()
    assert tokens == expected[: stop + 1]
    assert reasons == [None] * stop + ["stop"]


def test_the_next_turn_reuses_a_guessed_reply(backend: MlxVlmBackend) -> None:
    prompt = _prompt(70, 1)
    answer = _generate(backend, [prompt], 1)[0][0]
    turn = [*prompt, *answer, *_prompt(6, 3)]
    expected = _generate(backend, [turn], 1)[0][0]
    head = Oracle(answer, {5, 13})
    head.sent = 2
    _with_head(backend, head, Always(3))
    backend.configure_prefix_cache(64 << 20, 1024)
    assert _generate(backend, [prompt], 1) == ([answer], [0])
    backend._mtp = None
    assert _generate(backend, [turn], 1) == ([expected], [len(prompt) + ANSWER_TOKENS])


def test_a_second_request_joins_an_answer_being_guessed(backend: MlxVlmBackend) -> None:
    prompts = [_prompt(70, 1), _prompt(9, 2)]
    expected = [_generate(backend, [prompt], 1)[0][0] for prompt in prompts]
    head = Oracle(expected[0], {6})
    head.sent = 2
    decoder = _with_head(backend, head, Always(2))
    runner = backend.runner(lambda x: mx.argmax(x, axis=-1), greedy=True, capacity=2)

    def insert(ids: list[int], limit: int) -> int:
        embedded = backend.embed_ids(ids)
        return runner.insert(embedded.ids, max_tokens=limit, kwargs=embedded.kwargs, processors=[])

    first = insert(prompts[0], ANSWER_TOKENS)
    answers: dict[int, list[int]] = {first: []}
    while len(answers[first]) < 10:
        for response in runner.decode_step():
            answers[response.uid].append(response.token)
        runner.prefill_step()
    guessed = decoder.stats.passes
    assert guessed > 0
    second = insert(prompts[1], ANSWER_TOKENS)
    answers[second] = []
    decoder._policy = Always(0)
    while runner.has_work:
        for response in runner.decode_step():
            answers[response.uid].append(response.token)
        runner.prefill_step()
    runner.close()
    assert [answers[first], answers[second]] == expected
    # The guesses that were ready when the second request came are still checked.
    assert decoder.stats.passes <= guessed + 1


def test_rows_with_processors_are_decoded_plainly(backend: MlxVlmBackend) -> None:
    batch: Callable[..., Any] = lambda **changed: SimpleNamespace(  # noqa: E731
        **{
            "uids": [1],
            "_num_tokens": [3],
            "_next_tokens": mx.array([1]),
            "logits_processors": [],
            "thinking_budget_criteria": [],
            **changed,
        }
    )
    assert MtpDecoder.applies(batch())
    assert MtpDecoder.applies(batch(logits_processors=[[]]))
    assert not MtpDecoder.applies(batch(logits_processors=[[lambda tokens, logits: logits]]))
    assert not MtpDecoder.applies(batch(uids=[1, 2], _num_tokens=[3, 3]))
    assert not MtpDecoder.applies(batch(_num_tokens=[0]))


# --- the real head --------------------------------------------------------------------------------


def _save_head(folder: Path, model: Any, **changed: Any) -> None:
    from mlx.utils import tree_flatten  # noqa: PLC0415
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp import qwen4_exp_mtp  # noqa: PLC0415
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import (  # noqa: PLC0415
        Qwen4ExpMTPConfig,
    )

    config = {
        "model_type": "qwen4_exp_mtp",
        "block_size": 2,
        "tie_word_embeddings": False,
        "text_config": {**dataclasses.asdict(model.language_model.args), **changed},
    }
    folder.mkdir()
    mx.random.seed(7)
    head = qwen4_exp_mtp.Qwen4ExpMTPDraftModel(
        Qwen4ExpMTPConfig.from_dict(json.loads(json.dumps(config)))
    )
    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(head.parameters())))
    (folder / "config.json").write_text(json.dumps(config))


def test_a_head_next_to_the_weights_is_found_and_used(backend: MlxVlmBackend, tiny: Path) -> None:
    assert mtp_head.find_head(tiny, "qwen4_moe") is None
    _save_head(tiny / mtp_head.HEAD_FOLDER, backend._model)
    assert mtp_head.find_head(tiny, "qwen3_vl") is None
    folder = mtp_head.find_head(tiny, "qwen4_moe")
    assert folder == HeadSource(tiny / mtp_head.HEAD_FOLDER, embedded=False)
    prompt = _prompt(33, 4)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = mtp.load_head(folder, backend._model)
    head.set_dtype(mx.float32)
    decoder = _with_head(backend, head, Always(3))
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert decoder.stats.drafted > 0


@pytest.mark.parametrize("prefix", ["mtp.", "model.mtp.", "language_model.mtp."])
def test_a_head_inside_the_checkpoint_is_built_in_memory(
    backend: MlxVlmBackend, tiny: Path, tmp_path_factory: pytest.TempPathFactory, prefix: str
) -> None:
    from mlx.utils import tree_flatten  # noqa: PLC0415

    split = tmp_path_factory.mktemp("split") / "head"
    _save_head(split, backend._model)
    expected = mx.load(str(split / "model.safetensors"))
    mx.save_safetensors(
        str(tiny / "mtp.safetensors"), {prefix + name: value for name, value in expected.items()}
    )
    index = tiny / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    weight_map.update({prefix + name: "mtp.safetensors" for name in expected})
    index.write_text(json.dumps({"weight_map": weight_map}))
    # The tiny model's config names only the fields its own layers need; a real one lists all.
    config_file = tiny / "config.json"
    config = json.loads(config_file.read_text())
    config["text_config"] = json.loads(
        json.dumps(
            {**config["text_config"], **dataclasses.asdict(backend._model.language_model.args)}
        )
    )
    config_file.write_text(json.dumps(config))
    before = sorted(path.name for path in tiny.iterdir())
    source = mtp_head.find_head(tiny, "qwen4_moe")
    assert source == HeadSource(tiny, embedded=True)
    head = mtp.load_head(source, backend._model)
    got = dict(tree_flatten(head.parameters()))
    assert got.keys() == expected.keys()
    assert all(mx.array_equal(got[name], expected[name]).item() for name in expected)
    assert sorted(path.name for path in tiny.iterdir()) == before


def test_a_head_of_another_model_is_refused(backend: MlxVlmBackend, tiny: Path) -> None:
    _save_head(tiny / mtp_head.HEAD_FOLDER, backend._model, hidden_size=128)
    with pytest.raises(ValueError, match="another model"):
        mtp.load_head(HeadSource(tiny / mtp_head.HEAD_FOLDER, embedded=False), backend._model)


# --- when to guess --------------------------------------------------------------------------------


def _run_policy(policy: MtpPolicy, accepted: Callable[[int], int], steps: int) -> list[int]:
    """Feed the policy the costs measured on the M2 Max; returns the guesses of each step."""
    chosen = []
    for _ in range(steps):
        guesses = policy.guesses()
        chosen.append(guesses)
        if guesses == 0:
            policy.record_plain(PLAIN_S)
        else:
            policy.record_pass(
                guesses=guesses,
                accepted=min(accepted(guesses), guesses),
                elapsed_s=0.024 + 0.005 * (guesses - 1),
            )
    return chosen


FIRST_S = 0.024
EXTRA_S = 0.005
SLOW_FACTOR = 2.5
RECOVERY_BOUND = 200


def _honest_cost(guesses: int) -> float:
    return FIRST_S + EXTRA_S * (guesses - 1)


def _warmed(policy: MtpPolicy) -> MtpPolicy:
    for _ in range(mtp.PLAIN_WARMUP_STEPS):
        policy.record_plain(PLAIN_S)
    return policy


def _feed(policy: MtpPolicy, cost: Callable[[int], float], steps: int) -> list[int]:
    """Passes where every guess is right and a pass of `guesses` costs `cost(guesses)`."""
    chosen = []
    for _ in range(steps):
        guesses = policy.guesses()
        chosen.append(guesses)
        if guesses == 0:
            policy.record_plain(PLAIN_S)
        else:
            policy.record_pass(guesses=guesses, accepted=guesses, elapsed_s=cost(guesses))
    return chosen


def _after_a_load_spike(policy: MtpPolicy) -> list[int]:
    """Cheap, accepted deep passes; slow ones until one guess wins; then honest one-guess passes."""
    _feed(_warmed(policy), _honest_cost, 40)
    assert policy.guesses() >= 2
    for _ in range(100):
        guesses = policy.guesses()
        if guesses < 2:
            break
        policy.record_pass(
            guesses=guesses, accepted=guesses, elapsed_s=SLOW_FACTOR * _honest_cost(guesses)
        )
    assert policy.guesses() == 1
    return _feed(policy, lambda guesses: _honest_cost(1), RECOVERY_BOUND)


def test_a_load_spike_does_not_pin_the_depth_to_one() -> None:
    chosen = _after_a_load_spike(MtpPolicy(depth_cost=DEPTH_COST_LEGACY))
    assert max(chosen) >= 2


def test_without_cost_recovery_the_depth_stays_at_one() -> None:
    chosen = _after_a_load_spike(MtpPolicy(cost_recovery=False, depth_cost=DEPTH_COST_LEGACY))
    assert set(chosen) == {1}


def test_an_untimed_policy_ignores_cost_recovery() -> None:
    def accepted(guesses: int) -> int:
        return guesses if guesses % 2 else guesses - 1

    on = _run_policy(MtpPolicy(timed=False, cost_recovery=True), accepted, 400)
    off = _run_policy(MtpPolicy(timed=False, cost_recovery=False), accepted, 400)
    assert on == off


def test_deeper_guesses_that_really_cost_more_are_rarely_retried() -> None:
    def cost(guesses: int) -> float:
        return FIRST_S * guesses

    chosen = _feed(_warmed(MtpPolicy()), cost, 2000)
    assert sum(1 for guesses in chosen if guesses == 1) >= 0.9 * len(chosen)


def test_text_the_head_predicts_well_is_guessed_far_ahead() -> None:
    chosen = _run_policy(MtpPolicy(), lambda guesses: guesses, 200)
    assert 0 not in chosen[mtp.PLAIN_WARMUP_STEPS :]
    tail = chosen[-50:]
    # A narrower width is tried once in a while to keep its price honest.
    assert tail.count(MAX_GUESSES) >= len(tail) - 6
    assert 0 not in tail


def test_text_the_head_cannot_predict_is_left_alone_for_longer_and_longer() -> None:
    chosen = _run_policy(MtpPolicy(), lambda guesses: 0, 1200)
    assert sum(1 for guesses in chosen if guesses) < 0.08 * len(chosen)
    assert any(chosen[600:]), "it still has to try now and then"


def test_the_first_pause_is_short_and_each_further_one_twice_as_long() -> None:
    chosen = _run_policy(MtpPolicy(), lambda guesses: 0, 400)[mtp.PLAIN_WARMUP_STEPS :]
    pauses, run = [], 0
    for guesses in chosen:
        if guesses == 0:
            run += 1
        elif run:
            pauses.append(run)
            run = 0
    first = mtp.MIN_PAUSE_TOKENS
    assert pauses[:3] == [first, 2 * first, 4 * first]


def test_a_new_answer_starts_with_a_fresh_chance() -> None:
    policy = MtpPolicy()
    _run_policy(policy, lambda guesses: 0, 60)
    assert policy.guesses() == 0
    policy.begin()
    assert policy.guesses() > 0
    assert policy.acceptance == mtp.PRIOR_ACCEPTANCE


def test_interrupted_steps_do_not_count_as_slow() -> None:
    policy = MtpPolicy()
    for _ in range(10):
        policy.record_plain(PLAIN_S)
    policy.record_plain(1.0)
    assert policy._plain_s == pytest.approx(PLAIN_S)


# Timings of one pass with 1..4 guesses on the M2 Max (verify + accept + head, from the logs of
# a Qwen4 run) and of a plain step.
LOGGED_PASS_S = (0.0315, 0.0384, 0.0443, 0.0500)
LOGGED_PLAIN_S = 0.022
JITTER = 0.03


def _logged_cost(guesses: int, rng: random.Random, scale: float = 1.0) -> float:
    return LOGGED_PASS_S[guesses - 1] * scale * (1.0 + rng.uniform(-JITTER, JITTER))


def _accepted(guesses: int, rate: float, rng: random.Random) -> int:
    kept = 0
    while kept < guesses and rng.random() < rate:
        kept += 1
    return kept


def _drive(
    policy: MtpPolicy, rate: float, steps: int, rng: random.Random, scale: float = 1.0
) -> list[int]:
    """Steps on a machine with the logged timings; `rate` is how often each guess is right."""
    chosen = []
    for _ in range(steps):
        guesses = policy.guesses()
        chosen.append(guesses)
        if guesses == 0:
            policy.record_plain(LOGGED_PLAIN_S * scale * (1.0 + rng.uniform(-JITTER, JITTER)))
        else:
            policy.record_pass(
                guesses=guesses,
                accepted=_accepted(guesses, rate, rng),
                elapsed_s=_logged_cost(guesses, rng, scale),
            )
    return chosen


def _logged_policy(**kwargs: Any) -> MtpPolicy:
    policy = MtpPolicy(**kwargs)
    for _ in range(mtp.PLAIN_WARMUP_STEPS):
        policy.record_plain(LOGGED_PLAIN_S)
    return policy


def test_text_the_head_gets_right_84_percent_of_the_time_is_guessed_deeper_than_one() -> None:
    rng = random.Random(1)
    chosen = _drive(_logged_policy(), 0.84, 600, rng)
    tail = chosen[-200:]
    assert 0 not in tail
    assert sum(tail) / len(tail) > 2.0


def test_text_the_head_gets_right_37_percent_of_the_time_is_guessed_shallower() -> None:
    rng = random.Random(2)
    policy = _logged_policy()
    warm = _drive(policy, 0.84, 300, rng)
    assert sum(warm[-100:]) / 100 >= 3.0
    chosen = _drive(policy, 0.37, 600, rng)
    tail = chosen[-200:]
    assert sum(tail) / len(tail) < 0.5
    assert sum(1 for guesses in tail if guesses > 1) < 0.1 * len(tail)


def test_a_burst_of_foreign_load_does_not_change_the_depth_or_the_estimates() -> None:
    rng = random.Random(3)
    policy = _logged_policy()
    _drive(policy, 0.84, 300, rng)
    depth, costs = policy.guesses(), policy.width_costs()
    _drive(policy, 0.84, 60, rng, scale=2.5)
    assert policy.guesses() == depth
    assert policy.width_costs() == pytest.approx(costs, rel=0.05)
    assert policy.plain_cost == pytest.approx(LOGGED_PLAIN_S, rel=0.1)


def test_a_lasting_slowdown_is_learned() -> None:
    rng = random.Random(4)
    policy = _logged_policy()
    _drive(policy, 0.84, 300, rng)
    _drive(policy, 0.84, 1500, rng, scale=1.6)
    seen = policy.width_costs()
    assert seen[0] == pytest.approx(LOGGED_PASS_S[0] * 1.6, rel=0.1)


def test_the_first_pass_of_each_width_is_not_a_cost() -> None:
    policy = _logged_policy()
    prior = policy.width_costs()[0]
    for width in (1, 2):
        policy.record_pass(guesses=width, accepted=width, elapsed_s=0.082)
    assert policy.width_costs()[0] == pytest.approx(prior)
    for _ in range(mtp.SEED_SAMPLES):
        policy.record_pass(guesses=1, accepted=1, elapsed_s=0.0315)
    assert policy.width_costs()[0] == pytest.approx(0.0315)


def test_one_slow_sample_never_becomes_the_price_of_a_width() -> None:
    policy = _logged_policy()
    policy.record_pass(guesses=1, accepted=1, elapsed_s=0.082)  # the compile
    policy.record_pass(guesses=1, accepted=1, elapsed_s=0.0717)  # one slow pass
    assert policy.width_costs()[0] == pytest.approx(mtp.PRIOR_FIRST_COST * LOGGED_PLAIN_S)
    for _ in range(mtp.SEED_SAMPLES):
        policy.record_pass(guesses=1, accepted=1, elapsed_s=0.0323)
    assert policy.width_costs()[0] == pytest.approx(0.0323)


def test_widths_never_seen_are_worked_out_from_the_nearest_two_measured() -> None:
    policy = _logged_policy()
    for width in (1, 2):
        for _ in range(mtp.SEED_SAMPLES + 1):
            policy.record_pass(guesses=width, accepted=width, elapsed_s=LOGGED_PASS_S[width - 1])
    costs = policy.width_costs()
    assert costs[0] == pytest.approx(LOGGED_PASS_S[0], rel=0.01)
    assert costs[1] == pytest.approx(LOGGED_PASS_S[1], rel=0.01)
    step = costs[1] - costs[0]
    assert costs[2] == pytest.approx(costs[1] + step, rel=0.01)
    assert costs[3] == pytest.approx(costs[1] + 2 * step, rel=0.01)
    assert costs == sorted(costs)


def test_widths_without_any_measurement_use_the_prior() -> None:
    costs = _logged_policy().width_costs()
    expected = [
        (mtp.PRIOR_FIRST_COST + width * mtp.PRIOR_EXTRA_COST) * LOGGED_PLAIN_S
        for width in range(MAX_GUESSES)
    ]
    assert costs == pytest.approx(expected)


def test_a_width_measured_cheaper_than_a_narrower_one_never_makes_depth_cheaper() -> None:
    policy = _logged_policy()
    for width, seconds in ((1, 0.035), (2, 0.030)):
        for _ in range(3):
            policy.record_pass(guesses=width, accepted=width, elapsed_s=seconds)
    costs = policy.width_costs()
    assert costs == sorted(costs)


def test_the_price_of_a_plain_step_follows_the_passes_when_no_plain_step_runs() -> None:
    policy = _logged_policy()
    for _ in range(4):
        policy.record_pass(guesses=1, accepted=1, elapsed_s=LOGGED_PASS_S[0])
    policy.record_plain(LOGGED_PLAIN_S)
    ratio = LOGGED_PLAIN_S / LOGGED_PASS_S[0]
    assert policy.plain_cost == pytest.approx(LOGGED_PLAIN_S)
    for _ in range(200):
        policy.record_pass(guesses=1, accepted=1, elapsed_s=LOGGED_PASS_S[0] * 1.3)
    assert policy.plain_cost == pytest.approx(LOGGED_PLAIN_S * 1.3, rel=0.1)
    assert mtp.MIN_PLAIN_RATIO <= ratio <= mtp.MAX_PLAIN_RATIO


def test_legacy_takes_a_slow_sample_into_its_average_as_before() -> None:
    legacy = _logged_policy(depth_cost=DEPTH_COST_LEGACY)
    modern = _logged_policy(depth_cost=DEPTH_COST_PER_WIDTH)
    for policy in (legacy, modern):
        policy.guesses()
        for _ in range(20):
            policy.record_pass(guesses=1, accepted=1, elapsed_s=LOGGED_PASS_S[0])
    before = legacy._first_s
    legacy.record_pass(guesses=1, accepted=1, elapsed_s=2.5 * LOGGED_PASS_S[0])
    modern.record_pass(guesses=1, accepted=1, elapsed_s=2.5 * LOGGED_PASS_S[0])
    assert legacy._first_s > before * 1.05
    assert modern.width_costs()[0] == pytest.approx(LOGGED_PASS_S[0])


def test_legacy_counts_the_first_pass_of_a_width_as_it_always_did() -> None:
    legacy = _logged_policy(depth_cost=DEPTH_COST_LEGACY)
    legacy.guesses()
    before = legacy._first_s
    legacy.record_pass(guesses=1, accepted=1, elapsed_s=0.05)
    assert legacy._first_s != before


def test_an_untimed_policy_chooses_the_same_with_either_depth_cost() -> None:
    def accepted(guesses: int) -> int:
        return guesses if guesses % 2 else guesses - 1

    modern = _run_policy(MtpPolicy(timed=False, depth_cost=DEPTH_COST_PER_WIDTH), accepted, 300)
    legacy = _run_policy(MtpPolicy(timed=False, depth_cost=DEPTH_COST_LEGACY), accepted, 300)
    assert modern == legacy


LIVE_PASS_S = (0.0323, 0.03787, 0.04343, 0.04751)
LIVE_PLAIN_S = 0.0191
SLOW_SAMPLE_S = 0.07166


def _live_pass(policy: MtpPolicy, width: int, rate: float, rng: random.Random, slow: bool) -> None:
    policy.record_pass(
        guesses=width,
        accepted=_accepted(width, rate, rng),
        elapsed_s=SLOW_SAMPLE_S
        if slow
        else LIVE_PASS_S[width - 1] * (1 + rng.uniform(-0.03, 0.03)),
    )


def _live_policy() -> MtpPolicy:
    policy = MtpPolicy()
    for _ in range(mtp.PLAIN_WARMUP_STEPS):
        policy.record_plain(LIVE_PLAIN_S)
    return policy


def test_a_price_poisoned_by_one_slow_pass_comes_back_and_drafting_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live run: width 1 held 71.66 ms, the monotone rule copied it to every width, the
    cheapest-looking width was never the narrow one, and every probe of 8 passes ended in a
    longer pause."""
    rng = random.Random(7)
    policy = _live_policy()
    for width in (1, 2, 3, 4):
        for _ in range(mtp.SEED_SAMPLES + 2):
            _live_pass(policy, width, 0.7, rng, slow=False)
    policy._widths[0].reset(SLOW_SAMPLE_S)  # what the live run held after its slow sample
    assert policy.width_costs()[0] <= policy.width_costs()[1] < SLOW_SAMPLE_S
    stops: list[int] = []
    stop = policy._stop
    monkeypatch.setattr(policy, "_stop", lambda: (stops.append(policy._fresh), stop())[1])
    chosen = []
    for _ in range(600):
        width = policy.guesses()
        chosen.append(width)
        if width == 0:
            policy.record_plain(LIVE_PLAIN_S)
        else:
            _live_pass(policy, width, 0.7, rng, slow=False)
    assert chosen.count(0) < 0.5 * len(chosen)
    assert policy.width_costs() == pytest.approx(list(LIVE_PASS_S), rel=0.1)
    assert all(fresh >= mtp.MIN_FRESH_SAMPLES for fresh in stops)


def test_one_slow_sample_among_honest_passes_leaves_the_prices_alone() -> None:
    rng = random.Random(8)
    policy = _live_policy()
    for width in (1, 2, 3, 4):
        for _ in range(mtp.SEED_SAMPLES + 2):
            _live_pass(policy, width, 0.7, rng, slow=False)
    before = policy.width_costs()
    for width in (1, 2, 3, 4):
        _live_pass(policy, width, 0.7, rng, slow=True)
        for _ in range(4):
            _live_pass(policy, width, 0.7, rng, slow=False)
    assert policy.width_costs() == pytest.approx(before, rel=0.05)
    assert policy.width_costs() == pytest.approx(list(LIVE_PASS_S), rel=0.1)


def test_a_pause_is_not_extended_by_prices_from_before_it() -> None:
    policy = _live_policy()
    for width in (1, 2, 3, 4):
        for _ in range(mtp.SEED_SAMPLES + 2):
            policy.record_pass(guesses=width, accepted=0, elapsed_s=LIVE_PASS_S[width - 1])
    policy._passes = policy._fresh = 0
    chosen: list[int] = []
    for _ in range(mtp.MIN_PASSES + 3):
        guesses = policy.guesses()
        chosen.append(guesses)
        if guesses:
            policy.record_pass(guesses=guesses, accepted=0, elapsed_s=None)
    # Drafting that loses is stopped only after fresh samples: with none, it goes on.
    assert all(guesses > 0 for guesses in chosen)


def test_the_first_pause_of_the_live_run_agrees_with_the_formula() -> None:
    """Acceptance is the chance of a guess being right given the one before it was; the tokens
    of a pass of depth d are 1 + a1 + a1*a2 + ... and a pause needs MIN_SPEEDUP like legacy."""
    for kind in (DEPTH_COST_PER_WIDTH, DEPTH_COST_LEGACY):
        policy = MtpPolicy(depth_cost=kind)
        policy._plain_samples = mtp.PLAIN_WARMUP_STEPS
        policy._plain_s = LIVE_PLAIN_S
        policy._acceptance[False] = [0.657, 0.459, 0.65, 0.6]
        if kind == DEPTH_COST_PER_WIDTH:
            for width, seconds in enumerate(LIVE_PASS_S, start=1):
                policy._widths[width - 1].reset(seconds)
            policy._fresh = mtp.MIN_FRESH_SAMPLES
        else:
            policy._first_s, policy._extra_s = 0.0323, 0.0056
        policy._passes = mtp.MIN_PASSES
        tokens = 1.657
        assert policy._speed(1) * policy._cost(1) == pytest.approx(tokens)
        assert policy._speed(1) * LIVE_PLAIN_S < mtp.MIN_SPEEDUP
        assert policy.guesses() == 0

"""Guessing with the MTP head changes the speed of an answer and nothing else."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities import mtp
from silica_engine.modalities.mtp import MAX_GUESSES, MtpDecoder, MtpPolicy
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
    assert mtp.find_head(tiny, "qwen4_moe") is None
    _save_head(tiny / mtp.HEAD_FOLDER, backend._model)
    assert mtp.find_head(tiny, "qwen3_vl") is None
    folder = mtp.find_head(tiny, "qwen4_moe")
    assert folder == tiny / mtp.HEAD_FOLDER
    prompt = _prompt(33, 4)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = mtp.load_head(folder, backend._model)
    head.set_dtype(mx.float32)
    decoder = _with_head(backend, head, Always(3))
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert decoder.stats.drafted > 0


def test_a_head_of_another_model_is_refused(backend: MlxVlmBackend, tiny: Path) -> None:
    _save_head(tiny / mtp.HEAD_FOLDER, backend._model, hidden_size=128)
    with pytest.raises(ValueError, match="another model"):
        mtp.load_head(tiny / mtp.HEAD_FOLDER, backend._model)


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


def test_text_the_head_predicts_well_is_guessed_far_ahead() -> None:
    chosen = _run_policy(MtpPolicy(), lambda guesses: guesses, 200)
    assert 0 not in chosen[mtp.PLAIN_WARMUP_STEPS :]
    assert set(chosen[-50:]) == {MAX_GUESSES}


def test_text_the_head_cannot_predict_is_left_alone_for_longer_and_longer() -> None:
    chosen = _run_policy(MtpPolicy(), lambda guesses: 0, 1200)
    assert sum(1 for guesses in chosen if guesses) < 0.08 * len(chosen)
    assert any(chosen[600:]), "it still has to try now and then"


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

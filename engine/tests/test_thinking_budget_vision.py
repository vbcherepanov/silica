"""The thinking budget on the vision path: mlx-vlm's batch, with and without MTP passes."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from test_mtp import Always, Oracle, _with_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.draft.stats import RowStats
from silica_engine.modalities.mtp import MtpDecoder
from silica_engine.modalities.vision_backend import MlxVlmBackend
from silica_engine.thinking import Budget, FirstToken, Markers


def _markers(expected: list[int]) -> Markers:
    """Markers made of tokens the model does not produce by itself on this prompt."""
    free = [token for token in range(1, 256) if token not in expected]
    return Markers(start=free[0], end=(free[1],), suffix=(free[2],))


def _answers(
    backend: MlxVlmBackend,
    prompts: list[list[int]],
    budgets: list[Budget | None],
    capacity: int | None = None,
) -> list[list[int]]:
    runner = backend.runner(
        lambda x: mx.argmax(x, axis=-1), greedy=True, capacity=capacity or len(prompts)
    )
    backend.configure_prefix_cache(64 << 20, 1024)
    uids = []
    for ids, budget in zip(prompts, budgets, strict=True):
        embedded = backend.embed_ids(ids)
        first = budget.first() if budget is not None else None
        uids.append(
            runner.insert(
                embedded.ids,
                max_tokens=ANSWER_TOKENS,
                kwargs=embedded.kwargs,
                processors=[FirstToken(first)] if first is not None else [],
                budget=budget,
            )
        )
    answers: dict[int, list[int]] = {uid: [] for uid in uids}
    while runner.has_work:
        for response in runner.decode_step():
            answers[response.uid].append(response.token)
        runner.prefill_step()
    runner.close()
    return [answers[uid] for uid in uids]


def test_the_budget_forces_the_marker_into_the_batch(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    markers = _markers(expected)
    (answer,) = _answers(backend, [prompt], [Budget(4, markers, inside=True)])
    assert answer[:4] == expected[:4]
    assert answer[4:6] == [markers.end[0], markers.suffix[0]]
    assert len(answer) == ANSWER_TOKENS


def test_a_budget_that_is_not_reached_changes_nothing(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    markers = _markers(expected)
    assert _answers(backend, [prompt], [Budget(1000, markers, inside=True)]) == [expected]
    assert _answers(backend, [prompt], [None]) == [expected]


def test_a_budget_of_zero_starts_the_reply_with_the_marker(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    markers = _markers(_generate(backend, [prompt], 1)[0][0])
    (answer,) = _answers(backend, [prompt], [Budget(0, markers, inside=True)])
    assert answer[:2] == [markers.end[0], markers.suffix[0]]


def test_rows_of_one_batch_keep_their_own_budgets(backend: MlxVlmBackend) -> None:
    prompts = [_prompt(40, 5), _prompt(33, 6), _prompt(50, 7)]
    expected = [_generate(backend, [prompt], 1)[0][0] for prompt in prompts]
    markers = _markers([token for row in expected for token in row])
    budgets: list[Budget | None] = [
        Budget(2, markers, inside=True),
        None,
        Budget(6, markers, inside=True),
    ]
    first, free, last = _answers(backend, prompts, budgets)
    assert first[:2] == expected[0][:2]
    assert first[2:4] == [markers.end[0], markers.suffix[0]]
    assert free == expected[1]
    assert last[:6] == expected[2][:6]
    assert last[6:8] == [markers.end[0], markers.suffix[0]]


class Tolerant(Oracle):
    """An oracle that may be wrong about everything after the budget changed the answer."""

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


def test_a_pass_that_crosses_the_budget_is_cut_where_the_marker_goes(
    backend: MlxVlmBackend,
) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    markers = _markers(expected)
    plain = _answers(backend, [prompt], [Budget(5, markers, inside=True)])[0]
    head = Tolerant(expected, set())
    head.sent = 2
    decoder = _with_head(backend, head, Always(4))
    guessed = _answers(backend, [prompt], [Budget(5, markers, inside=True)])[0]
    assert decoder.stats.passes > 0, "a budget does not switch the guesses off"
    assert decoder.stats.accepted > 0
    assert guessed[:7] == plain[:7] == [*expected[:5], markers.end[0], markers.suffix[0]]
    assert len(guessed) == ANSWER_TOKENS


def test_the_budget_does_not_stop_the_guesses_when_it_is_not_reached(
    backend: MlxVlmBackend,
) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    markers = _markers(expected)
    head = Oracle(expected, set())
    head.sent = 2
    decoder = _with_head(backend, head, Always(3))
    assert _answers(backend, [prompt], [Budget(1000, markers, inside=True)]) == [expected]
    assert decoder.stats.accepted == decoder.stats.drafted > 0


# --- counters of a request ----------------------------------------------------------------------


def _counted(backend: MlxVlmBackend, prompt: list[int]) -> tuple[RowStats, list[int]]:
    runner = backend.runner(lambda x: mx.argmax(x, axis=-1), greedy=True, capacity=1)
    backend.configure_prefix_cache(64 << 20, 1024)
    embedded = backend.embed_ids(prompt)
    uid = runner.insert(
        embedded.ids, max_tokens=ANSWER_TOKENS, kwargs=embedded.kwargs, processors=[]
    )
    tokens: list[int] = []
    while runner.has_work:
        tokens += [response.token for response in runner.decode_step()]
        runner.prefill_step()
    stats = runner.take_stats(uid)
    assert runner.take_stats(uid) == RowStats(), "the counters are handed over once"
    runner.close()
    return stats, tokens


def test_the_counters_of_a_request_add_up_to_its_tokens(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = Oracle(expected, {7})
    head.sent = 2
    backend._mtp = MtpDecoder(backend._model, head, Always(3), long_context_tokens=1)
    stats, tokens = _counted(backend, prompt)
    assert tokens == expected
    assert stats.passes == backend._mtp.stats.passes > 0
    assert stats.drafted == backend._mtp.stats.drafted
    assert stats.accepted == backend._mtp.stats.accepted
    assert stats.long_passes == stats.passes
    assert stats.mean_depth == stats.drafted / stats.passes
    assert stats.plain_steps + stats.pass_tokens == len(expected)


def test_a_threshold_that_is_never_reached_counts_no_long_passes(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = Oracle(expected, set())
    head.sent = 2
    backend._mtp = MtpDecoder(backend._model, head, Always(2), long_context_tokens=10**6)
    stats, _ = _counted(backend, prompt)
    assert stats.passes > 0
    assert stats.long_passes == 0


def test_a_decoder_without_a_threshold_counts_no_long_passes(backend: MlxVlmBackend) -> None:
    prompt = _prompt(40, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = Oracle(expected, set())
    head.sent = 2
    _with_head(backend, head, Always(2))
    stats, _ = _counted(backend, prompt)
    assert stats.passes > 0
    assert stats.long_passes == 0

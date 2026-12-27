"""The warm-up at load compiles what a pass needs and keeps nothing of itself."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from test_modal_vision_batch import FakeBackend, _handler
from test_modal_vision_batch import media as media  # noqa: PLC0414 - a fixture
from test_mtp import Always, _with_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities import mtp, mtp_warmup, ngram_host
from silica_engine.modalities.mtp import MAX_GUESSES, MtpDecoder
from silica_engine.modalities.vision_backend import MlxVlmBackend

pytest.importorskip("mlx_vlm")


class Head:
    """A head that keeps what it was asked, with the state a warm-up must restore."""

    def __init__(self) -> None:
        self._lm_head_fn: Any = "the head's own"
        self._next_position = 5
        self.resets = 0
        self.accepted: list[tuple[int, int | None]] = []
        self.drafts: list[int] = []

    def reset(self, target: Any) -> None:
        self.resets += 1
        self._next_position = 0

    def accept_verified_tokens(
        self,
        hidden: mx.array,
        proposals: Any,
        accepted: int,
        following: list[int],
        *_: Any,
        **__: Any,
    ) -> None:
        self.accepted.append((int(hidden.shape[1]), proposals))

    def draft_block(self, *args: Any, greedy: bool) -> mx.array:
        self.drafts.append(args[3])
        return mx.array([[1, 2]])


def _decoder(backend: MlxVlmBackend, head: Head) -> MtpDecoder:
    return _with_head(backend, head, Always(2))


def _verify_widths(backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    language = backend._model.language_model
    widths: list[int] = []
    verify = language.speculative_verify_hidden

    def spy(inputs: mx.array, cache: Any) -> Any:
        widths.append(int(inputs.shape[1]) - 1)
        return verify(inputs, cache)

    monkeypatch.setattr(language, "speculative_verify_hidden", spy)
    return widths


def test_a_pass_of_every_width_and_the_head_once_are_run(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = Head()
    decoder = _decoder(backend, head)
    widths = _verify_widths(backend, monkeypatch)
    decoder.warm_up()
    assert widths == list(range(1, MAX_GUESSES + 1))
    assert len(head.accepted) == 1
    assert head.drafts == [mtp_warmup.WARMUP_DRAFT_GUESSES + 1]


def test_no_state_of_the_decoder_changes(backend: MlxVlmBackend) -> None:
    host = ngram_host.install(backend._model.language_model)
    assert host is not None
    head = Head()
    decoder = _decoder(backend, head)
    decoder._host = host
    table = host.tables[0]
    language = backend._model.language_model
    rope = (language._rope_deltas, language._position_ids)
    before = (
        copy.deepcopy(vars(decoder._policy)),
        copy.deepcopy(vars(decoder._seeded_policy)),
        copy.deepcopy(vars(decoder.stats)) if hasattr(decoder.stats, "__dict__") else decoder.stats,
        decoder._session,
        decoder._answer,
        decoder.last,
        table.stats(),
        table.last_ids,
        head._lm_head_fn,
        len(host._answers),
        host.checked,
    )
    decoder.warm_up()
    after = (
        vars(decoder._policy),
        vars(decoder._seeded_policy),
        decoder.stats,
        decoder._session,
        decoder._answer,
        decoder.last,
        table.stats(),
        table.last_ids,
        head._lm_head_fn,
        len(host._answers),
        host.checked,
    )
    assert repr(before) == repr(after)
    assert (language._rope_deltas, language._position_ids) == rope
    assert head._next_position == 0  # reset: the next answer starts it as it always does
    assert decoder._timer.empty


def test_the_answers_are_the_same_after_a_warm_up(backend: MlxVlmBackend) -> None:
    prompt = _prompt(50, 8)
    expected = _generate(backend, [prompt], 1)[0][0]
    assert len(expected) == ANSWER_TOKENS
    decoder = _decoder(backend, Head())
    decoder.warm_up()
    backend._mtp = None
    assert _generate(backend, [prompt], 1)[0][0] == expected


def test_a_store_of_experts_on_disk_limits_the_widths(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoder = _decoder(backend, Head())
    decoder._offload = SimpleNamespace(row_capacity=lambda: 3)
    widths = _verify_widths(backend, monkeypatch)
    decoder.warm_up()
    assert widths == [1, 2]
    decoder._offload = SimpleNamespace(row_capacity=lambda: 1)
    widths.clear()
    decoder.warm_up()
    assert widths == []


def test_a_failing_pass_still_gives_the_state_back(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = Head()
    decoder = _decoder(backend, head)
    language = backend._model.language_model

    def broken(inputs: mx.array, cache: Any) -> Any:
        raise RuntimeError("no kernel")

    monkeypatch.setattr(language, "speculative_verify_hidden", broken)
    with pytest.raises(RuntimeError, match="no kernel"):
        decoder.warm_up()
    assert head._lm_head_fn == "the head's own"
    assert head.resets >= 1


def test_the_first_pass_of_a_width_is_left_out_of_the_cost(backend: MlxVlmBackend) -> None:
    """Whether or not the warm-up ran: a width's first sample is compile time."""
    decoder = _decoder(backend, Head())
    policy = decoder._policy
    for _ in range(4):
        policy.record_plain(0.02)
    policy.guesses()
    policy.record_pass(guesses=2, accepted=2, elapsed_s=0.082)
    assert policy.width_costs()[1] != pytest.approx(0.082)
    for _ in range(mtp.SEED_SAMPLES):
        policy.record_pass(guesses=2, accepted=2, elapsed_s=0.033)
    assert policy.width_costs()[1] == pytest.approx(0.033)


def test_the_vision_handler_runs_the_warm_up_it_was_given_and_none_otherwise(media: Any) -> None:
    calls: list[str] = []
    handler = _handler(media, FakeBackend())
    handler.warm_up()
    handler._warm = lambda: calls.append("warm")
    handler.warm_up()
    assert calls == ["warm"]

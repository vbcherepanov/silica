"""The MTP head reads the end of the prompt before it guesses: better guesses, the same answer."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from test_mtp import Always, _save_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.fastpath.check import relative_error
from silica_engine.modalities import head_prefill, mtp, mtp_head
from silica_engine.modalities.head_prefill import HEAD_PREFILL_MIN_TOKENS, TAILS, PromptTail
from silica_engine.modalities.mtp import MtpDecoder
from silica_engine.modalities.vision_backend import MlxVlmBackend


@pytest.fixture(autouse=True)
def capture_off() -> Iterator[None]:
    head_prefill.set_tail_capture(False)
    yield
    head_prefill.set_tail_capture(False)


def _real_head(backend: MlxVlmBackend, tiny: Path) -> Any:
    _save_head(tiny / mtp_head.HEAD_FOLDER, backend._model)
    source = mtp_head.find_head(tiny, "qwen4_moe")
    assert source is not None
    head = mtp.load_head(source, backend._model)
    head.set_dtype(mx.float32)
    return head


def _decoder(backend: MlxVlmBackend, head: Any, *, prefill: bool) -> MtpDecoder:
    decoder = MtpDecoder(backend._model, head, Always(2), prefill_head=prefill)
    backend._mtp = decoder
    return decoder


class OffsetsAtStart:
    """Records how much the head's cache holds after the first guesses of each answer."""

    def __init__(self, decoder: MtpDecoder, head: Any) -> None:
        self.after_first: list[int] = []
        original = decoder._guess

        def noted(batch: Any, session: Any, *args: Any, **kwargs: Any) -> None:
            original(batch, session, *args, **kwargs)
            if kwargs.get("fresh"):
                self.after_first.append(int(head._cache[0].offset))

        decoder._guess = noted  # type: ignore[method-assign]


def test_the_head_starts_with_the_end_of_the_prompt_and_the_answer_is_the_same(
    backend: MlxVlmBackend, tiny: Path
) -> None:
    prompt = _prompt(40, 4)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = _real_head(backend, tiny)
    empty = OffsetsAtStart(_decoder(backend, head, prefill=False), head)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    head_prefill.set_tail_capture(True)
    read = OffsetsAtStart(_decoder(backend, head, prefill=True), head)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert len(empty.after_first) == len(read.after_first) == 1
    assert read.after_first[0] == empty.after_first[0] + len(prompt)
    assert len(TAILS) == 0


@pytest.mark.parametrize("length", [HEAD_PREFILL_MIN_TOKENS - 1, 300])
def test_a_short_prompt_is_not_read_and_a_long_one_only_at_its_end(
    backend: MlxVlmBackend, tiny: Path, length: int
) -> None:
    prompt = _prompt(length, 5)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = _real_head(backend, tiny)
    empty = OffsetsAtStart(_decoder(backend, head, prefill=False), head)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    head_prefill.set_tail_capture(True)
    read = OffsetsAtStart(_decoder(backend, head, prefill=True), head)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    held = min(length, head_prefill.HEAD_PREFILL_TOKENS) if length >= HEAD_PREFILL_MIN_TOKENS else 0
    assert read.after_first == [empty.after_first[0] + held]


def _tails_after_prefill(
    backend: MlxVlmBackend, prompts: list[list[int]]
) -> tuple[list[int], dict[int, PromptTail]]:
    runner = backend.runner(lambda x: mx.argmax(x, axis=-1), greedy=True, capacity=len(prompts))
    uids = []
    for ids in prompts:
        embedded = backend.embed_ids(ids)
        uids.append(
            runner.insert(embedded.ids, max_tokens=4, kwargs=embedded.kwargs, processors=[])
        )
    seen: dict[int, PromptTail] = {}
    while runner.has_work:
        runner.prefill_step()
        for uid in uids:
            if uid in TAILS._tails and uid not in seen:
                seen[uid] = TAILS._tails[uid]
        if len(seen) == len(uids):
            break
        runner.decode_step()
    runner.close()
    return uids, seen


def _reference(backend: MlxVlmBackend, prompt: list[int]) -> mx.array:
    """The hidden states of a prompt read alone."""
    lm = backend._model.language_model
    out = lm(mx.array([prompt]), cache=lm.make_cache(), return_hidden=True)
    return out.hidden_states[0]  # type: ignore[no-any-return]


def test_the_tail_holds_the_hidden_states_of_the_prompt_tokens_of_each_row(
    backend: MlxVlmBackend,
) -> None:
    head_prefill.set_tail_capture(True)
    backend._mtp = MtpDecoder(backend._model, object(), Always(0))
    prompts = [_prompt(70, 1), _prompt(41, 2)]
    uids, tails = _tails_after_prefill(backend, prompts)
    for uid, prompt in zip(uids, prompts, strict=True):
        tail = tails[uid]
        count = tail.length
        assert count == min(len(prompt), head_prefill.HEAD_PREFILL_TOKENS)
        assert tail.ids.tolist() == [prompt[-count:]]
        reference = _reference(backend, prompt)[:, -count:]
        assert relative_error([reference], [tail.hidden]) < 1e-4


def test_a_prompt_read_from_the_prefix_cache_leaves_only_its_unread_end(
    backend: MlxVlmBackend,
) -> None:
    head_prefill.set_tail_capture(True)
    first = _prompt(64, 3)
    backend.configure_prefix_cache(64 << 20, 1024)
    _generate(backend, [first], 1)
    backend._mtp = MtpDecoder(backend._model, object(), Always(0))
    longer = [*first, *_prompt(30, 4)]
    uids, tails = _tails_after_prefill(backend, [longer])
    tail = tails[uids[0]]
    assert 0 < tail.length < len(longer)
    assert tail.ids.tolist() == [longer[-tail.length :]]


def test_nothing_is_kept_when_the_capture_is_off(backend: MlxVlmBackend) -> None:
    decoder = MtpDecoder(backend._model, object(), Always(0))
    assert decoder.prompt_kwargs({"a": 1}) == {"a": 1}
    backend._mtp = decoder
    runner = backend.runner(lambda x: mx.argmax(x, axis=-1), greedy=True, capacity=1)
    embedded = backend.embed_ids(_prompt(40, 6))
    runner.insert(embedded.ids, max_tokens=2, kwargs=embedded.kwargs, processors=[])
    while runner.has_work:
        runner.decode_step()
        runner.prefill_step()
    runner.close()
    assert len(TAILS) == 0


def test_the_capture_switch_installs_once_and_clears_what_waits() -> None:
    TAILS.put(1, PromptTail(mx.zeros((1, 1), dtype=mx.int32), mx.zeros((1, 1, 4))))
    head_prefill.set_tail_capture(True)
    head_prefill.set_tail_capture(True)
    assert head_prefill.tail_capture_enabled()
    assert len(TAILS) == 1
    head_prefill.set_tail_capture(False)
    assert not head_prefill.tail_capture_enabled()
    assert len(TAILS) == 0


def test_the_registry_is_bounded_and_hands_out_a_tail_once() -> None:
    tails = head_prefill.PromptTails(limit=2)
    make = lambda: PromptTail(mx.zeros((1, 1), dtype=mx.int32), mx.zeros((1, 1, 4)))  # noqa: E731
    for uid in (1, 2, 3):
        tails.put(uid, make())
    assert len(tails) == 2
    assert tails.take(1) is None
    tails.note_first(2, 7)
    tails.note_first(2, 9)
    taken = tails.take(2)
    assert taken is not None
    assert taken.first == 7
    assert tails.take(2) is None
    tails.discard(3)
    assert len(tails) == 0


def test_an_answer_that_waited_too_long_starts_with_an_empty_head(
    backend: MlxVlmBackend, tiny: Path
) -> None:
    head = _real_head(backend, tiny)
    decoder = _decoder(backend, head, prefill=True)
    head.reset(backend._model.language_model)
    tail = PromptTail(mx.zeros((1, 20), dtype=mx.int32), mx.zeros((1, 20, 128)), first=3)
    session = mtp._Session(uid=5, sent=0, start=head_prefill.HEAD_PREFILL_MAX_GAP + 1)
    TAILS.put(5, tail)
    assert decoder._read_prompt(session) is False
    assert len(TAILS) == 0
    assert head._cache[0].offset == 0


def test_a_tail_without_the_first_answer_token_is_not_used(
    backend: MlxVlmBackend, tiny: Path
) -> None:
    head = _real_head(backend, tiny)
    decoder = _decoder(backend, head, prefill=True)
    head.reset(backend._model.language_model)
    TAILS.put(5, PromptTail(mx.zeros((1, 20), dtype=mx.int32), mx.zeros((1, 20, 128))))
    assert decoder._read_prompt(mtp._Session(uid=5, sent=0, start=1)) is False
    assert ANSWER_TOKENS > 0

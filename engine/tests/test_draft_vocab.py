"""The MTP head guesses over part of the vocabulary; the model still decides every token."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
import structlog
from mlx import nn
from test_mtp import Always, _save_head
from test_ngram_table import _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities import draft_vocab, mtp, mtp_head
from silica_engine.modalities.draft_vocab import RECENT_CONTEXT_TOKENS, ShortVocab, find_rows
from silica_engine.modalities.mtp import MAX_TRACKED_ANSWERS, MtpDecoder
from silica_engine.modalities.mtp_options import DRAFT_VOCAB_FULL, DRAFT_VOCAB_SHORT
from silica_engine.modalities.vision_backend import MlxVlmBackend

STATIC = 64
VOCAB = 256


def _hidden(model: Any, salt: int = 0) -> mx.array:
    size = int(model.language_model.args.hidden_size)
    return mx.random.normal((1, 3, size), key=mx.random.key(salt))


def _quantize_head(model: Any, bits: int = 4) -> None:
    lm = model.language_model
    lm.lm_head = nn.QuantizedLinear.from_linear(lm.lm_head, group_size=64, bits=bits)


@pytest.mark.parametrize("quantized", [False, True])
def test_the_short_logits_are_the_whole_ones_on_the_rows_they_cover(
    backend: MlxVlmBackend, quantized: bool
) -> None:
    model = backend._model
    if quantized:
        _quantize_head(model)
    rows = find_rows(model.language_model)
    assert rows is not None
    assert (rows.scales is not None) == quantized
    short = ShortVocab(rows, STATIC)
    extra = short.extra_ids([100, 3, 200, 100, VOCAB + 5], [255, 10])
    assert extra == [100, 200, 255]
    hidden = _hidden(model)
    whole = rows.full(hidden)
    got = short.logits(extra)(hidden)
    assert got.shape == whole.shape
    covered = [*range(STATIC), *extra]
    assert mx.allclose(got[..., covered], whole[..., covered], atol=1e-4, rtol=1e-4).item()
    outside = [token for token in range(VOCAB) if token not in covered]
    assert bool(mx.all(got[..., outside] == -mx.inf).item())


def test_the_best_token_of_the_short_logits_is_the_best_of_the_whole_ones_when_it_is_covered(
    backend: MlxVlmBackend,
) -> None:
    model = backend._model
    rows = find_rows(model.language_model)
    assert rows is not None
    short = ShortVocab(rows, STATIC)
    agreed = differed = 0
    for salt in range(40):
        hidden = _hidden(model, salt)
        best = int(mx.argmax(rows.full(hidden)[0, -1]).item())
        got = int(mx.argmax(short.logits([])(hidden)[0, -1]).item())
        if best < STATIC:
            assert got == best
            agreed += 1
        else:
            assert got < STATIC
            differed += 1
        assert short.logits([best])(hidden)[0, -1].argmax().item() in (best, got)
    assert agreed > 0
    assert differed > 0


def test_every_row_is_covered_when_the_prefix_is_the_whole_vocabulary(
    backend: MlxVlmBackend,
) -> None:
    rows = find_rows(backend._model.language_model)
    assert rows is not None
    short = ShortVocab(rows, 10 * VOCAB)
    assert short.static == VOCAB
    assert short.extra_ids([1, 300], [2]) == []
    hidden = _hidden(backend._model)
    assert mx.allclose(short.logits([])(hidden), rows.full(hidden), atol=1e-4).item()


def test_a_head_with_a_bias_or_without_a_matrix_is_not_supported() -> None:
    biased = SimpleNamespace(lm_head=nn.Linear(8, 16, bias=True))
    assert find_rows(biased) is None
    assert find_rows(SimpleNamespace()) is None
    with structlog.testing.capture_logs() as logs:
        assert ShortVocab.build(biased) is None
    assert [entry["event"] for entry in logs] == ["draft_vocab_unsupported"]


def test_the_self_check_keeps_the_whole_matrix_when_the_rows_differ(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ShortVocab.build(backend._model.language_model, STATIC) is not None
    monkeypatch.setattr(ShortVocab, "error", lambda *args: 1.0)
    with structlog.testing.capture_logs() as logs:
        assert ShortVocab.build(backend._model.language_model, STATIC) is None
    (entry,) = logs
    assert entry["event"] == "draft_vocab_self_check_failed"
    assert entry["relative_error"] == 1.0
    assert entry["tolerance"] == draft_vocab.SELF_CHECK_RTOL


# --- in the decoder -----------------------------------------------------------------------------


def _real_head(backend: MlxVlmBackend, tiny: Path) -> Any:
    _save_head(tiny / mtp_head.HEAD_FOLDER, backend._model)
    source = mtp_head.find_head(tiny, "qwen4_moe")
    assert source is not None
    head = mtp.load_head(source, backend._model)
    head.set_dtype(mx.float32)
    return head


def _decoder(backend: MlxVlmBackend, head: Any, mode: str, **kwargs: Any) -> MtpDecoder:
    decoder = MtpDecoder(
        backend._model, head, Always(3), draft_vocab=mode, short_rows=STATIC, **kwargs
    )
    backend._mtp = decoder
    return decoder


class Calls:
    """Notes which output function the head multiplies with at each guess."""

    def __init__(self, head: Any) -> None:
        self.kinds: list[str] = []
        self._head = head
        original = head.draft_block

        def noted(*args: Any, **kwargs: Any) -> mx.array:
            name = getattr(head._lm_head_fn, "__name__", "")
            self.kinds.append(DRAFT_VOCAB_SHORT if name == "short" else DRAFT_VOCAB_FULL)
            return original(*args, **kwargs)  # type: ignore[no-any-return]

        head.draft_block = noted

    def stop(self) -> None:
        del self._head.draft_block


@pytest.mark.parametrize("prompt_length", [12, 40, 70])
def test_a_short_vocabulary_changes_the_guesses_and_not_the_answer(
    backend: MlxVlmBackend, tiny: Path, prompt_length: int
) -> None:
    prompt = _prompt(prompt_length, 9)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = _real_head(backend, tiny)
    full = _decoder(backend, head, DRAFT_VOCAB_FULL, stop_tokens=[0])
    full_calls = Calls(head)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    full_calls.stop()
    short = _decoder(backend, head, DRAFT_VOCAB_SHORT, stop_tokens=[0])
    short_calls = Calls(head)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert set(full_calls.kinds) == {DRAFT_VOCAB_FULL}
    assert set(short_calls.kinds) == {DRAFT_VOCAB_SHORT}
    assert full.stats.drafted > 0
    assert short.stats.drafted > 0


def test_a_sampled_answer_is_guessed_over_the_whole_vocabulary(
    backend: MlxVlmBackend, tiny: Path
) -> None:
    from silica_engine.protocol import Sampling  # noqa: PLC0415
    from silica_engine.sampling import SamplerFactory, SamplingDefaults  # noqa: PLC0415

    head = _real_head(backend, tiny)
    decoder = _decoder(backend, head, DRAFT_VOCAB_SHORT)
    calls = Calls(head)
    sampler = SamplerFactory(SamplingDefaults(), VOCAB).sampler(Sampling(temperature=1.0, top_k=5))
    runner = backend.runner(sampler, greedy=False, capacity=1)
    embedded = backend.embed_ids(_prompt(30, 2))
    runner.insert(embedded.ids, max_tokens=12, kwargs=embedded.kwargs, processors=[])
    while runner.has_work:
        runner.decode_step()
        runner.prefill_step()
    runner.close()
    assert decoder.stats.drafted > 0
    assert set(calls.kinds) == {DRAFT_VOCAB_FULL}


def test_the_context_the_short_vocabulary_covers_is_what_was_read_and_written(
    backend: MlxVlmBackend, tiny: Path
) -> None:
    decoder = _decoder(backend, _real_head(backend, tiny), DRAFT_VOCAB_SHORT)
    ids = list(range(RECENT_CONTEXT_TOKENS + 50))
    decoder.prompt_started(7, ids)
    assert list(decoder._recent[7]) == ids[-RECENT_CONTEXT_TOKENS:]
    decoder.token_sent(7, 3)
    assert decoder._recent[7][-1] == 3
    assert len(decoder._recent[7]) == RECENT_CONTEXT_TOKENS
    decoder.forget(7)
    assert 7 not in decoder._recent
    for uid in range(MAX_TRACKED_ANSWERS + 3):
        decoder.prompt_started(uid, [1])
    assert len(decoder._recent) == MAX_TRACKED_ANSWERS
    assert 0 not in decoder._recent


def test_nothing_is_tracked_when_the_vocabulary_is_whole(
    backend: MlxVlmBackend, tiny: Path
) -> None:
    decoder = _decoder(backend, _real_head(backend, tiny), DRAFT_VOCAB_FULL)
    decoder.prompt_started(1, [1, 2, 3])
    decoder.token_sent(1, 4)
    assert not decoder._recent

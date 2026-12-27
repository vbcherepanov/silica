"""The n-gram rows of a decode step computed on the host give the model's own rows."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from structlog.testing import capture_logs
from test_mtp import Always, Oracle, _with_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt, _tables, _wait_for_cache
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities import ngram_host, ngram_table
from silica_engine.modalities.mtp import MtpDecoder, MtpPolicy
from silica_engine.modalities.vision_backend import MlxVlmBackend

pytest.importorskip("mlx_vlm")

PLE_LAYER = 1
BIG_TOKEN = 2**31 - 1


def _ple(backend: MlxVlmBackend) -> Any:
    return backend._model.language_model.model.layers[PLE_LAYER].ple.ple_embedding


def _host(backend: MlxVlmBackend, **kwargs: Any) -> ngram_host.HostIds:
    host = ngram_host.install(backend._model.language_model, **kwargs)
    assert host is not None
    return host


def _histories() -> list[list[int]]:
    rng = np.random.default_rng(11)
    return [
        [0],  # shorter than the context: the layer's own end-of-sequence fill shows
        [0, 0, 0, 0, 0],
        [int(t) for t in rng.integers(0, 6, 40)],  # end-of-sequence in every window
        [int(t) for t in rng.integers(0, 256, 40)],
        [BIG_TOKEN, 1, BIG_TOKEN, 0, BIG_TOKEN - 1, 7, 7, 7, BIG_TOKEN, 0, 1],  # products wrap
    ]


@pytest.mark.parametrize("history", _histories())
def test_host_ids_equal_the_models_on_random_histories(
    backend: MlxVlmBackend, history: list[int]
) -> None:
    host = _host(backend, check_all=True)
    embedding = _ple(backend)
    cache = backend._model.language_model.make_cache()[PLE_LAYER]
    rng = np.random.default_rng(len(history))
    first = int(rng.integers(1, len(history) + 1))
    host.begin(7, [])
    host.arm(7, 0)
    calls = 0
    at = 0
    for length in [first, *rng.integers(1, 5, len(history)).tolist()]:
        piece = history[at : at + int(length)]
        if not piece:
            break
        host.arm(7, at)
        embedding(mx.array([piece]), cache)
        host.commit(7, piece)
        at += len(piece)
        calls += 1
    assert host.checked == calls > 0
    assert not host.disabled


def test_the_host_serves_the_rows_when_it_is_not_checking(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ngram_host, "CHECKED_CALLS", 0)
    host = _host(backend)
    embedding = _ple(backend)
    stock = backend._model.language_model.make_cache()[PLE_LAYER]
    served = backend._model.language_model.make_cache()[PLE_LAYER]
    tokens = [3, 0, 9, 9, BIG_TOKEN, 4, 0, 0, 5, 1, 2]
    host.begin(1, [])
    expected = []
    for piece in (tokens[:4], tokens[4:5], tokens[5:9], tokens[9:]):
        ngram_host.remove(backend._model.language_model)
        expected.append(embedding(mx.array([piece]), stock))
        setattr(embedding, ngram_host.HOST_ATTRIBUTE, host)
        host.arm(1, host._answers[1].sent)
        got = embedding(mx.array([piece]), served)
        host.commit(1, piece)
        assert mx.array_equal(got, expected[-1]).item()
    assert host.served == 4
    assert host.checked == 0
    assert mx.array_equal(served[3], stock[3]).item()


def test_a_step_the_host_cannot_vouch_for_is_left_to_the_model(backend: MlxVlmBackend) -> None:
    host = _host(backend)
    host.begin(1, [5, 6])
    host.arm(1, 1)  # the batch has sent one token, the host two fewer
    assert host.rows(PLE_LAYER, mx.array([[3]])) is None
    host.arm(1, 0)
    assert host.rows(PLE_LAYER, mx.array([[3]])) is not None
    assert host.rows(PLE_LAYER, mx.array([[3], [4]])) is None  # two rows
    host.disarm()
    assert host.rows(PLE_LAYER, mx.array([[3]])) is None
    host.arm(2, 0)  # an answer it never saw
    assert host.rows(PLE_LAYER, mx.array([[3]])) is None


def test_the_answer_a_head_guessed_is_the_same_with_host_ids(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = _prompt(70, 1)
    expected = _generate(backend, [prompt], 1)[0][0]
    monkeypatch.setattr(ngram_host, "CHECKED_CALLS", 0)
    for count, misses in ((1, set()), (3, {3, 4, 11}), (4, set(range(ANSWER_TOKENS)))):
        host = _host(backend)
        head = Oracle(expected, misses)
        head.sent = 2
        decoder = _with_head(backend, head, Always(count))
        decoder._host = host
        assert _generate(backend, [prompt], 1)[0][0] == expected
        assert decoder.stats.passes > 0
        assert host.served > 0
        assert not host.disabled
        if misses:
            assert decoder.stats.accepted < decoder.stats.drafted


class Alternating(MtpPolicy):
    """Plain steps and passes of different widths, in turn."""

    def __init__(self) -> None:
        super().__init__()
        self._turn = 0

    def guesses(self) -> int:
        self._turn += 1
        return (0, 3, 2, 0, 1, 4)[self._turn % 6]


class Follower(Oracle):
    """An oracle that finds its place in the answer again after plain steps."""

    def accept_verified_tokens(
        self,
        hidden: mx.array,
        proposals: Any,
        accepted: int,
        following: list[int],
        *_: Any,
        **__: Any,
    ) -> None:
        self.at = next(
            (i + 1 for i in range(self.at, len(self.answer)) if self.answer[i] == following[0]),
            self.at,
        )


def test_plain_steps_and_passes_share_one_history(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = _prompt(33, 4)
    expected = _generate(backend, [prompt], 1)[0][0]
    host = _host(backend, check_all=True)
    head = Follower(expected, {2, 6, 7})
    decoder = _with_head(backend, head, Alternating())
    decoder._host = host
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert host.checked >= 5
    assert decoder.stats.passes > 0
    assert decoder.stats.accepted < decoder.stats.drafted
    assert not host.disabled
    assert host._answers == {}  # the answer ended and was forgotten


def test_rows_of_a_batch_are_not_host_ids(backend: MlxVlmBackend) -> None:
    prompts = [_prompt(20, 1), _prompt(25, 2)]
    expected = _generate(backend, prompts, 2)[0]
    host = _host(backend, check_all=True)
    decoder = MtpDecoder(backend._model, Oracle([], set()), Always(0))
    decoder._host = host
    backend._mtp = decoder
    assert _generate(backend, prompts, 2)[0] == expected
    assert host.served == 0
    assert not host.disabled


def test_a_difference_switches_the_host_ids_off_once_and_the_model_answers(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = _prompt(40, 3)
    expected = _generate(backend, [prompt], 1)[0][0]
    host = _host(backend)
    real = ngram_table.row_ids

    def wrong(history: Any, params: Any, length: int) -> Any:
        return real(history, params, length) + 1

    monkeypatch.setattr(ngram_host, "ngram_table", SimpleNamespace(row_ids=wrong))
    head = Oracle(expected, set())
    head.sent = 2
    decoder = _with_head(backend, head, Always(2))
    decoder._host = host
    with capture_logs() as logs:
        assert _generate(backend, [prompt], 1)[0][0] == expected
    warnings = [entry for entry in logs if entry["event"] == "ngram_host_ids_mismatch"]
    assert len(warnings) == 1
    assert warnings[0]["log_level"] == "warning"
    assert host.disabled
    assert host.served == 0
    assert host.rows(PLE_LAYER, mx.array([[1]])) is None


def test_the_first_calls_are_checked_and_the_environment_checks_them_all(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = backend._model.language_model
    assert not _host(backend).check_all
    monkeypatch.setenv(ngram_host.ENV_CHECK, "1")
    host = ngram_host.install(model)
    assert host is not None
    assert host.check_all
    host.checked = ngram_host.CHECKED_CALLS + 5
    assert host.verifying
    monkeypatch.setenv(ngram_host.ENV_CHECK, "off")
    other = ngram_host.install(model)
    assert other is not None
    other.checked = ngram_host.CHECKED_CALLS
    assert not other.verifying


def test_models_without_a_mapped_table_get_no_host_ids() -> None:
    import tiny_qwen4  # noqa: PLC0415

    assert ngram_host.install(tiny_qwen4.build(quantized=False).language_model) is None


def test_the_layers_return_to_the_models_ids_when_the_host_is_removed(
    backend: MlxVlmBackend,
) -> None:
    _host(backend)
    ngram_host.remove(backend._model.language_model)
    assert getattr(_ple(backend), ngram_host.HOST_ATTRIBUTE) is None


def test_rows_found_in_the_read_ahead_cache_are_not_read_through_the_pool(
    tmp_path: Any,
) -> None:
    rows, info = _tables(tmp_path)
    table = ngram_table.MappedTable(info)
    ids = np.random.default_rng(5).integers(0, sum((40, 40, 37)), (1, 5, 4))
    table.prefetch(ids)
    _wait_for_cache(table, len(np.unique(ids)))

    class Refusing:
        def submit(self, *_: Any, **__: Any) -> None:
            raise AssertionError("a cached row went through the pool")

    table._readers = Refusing()  # type: ignore[assignment]
    got = table.lookup(ids, ahead=True)
    assert mx.array_equal(got, rows[mx.array(ids)]).item()


def test_the_next_token_is_read_ahead_as_soon_as_it_is_known(backend: MlxVlmBackend) -> None:
    host = _host(backend)
    table = host.tables[0]
    asked: list[Any] = []
    prefetch = table.prefetch
    table.prefetch = lambda ids: (asked.append(np.array(ids)), prefetch(ids))[1]  # type: ignore[method-assign]
    host.begin(1, [4, 5, 6])
    host.expect(1, 9)
    assert len(asked) == len(host.layers)
    params = next(iter(host.layers.values()))
    window = np.array([5, 6, 9][-(params.context_len + 1) :], dtype=np.int64)
    window = np.concatenate(
        [np.full(params.context_len + 1 - len(window), params.eos_token_id), window]
    )
    assert np.array_equal(asked[0], ngram_table.row_ids(window, params, 1))
    host.arm(1, 0)
    ids, ahead = host.rows(PLE_LAYER, mx.array([[9]])) or (None, False)
    assert ahead
    assert ids is not None
    assert np.array_equal(ids[0], asked[0])
    host.commit(1, [9])
    host.arm(1, 1)
    assert host.rows(PLE_LAYER, mx.array([[2]]))[1] is False  # type: ignore[index]

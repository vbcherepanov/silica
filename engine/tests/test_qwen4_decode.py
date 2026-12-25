"""One wide verify pass at long context instead of pairs: the same blocks, the same answers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import structlog
import tiny_qwen4
from test_mtp import Always, Oracle, _with_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.fastpath.check import relative_error
from silica_engine.modalities import qwen4_decode as decode
from silica_engine.modalities.vision_backend import MlxVlmBackend

# The tiny model keeps 4 blocks of 4 tokens: attention selects from the 20th token on.
SPARSE_START = 20
# How far the wide pass may be from the pairs: float32 runs the masked dense attention (the kernel
# takes half precision only) and rounds the same; the kernel agrees to the rounding of the format.
EXACT: dict[Any, float] = {mx.float32: 1e-5, mx.float16: 2e-3, mx.bfloat16: 2e-2}


@pytest.fixture(autouse=True)
def wide_off() -> Iterator[None]:
    decode.set_wide_verify(False)
    yield
    decode.set_wide_verify(False)


def _in_dtype(model: Any, dtype: mx.Dtype) -> None:
    """The tiny model computes in float32 while its n-gram table says so."""
    model.set_dtype(dtype)
    model.language_model.model.layers[1].ple.ple_embedding.ngram_embedding.dtype = dtype


class KernelCalls:
    """Counts the attention calls that reach the kernel, whichever module's name they use."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mlx_vlm.models.qwen4_exp import language, qsa_kernel  # noqa: PLC0415

        self.calls: list[int] = []
        original = qsa_kernel.dispatch_qsa_attention

        def counted(queries: mx.array, *args: Any, **kwargs: Any) -> mx.array:
            self.calls.append(int(queries.shape[2]))
            return original(queries, *args, **kwargs)  # type: ignore[no-any-return]

        monkeypatch.setattr(language, "dispatch_qsa_attention", counted)
        monkeypatch.setattr(qsa_kernel, "dispatch_qsa_attention", counted)

    @property
    def lengths(self) -> list[int]:
        """The positions of each call after the prefill (the tiny model has one attention layer,
        and the prefill is its first call)."""
        return self.calls[1:]


def test_the_tiny_model_selects_from_the_twentieth_token(backend: MlxVlmBackend) -> None:
    assert decode.sparse_start_tokens(backend._model) == SPARSE_START


@pytest.mark.parametrize("width", [3, 5])
def test_a_pass_in_the_selection_is_not_split(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    calls = KernelCalls(monkeypatch)
    decode.verify_probe(backend._model, SPARSE_START + 6, width, 1)
    assert calls.lengths == [2] * (width // 2) + [1] * (width % 2)
    calls.calls.clear()
    decode.set_wide_verify(True)
    decode.verify_probe(backend._model, SPARSE_START + 6, width, 1)
    assert calls.lengths == [width]


def test_a_pass_of_two_positions_is_left_to_mlx_vlm(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = KernelCalls(monkeypatch)
    decode.set_wide_verify(True)
    decode.verify_probe(backend._model, SPARSE_START + 6, 2, 1)
    assert calls.lengths == [2]


def test_a_pass_that_crosses_into_the_selection_is_left_to_mlx_vlm(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its first positions see the whole context: mlx-vlm reads those densely, one at a time."""
    calls = KernelCalls(monkeypatch)
    context, width = SPARSE_START - 3, 6
    decode.verify_probe(backend._model, context, width, 1)
    stock = list(calls.lengths)
    assert stock == [1] * (context + width - SPARSE_START + 1)
    calls.calls.clear()
    decode.set_wide_verify(True)
    decode.verify_probe(backend._model, context, width, 1)
    assert calls.lengths == stock


def test_the_first_pass_wholly_in_the_selection_is_not_split(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = KernelCalls(monkeypatch)
    decode.set_wide_verify(True)
    decode.verify_probe(backend._model, SPARSE_START - 1, 5, 1)
    assert calls.lengths == [5]


# Deep enough for a rounding to grow into another token: the 35B model has ten attention layers.
DEEP_LAYERS = 16


@pytest.fixture(scope="module")
def deep() -> Any:
    """A half-precision 4-bit model of several attention layers, as the checkpoints are."""
    pytest.importorskip("mlx_vlm")
    return tiny_qwen4.build(quantized=True, dtype=mx.bfloat16, num_hidden_layers=DEEP_LAYERS)


def test_a_deep_model_selects_where_the_tiny_one_does(deep: Any) -> None:
    assert decode.sparse_start_tokens(deep) == SPARSE_START


@pytest.mark.parametrize("width", [3, 5, 6, 8])
def test_a_crossing_pass_of_a_deep_half_precision_model_is_the_stock_one(
    deep: Any, width: int
) -> None:
    """The kernel rounds a position that sees the whole context another way than the dense
    attention the decoder reads it with; ten attention layers make other tokens of that."""
    lm = deep.language_model
    for context in range(SPARSE_START - width, SPARSE_START - 1):
        decode.set_wide_verify(False)
        stock = decode.verify_probe(deep, context, width, context)
        decode.set_wide_verify(True)
        wide = decode.verify_probe(deep, context, width, context)
        assert mx.array_equal(stock, wide).item(), (context, width)
        assert mx.array_equal(
            mx.argmax(lm.speculative_logits_from_hidden(stock), axis=-1),
            mx.argmax(lm.speculative_logits_from_hidden(wide), axis=-1),
        ).item()


@pytest.mark.parametrize("width", [3, 5, 6, 8])
def test_a_pass_in_the_selection_of_a_deep_half_precision_model_keeps_its_tokens(
    deep: Any, width: int
) -> None:
    lm = deep.language_model
    for context in range(SPARSE_START - 1, SPARSE_START + 12):
        decode.set_wide_verify(False)
        stock = decode.verify_probe(deep, context, width, context)
        decode.set_wide_verify(True)
        wide = decode.verify_probe(deep, context, width, context)
        assert relative_error([stock], [wide]) < EXACT[mx.float16], (context, width)
        assert mx.array_equal(
            mx.argmax(lm.speculative_logits_from_hidden(stock), axis=-1),
            mx.argmax(lm.speculative_logits_from_hidden(wide), axis=-1),
        ).item()


def test_the_self_check_passes_on_a_deep_half_precision_model(deep: Any) -> None:
    check = decode.wide_verify_check(deep)
    assert (check.token_flips, check.passed) == (0, True)
    assert check.relative_error <= EXACT[mx.float16]
    with structlog.testing.capture_logs() as logs:
        assert decode.enable_wide_verify(deep)
    assert decode.wide_verify_enabled()
    (line,) = [entry for entry in logs if entry["event"] == "wide_verify_self_check"]
    assert (line["token_flips"], line["tolerance"]) == (0, decode.SELF_CHECK_RTOL)
    assert line["relative_error"] == check.relative_error


def test_a_pass_before_the_selection_is_left_to_mlx_vlm(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = KernelCalls(monkeypatch)
    decode.set_wide_verify(True)
    decode.verify_probe(backend._model, 6, 4, 1)
    assert calls.lengths == []


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_every_pass_across_the_threshold_gives_the_stock_hidden_states(
    backend: MlxVlmBackend, dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlx_vlm.models.qwen4_exp import qsa_kernel  # noqa: PLC0415

    _in_dtype(backend._model, dtype)
    plans: set[str] = set()
    plan = qsa_kernel.select_qsa_execution_plan

    def noted(*args: Any, **kwargs: Any) -> Any:
        chosen = plan(*args, **kwargs)
        plans.add(chosen.value)
        return chosen

    monkeypatch.setattr(qsa_kernel, "select_qsa_execution_plan", noted)
    worst = 0.0
    for context in range(SPARSE_START - 7, SPARSE_START + 9):
        for width in (3, 4, 5, 8):
            decode.set_wide_verify(False)
            stock = decode.verify_probe(backend._model, context, width, context + width)
            decode.set_wide_verify(True)
            wide = decode.verify_probe(backend._model, context, width, context + width)
            worst = max(worst, relative_error([stock], [wide]))
    assert worst < EXACT[dtype]
    kernel = "indexed_sparse_prefill"
    assert (kernel in plans) == (dtype != mx.float32)


def test_the_logits_of_a_pass_across_the_threshold_match(backend: MlxVlmBackend) -> None:
    lm = backend._model.language_model
    context, width = SPARSE_START - 2, 5

    def logits(wide: bool) -> mx.array:
        decode.set_wide_verify(wide)
        hidden = decode.verify_probe(backend._model, context, width, 9)
        return lm.speculative_logits_from_hidden(hidden)  # type: ignore[no-any-return]

    stock, wide = logits(False), logits(True)
    assert relative_error([stock], [wide]) < EXACT[mx.float32]
    assert mx.array_equal(mx.argmax(stock, axis=-1), mx.argmax(wide, axis=-1)).item()


@pytest.mark.parametrize("misses", [set(), {3, 4, 11}])
@pytest.mark.parametrize("prompt_length", [9, 15, 18, 24])
def test_a_long_answer_is_the_same_with_the_wide_pass(
    backend: MlxVlmBackend, prompt_length: int, misses: set[int]
) -> None:
    prompt = _prompt(prompt_length, 1)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = Oracle(expected, misses)
    head.sent = 2
    decoder = _with_head(backend, head, Always(4))
    decode.set_wide_verify(True)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert decoder.stats.passes > 0
    assert prompt_length + ANSWER_TOKENS > SPARSE_START


def test_passes_at_long_context_are_counted(backend: MlxVlmBackend) -> None:
    prompt = _prompt(12, 3)
    expected = _generate(backend, [prompt], 1)[0][0]
    head = Oracle(expected, set())
    head.sent = 2
    decoder = _with_head(backend, head, Always(2))
    decoder._long_context = decode.sparse_start_tokens(backend._model)
    flags: list[bool] = []
    original = decoder.run

    def noted(batch: Any) -> Any:
        result = original(batch)
        assert decoder.last is not None
        flags.append(decoder.last.long_context)
        return result

    decoder.run = noted  # type: ignore[method-assign]
    _generate(backend, [prompt], 1)
    assert False in flags
    assert flags[-1] is True
    assert flags == sorted(flags)


def test_the_switch_follows_the_probe(backend: MlxVlmBackend) -> None:
    model = backend._model
    assert not decode.wide_verify_enabled()
    assert decode.enable_wide_verify(model) is True
    assert decode.wide_verify_enabled()
    assert decode.enable_wide_verify(model, False) is False
    assert not decode.wide_verify_enabled()


def test_a_probe_that_fails_keeps_mlx_vlm_in_charge(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    gross = decode.WideVerifyCheck(relative_error=1.0, token_flips=0)
    monkeypatch.setattr(decode, "wide_verify_check", lambda model: gross)
    with structlog.testing.capture_logs() as logs:
        assert decode.enable_wide_verify(backend._model) is False
    assert not decode.wide_verify_enabled()
    failed = [entry for entry in logs if entry["event"] == "wide_verify_self_check_failed"]
    assert len(failed) == 1
    assert (failed[0]["relative_error"], failed[0]["token_flips"]) == (1.0, 0)
    assert failed[0]["tolerance"] == decode.SELF_CHECK_RTOL


def test_another_token_fails_the_probe_however_close_the_hidden_states_are(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert decode.WideVerifyCheck(relative_error=0.0, token_flips=0).passed
    assert decode.WideVerifyCheck(relative_error=decode.SELF_CHECK_RTOL, token_flips=0).passed
    flipped = decode.WideVerifyCheck(relative_error=0.0, token_flips=1)
    assert not flipped.passed
    monkeypatch.setattr(decode, "wide_verify_check", lambda model: flipped)
    with structlog.testing.capture_logs() as logs:
        assert decode.enable_wide_verify(backend._model) is False
    assert not decode.wide_verify_enabled()
    (failed,) = [entry for entry in logs if entry["event"] == "wide_verify_self_check_failed"]
    assert (failed["relative_error"], failed["token_flips"]) == (0.0, 1)


def test_the_probe_restores_what_it_lowers(backend: MlxVlmBackend) -> None:
    indexers = decode._indexers(backend._model)
    before = [indexer.block_topk for indexer in indexers]
    decode.wide_verify_check(backend._model)
    assert [indexer.block_topk for indexer in indexers] == before
    assert not decode.wide_verify_enabled()


def test_a_model_without_selection_attention_has_no_threshold() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    assert decode.sparse_start_tokens(SimpleNamespace()) is None
    assert decode.enable_wide_verify(SimpleNamespace()) is False
    assert not decode.wide_verify_enabled()


def test_missing_internals_leave_the_pass_off(
    backend: MlxVlmBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(decode, "REQUIRED", (*decode.REQUIRED, f"{decode.KERNEL_MODULE}:gone"))
    with structlog.testing.capture_logs() as logs:
        assert decode.enable_wide_verify(backend._model) is False
    (entry,) = [item for item in logs if item["event"] == "wide_verify_unavailable"]
    assert entry["missing"] == [f"{decode.KERNEL_MODULE}:gone"]


# --- index keys in a buffer ---------------------------------------------------------------------


@pytest.fixture
def buffer_off() -> Iterator[None]:
    decode.set_index_buffer(False)
    yield
    decode.set_index_buffer(False)


def _batch_cache() -> Any:
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache  # noqa: PLC0415

    return BatchQSAKVCache


def _stock_update() -> Any:
    decode.install_index_buffer_hook()
    return getattr(_batch_cache(), decode.INDEX_STOCK)


def _random_ops(seed: int, steps: int) -> list[int]:
    """Appends (positive) and roll-backs (negative) that never take back more than is held."""
    rng = np.random.default_rng(seed)
    held, ops = 0, []
    for _ in range(steps):
        if held > 4 and rng.random() < 0.3:
            back = int(rng.integers(1, min(held, 4) + 1))
            ops.append(-back)
            held -= back
        else:
            length = int(rng.choice([1, 1, 1, 2, 3, 5, 40, 300]))
            ops.append(length)
            held += length
    return ops


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("mrope", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_buffer_hands_out_what_mlx_vlm_does(
    buffer_off: None, rows: int, mrope: bool, seed: int
) -> None:
    cache_class = _batch_cache()
    stock_update = _stock_update()
    stock, buffered = cache_class([0] * rows), cache_class([0] * rows)
    decode.set_index_buffer(True)
    position = 0
    for step, op in enumerate(_random_ops(seed, 60)):
        if op < 0:
            for cache in (stock, buffered):
                cache.index_offset += op
            position += op
            continue
        keys = mx.random.normal((rows, op, 8), key=mx.random.key(seed * 1000 + step))
        ids = mx.broadcast_to(mx.arange(position, position + op, dtype=mx.int32), (rows, op))
        if mrope:
            ids = mx.broadcast_to(ids[None], (3, rows, op))
        position += op
        wanted = stock_update(stock, keys, ids)
        got = buffered.update_indexer(keys, ids)
        assert all(mx.array_equal(a, b).item() for a, b in zip(wanted, got, strict=True))
        assert got[0].shape[1] == buffered.index_offset == stock.index_offset
    for a, b in zip(stock.state[1:3], buffered.state[1:3], strict=True):
        assert mx.array_equal(a, b).item()


def test_text_positions_meeting_mrope_positions_are_promoted_as_mlx_vlm_does(
    buffer_off: None,
) -> None:
    cache_class = _batch_cache()
    stock_update = _stock_update()
    stock, buffered = cache_class([0]), cache_class([0])
    decode.set_index_buffer(True)
    keys = mx.random.normal((1, 3, 8))
    text = mx.arange(3, dtype=mx.int32)[None]
    mrope = mx.broadcast_to(mx.arange(3, 5, dtype=mx.int32), (3, 1, 2))
    for ids in (text, mrope, mrope + 2):
        step = keys[:, : ids.shape[-1]]
        wanted = stock_update(stock, step, ids)
        got = buffered.update_indexer(step, ids)
        assert all(mx.array_equal(a, b).item() for a, b in zip(wanted, got, strict=True))
    with pytest.raises(ValueError, match="2-D text positions or 3-D"):
        buffered.update_indexer(keys, mx.zeros((1, 1, 1, 3), dtype=mx.int32))


def test_the_buffer_grows_by_a_quarter_and_writes_in_place(buffer_off: None) -> None:
    cache = _batch_cache()([0])
    decode.set_index_buffer(True)
    ids = mx.arange(10, dtype=mx.int32)[None]
    cache.update_indexer(mx.ones((1, 10, 8)), ids)
    first = cache.index_keys.shape[1]
    assert first == 10 + decode.INDEX_MIN_STEP
    for _ in range(decode.INDEX_MIN_STEP):
        cache.update_indexer(mx.ones((1, 1, 8)), mx.zeros((1, 1), dtype=mx.int32))
    assert cache.index_keys.shape[1] == first
    cache.update_indexer(mx.ones((1, 1, 8)), mx.zeros((1, 1), dtype=mx.int32))
    assert cache.index_keys.shape[1] == first + max(decode.INDEX_MIN_STEP, first // 4)
    assert cache.index_offset == 10 + decode.INDEX_MIN_STEP + 1


def test_a_buffer_longer_than_its_content_survives_filter_extend_and_finalize(
    buffer_off: None,
) -> None:
    cache_class = _batch_cache()
    decode.set_index_buffer(True)
    caches = []
    for rows in (2, 1):
        cache = cache_class([0] * rows)
        keys = mx.random.normal((rows, 7, 8), key=mx.random.key(rows))
        cache.update_indexer(keys, mx.broadcast_to(mx.arange(7, dtype=mx.int32), (rows, 7)))
        caches.append(cache)
    first, other = caches
    held = first.index_keys[:, :7]
    first.extend(other)
    assert first.index_keys.shape[1] == first.index_offset == 7
    assert mx.array_equal(first.index_keys[:2], held).item()
    first.filter(mx.array([0, 2]))
    assert first.index_keys.shape[0] == 2
    exact = cache_class([0])
    exact.update_indexer(mx.ones((1, 5, 8)), mx.arange(5, dtype=mx.int32)[None])
    exact.finalize()
    assert exact.index_keys.shape[1] == exact.index_offset == 5


def test_a_self_check_that_fails_leaves_the_stock_update(
    buffer_off: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(decode, "index_buffer_matches", lambda: False)
    with structlog.testing.capture_logs() as logs:
        assert decode.enable_index_buffer() is False
    assert not decode.index_buffer_enabled()
    assert [entry["event"] for entry in logs] == ["index_buffer_self_check_failed"]


def test_the_probe_of_the_buffer_passes_and_the_switch_follows_it(buffer_off: None) -> None:
    assert decode.index_buffer_matches()
    assert decode.enable_index_buffer() is True
    assert decode.index_buffer_enabled()
    assert decode.enable_index_buffer(False) is False
    assert not decode.index_buffer_enabled()


def _index_views(backend: MlxVlmBackend, prompts: list[list[int]], misses: set[int]) -> list[Any]:
    """Every pair of index keys and positions the model's attention is handed while the prompts
    are answered with guesses, as numpy arrays."""
    cache_class = _batch_cache()
    handed: list[Any] = []
    current = cache_class.update_indexer

    def recording(self: Any, keys: mx.array, position_ids: mx.array) -> Any:
        result = current(self, keys, position_ids)
        handed.append([np.asarray(part) for part in result])
        return result

    cache_class.update_indexer = recording
    try:
        expected = _generate(backend, prompts, len(prompts))[0]
        head = Oracle(expected[0], misses)
        head.sent = 2
        _with_head(backend, head, Always(3))
        assert _generate(backend, prompts, len(prompts))[0] == expected
    finally:
        cache_class.update_indexer = current
    return handed


@pytest.mark.parametrize("prompts", [1, 2])
def test_answers_and_index_keys_are_the_same_with_the_buffer(
    backend: MlxVlmBackend, buffer_off: None, prompts: int
) -> None:
    ids = [_prompt(length, length) for length in (14, 31)[:prompts]]
    stock = _index_views(backend, ids, {3, 4, 11})
    decode.set_index_buffer(True)
    buffered = _index_views(backend, ids, {3, 4, 11})
    assert len(stock) == len(buffered)
    assert all(
        a.shape == b.shape and np.array_equal(a, b)
        for pair_a, pair_b in zip(stock, buffered, strict=True)
        for a, b in zip(pair_a, pair_b, strict=True)
    )

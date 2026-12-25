"""Reading a prompt with Qwen4: plain projections, n-gram read-ahead, chunk sizes."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import tiny_qwen4
from structlog.testing import capture_logs
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine import fastpath
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.modalities import auto_sizing, ngram_table, qwen4_prefill, vision_backend
from silica_engine.modalities.qwen4_prefill import PrefillSettings
from silica_engine.modalities.vision_backend import MlxVlmBackend
from silica_engine.sizing import Sizing

pytest.importorskip("mlx_vlm")

PLE_LAYER = 1
PLAIN_ONLY = PrefillSettings(plain=True, readahead=False)
NEITHER = PrefillSettings(plain=False, readahead=False)
ACTIVATION_BYTES = 1000


@pytest.fixture(autouse=True)
def _restore_mlx_vlm() -> Iterator[None]:
    yield
    qwen4_prefill.restore_row_invariant()


def _tokens(length: int, seed: int, rows: int = 1) -> mx.array:
    return mx.array([_prompt(length, seed + row) for row in range(rows)])


class RowSpy:
    """Stands in for a layer's n-gram embedding and keeps the row ids it was asked for."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.seen: list[np.ndarray[Any, Any]] = []

    def __call__(self, ids: mx.array) -> mx.array:
        self.seen.append(np.array(ids))
        return self.inner(ids)


def _ple(model: Any) -> Any:
    return model.language_model.model.layers[PLE_LAYER].ple.ple_embedding


# --- the row ids in NumPy equal the model's ---------------------------------------------------


def _random_prompt(length: int, seed: int) -> list[int]:
    """Tokens from a small alphabet that includes the end-of-sequence id, so n-grams reset."""
    return [int(t) for t in np.random.default_rng(seed).integers(0, 6, length)]


@pytest.mark.parametrize("chunks", [[41], [1, 40], [7, 7, 7, 20], [16, 16, 9], [5, 1, 1, 1, 33]])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_row_ids_in_numpy_equal_the_models(chunks: list[int], seed: int) -> None:
    model = tiny_qwen4.build(quantized=False)
    embedding = _ple(model)
    spy = RowSpy(embedding.ngram_embedding)
    embedding.ngram_embedding = spy
    params = ngram_table.hash_params(embedding)
    prompt = _random_prompt(sum(chunks), seed)
    cache = model.language_model.make_cache()
    start = 0
    history = ngram_table.initial_context(params, None)
    for length in chunks:
        piece = prompt[start : start + length]
        model.language_model(mx.array([piece]), cache=cache)
        window = np.concatenate([history[-params.context_len :], piece])
        expected = ngram_table.row_ids(window, params, length)
        assert np.array_equal(spy.seen[-1][0], expected)
        history = np.concatenate([history, piece])
        start += length
    assert len(spy.seen) == len(chunks)


def test_row_ids_continue_a_cached_prefix() -> None:
    model = tiny_qwen4.build(quantized=False)
    embedding = _ple(model)
    spy = RowSpy(embedding.ngram_embedding)
    embedding.ngram_embedding = spy
    params = ngram_table.hash_params(embedding)
    prompt = _random_prompt(60, 9)
    cache = model.language_model.make_cache()
    model.language_model(mx.array([prompt[:37]]), cache=cache)
    carried = np.asarray(cache[PLE_LAYER][qwen4_prefill.PLE_CACHE_SLOT])
    context = ngram_table.initial_context(params, carried)
    assert context.tolist() == prompt[37 - params.context_len : 37]
    model.language_model(mx.array([prompt[37:]]), cache=cache)
    window = np.concatenate([context, prompt[37:]])
    assert np.array_equal(spy.seen[-1][0], ngram_table.row_ids(window, params, 23))


def test_row_ids_refuse_a_history_of_the_wrong_length() -> None:
    params = ngram_table.hash_params(_ple(tiny_qwen4.build(quantized=False)))
    with pytest.raises(ValueError, match="history"):
        ngram_table.row_ids(np.zeros(3, dtype=np.int64), params, 5)


# --- plain projections ------------------------------------------------------------------------


class ProjectionSpy:
    """Counts the row-by-row multiplications mlx-vlm makes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mlx_vlm.models.qwen4_exp import language  # noqa: PLC0415

        self.calls = 0
        real = language.singleton_quantized_linear

        def counted(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(language, "singleton_quantized_linear", counted)


def _prefill(model: Any, length: int, rows: int = 1) -> mx.array:
    logits = model.language_model(_tokens(length, 3, rows), cache=model.language_model.make_cache())
    mx.eval(logits.logits)
    return logits.logits  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("length", "rows", "plain"),
    [
        (40, 1, True),
        (qwen4_prefill.PLAIN_PREFILL_MIN_TOKENS, 1, False),
        (qwen4_prefill.PLAIN_PREFILL_MIN_TOKENS + 1, 1, True),
        (10, 1, False),
        (40, 2, False),
    ],
)
def test_long_chunks_of_one_row_are_multiplied_as_a_whole(
    monkeypatch: pytest.MonkeyPatch, length: int, rows: int, plain: bool
) -> None:
    model = tiny_qwen4.build(quantized=True)
    spy = ProjectionSpy(monkeypatch)
    qwen4_prefill.install_prefill(model, PLAIN_ONLY)
    spy.calls = 0  # the load-time comparison multiplies row by row
    _prefill(model, length, rows)
    assert (spy.calls == 0) == plain


def test_the_option_off_keeps_the_row_by_row_multiplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_qwen4.build(quantized=True)
    spy = ProjectionSpy(monkeypatch)
    qwen4_prefill.install_prefill(model, PLAIN_ONLY)
    qwen4_prefill.install_prefill(model, NEITHER)
    assert not qwen4_prefill.plain_prefill_installed()
    spy.calls = 0
    _prefill(model, 40)
    assert spy.calls > 0


def test_plain_and_row_by_row_prompts_give_the_same_answers() -> None:
    model = tiny_qwen4.build(quantized=True)
    qwen4_prefill.install_prefill(model, NEITHER)
    expected = _prefill(model, 70)
    qwen4_prefill.install_prefill(model, PLAIN_ONLY)
    got = _prefill(model, 70)
    assert relative_error([expected], [got]) < SELF_CHECK_RTOL
    assert mx.argmax(got, axis=-1).tolist() == mx.argmax(expected, axis=-1).tolist()


def test_a_mismatch_at_load_leaves_mlx_vlms_multiplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_qwen4.build(quantized=True)
    monkeypatch.setattr(qwen4_prefill, "relative_error", lambda *_: 1.0)
    with capture_logs() as logs:
        assert not qwen4_prefill.install_plain_prefill(model)
    assert not qwen4_prefill.plain_prefill_installed()
    (entry,) = [entry for entry in logs if entry["event"] == "plain_prefill_self_check_failed"]
    assert entry["relative_error"] == 1.0
    assert entry["tolerance"] == SELF_CHECK_RTOL


def test_the_plain_prefill_composes_with_the_fast_path() -> None:
    stock = tiny_qwen4.build(quantized=True)
    fast = tiny_qwen4.build(quantized=True)
    assert fastpath.accelerate(fast).changed
    qwen4_prefill.install_prefill(fast, PLAIN_ONLY)
    expected, got = _prefill(stock, 70), _prefill(fast, 70)
    assert relative_error([expected], [got]) < SELF_CHECK_RTOL
    assert mx.argmax(got, axis=-1).tolist() == mx.argmax(expected, axis=-1).tolist()


def test_other_models_are_left_alone() -> None:
    qwen4_prefill.install_prefill(SimpleNamespace(language_model=object()), PLAIN_ONLY)
    assert not qwen4_prefill.plain_prefill_installed()


# --- read-ahead ------------------------------------------------------------------------------


class Recorder:
    """Wraps a table's `prefetch` and `lookup`, keeping what each was given and in what order."""

    def __init__(self, table: ngram_table.MappedTable) -> None:
        self.events: list[tuple[str, np.ndarray[Any, Any]]] = []
        self.mlx_lookups = 0
        # Lookups that said their rows were read ahead: the planned reader's, and no other.
        self.ahead_lookups = 0
        prefetch, lookup = table.prefetch, table.lookup
        call = type(table).__call__

        def record_prefetch(ids: Any) -> None:
            self.events.append(("prefetch", np.unique(np.asarray(ids))))
            prefetch(ids)

        def record_lookup(ids: Any, *, ahead: bool = False) -> mx.array:
            self.ahead_lookups += ahead
            self.events.append(("lookup", np.unique(np.asarray(ids))))
            return lookup(ids, ahead=ahead)

        def record_call(ids: mx.array) -> mx.array:
            self.mlx_lookups += 1
            return call(table, ids)

        table.prefetch = record_prefetch  # type: ignore[method-assign]
        table.lookup = record_lookup  # type: ignore[method-assign]
        type(table).__call__ = lambda _self, ids: record_call(ids)  # type: ignore[method-assign]
        self._restore = (table, call)

    def close(self) -> None:
        table, call = self._restore
        type(table).__call__ = call  # type: ignore[method-assign]


@pytest.fixture
def mapped(tiny: Path) -> tuple[Any, ngram_table.MappedTable]:
    from mlx_vlm import utils  # noqa: PLC0415

    info = ngram_table.find(tiny, json.loads((tiny / "config.json").read_text()))
    with ngram_table.mapped_loading(info) as table:
        model = utils.load_model(tiny)
    model.set_dtype(mx.float32)
    assert table is not None
    table.dtype = mx.float32
    return model, table


def _backend(model: Any, settings: PrefillSettings) -> MlxVlmBackend:
    from mlx_vlm.utils import StoppingCriteria  # noqa: PLC0415

    tokenizer = SimpleNamespace(stopping_criteria=StoppingCriteria([]))
    return MlxVlmBackend(model, SimpleNamespace(tokenizer=tokenizer), prefill=settings)


def _first_logits(backend: MlxVlmBackend, prompt: list[int]) -> tuple[list[int], list[mx.array]]:
    seen: list[mx.array] = []

    def sampler(logits: mx.array) -> mx.array:
        seen.append(logits)
        return mx.argmax(logits, axis=-1)

    runner = backend.runner(sampler, greedy=False, capacity=1)
    embedded = backend.embed_ids(prompt)
    uid = runner.insert(embedded.ids, max_tokens=8, kwargs=embedded.kwargs, processors=[])
    answer: list[int] = []
    running = True
    while running:
        for response in runner.decode_step():
            if response.uid == uid:
                answer.append(response.token)
                running = response.finish_reason is None
        runner.prefill_step()
    runner.close()
    mx.eval(seen)
    return answer, seen


STEP = 16
SMALL_STEPS = PrefillSettings(plain=False, readahead=True, step_tokens=STEP)
NO_READAHEAD = PrefillSettings(plain=False, readahead=False, step_tokens=STEP)


@pytest.mark.parametrize("length", [5, STEP + 1, 70, 3 * STEP + 1])
def test_read_ahead_changes_no_bit_of_the_answer(
    mapped: tuple[Any, ngram_table.MappedTable], length: int
) -> None:
    model, _ = mapped
    prompt = _prompt(length, length)
    off = _first_logits(_backend(model, NO_READAHEAD), prompt)
    on = _first_logits(_backend(model, SMALL_STEPS), prompt)
    assert on[0] == off[0]
    assert len(on[1]) == len(off[1])
    assert all(mx.array_equal(a, b).item() for a, b in zip(on[1], off[1], strict=True))


def test_each_chunk_is_read_ahead_before_it_is_looked_up(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, table = mapped
    recorder = Recorder(table)
    try:
        backend = _backend(model, SMALL_STEPS)
        _first_logits(backend, _prompt(4 * STEP + 3, 5))
    finally:
        recorder.close()
    lookups = [i for i, (kind, _) in enumerate(recorder.events) if kind == "lookup"]
    assert len(lookups) >= 4
    # Chunks of the prompt are STEP columns; the first one is looked up without a hint.
    for later in lookups[1:4]:
        wanted = recorder.events[later][1]
        warmed = np.concatenate(
            [ids for kind, ids in recorder.events[:later] if kind == "prefetch"]
        )
        assert np.isin(wanted, warmed).all()
    # Only the last prompt token and the answer's tokens are looked up through MLX.
    assert len(lookups) - recorder.mlx_lookups >= 4
    # The planned chunks search the read-ahead cache; the lookups through MLX never do.
    assert recorder.ahead_lookups == len(lookups) - recorder.mlx_lookups


def test_without_read_ahead_the_table_is_asked_through_mlx(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, table = mapped
    recorder = Recorder(table)
    try:
        _first_logits(_backend(model, NO_READAHEAD), _prompt(3 * STEP, 6))
    finally:
        recorder.close()
    assert not [kind for kind, _ in recorder.events if kind == "prefetch"]
    assert recorder.mlx_lookups >= 3
    assert recorder.ahead_lookups == 0


def test_read_ahead_leaves_rows_of_a_batch_to_mlx_vlm(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, table = mapped
    prompts = [_prompt(length, length) for length in (40, 23)]
    alone = [_generate(_backend(model, NO_READAHEAD), [p], 1)[0][0] for p in prompts]
    backend = _backend(model, SMALL_STEPS)
    recorder = Recorder(table)
    try:
        answers = _generate(backend, prompts, 2)[0]
    finally:
        recorder.close()
    assert not [kind for kind, _ in recorder.events if kind == "prefetch"]
    assert answers == alone


def test_a_prompt_that_continues_a_cached_prefix_is_read_ahead_from_its_state(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, table = mapped
    first = _prompt(5 * STEP, 1)
    turn = [*first, *_prompt(3 * STEP + 2, 2)]
    # The settings belong to the model: the plain backend is used up before the other is made.
    expected = _generate(_backend(model, NO_READAHEAD), [turn], 1)[0]
    backend = _backend(model, SMALL_STEPS)
    backend.configure_prefix_cache(64 << 20, 1024)
    cold = _generate(backend, [first], 1)
    recorder = Recorder(table)
    try:
        answers, cached = _generate(backend, [turn], 1)
    finally:
        recorder.close()
    assert cold[1] == [0]
    assert cached[0] > 0
    assert answers == expected
    assert [kind for kind, _ in recorder.events].count("prefetch") > 0


def test_read_ahead_needs_the_mapped_table() -> None:
    model = tiny_qwen4.build(quantized=False)
    assert not qwen4_prefill.install_ngram_readahead(model.language_model)


def test_the_answer_length_is_unchanged_by_the_settings(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    answer = _generate(_backend(model, PrefillSettings()), [_prompt(50, 8)], 1)[0][0]
    assert len(answer) == ANSWER_TOKENS


# --- options and memory --------------------------------------------------------------------------


def _parse(*flags: str) -> Any:
    import argparse  # noqa: PLC0415

    from silica_engine.modalities import options  # noqa: PLC0415

    parser = argparse.ArgumentParser()
    options.add_arguments(parser)
    return options.from_args(parser.parse_args(list(flags)))


def test_the_defaults_are_what_mlx_vlm_does_alone() -> None:
    parsed = _parse()
    assert parsed.vision_prefill_plain is True
    assert parsed.ngram_readahead is True
    assert parsed.ngram_resident_scales == "auto"
    assert parsed.mtp_seeded is True
    # Not set: the engine derives the step, with mlx-vlm's own sizes as the upper step.
    assert parsed.vision_prefill_tokens is None
    assert parsed.vision_checkpoint_tokens is None
    assert PrefillSettings() == PrefillSettings(
        plain=True, readahead=True, step_tokens=2048, checkpoint_tokens=2048
    )


def test_the_flags_switch_each_option() -> None:
    parsed = _parse(
        "--no-vision-prefill-plain",
        "--no-ngram-readahead",
        "--no-ngram-resident-scales",
        "--vision-prefill-tokens=4096",
        "--vision-checkpoint-tokens=0",
    )
    assert not parsed.vision_prefill_plain
    assert not parsed.ngram_readahead
    assert parsed.ngram_resident_scales == "false"
    assert (parsed.vision_prefill_tokens, parsed.vision_checkpoint_tokens) == (4096, 0)


@pytest.mark.parametrize(
    "flags",
    [
        ["--vision-prefill-tokens=0"],
        ["--vision-prefill-tokens=63"],
        ["--vision-prefill-tokens=32769"],
        ["--vision-checkpoint-tokens=-1"],
        ["--vision-checkpoint-tokens=7"],
        ["--vision-checkpoint-tokens=1048577"],
    ],
)
def test_chunk_sizes_out_of_range_are_refused(flags: list[str]) -> None:
    from silica_engine.modalities.options import OptionsError  # noqa: PLC0415

    with pytest.raises(OptionsError, match=r"vision_(prefill|checkpoint)_tokens"):
        _parse(*flags)


def test_a_load_frame_may_carry_the_options(tmp_path: Path) -> None:
    from silica_engine import config  # noqa: PLC0415

    (tmp_path / "config.json").write_text("{}")
    loaded = config.config_from_load(
        {
            "model": str(tmp_path),
            "vision_prefill_plain": False,
            "ngram_readahead": False,
            "ngram_resident_scales": False,
            "vision_prefill_tokens": 1024,
            "vision_checkpoint_tokens": 4096,
        },
        socket=tmp_path / "s.sock",
        parent_pid=None,
        log_level="info",
    )
    options = loaded.modality
    assert (options.vision_prefill_plain, options.ngram_readahead) == (False, False)
    assert options.ngram_resident_scales == "false"
    assert (options.vision_prefill_tokens, options.vision_checkpoint_tokens) == (1024, 4096)


def test_a_larger_chunk_reserves_proportionally_more_working_memory() -> None:
    from silica_engine.modalities import probe  # noqa: PLC0415

    text = {"hc_count": 4, "hidden_size": 2048}
    default = probe._hyper_connection_bytes(text)
    assert probe._hyper_connection_bytes(text, 2 * probe.HYPER_CHUNK_TOKENS) == 2 * default
    assert probe._hyper_connection_bytes(text, probe.HYPER_CHUNK_TOKENS // 2) == default // 2


# --- chunk sizes ---------------------------------------------------------------------------------


def test_the_runner_prefills_in_the_configured_chunks(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    backend = _backend(model, PrefillSettings(step_tokens=24, checkpoint_tokens=40))
    runner = backend.runner(lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=1)
    assert runner._inner.prefill_step_size == 24
    runner.close()
    assert _backend(model, PrefillSettings()).runner(
        lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=1
    )._inner.prefill_step_size == (qwen4_prefill.DEFAULT_STEP_TOKENS)


@pytest.mark.parametrize("interval", [0, 40, qwen4_prefill.DEFAULT_CHECKPOINT_TOKENS])
def test_the_prefix_cache_checkpoints_at_the_configured_spacing(
    mapped: tuple[Any, ngram_table.MappedTable], interval: int
) -> None:
    model, _ = mapped
    backend = _backend(model, PrefillSettings(checkpoint_tokens=interval))
    backend.configure_prefix_cache(64 << 20, 1024)
    assert backend._prefix.checkpoint_interval_tokens == interval


def _sized_backend(model: Any, mode: Sizing, settings: PrefillSettings) -> MlxVlmBackend:
    from mlx_vlm.utils import StoppingCriteria  # noqa: PLC0415

    tokenizer = SimpleNamespace(stopping_criteria=StoppingCriteria([]))
    return MlxVlmBackend(
        model,
        SimpleNamespace(tokenizer=tokenizer),
        prefill=settings,
        sizing=mode,
        activation_bytes_per_token=ACTIVATION_BYTES,
    )


def _step_size(backend: MlxVlmBackend) -> int:
    runner = backend.runner(lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=1)
    return int(runner._inner.prefill_step_size)  # type: ignore[attr-defined]


def test_auto_bounds_the_snapshots_by_the_budget_and_fixed_keeps_their_count(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    budget, per_token = 64 << 20, 1024
    fixed = _sized_backend(model, Sizing.FIXED, PrefillSettings())
    fixed.configure_prefix_cache(budget, per_token)
    assert fixed._prefix._exact_cache_max == auto_sizing.FIXED_PREFIX_SNAPSHOTS
    automatic = _sized_backend(model, Sizing.AUTO, PrefillSettings())
    automatic.configure_prefix_cache(budget, per_token)
    assert automatic._prefix._exact_cache_max == budget // (
        auto_sizing.SNAPSHOT_MIN_TOKENS * per_token
    )
    assert automatic._prefix.memory_max_bytes == budget
    assert automatic.prefix_resident_bytes() == 0


def test_a_small_working_memory_shortens_the_step_mlx_vlm_reads(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    working = 2 * 512 * ACTIVATION_BYTES
    backend = _sized_backend(model, Sizing.AUTO, PrefillSettings())
    assert _step_size(backend) == qwen4_prefill.DEFAULT_STEP_TOKENS
    backend.bind_working(working)
    assert backend.prefill_step_tokens == _step_size(backend) == 512
    backend.bind_working(64 * working)
    assert _step_size(backend) == qwen4_prefill.DEFAULT_STEP_TOKENS
    explicit = _sized_backend(model, Sizing.AUTO, PrefillSettings(step_explicit=True))
    explicit.bind_working(working)
    assert _step_size(explicit) == qwen4_prefill.DEFAULT_STEP_TOKENS
    fixed = _sized_backend(model, Sizing.FIXED, PrefillSettings())
    fixed.bind_working(working)
    assert _step_size(fixed) == qwen4_prefill.DEFAULT_STEP_TOKENS


def test_the_chunk_size_changes_the_steps_and_not_the_answer(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, table = mapped
    prompt = _prompt(150, 4)
    answers = []
    steps = []
    for tokens in (64, 100, qwen4_prefill.DEFAULT_STEP_TOKENS):
        recorder = Recorder(table)
        try:
            backend = _backend(model, PrefillSettings(readahead=False, step_tokens=tokens))
            answers.append(_generate(backend, [prompt], 1)[0][0])
        finally:
            recorder.close()
        steps.append(recorder.mlx_lookups)
    assert answers[0] == answers[1] == answers[2]
    # One lookup per chunk of the prompt, one for its last token, one per decoded token.
    assert steps[0] > steps[1] > steps[2]


# --- the measured cost of a prompt token --------------------------------------------------------


def _calibrated_backend(model: Any, calibrated: int, settings: PrefillSettings) -> MlxVlmBackend:
    from mlx_vlm.utils import StoppingCriteria  # noqa: PLC0415

    tokenizer = SimpleNamespace(stopping_criteria=StoppingCriteria([]))
    return MlxVlmBackend(
        model,
        SimpleNamespace(tokenizer=tokenizer),
        prefill=settings,
        sizing=Sizing.AUTO,
        activation_bytes_per_token=ACTIVATION_BYTES,
        calibrated_activation_bytes_per_token=calibrated,
    )


def test_a_measured_pass_replaces_the_estimate_and_rebounds_live_runners(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    backend = _sized_backend(model, Sizing.AUTO, PrefillSettings())
    backend.bind_working(64 * 2048 * ACTIVATION_BYTES)
    runner = backend.runner(lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=1)
    inner = runner._inner  # type: ignore[attr-defined]
    assert backend.activation_bytes_per_token == ACTIVATION_BYTES
    assert inner.prefill_step_size == qwen4_prefill.DEFAULT_STEP_TOKENS
    tokens = vision_backend.ACTIVATION_SAMPLE_MIN_TOKENS
    # The first pass of an engine sets up kernels and buffers: it is not a measurement.
    backend._note_pass(tokens, tokens * 512 * ACTIVATION_BYTES)
    assert backend.activation_bytes_per_token == ACTIVATION_BYTES
    # Neither is a pass too short to say what a token costs.
    backend._note_pass(tokens - 1, tokens * 512 * ACTIVATION_BYTES)
    assert backend.activation_bytes_per_token == ACTIVATION_BYTES
    backend._note_pass(tokens, tokens * 128 * ACTIVATION_BYTES)
    assert backend.activation_bytes_per_token == 128 * ACTIVATION_BYTES
    assert backend.prefill_step_tokens == inner.prefill_step_size == 512
    # A cheaper pass does not take back what a dearer one showed.
    backend._note_pass(tokens, tokens * ACTIVATION_BYTES)
    assert backend.activation_bytes_per_token == 128 * ACTIVATION_BYTES
    assert inner.prefill_step_size == 512


def test_what_earlier_runs_measured_bounds_the_step_from_the_start(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    backend = _calibrated_backend(model, 4 * ACTIVATION_BYTES, PrefillSettings())
    assert backend.activation_bytes_per_token == 4 * ACTIVATION_BYTES
    backend.bind_working(2 * 512 * 4 * ACTIVATION_BYTES)
    assert _step_size(backend) == 512


def test_an_explicit_step_is_measured_but_never_bounded(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    explicit = _sized_backend(model, Sizing.AUTO, PrefillSettings(step_explicit=True))
    explicit.bind_working(2 * 512 * ACTIVATION_BYTES)
    tokens = vision_backend.ACTIVATION_SAMPLE_MIN_TOKENS
    explicit._note_pass(tokens, 0)
    explicit._note_pass(tokens, tokens * 64 * ACTIVATION_BYTES)
    assert explicit.activation_bytes_per_token == 64 * ACTIVATION_BYTES
    assert _step_size(explicit) == qwen4_prefill.DEFAULT_STEP_TOKENS
    fixed = _sized_backend(model, Sizing.FIXED, PrefillSettings())
    runner = fixed.runner(lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=1)
    assert runner._on_pass is None  # type: ignore[attr-defined]


def test_reading_a_prompt_measures_its_passes_and_the_cache_it_leaves(
    mapped: tuple[Any, ngram_table.MappedTable],
) -> None:
    model, _ = mapped
    seen: list[tuple[int, int]] = []
    backend = _sized_backend(
        model, Sizing.AUTO, PrefillSettings(readahead=False, step_tokens=64, step_explicit=True)
    )
    backend._note_pass = lambda tokens, working: seen.append((tokens, working))  # type: ignore[method-assign]
    runner = backend.runner(lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=1)
    prompt = _prompt(150, 4)
    embedded = backend.embed_ids(prompt)
    uid = runner.insert(embedded.ids, max_tokens=2, kwargs=embedded.kwargs, processors=[])
    assert runner.kv_held() == vision_backend.KvHeld()
    while not runner.kv_held().uids:  # type: ignore[union-attr]
        runner.prefill_step()
    # Every full step read 64 columns of the one row; the working memory is never negative.
    assert seen
    assert {tokens for tokens, _ in seen} <= {64, (len(prompt) - 1) % 64}
    assert sum(tokens for tokens, _ in seen) <= len(prompt)
    assert all(working >= 0 for _, working in seen)
    held = runner.kv_held()
    assert held is not None
    assert held.uids == frozenset({uid})
    assert held.nbytes > 0
    runner.decode_step()
    assert runner.kv_held().nbytes >= held.nbytes  # type: ignore[union-attr]
    runner.remove(uid)
    assert runner.kv_held() == vision_backend.KvHeld()
    runner.close()

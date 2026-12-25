"""What automatic sizing still lacked: measurements from the llama.cpp engines, a cost per prompt
token for every vision model, and options that tell "not set" from a value the user chose."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from test_llamacpp import Collector, FakeClient, service
from test_modal_vision_batch import FakeBackend, _handler, _op, _start, media  # noqa: F401

from silica_engine import config
from silica_engine.app import planned_activation
from silica_engine.config import ConfigError, EngineConfig
from silica_engine.llamacpp import entry as llama_entry
from silica_engine.llamacpp import process as llama_process
from silica_engine.modalities import entry, mlx_peak, options, probe
from silica_engine.modalities import vision_backend as vb
from silica_engine.modalities.loaders import _prefill_settings
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import (
    DEFAULT_VISION_CHECKPOINT_TOKENS,
    DEFAULT_VISION_PREFILL_TOKENS,
    ModalityOptions,
    OptionsError,
)
from silica_engine.protocol import Stats
from silica_engine.sizing import Sizing

MIB = 1 << 20
GIB = 1 << 30


def _parse(*flags: str) -> ModalityOptions:
    parser = argparse.ArgumentParser()
    options.add_arguments(parser)
    return options.from_args(parser.parse_args(list(flags)))


def _load(tmp_path: Path, **values: Any) -> EngineConfig:
    (tmp_path / "config.json").write_text("{}")
    return config.config_from_load(
        {"model": str(tmp_path), **values},
        socket=tmp_path / "s.sock",
        parent_pid=None,
        log_level="info",
    )


# --- a step that is not set, and one the user chose ---------------------------------------------


def test_auto_is_the_same_as_leaving_the_step_out() -> None:
    spelled = _parse("--vision-prefill-tokens=auto", "--vision-checkpoint-tokens", "AUTO")
    assert (spelled.vision_prefill_tokens, spelled.vision_checkpoint_tokens) == (None, None)
    assert spelled == _parse()


def test_an_explicit_default_is_still_explicit(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    chosen = _parse(
        f"--vision-prefill-tokens={DEFAULT_VISION_PREFILL_TOKENS}",
        f"--vision-checkpoint-tokens={DEFAULT_VISION_CHECKPOINT_TOKENS}",
    )
    assert chosen.vision_prefill_tokens == DEFAULT_VISION_PREFILL_TOKENS
    settings = _prefill_settings(
        EngineConfig(model=tmp_path, socket=tmp_path / "s", modality=chosen)
    )
    assert settings.step_explicit
    assert settings.step_tokens == DEFAULT_VISION_PREFILL_TOKENS
    unset = _prefill_settings(EngineConfig(model=tmp_path, socket=tmp_path / "s"))
    assert not unset.step_explicit
    assert (unset.step_tokens, unset.checkpoint_tokens) == (
        DEFAULT_VISION_PREFILL_TOKENS,
        DEFAULT_VISION_CHECKPOINT_TOKENS,
    )


@pytest.mark.parametrize("flag", ["--vision-prefill-tokens=some", "--vision-checkpoint-tokens=2k"])
def test_a_step_is_auto_or_a_number(flag: str) -> None:
    with pytest.raises(SystemExit):
        _parse(flag)


def test_an_explicit_step_is_still_checked_against_its_range() -> None:
    with pytest.raises(OptionsError, match="vision_prefill_tokens must be auto or in"):
        _parse("--vision-prefill-tokens=1")
    assert _parse("--vision-checkpoint-tokens=0").vision_checkpoint_tokens == 0


@pytest.mark.parametrize(
    ("sent", "expected"),
    [(None, None), ("auto", None), (1024, 1024), (DEFAULT_VISION_PREFILL_TOKENS, 2048)],
)
def test_a_load_frame_spells_the_step_as_null_auto_or_a_number(
    tmp_path: Path, sent: Any, expected: int | None
) -> None:
    loaded = _load(tmp_path, vision_prefill_tokens=sent, vision_checkpoint_tokens=sent)
    assert loaded.modality.vision_prefill_tokens == expected
    assert loaded.modality.vision_checkpoint_tokens == expected
    assert _load(tmp_path).modality.vision_prefill_tokens is None


# --- the cost of a prompt token -----------------------------------------------------------------


def test_every_text_model_gets_an_estimate_from_its_shape() -> None:
    qwen3_8b = {"hidden_size": 4096, "num_hidden_layers": 36}
    estimate = probe.prefill_activation_bytes_per_token(qwen3_8b)
    assert estimate == 36 * 4096 * probe.PREFILL_LAYER_WIDTHS * probe.BYTES_PER_ELEMENT
    # The chat probe measured 1.52 MB per token on this shape.
    assert abs(estimate - 1_520_000) < 0.05 * 1_520_000
    streams = {"hc_count": 4, "hidden_size": 2048, "num_hidden_layers": 40}
    assert probe.prefill_activation_bytes_per_token(streams) == (
        4 * 2048 * probe.HYPER_WIDTHS * probe.BYTES_PER_ELEMENT
    )


def test_the_engine_takes_the_cost_earlier_runs_measured(tmp_path: Path) -> None:
    loaded = _load(tmp_path, activation_bytes_per_token=2_000_000)
    assert loaded.activation_bytes_per_token == 2_000_000
    assert _load(tmp_path).activation_bytes_per_token is None
    with pytest.raises(ConfigError, match="activation_bytes_per_token"):
        _load(tmp_path, activation_bytes_per_token=-1)
    assert probe.FEATURE_ACTIVATION in probe.FEATURES


def test_the_chat_engine_plans_with_the_larger_of_its_probe_and_earlier_runs(
    tmp_path: Path,
) -> None:
    calibrated = _load(tmp_path, activation_bytes_per_token=900)
    assert planned_activation(500, calibrated, Sizing.AUTO) == 900
    assert planned_activation(1500, calibrated, Sizing.AUTO) == 1500
    assert planned_activation(500, calibrated, Sizing.FIXED) == 500
    assert planned_activation(500, _load(tmp_path), Sizing.AUTO) == 500


def test_a_pass_is_charged_how_far_it_raised_the_memory() -> None:
    kept = mx.random.uniform(shape=(1 << 20,))
    mx.eval(kept)
    before = mlx_peak.lifetime_peak()
    with mlx_peak.PassPeak() as measured:
        total = mx.sum(mx.concatenate([kept, kept, kept, kept]) * 2.0)
        mx.eval(total)
    assert measured.growth_bytes >= 3 * kept.nbytes
    # Measuring a pass resets MLX's counter; the lifetime peak does not fall with it.
    assert mlx_peak.lifetime_peak() >= before
    with mlx_peak.PassPeak() as idle:
        pass
    assert idle.growth_bytes == 0
    assert mlx_peak.lifetime_peak() >= before


def test_a_measured_step_is_not_charged_for_the_kv_it_appends() -> None:
    kept = mx.random.uniform(shape=(1 << 20,))
    mx.eval(kept)
    batch = _PromptBatch(rows=1)
    inner = SimpleNamespace(has_pending_prompts=True, _generation_batch=None, _prompt_batch=batch)

    def step() -> list[Any]:
        batch._processed_prompt_columns += 256
        appended = mx.concatenate([kept, kept, kept, kept]) * 2.0
        batch.prompt_cache.append(SimpleNamespace(state=appended))
        return []

    inner.prefill_step = step
    seen: list[tuple[int, int]] = []
    runner = _measuring_runner(inner, seen)
    runner.prefill_step()
    runner.prefill_step()
    # All the memory a step raised is the 16 MiB it appended to the cache.
    assert [tokens for tokens, _ in seen] == [256, 256]
    assert all(working < kept.nbytes for _, working in seen)
    assert mx.get_peak_memory() >= 4 * kept.nbytes


class _PromptBatch:
    def __init__(self, rows: int) -> None:
        self.uids = list(range(rows))
        self._processed_prompt_columns = 0
        self.prompt_cache: list[Any] = []


def _measuring_runner(inner: Any, seen: list[tuple[int, int]]) -> vb._Runner:
    return vb._Runner(inner, None, on_pass=lambda tokens, working: seen.append((tokens, working)))


def test_a_measured_step_counts_the_columns_of_every_row_it_read() -> None:
    batch = _PromptBatch(rows=2)
    inner = SimpleNamespace(has_pending_prompts=True, _generation_batch=None, _prompt_batch=batch)

    def step() -> list[Any]:
        batch._processed_prompt_columns += 300
        return []

    inner.prefill_step = step
    seen: list[tuple[int, int]] = []
    runner = _measuring_runner(inner, seen)
    runner.prefill_step()
    runner.prefill_step()
    assert [tokens for tokens, _ in seen] == [600, 600]


def test_a_step_that_starts_a_prompt_counts_from_its_first_column() -> None:
    inner = SimpleNamespace(has_pending_prompts=True, _generation_batch=None, _prompt_batch=None)

    def step() -> list[Any]:
        inner._prompt_batch = _PromptBatch(rows=1)
        inner._prompt_batch._processed_prompt_columns = 128
        return []

    inner.prefill_step = step
    seen: list[tuple[int, int]] = []
    _measuring_runner(inner, seen).prefill_step()
    assert [tokens for tokens, _ in seen] == [128]


def test_a_step_that_ends_the_prompt_is_not_a_measurement() -> None:
    batch = _PromptBatch(rows=1)
    inner = SimpleNamespace(has_pending_prompts=True, _generation_batch=None, _prompt_batch=batch)

    def step() -> list[Any]:
        inner._prompt_batch = None
        return []

    inner.prefill_step = step
    seen: list[tuple[int, int]] = []
    _measuring_runner(inner, seen).prefill_step()
    assert seen == []


def test_a_decode_step_with_no_prompt_waiting_is_not_measured() -> None:
    """Every decode step asks the prefill to advance; with nothing to read it must cost no
    measurement and leave MLX's peak counter alone."""
    inner = SimpleNamespace(
        has_pending_prompts=False, _generation_batch=None, _prompt_batch=None, prefill_step=list
    )
    seen: list[tuple[int, int]] = []
    runner = _measuring_runner(inner, seen)
    held = mx.random.uniform(shape=(1 << 18,))
    mx.eval(held * 2.0)
    peak = mx.get_peak_memory()
    assert runner.prefill_step() == {}
    assert seen == []
    assert mx.get_peak_memory() == peak


# --- the KV of the rows, as allocated -----------------------------------------------------------


def test_a_runner_reports_the_bytes_of_the_cache_its_rows_decode_with() -> None:
    cache = [mx.zeros((2, 8, 16), dtype=mx.float16), mx.zeros((2, 4), dtype=mx.float32)]
    batch = SimpleNamespace(uids=[7, 9], prompt_cache=cache)
    inner = SimpleNamespace(
        has_pending_prompts=False, prefill_step=lambda: [], _generation_batch=batch
    )
    runner = vb._Runner(inner, None)
    assert runner.kv_held() == vb.KvHeld()
    runner.prefill_step()
    assert runner.kv_held() == vb.KvHeld(2 * 8 * 16 * 2 + 2 * 4 * 4, frozenset({7, 9}))
    batch.uids = []
    runner.prefill_step()
    assert runner.kv_held() == vb.KvHeld()


def test_decoding_rows_count_as_allocated_and_reading_rows_as_estimated(
    media: MediaDir,  # noqa: F811
) -> None:
    backend = FakeBackend()
    backend.activation_bytes_per_token = 4321
    handler = _handler(media, backend, kv=100)
    assert handler.memory_in_use().activation_bytes_per_token == 4321
    assert entry.activation_bytes_per_token(handler) == 4321
    started, _ = _start(handler, _op("a", max_tokens=3))
    assert started
    assert handler._engine is not None
    group = next(iter(handler._engine._groups.values()))
    ((uid, row),) = group.rows.items()
    estimate = row.tally.prompt_tokens * 100
    assert handler.memory_in_use().rows_bytes == estimate
    group.runner.held = vb.KvHeld(5555, frozenset({uid}))  # type: ignore[attr-defined]
    assert handler.memory_in_use().rows_bytes == 5555
    # A row the runner does not decode yet is still reading its prompt.
    group.runner.held = vb.KvHeld(5555, frozenset({uid + 1000}))  # type: ignore[attr-defined]
    assert handler.memory_in_use().rows_bytes == 5555 + estimate


# --- the llama.cpp engines ----------------------------------------------------------------------


def test_the_kernel_keeps_the_peak_footprint_of_a_process() -> None:
    own = os.getpid()
    assert llama_process.peak_footprint_of(own) >= llama_process.footprint_of(own) > 0
    assert llama_process.peak_footprint_of(2**22 - 1) == 0


class _Server:
    def __init__(self, footprint: int, peak: int) -> None:
        self.footprint = footprint
        self.peak = peak

    def alive(self) -> bool:
        return True

    def tail(self) -> str:
        return ""

    def footprint_bytes(self) -> int:
        return self.footprint

    def peak_footprint_bytes(self) -> int:
        return self.peak


def _watcher(server: _Server, wrapper: int, baseline: int) -> tuple[llama_entry.Watcher, Any]:
    svc, _ = service(FakeClient())
    plan = SimpleNamespace(slots=2, context_tokens=4096, kv_budget_bytes=4096 * 1000)
    cfg = SimpleNamespace(stats_interval_s=0.01, swap_limit_bytes=0)
    watcher = llama_entry.Watcher(
        service=svc,
        server=server,  # type: ignore[arg-type]
        outbox=SimpleNamespace(send=Collector()),  # type: ignore[arg-type]
        plan=plan,  # type: ignore[arg-type]
        cfg=cfg,  # type: ignore[arg-type]
        kv_bytes_per_token=1000,
        baseline_bytes=baseline,
        child_peak=server.peak_footprint_bytes,
    )
    watcher._process = SimpleNamespace(footprint_bytes=lambda: wrapper)  # type: ignore[assignment]
    return watcher, svc


def test_a_llama_engine_reports_the_peaks_of_wrapper_and_server_together() -> None:
    server = _Server(footprint=5 * GIB, peak=5 * GIB)
    watcher, svc = _watcher(server, wrapper=100 * MIB, baseline=5 * GIB + 100 * MIB)
    idle = watcher.stats()
    assert isinstance(idle, Stats)
    assert idle.footprint_bytes == idle.footprint_peak_bytes == 5 * GIB + 100 * MIB
    assert (idle.working_peak_bytes, idle.kv_peak_bytes) == (0, 0)
    # The server spiked between two readings: the kernel remembers, the reading does not.
    server.peak = 6 * GIB
    svc.counters.begin()
    busy = watcher.stats()
    assert busy.footprint_bytes == 5 * GIB + 100 * MIB
    assert busy.footprint_peak_bytes == 6 * GIB + 100 * MIB
    assert busy.working_peak_bytes == GIB
    assert busy.kv_peak_bytes == busy.kv_used_bytes == 1000 * 4096 // 2
    svc.counters.end(0, 0)
    server.footprint, server.peak = 4 * GIB, 6 * GIB
    after = watcher.stats()
    assert (after.kv_used_bytes, after.kv_peak_bytes) == (0, 1000 * 4096 // 2)
    assert after.footprint_peak_bytes == 6 * GIB + 100 * MIB


def test_without_a_baseline_the_working_memory_stays_unmeasured() -> None:
    watcher, _ = _watcher(_Server(5 * GIB, 7 * GIB), wrapper=100 * MIB, baseline=0)
    stats = watcher.stats()
    assert stats.footprint_peak_bytes == 7 * GIB + 100 * MIB
    assert stats.working_peak_bytes == 0


def test_the_ready_of_a_llama_engine_carries_what_it_measured(tmp_path: Path) -> None:
    cfg = _load(tmp_path, hard_limit_bytes=8 * GIB, kv_budget_bytes=GIB)
    plan = llama_entry.Plan(slots=2, kv_budget_bytes=GIB, context_tokens=4096, max_model_len=2048)
    measured = llama_entry.Measured(runtime_bytes=60 * MIB, baseline_bytes=5 * GIB)
    report = llama_entry.memory_report(cfg, plan, measured, 8 * GIB, 8 * GIB - 120 * MIB)
    assert report.sizing == "auto"
    assert (report.runtime_bytes, report.baseline_bytes) == (60 * MIB, 5 * GIB)
    assert (report.kv_requested_bytes, report.kv_planned_bytes) == (GIB, GIB)
    assert report.reserve_bytes == 120 * MIB
    assert report.activation_bytes_per_token == 0
    unjailed = llama_entry.memory_report(cfg, plan, measured, 0, 8 * GIB)
    assert unjailed.reserve_bytes == 0


def test_a_baseline_needs_both_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_entry, "_wrapper_bytes", lambda: 100 * MIB)
    assert llama_entry.measured_baseline(_Server(5 * GIB, 5 * GIB)) == 5 * GIB + 100 * MIB  # type: ignore[arg-type]
    assert llama_entry.measured_baseline(_Server(0, 0)) == 0  # type: ignore[arg-type]
    monkeypatch.setattr(llama_entry, "_wrapper_bytes", lambda: 0)
    assert llama_entry.measured_baseline(_Server(5 * GIB, 5 * GIB)) == 0  # type: ignore[arg-type]

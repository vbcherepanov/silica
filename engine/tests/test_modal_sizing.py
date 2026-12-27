"""Automatic sizing of the non-chat engines: the probe's feature gate, the options every kind
parses, the amounts derived from the memory plan, and the memory a run reports."""

from __future__ import annotations

import socket
import threading
from pathlib import Path
from typing import Any

import pytest
import structlog
from test_modal_runtime import FakeHandler, Harness, RowsHandler, Sink
from test_modal_vision_batch import FakeBackend, _handler, _op, _start, media  # noqa: F401

from silica_engine import jail, protocol, sizing
from silica_engine.config import ConfigError, EngineConfig, config_from_load
from silica_engine.memory import Ceilings, MemoryConfigError, MemoryPlan
from silica_engine.modalities import auto_sizing, entry, probe
from silica_engine.modalities.base import (
    Description,
    JobContext,
    MemoryInUse,
    Prepared,
    ReportsMemory,
)
from silica_engine.modalities.frames import Scores
from silica_engine.modalities.kinds import KIND_CHOICES, Kind
from silica_engine.modalities.loaders import _prefill_settings
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import (
    DEFAULT_VISION_PREFILL_TOKENS,
    MIN_VISION_PREFILL_TOKENS,
    ModalityOptions,
)
from silica_engine.modalities.runtime import ModalityRuntime
from silica_engine.modalities.vision import VisionHandler
from silica_engine.modalities.vision_backend import PREFIX_SNAPSHOTS
from silica_engine.protocol import Step
from silica_engine.sizing import Sizing

MIB = 1 << 20
GIB = 1 << 30
WAIT_S = 5.0
# Qwen4-35B-A3B: four hidden streams of 2048, as the probe estimates their working memory.
QWEN4_TEXT = {"hc_count": 4, "hidden_size": 2048}
QWEN4_ACTIVATION = 4 * 2048 * probe.HYPER_WIDTHS * probe.BYTES_PER_ELEMENT


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    (folder / "media").mkdir(mode=0o700)
    return folder


# --- the feature gate ---------------------------------------------------------------------------


@pytest.mark.parametrize("supported", [True, False])
def test_every_probe_result_advertises_sizing(supported: bool) -> None:
    result = probe.Probe(Kind.EMBEDDING, "detected", {}, 100, 10, supported, "")
    assert result.to_json()["features"] == [
        probe.FEATURE_SIZING,
        probe.FEATURE_ACTIVATION,
        probe.FEATURE_OFFLOAD,
    ]


@pytest.mark.parametrize("kind", KIND_CHOICES)
@pytest.mark.parametrize("mode", sizing.SIZING_MODES)
def test_the_configuration_of_every_kind_accepts_the_sizing_options(
    model_dir: Path, kind: str, mode: str
) -> None:
    cfg = config_from_load(
        {
            "model": str(model_dir),
            "media_dir": str(model_dir / "media"),
            "kind": kind,
            "sizing": mode,
            "working_reserve_bytes": 123,
        },
        socket=model_dir / "s",
        parent_pid=None,
        log_level="info",
    )
    assert (cfg.sizing, cfg.working_reserve_bytes) == (mode, 123)


@pytest.mark.parametrize("kind", KIND_CHOICES)
def test_the_configuration_of_every_kind_rejects_an_unknown_sizing(
    model_dir: Path, kind: str
) -> None:
    with pytest.raises(ConfigError, match="sizing"):
        config_from_load(
            {
                "model": str(model_dir),
                "media_dir": str(model_dir / "media"),
                "kind": kind,
                "sizing": "bogus",
            },
            socket=model_dir / "s",
            parent_pid=None,
            log_level="info",
        )


# --- derived amounts ----------------------------------------------------------------------------


def test_the_buffer_cache_is_the_chat_share_of_the_limit_in_auto() -> None:
    limit = 20 * GIB
    assert auto_sizing.cache_bytes(limit, Sizing.AUTO) == sizing.BUFFER_CACHE.of(limit)
    assert auto_sizing.cache_bytes(limit, Sizing.FIXED) == entry.MODALITY_CACHE_BYTES == 256 * MIB


def test_working_memory_is_what_the_plan_leaves_besides_weights_and_kv() -> None:
    plan = MemoryPlan(
        memory_limit_bytes=10 * GIB,
        model_bytes=6 * GIB,
        kv_budget_bytes=3 * GIB,
        cache_ram_bytes=0,
        buffer_cache_bytes=0,
        clamped=False,
    )
    assert auto_sizing.working_bytes(plan) == GIB


def test_fixed_sizing_keeps_the_snapshot_count() -> None:
    assert auto_sizing.snapshot_entries(8 * GIB, 1000, Sizing.FIXED) == PREFIX_SNAPSHOTS == 32


def test_auto_bounds_the_snapshots_by_the_bytes_of_the_budget() -> None:
    per_token = 100_000
    shortest = auto_sizing.SNAPSHOT_MIN_TOKENS * per_token
    assert auto_sizing.snapshot_entries(100 * shortest, per_token, Sizing.AUTO) == 100
    assert auto_sizing.snapshot_entries(3 * shortest + 1, per_token, Sizing.AUTO) == 3
    # A budget below one snapshot still lets the memory bound, not the count, refuse it.
    assert auto_sizing.snapshot_entries(shortest - 1, per_token, Sizing.AUTO) == 1
    # Without a cost per token there is nothing to derive the count from.
    assert auto_sizing.snapshot_entries(GIB, 0, Sizing.AUTO) == PREFIX_SNAPSHOTS


def _step(working: int, *, explicit: bool = False, mode: Sizing = Sizing.AUTO) -> int:
    return auto_sizing.prefill_step_tokens(
        DEFAULT_VISION_PREFILL_TOKENS,
        explicit=explicit,
        working=working,
        activation_bytes_per_token=QWEN4_ACTIVATION,
        floor=MIN_VISION_PREFILL_TOKENS,
        mode=mode,
    )


def test_the_probe_estimate_per_prompt_token_matches_its_chunk_estimate() -> None:
    assert probe.prefill_activation_bytes_per_token(QWEN4_TEXT) == QWEN4_ACTIVATION
    assert probe.prefill_activation_bytes_per_token({"hidden_size": 2048}) == 0


def test_a_small_working_memory_shortens_the_prefill_step() -> None:
    working = GIB
    expected = auto_sizing.PREFILL_WORKING_SHARE.of(working) // QWEN4_ACTIVATION
    assert MIN_VISION_PREFILL_TOKENS < expected < DEFAULT_VISION_PREFILL_TOKENS
    assert _step(working) == expected


def test_a_large_working_memory_leaves_the_default_step() -> None:
    assert _step(8 * GIB) == DEFAULT_VISION_PREFILL_TOKENS


def test_the_step_never_falls_below_the_smallest_the_option_allows() -> None:
    assert _step(MIB) == MIN_VISION_PREFILL_TOKENS


def test_an_explicit_step_fixed_sizing_and_an_unknown_cost_keep_the_configured_step() -> None:
    assert _step(GIB, explicit=True) == DEFAULT_VISION_PREFILL_TOKENS
    assert _step(GIB, mode=Sizing.FIXED) == DEFAULT_VISION_PREFILL_TOKENS
    unknown = auto_sizing.prefill_step_tokens(
        DEFAULT_VISION_PREFILL_TOKENS,
        explicit=False,
        working=GIB,
        activation_bytes_per_token=0,
        floor=MIN_VISION_PREFILL_TOKENS,
        mode=Sizing.AUTO,
    )
    assert unknown == DEFAULT_VISION_PREFILL_TOKENS


def test_only_a_step_the_user_set_counts_as_explicit(model_dir: Path) -> None:
    default = EngineConfig(model=model_dir, socket=model_dir / "s")
    chosen = EngineConfig(
        model=model_dir,
        socket=model_dir / "s",
        modality=ModalityOptions(vision_prefill_tokens=1024),
    )
    assert not _prefill_settings(default).step_explicit
    assert _prefill_settings(chosen).step_explicit
    assert _prefill_settings(chosen).step_tokens == 1024


# --- the vision handler -------------------------------------------------------------------------


def test_the_handler_passes_the_working_memory_to_its_backend(media: MediaDir) -> None:  # noqa: F811
    backend = FakeBackend()
    handler = _handler(media, backend)
    handler.bind_memory(1000)
    assert backend.working_bytes == 0
    handler.bind_memory(1000, 4321)
    assert backend.working_bytes == 4321


def test_the_handler_reports_the_kv_of_its_rows_and_of_finished_prompts(
    media: MediaDir,  # noqa: F811
) -> None:
    backend = FakeBackend()
    backend.prefix_resident = 555
    handler = _handler(media, backend, kv=100)
    assert isinstance(handler, ReportsMemory)
    assert handler.memory_in_use() == MemoryInUse(rows_bytes=0, prefix_bytes=555)
    started, _ = _start(handler, _op("a", max_tokens=3))
    assert started
    assert handler._engine is not None
    row = next(iter(next(iter(handler._engine._groups.values())).rows.values()))
    prompt_tokens = row.tally.prompt_tokens
    assert prompt_tokens > 0
    assert handler.memory_in_use().rows_bytes == prompt_tokens * 100
    handler.step()
    assert row.tally.sent_tokens == 1
    assert handler.memory_in_use().rows_bytes == (prompt_tokens + 1) * 100


# --- the governor of a non-chat engine ----------------------------------------------------------


def _plan(limit: int, model: int, kv: int) -> MemoryPlan:
    return MemoryPlan(
        memory_limit_bytes=limit,
        model_bytes=model,
        kv_budget_bytes=kv,
        cache_ram_bytes=0,
        buffer_cache_bytes=0,
        clamped=False,
    )


def _governor(
    model: Path,
    handler: Any,
    mode: Sizing,
    *,
    hard: int,
    baseline: int,
    floor: int = 0,
    layers: int = 0,
) -> Any:
    cfg = EngineConfig(
        model=model,
        socket=model / "s",
        sizing=mode.value,
        working_reserve_bytes=floor or None,
    )
    return entry.build_governor(
        cfg,
        _plan(hard - GIB, 4 * GIB, 6 * GIB),
        handler,
        mode=mode,
        ceilings=Ceilings(hard_limit_bytes=hard),
        process=jail.ProcessMemory(),
        swap=jail.SwapGrowth(),
        baseline_bytes=baseline,
        runtime_bytes=GIB // 2,
        kv_layers=layers,
    )


def test_auto_keeps_room_for_rebuilding_a_lane_of_the_layers_that_hold_kv(
    model_dir: Path,
) -> None:
    hard, baseline, layers = 12 * GIB, 5 * GIB, 10
    governor = _governor(
        model_dir, RowsHandler(), Sizing.AUTO, hard=hard, baseline=baseline, layers=layers
    )
    reserve = sizing.reserve_bytes(hard, hard - GIB)
    fitted = sizing.kv_under_hard(hard, baseline, reserve, layers)
    assert governor.kv_budget_bytes == fitted < hard - baseline - reserve
    assert governor.costs.kv_layers == layers


def test_auto_fits_the_kv_of_a_handler_that_holds_one_under_the_hard_limit(
    model_dir: Path,
) -> None:
    hard, baseline = 12 * GIB, 5 * GIB
    governor = _governor(model_dir, RowsHandler(), Sizing.AUTO, hard=hard, baseline=baseline)
    reserve = sizing.reserve_bytes(hard, hard - GIB)
    assert governor.kv_budget_bytes == min(6 * GIB, hard - baseline - reserve)
    floored = _governor(
        model_dir, RowsHandler(), Sizing.AUTO, hard=hard, baseline=baseline, floor=4 * GIB
    )
    assert floored.kv_budget_bytes == hard - baseline - 4 * GIB


def test_auto_refuses_a_kv_handler_the_hard_limit_leaves_no_room_for(model_dir: Path) -> None:
    with pytest.raises(MemoryConfigError, match="leaves no room for KV"):
        _governor(model_dir, RowsHandler(), Sizing.AUTO, hard=6 * GIB, baseline=6 * GIB)


def test_a_handler_without_kv_and_fixed_sizing_keep_the_planned_budget(model_dir: Path) -> None:
    hard = 6 * GIB
    plain = _governor(model_dir, FakeHandler(), Sizing.AUTO, hard=hard, baseline=hard)
    fixed = _governor(model_dir, RowsHandler(), Sizing.FIXED, hard=hard, baseline=hard)
    assert (plain.kv_budget_bytes, fixed.kv_budget_bytes) == (6 * GIB, 6 * GIB)


# --- what a run reports -------------------------------------------------------------------------


class Reading:
    def __init__(self, footprint: int) -> None:
        self.active_bytes = 0
        self.footprint_bytes = footprint
        self.swapped_bytes = 0


class ScriptedGovernor:
    """Footprints in the order the monitor reads them; the last one repeats."""

    def __init__(self, footprints: list[int]) -> None:
        self.footprints = footprints
        self.ceilings = Ceilings()
        self.kv_budget_bytes = 0
        self.sizing = Sizing.AUTO
        self.reserve_bytes = 0

    def read(self, *, lanes_bytes: int, prefix_ram_bytes: int, has_work: bool) -> Reading:
        value = self.footprints.pop(0) if len(self.footprints) > 1 else self.footprints[0]
        return Reading(value)

    def admission_allowed(self, reading: Reading) -> bool:
        return True

    def must_shed(self, reading: Reading) -> bool:
        return False

    def over_swap(self, reading: Reading) -> bool:
        return False


class HoldingHandler(FakeHandler):
    def memory_in_use(self) -> MemoryInUse:
        return MemoryInUse(rows_bytes=30, prefix_bytes=20)


def _last_stats(handler: FakeHandler, footprints: list[int], baseline: int) -> protocol.Stats:
    sink = Sink()
    runtime = ModalityRuntime(
        handler=handler,
        emit=sink,
        max_waiting=8,
        stats_interval_s=0.0,
        governor=ScriptedGovernor(footprints),  # type: ignore[arg-type]
        baseline_bytes=baseline,
    )
    for _ in range(len(footprints) + 1):
        assert runtime._monitor_tick()
    return next(f for f in reversed(sink.frames) if isinstance(f, protocol.Stats))


def test_stats_carry_the_peaks_with_the_kv_taken_out_of_the_working_memory() -> None:
    stats = _last_stats(HoldingHandler(), [1000, 1900, 1200], baseline=900)
    assert stats.footprint_bytes == 1200
    assert stats.footprint_peak_bytes == 1900
    assert stats.kv_peak_bytes == 50
    assert stats.working_peak_bytes == 1900 - 900 - 50
    assert (stats.kv_used_bytes, stats.prefix_ram_bytes) == (30, 20)


def test_without_a_baseline_the_working_memory_is_not_reported() -> None:
    stats = _last_stats(FakeHandler(), [1000, 1900], baseline=0)
    assert (stats.footprint_peak_bytes, stats.working_peak_bytes, stats.kv_peak_bytes) == (
        1900,
        0,
        0,
    )


# --- one line per request ------------------------------------------------------------------------

SIZING_REQUEST_FIELDS = {
    "id",
    "sizing",
    "kv_reserved",
    "kv_peak",
    "footprint_peak",
    "working_peak",
    "reserve",
    "headroom_min",
}
# What the logger adds to every line.
LOG_FIELDS = {"event", "log_level", "component"}
ROW_KV = 40
PREFIX_KV = 10
ROW_RESERVED = 700


class KvRows(RowsHandler):
    """Rows that hold KV while they run, and say what was set aside for each."""

    def start(self, job: Prepared[Any], ctx: JobContext) -> bool:
        ctx.kv_reserved_bytes = ROW_RESERVED
        return super().start(job, ctx)

    def memory_in_use(self) -> MemoryInUse:
        return MemoryInUse(rows_bytes=ROW_KV * len(self.rows), prefix_bytes=PREFIX_KV)


def _scripted(
    footprints: list[int], mode: Sizing = Sizing.AUTO, *, hard: int = 0, reserve: int = 0
) -> ScriptedGovernor:
    governor = ScriptedGovernor(footprints)
    governor.sizing = mode
    governor.ceilings = Ceilings(hard_limit_bytes=hard)
    governor.reserve_bytes = reserve
    return governor


def _sizing_requests(logs: list[Any]) -> list[dict[str, Any]]:
    return [dict(line) for line in logs if line["event"] == "sizing_request"]


def _served(handler: FakeHandler, ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
    """The `sizing_request` lines of a run that serves `ids`."""
    with structlog.testing.capture_logs() as logs:
        h = Harness(handler, **kwargs)
        try:
            for name in ids:
                h.submit(name)
            h.sink.wait_for(lambda frames: len([f for f in frames if isinstance(f, Scores)]) == 3)
        finally:
            h.close()
    return _sizing_requests(logs)


@pytest.mark.parametrize("mode", [Sizing.AUTO, Sizing.FIXED])
def test_every_served_row_leaves_a_sizing_request_line_in_both_modes(mode: Sizing) -> None:
    governor = _scripted([2000], mode, hard=5000, reserve=300)
    lines = _served(KvRows(room=2), ["a", "b", "c"], governor=governor, baseline_bytes=900)
    assert sorted(line["id"] for line in lines) == ["a", "b", "c"]
    for line in lines:
        assert set(line) - LOG_FIELDS == SIZING_REQUEST_FIELDS
        assert (line["sizing"], line["kv_reserved"]) == (mode.value, ROW_RESERVED)
        assert (line["footprint_peak"], line["reserve"], line["headroom_min"]) == (2000, 300, 3000)
        assert PREFIX_KV <= line["kv_peak"] <= PREFIX_KV + 2 * ROW_KV
        # Working memory is the footprint without the loaded engine and the KV held.
        assert 2000 - 900 - PREFIX_KV - 2 * ROW_KV <= line["working_peak"] <= 2000 - 900 - PREFIX_KV


def test_a_row_put_back_in_the_queue_leaves_one_line() -> None:
    handler = KvRows(room=2)
    handler.refuse_once = {"a"}
    lines = _served(handler, ["a", "b", "c"], governor=_scripted([2000]))
    assert sorted(line["id"] for line in lines) == ["a", "b", "c"]


def test_a_request_that_is_not_a_row_leaves_a_line_without_a_hard_limit() -> None:
    lines = _served(FakeHandler(), ["a", "b", "c"], governor=_scripted([2000]))
    assert sorted(line["id"] for line in lines) == ["a", "b", "c"]
    assert {(line["kv_reserved"], line["headroom_min"]) for line in lines} == {(0, None)}


def test_without_a_governor_there_is_no_sizing_request_line() -> None:
    assert _served(FakeHandler(), ["a", "b", "c"]) == []


def test_rows_of_a_batch_that_failed_leave_their_lines() -> None:
    handler = KvRows(room=2)
    handler.fail_step = True
    with structlog.testing.capture_logs() as logs:
        h = Harness(handler, governor=_scripted([2000]))
        try:
            h.submit("a")
            h.submit("b")
            h.sink.wait_for(
                lambda frames: len([f for f in frames if isinstance(f, protocol.RequestError)]) == 2
            )
        finally:
            h.close()
    assert sorted(line["id"] for line in _sizing_requests(logs)) == ["a", "b"]


def test_a_request_is_charged_only_the_readings_of_its_own_flight() -> None:
    runtime = ModalityRuntime(
        handler=HoldingHandler(),
        emit=Sink(),
        max_waiting=8,
        stats_interval_s=60.0,
        governor=_scripted([5000, 1000, 1200, 800], hard=6000),  # type: ignore[arg-type]
        baseline_bytes=500,
    )
    assert runtime._monitor_tick()
    with structlog.testing.capture_logs() as logs:
        runtime._begin(Prepared(id="r", data=None), 0.0)
        assert runtime._monitor_tick()
        # The reading taken when the request ends counts too: 1200.
        runtime._end("r")
        assert runtime._monitor_tick()
    (line,) = _sizing_requests(logs)
    assert (line["footprint_peak"], line["headroom_min"]) == (1200, 6000 - 1200)
    assert (line["kv_peak"], line["working_peak"]) == (50, 1200 - 500 - 50)
    assert runtime.peaks.footprint_bytes == 5000


def _vision_requests(
    handler: VisionHandler, ops: list[protocol.Generate], mode: Sizing
) -> list[dict[str, Any]]:
    """The `sizing_request` lines of a vision engine that serves `ops` to their end."""
    sink = Sink()
    runtime = ModalityRuntime(
        handler=handler,
        emit=sink,
        max_waiting=8,
        stats_interval_s=60.0,
        governor=_scripted([3000], mode, hard=9000, reserve=400),  # type: ignore[arg-type]
        baseline_bytes=1000,
    )
    worker = threading.Thread(target=runtime.run, daemon=True)
    with structlog.testing.capture_logs() as logs:
        worker.start()
        for op in ops:
            runtime.submit(op)
        sink.wait_for(
            lambda frames: (
                sum(1 for f in frames if isinstance(f, Step) for d in f.d if d.fin) == len(ops)
            )
        )
        runtime.stop()
        worker.join(WAIT_S)
    assert not worker.is_alive()
    return _sizing_requests(logs)


@pytest.mark.parametrize("mode", [Sizing.AUTO, Sizing.FIXED])
def test_every_finished_vision_request_leaves_a_sizing_request_line(
    media: MediaDir,  # noqa: F811 - the fixture
    mode: Sizing,
) -> None:
    kv = 100
    handler = _handler(media, FakeBackend(), concurrency=2, kv=kv)
    ops = [_op("v1", max_tokens=3), _op("v2", max_tokens=5), _op("v3", max_tokens=4)]
    planned = {op.id: handler._plan(handler.prepare(op).data) for op in ops}
    lines = _vision_requests(handler, ops, mode)
    assert sorted(line["id"] for line in lines) == ["v1", "v2", "v3"]
    for line in lines:
        plan = planned[line["id"]]
        assert set(line) - LOG_FIELDS == SIZING_REQUEST_FIELDS
        assert line["sizing"] == mode.value
        assert line["kv_reserved"] == (plan.bound + plan.wanted) * kv > 0
        assert (line["footprint_peak"], line["reserve"], line["headroom_min"]) == (3000, 400, 6000)
        # The two peaks come from different readings: the working memory is largest when the
        # least KV is held.
        assert 3000 - 1000 - line["kv_peak"] <= line["working_peak"] <= 3000 - 1000


def _serve(
    monkeypatch: pytest.MonkeyPatch, model: Path, mode: Sizing, handler: FakeHandler | None = None
) -> tuple[protocol.Ready, list[dict[str, Any]], list[int]]:
    """One engine run on a socket pair, the test as its gateway: `ready`, then `shutdown`."""
    hard = 6 * GIB
    cache_limits: list[int] = []
    monkeypatch.setattr(entry, "apply_limits", lambda plan, device: None)
    monkeypatch.setattr(entry.mx, "set_cache_limit", cache_limits.append)
    monkeypatch.setattr(entry.mx, "clear_cache", lambda: None)
    monkeypatch.setattr(entry.signal, "signal", lambda *_: None)
    monkeypatch.setattr(entry, "modality_ceilings", lambda cfg: Ceilings(hard_limit_bytes=hard))
    monkeypatch.setattr(entry, "measured_baseline_bytes", lambda process: 4096)
    cfg = EngineConfig(
        model=model,
        socket=model / "s",
        memory_limit_bytes=4 * GIB,
        hard_limit_bytes=hard,
        sizing=mode.value,
        stats_interval_s=0.01,
    )
    gateway, engine = socket.socketpair()
    gateway.settimeout(WAIT_S)
    seen: list[protocol.Ready] = []

    def play_gateway() -> None:
        while True:
            event = protocol.decode_event(protocol.read_frame(gateway))
            if isinstance(event, protocol.Ready):
                seen.append(event)
                gateway.sendall(protocol.encode_frame(protocol.Shutdown()))
                return

    player = threading.Thread(target=play_gateway, daemon=True)
    player.start()
    with structlog.testing.capture_logs() as logs:
        code = entry.serve(
            cfg, engine, handler or FakeHandler(), 1.0, jail.SwapGrowth(), runtime_bytes=2048
        )
    player.join(WAIT_S)
    gateway.close()
    engine.close()
    assert code == 0
    return seen[0], logs, cache_limits


def test_an_auto_run_reports_its_memory_and_logs_plan_and_summary(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    ready, logs, cache_limits = _serve(monkeypatch, model_dir, Sizing.AUTO)
    memory = ready.memory
    assert memory is not None
    assert (memory.sizing, memory.runtime_bytes, memory.baseline_bytes) == ("auto", 2048, 4096)
    assert memory.reserve_bytes == sizing.reserve_bytes(6 * GIB, ready.limits.memory_limit_bytes)
    assert memory.kv_planned_bytes == ready.limits.kv_budget_bytes
    assert cache_limits == [sizing.BUFFER_CACHE.of(ready.limits.memory_limit_bytes)]
    plan = next(line for line in logs if line["event"] == "sizing_plan")
    assert (plan["sizing"], plan["runtime"], plan["baseline"]) == ("auto", 2048, 4096)
    summary = next(line for line in logs if line["event"] == "sizing_summary")
    assert summary["kind"] == "embedding"
    assert {"footprint_peak", "working_peak", "kv_peak"} <= set(summary)


class LayeredHandler(FakeHandler):
    """A handler whose model keeps KV in some of its layers."""

    def describe(self) -> Description:
        return Description(model_bytes=10, capabilities={}, kv_layers=10)


@pytest.mark.parametrize("mode", [Sizing.AUTO, Sizing.FIXED])
def test_ready_and_the_plan_carry_the_layers_that_hold_kv(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, mode: Sizing
) -> None:
    ready, logs, _ = _serve(monkeypatch, model_dir, mode, LayeredHandler())
    assert ready.memory is not None
    assert ready.memory.kv_layers == 10
    plan = next(line for line in logs if line["event"] == "sizing_plan")
    assert plan["kv_layers"] == 10


def test_a_handler_without_a_kv_cache_reports_no_layers(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    ready, _, _ = _serve(monkeypatch, model_dir, Sizing.AUTO)
    assert ready.memory is not None
    assert ready.memory.kv_layers == 0


def test_a_fixed_run_keeps_the_fixed_cache_and_measures_no_baseline(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    ready, _, cache_limits = _serve(monkeypatch, model_dir, Sizing.FIXED)
    assert ready.memory is not None
    assert (ready.memory.sizing, ready.memory.baseline_bytes) == ("fixed", 0)
    assert cache_limits == [entry.MODALITY_CACHE_BYTES]


class PassHandler(FakeHandler):
    """A handler whose passes are as large as a token budget."""

    def __init__(self) -> None:
        super().__init__()
        self.bound: list[int] = []
        self.headrooms: list[int] = []

    def measure_pass(self, headroom_bytes: int = 0) -> int:
        self.headrooms.append(headroom_bytes)
        return 7 * MIB

    def bind_pass_memory(self, budget_bytes: int) -> None:
        self.bound.append(budget_bytes)


def test_an_auto_run_reports_the_load_peak_and_the_pass_and_holds_passes_to_the_plan(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    monkeypatch.setattr(entry, "peak_footprint_bytes", lambda process: 123456)
    handler = PassHandler()
    ready, logs, _ = _serve(monkeypatch, model_dir, Sizing.AUTO, handler)
    assert ready.memory is not None
    assert (ready.memory.load_peak_bytes, ready.memory.pass_bytes) == (123456, 7 * MIB)
    assert handler.bound == [ready.memory.kv_planned_bytes]
    assert len(handler.headrooms) == 1
    plan = next(line for line in logs if line["event"] == "sizing_plan")
    assert (plan["load_peak"], plan["pass_bytes"]) == (123456, 7 * MIB)


def test_a_fixed_run_measures_no_pass_and_no_load_peak(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    handler = PassHandler()
    ready, _, _ = _serve(monkeypatch, model_dir, Sizing.FIXED, handler)
    assert ready.memory is not None
    assert (ready.memory.load_peak_bytes, ready.memory.pass_bytes) == (0, 0)
    assert handler.bound == []


def test_a_handler_without_passes_reports_none(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    ready, _, _ = _serve(monkeypatch, model_dir, Sizing.AUTO)
    assert ready.memory is not None
    assert ready.memory.pass_bytes == 0


def test_the_measuring_pass_gets_what_is_left_below_the_lowest_ceiling() -> None:
    ceilings = Ceilings(hard_limit_bytes=1200 * MIB)
    assert entry.pass_headroom_bytes(ceilings, 1300 * MIB, 700 * MIB) == 500 * MIB
    assert entry.pass_headroom_bytes(ceilings, 1100 * MIB, 700 * MIB) == 400 * MIB
    assert entry.pass_headroom_bytes(Ceilings(), 1100 * MIB, 700 * MIB) == 400 * MIB
    assert entry.pass_headroom_bytes(Ceilings(), 0, 700 * MIB) == 0
    assert entry.pass_headroom_bytes(ceilings, 0, 0) == 0
    assert entry.pass_headroom_bytes(ceilings, 0, 1300 * MIB) == 1

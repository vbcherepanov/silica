"""Automatic sizing: the arithmetic shared with the gateway, and what the engine derives from it."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import pytest
import structlog
from fake_text import SchedulerRig, build_model

from silica_engine import prefetch, protocol, sizing, standby
from silica_engine.app import outbox_bytes
from silica_engine.config import EngineConfig
from silica_engine.llamacpp.entry import LLAMA_OVERHEAD_BYTES, child_limits
from silica_engine.memory import (
    BUFFER_CACHE_MIN_BYTES,
    IDLE_FOOTPRINT_SLACK_BYTES,
    KV_BUDGET_CAP_BYTES,
    SCRATCH_RESERVE_MIN_BYTES,
    Ceilings,
    DeviceMemory,
    KvShape,
    MemoryConfigError,
    MemoryGovernor,
    MemoryPlan,
    Pressure,
    ProcessCosts,
    derive_kv_budget,
    plan_memory,
)
from silica_engine.server import OUTBOX_MAX_QUEUED_BYTES
from silica_engine.sizing import Sizing
from silica_engine.warm_cache import FUSED_FREE_MARGIN_BYTES, WarmCache

MIB = 1024**2
GIB = 1024**3
VECTORS = Path(__file__).resolve().parents[2] / "docs" / "sizing-vectors.json"
PHYSICAL_SIZES = (8 * GIB, 16 * GIB, 32 * GIB, 64 * GIB, 128 * GIB)
WEIGHTS = 9 * GIB // 2
RUNTIME = GIB // 2
BASELINE = 5 * GIB
LAYERS = 36
KV_PER_TOKEN = 147_456
PROMPT = [3 + (i * 7) % 200 for i in range(20)]


class Calm:
    def level(self) -> Pressure:
        return Pressure.NORMAL


class ScriptedProcess:
    """A footprint reader that returns one scripted value per reading, then the last one."""

    def __init__(self, footprints: list[int]) -> None:
        self._footprints = footprints
        self._next = 0

    def footprint_bytes(self) -> int:
        value = self._footprints[min(self._next, len(self._footprints) - 1)]
        self._next += 1
        return value


def _vectors() -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = json.loads(VECTORS.read_text())["vectors"]
    return loaded


def _granted(row: dict[str, Any], **changes: int) -> int:
    inputs = {
        key: row[key]
        for key in ("hard", "weights", "baseline", "runtime", "kv_layers", "working_floor")
    }
    return sizing.granted_kv(**{**inputs, **changes})


# --- the shared function -------------------------------------------------------------------


@pytest.mark.parametrize("row", _vectors(), ids=lambda row: str(row["name"]))
def test_granted_kv_matches_the_shared_vectors(row: dict[str, Any]) -> None:
    assert _granted(row) == row["granted_kv"]


def test_the_vector_file_states_the_fractions_in_use() -> None:
    fractions = json.loads(VECTORS.read_text())["fractions"]
    assert fractions["runtime_growth_factor"] == sizing.RUNTIME_GROWTH_FACTOR
    assert fractions["stream_layer_copies"] == sizing.STREAM_LAYER_COPIES
    for name, share in (
        ("footprint_margin", sizing.FOOTPRINT_MARGIN),
        ("activation_reserve", sizing.ACTIVATION_RESERVE),
        ("buffer_cache", sizing.BUFFER_CACHE),
        ("scratch_reserve", sizing.SCRATCH_RESERVE),
    ):
        assert fractions[name] == {
            "numerator": share.numerator,
            "denominator": share.denominator,
        }


def test_the_vectors_cover_both_bounds_a_floor_and_a_zero() -> None:
    rows = _vectors()
    assert any(row["granted_kv"] == 0 for row in rows)
    assert any(row["working_floor"] > 0 and row["granted_kv"] > 0 for row in rows)
    assert any(row["kv_layers"] == 0 for row in rows)


@pytest.mark.parametrize("row", _vectors(), ids=lambda row: str(row["name"]))
def test_granted_kv_never_shrinks_when_the_hard_limit_grows(row: dict[str, Any]) -> None:
    step = 64 * MIB
    grants = [_granted(row, hard=row["hard"] + step * i) for i in range(6)]
    assert grants == sorted(grants)


def test_a_calibrated_floor_above_the_fractions_lowers_the_grant() -> None:
    common = {
        "hard": 19 * GIB,
        "weights": WEIGHTS,
        "baseline": BASELINE,
        "runtime": RUNTIME,
        "kv_layers": LAYERS,
    }
    plain = sizing.granted_kv(**common)
    assert sizing.granted_kv(**common, working_floor=MIB) == plain
    assert sizing.granted_kv(**common, working_floor=4 * GIB) < plain


# --- the memory plan -----------------------------------------------------------------------


def _device(physical: int) -> DeviceMemory:
    return DeviceMemory(total_bytes=physical, recommended_working_set_bytes=physical)


def _shape() -> KvShape:
    return KvShape(
        kv_bytes_per_token=KV_PER_TOKEN, state_bytes_per_seq=0, max_num_seqs=32, max_model_len=40960
    )


def _plan(physical: int, mode: Sizing, limit: int | None = None) -> MemoryPlan:
    return plan_memory(
        _device(physical),
        model_bytes=WEIGHTS,
        requested_limit=limit if limit is not None else physical * 7 // 10,
        default_fraction=0.5,
        requested_kv_budget=None,
        requested_cache_ram=None,
        cache_ram_fraction=0.3,
        default_kv_shape=_shape(),
        sizing=mode,
    )


@pytest.mark.parametrize("physical", PHYSICAL_SIZES)
def test_fixed_sizing_plans_as_before(physical: int) -> None:
    limit = physical * 7 // 10
    plan = _plan(physical, Sizing.FIXED)
    scratch = max(SCRATCH_RESERVE_MIN_BYTES, int(limit * 0.10))
    wanted = 32 * 8192 * KV_PER_TOKEN
    derived = min(max(wanted, 256 * MIB), KV_BUDGET_CAP_BYTES, int(limit * 0.25))
    assert plan.kv_budget_bytes == min(derived, limit - WEIGHTS - scratch)
    assert plan.buffer_cache_bytes == max(BUFFER_CACHE_MIN_BYTES, int(limit * 0.05))
    assert plan == plan_memory(
        _device(physical),
        model_bytes=WEIGHTS,
        requested_limit=limit,
        default_fraction=0.5,
        requested_kv_budget=None,
        requested_cache_ram=None,
        cache_ram_fraction=0.3,
        default_kv_shape=_shape(),
    )


def test_auto_derives_a_quarter_of_the_limit_with_no_byte_cap() -> None:
    limit = 448 * GIB // 10
    plan = _plan(64 * GIB, Sizing.AUTO)
    assert plan.kv_budget_bytes == limit * 25 // 100
    assert plan.kv_budget_bytes > KV_BUDGET_CAP_BYTES
    assert plan.buffer_cache_bytes == limit * 5 // 100


def test_auto_scratch_and_buffer_cache_have_no_byte_floor() -> None:
    limit = 2 * GIB
    plan = plan_memory(
        _device(8 * GIB),
        model_bytes=GIB,
        requested_limit=limit,
        default_fraction=0.5,
        requested_kv_budget=None,
        requested_cache_ram=None,
        cache_ram_fraction=0.3,
        sizing=Sizing.AUTO,
    )
    assert plan.kv_budget_bytes == limit - GIB - limit * 10 // 100
    assert plan.buffer_cache_bytes == limit * 5 // 100 < BUFFER_CACHE_MIN_BYTES


def test_the_auto_floor_is_one_short_sequence_of_this_model() -> None:
    shape = KvShape(
        kv_bytes_per_token=KV_PER_TOKEN,
        state_bytes_per_seq=MIB,
        max_num_seqs=32,
        max_model_len=4096,
    )
    floor = MIB + sizing.KV_FLOOR_TOKENS * KV_PER_TOKEN
    assert derive_kv_budget(shape, 100 * MIB, Sizing.AUTO) == floor
    assert sizing.kv_floor(0, MIB) == 0


def test_the_plan_agrees_with_the_shared_function() -> None:
    hard = 19 * GIB
    limit = sizing.mlx_limit(hard, RUNTIME)
    plan = _plan(64 * GIB, Sizing.AUTO, limit)
    governor = _governor(plan, hard=hard)
    assert governor.kv_budget_bytes == min(
        limit * 25 // 100,
        sizing.granted_kv(
            hard=hard, weights=WEIGHTS, baseline=BASELINE, runtime=RUNTIME, kv_layers=LAYERS
        ),
    )


# --- the governor --------------------------------------------------------------------------


def _governor(
    plan: MemoryPlan,
    *,
    hard: int,
    baseline: int = BASELINE,
    working_floor: int = 0,
    process: ScriptedProcess | None = None,
    mode: Sizing = Sizing.AUTO,
) -> MemoryGovernor:
    return MemoryGovernor(
        plan,
        Calm(),  # type: ignore[arg-type]
        KV_PER_TOKEN,
        costs=ProcessCosts(
            baseline_bytes=baseline,
            kv_layers=LAYERS,
            runtime_bytes=RUNTIME,
            working_floor_bytes=working_floor,
        ),
        ceilings=Ceilings(hard_limit_bytes=hard),
        process=process,  # type: ignore[arg-type]
        sizing=mode,
    )


def _wide_plan(hard: int) -> MemoryPlan:
    limit = sizing.mlx_limit(hard, RUNTIME)
    return MemoryPlan(
        memory_limit_bytes=limit,
        model_bytes=WEIGHTS,
        kv_budget_bytes=limit,
        cache_ram_bytes=GIB,
        buffer_cache_bytes=limit * 5 // 100,
        clamped=False,
    )


def test_the_governor_fits_with_the_shared_arithmetic() -> None:
    hard = 12 * GIB
    governor = _governor(_wide_plan(hard), hard=hard)
    reserve = sizing.reserve_bytes(hard, sizing.mlx_limit(hard, RUNTIME))
    assert governor.reserve_bytes == reserve
    assert governor.kv_budget_bytes == sizing.kv_under_hard(hard, BASELINE, reserve, LAYERS)


def test_a_working_floor_above_the_fractions_lowers_the_fitted_budget() -> None:
    hard = 12 * GIB
    plain = _governor(_wide_plan(hard), hard=hard)
    floored = _governor(_wide_plan(hard), hard=hard, working_floor=3 * GIB)
    assert floored.reserve_bytes == 3 * GIB
    assert floored.kv_budget_bytes < plain.kv_budget_bytes
    assert _governor(_wide_plan(hard), hard=hard, working_floor=MIB).kv_budget_bytes == (
        plain.kv_budget_bytes
    )


def test_a_hard_limit_at_baseline_plus_reserve_does_not_start() -> None:
    hard = 12 * GIB
    reserve = sizing.reserve_bytes(hard, sizing.mlx_limit(hard, RUNTIME))
    with pytest.raises(MemoryConfigError, match="leaves no room for KV"):
        _governor(_wide_plan(hard), hard=hard, baseline=hard - reserve)
    with pytest.raises(MemoryConfigError, match="leaves no room for KV"):
        _governor(_wide_plan(hard), hard=hard, baseline=hard)


def test_the_idle_slack_follows_the_hard_limit_in_auto() -> None:
    hard = 16 * GIB
    assert _governor(_wide_plan(hard), hard=hard).idle_slack_bytes == hard // 256
    fixed = _governor(_wide_plan(hard), hard=hard, mode=Sizing.FIXED)
    assert fixed.idle_slack_bytes == IDLE_FOOTPRINT_SLACK_BYTES


def test_peaks_follow_a_scripted_footprint() -> None:
    hard = 19 * GIB
    footprints = [BASELINE + 100 * MIB, BASELINE + 900 * MIB, BASELINE + 300 * MIB]
    governor = _governor(_wide_plan(hard), hard=hard, process=ScriptedProcess(footprints))
    governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    window = governor.open_window()
    governor.read(lanes_bytes=400 * MIB, prefix_ram_bytes=100 * MIB, has_work=True)
    governor.read(lanes_bytes=200 * MIB, prefix_ram_bytes=0, has_work=True)
    peaks = governor.close_window(window)
    assert peaks.footprint_bytes == BASELINE + 900 * MIB
    assert peaks.working_bytes == 400 * MIB
    assert peaks.kv_bytes == 500 * MIB
    assert governor.peaks.working_bytes == 400 * MIB
    governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    assert peaks.footprint_bytes == BASELINE + 900 * MIB


def test_a_window_only_sees_what_happened_while_it_was_open() -> None:
    hard = 19 * GIB
    footprints = [BASELINE + 2 * GIB, BASELINE + 50 * MIB]
    governor = _governor(_wide_plan(hard), hard=hard, process=ScriptedProcess(footprints))
    governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    window = governor.open_window()
    governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    assert governor.close_window(window).working_bytes == 50 * MIB
    assert governor.peaks.working_bytes == 2 * GIB


# --- the scheduler's self-check ------------------------------------------------------------


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[SchedulerRig]:
    made = SchedulerRig(build_model(), tmp_path)
    yield made
    made.close()


def test_each_finished_request_logs_one_sizing_line(rig: SchedulerRig) -> None:
    with structlog.testing.capture_logs() as logs:
        rig.ask("a", PROMPT, max_tokens=4)
        rig.ask("b", PROMPT, max_tokens=4)
    lines = [entry for entry in logs if entry["event"] == "sizing_request"]
    assert [line["id"] for line in lines] == ["a", "b"]
    for line in lines:
        assert line["kv_reserved"] == rig.governor.lane_cost_bytes(1, len(PROMPT) + 4)
        assert line["kv_peak"] > 0
        assert line["sizing"] == "fixed"
        assert line["headroom_min"] is None


def test_stats_carry_the_peaks(rig: SchedulerRig) -> None:
    rig.ask("a", PROMPT, max_tokens=4)
    assert rig.governor.peaks.kv_bytes > 0
    frame = protocol.Stats(kv_peak_bytes=rig.governor.peaks.kv_bytes)
    decoded = msgspec.json.decode(msgspec.json.encode(frame))
    assert decoded["kv_peak_bytes"] == rig.governor.peaks.kv_bytes


# --- frames --------------------------------------------------------------------------------


def _ready(**extra: Any) -> protocol.Ready:
    return protocol.Ready(
        engine_version="0",
        mlx_version="0",
        mlx_lm_version="0",
        model=protocol.ModelInfo(
            path="m",
            max_model_len=1,
            model_bytes=1,
            kv_bytes_per_token=1,
            vocab_size=1,
            has_chat_template=False,
            has_thinking=False,
            has_tool_calling=False,
        ),
        limits=protocol.Limits(
            memory_limit_bytes=1, kv_budget_bytes=1, max_num_seqs=1, max_lanes=1
        ),
        load_ms=1.0,
        **extra,
    )


def test_frames_written_before_the_new_fields_still_decode() -> None:
    old_ready = msgspec.json.decode(msgspec.json.encode(_ready()))
    del old_ready["memory"]
    assert msgspec.convert(old_ready, protocol.Ready).memory is None
    assert msgspec.convert({"ev": "stats"}, protocol.Stats).working_peak_bytes == 0
    old_standby = {"ev": "standby", "engine_version": "0", "imports_ms": 1.0}
    assert msgspec.convert(old_standby, protocol.Standby).footprint_bytes == 0


def test_the_new_fields_round_trip() -> None:
    report = protocol.MemoryReport(
        sizing="auto",
        runtime_bytes=1,
        baseline_bytes=2,
        kv_layers=3,
        activation_bytes_per_token=4,
        kv_requested_bytes=5,
        kv_planned_bytes=6,
        reserve_bytes=7,
        pass_reserve_bytes=8,
    )
    ready = _ready(memory=report)
    assert msgspec.json.decode(msgspec.json.encode(ready), type=protocol.Ready) == ready
    stats = protocol.Stats(footprint_peak_bytes=9, working_peak_bytes=10, kv_peak_bytes=11)
    assert msgspec.json.decode(msgspec.json.encode(stats), type=protocol.Stats) == stats
    warm = protocol.Standby(engine_version="0", imports_ms=1.0, footprint_bytes=12)
    assert msgspec.json.decode(msgspec.json.encode(warm), type=protocol.Standby) == warm


# --- machine-scaled amounts ----------------------------------------------------------------


def _config(tmp_path: Path, **settings: Any) -> EngineConfig:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    return EngineConfig(model=model, socket=tmp_path / "s.sock", **settings)


def _refused(cfg: EngineConfig, installed: int, mode: str, physical: int) -> bool:
    try:
        standby.check_ceiling(cfg, installed, mode=mode, physical_bytes=physical)
    except standby.LoadRefused:
        return True
    return False


@pytest.mark.parametrize("wanted", [2 * GIB, 6 * GIB, 20 * GIB, 40 * GIB])
@pytest.mark.parametrize("above", [0, 512 * MIB, GIB, GIB + MIB, 2 * GIB, 2 * GIB + MIB, 9 * GIB])
def test_on_64_gib_the_ceiling_check_is_the_fixed_one(
    tmp_path: Path, wanted: int, above: int
) -> None:
    cfg = _config(tmp_path, hard_limit_bytes=wanted)
    installed = wanted + above
    assert _refused(cfg, installed, "auto", 64 * GIB) == _refused(cfg, installed, "fixed", 0)


def test_on_8_gib_a_ceiling_300_mib_above_the_model_is_refused(tmp_path: Path) -> None:
    cfg = _config(tmp_path, hard_limit_bytes=3 * GIB)
    assert _refused(cfg, 3 * GIB + 300 * MIB, "auto", 8 * GIB)
    assert not _refused(cfg, 3 * GIB + 300 * MIB, "fixed", 8 * GIB)
    assert not _refused(cfg, 3 * GIB + 128 * MIB, "auto", 8 * GIB)


def test_a_ceiling_below_the_model_is_refused_in_both_modes(tmp_path: Path) -> None:
    cfg = _config(tmp_path, hard_limit_bytes=3 * GIB)
    assert _refused(cfg, 2 * GIB, "auto", 64 * GIB)
    assert _refused(cfg, 2 * GIB, "fixed", 64 * GIB)


@pytest.mark.parametrize("physical", PHYSICAL_SIZES)
def test_the_swap_limit_scales_with_the_machine(physical: int) -> None:
    assert sizing.swap_limit(physical) == physical // 64
    assert sizing.swap_limit(64 * GIB) == GIB


def test_the_prefetch_cap_is_the_weights_or_a_share_of_the_machine(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    shard = cfg.model / "model.safetensors"
    shard.write_bytes(b"x" * 4096)
    assert prefetch.max_bytes_for(cfg, [shard], 64 * GIB) == 4096
    assert sizing.prefetch_max(30 * GIB, 64 * GIB) == 4 * GIB == prefetch.MAX_BYTES
    assert sizing.prefetch_max(30 * GIB, 8 * GIB) == GIB // 2
    fixed = _config(tmp_path, sizing="fixed")
    assert prefetch.max_bytes_for(fixed, [shard], 8 * GIB) == prefetch.MAX_BYTES


def test_the_outbox_follows_the_measured_runtime() -> None:
    assert outbox_bytes(Sizing.AUTO, 512 * MIB) == 256 * MIB == OUTBOX_MAX_QUEUED_BYTES
    assert outbox_bytes(Sizing.AUTO, 300 * MIB) == 150 * MIB
    assert outbox_bytes(Sizing.AUTO, 0) == OUTBOX_MAX_QUEUED_BYTES
    assert outbox_bytes(Sizing.FIXED, 300 * MIB) == OUTBOX_MAX_QUEUED_BYTES


def test_the_fused_weights_margin_follows_the_volume(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    volume = 256 * 1000**3
    auto = WarmCache(None, model, sizing=Sizing.AUTO)
    assert auto._free_margin(volume) == int(volume * 0.10)
    assert WarmCache(None, model)._free_margin(volume) == FUSED_FREE_MARGIN_BYTES


# --- the llama.cpp child -------------------------------------------------------------------


def test_the_llama_child_gets_the_hard_limit_less_twice_the_wrapper(tmp_path: Path) -> None:
    cfg = _config(tmp_path, hard_limit_bytes=8 * GIB)
    limits = child_limits(cfg, wrapper_bytes=60 * MIB)
    assert limits.child_limit == 8 * GIB - 120 * MIB
    assert limits.memory_limit == limits.child_limit


def test_an_unmeasured_wrapper_and_fixed_sizing_keep_the_byte_amount(tmp_path: Path) -> None:
    cfg = _config(tmp_path, hard_limit_bytes=8 * GIB)
    assert child_limits(cfg, wrapper_bytes=0).child_limit == 8 * GIB - LLAMA_OVERHEAD_BYTES
    fixed = _config(tmp_path, hard_limit_bytes=8 * GIB, memory_limit_bytes=7 * GIB, sizing="fixed")
    limits = child_limits(fixed, wrapper_bytes=60 * MIB)
    assert (limits.memory_limit, limits.child_limit) == (7 * GIB, 8 * GIB - LLAMA_OVERHEAD_BYTES)

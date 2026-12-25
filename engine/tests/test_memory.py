from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest
import tiny_generic
import tiny_qwen
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache, make_prompt_cache

from silica_engine.memory import (
    ACTIVE_HIGH_WATERMARK,
    BUFFER_CACHE_MIN_BYTES,
    FOOTPRINT_HIGH_WATERMARK,
    KV_ALLOC_STEP_TOKENS,
    KV_BUDGET_CAP_BYTES,
    KV_BUDGET_FLOOR_BYTES,
    KV_TYPICAL_CONTEXT_TOKENS,
    MIB,
    SCRATCH_RESERVE_MIN_BYTES,
    SWAP_SAMPLE_INTERVAL_S,
    Ceilings,
    DeviceMemory,
    KvShape,
    MemoryConfigError,
    MemoryGovernor,
    MemoryPlan,
    Pressure,
    Reading,
    Sampled,
    SwapPolicy,
    SwapWatch,
    SystemPressure,
    Verdict,
    derive_kv_budget,
    padded_tokens,
    plan_memory,
    split_cache_bytes,
)

GIB = 1024**3
DEVICE = DeviceMemory(total_bytes=16 * GIB, recommended_working_set_bytes=12 * GIB)


def _plan(**overrides: object) -> MemoryPlan:
    params: dict[str, object] = {
        "model_bytes": 2 * GIB,
        "requested_limit": None,
        "default_fraction": 0.5,
        "requested_kv_budget": None,
        "requested_cache_ram": None,
        "cache_ram_fraction": 0.25,
    }
    params.update(overrides)
    return plan_memory(DEVICE, **params)  # type: ignore[arg-type]


# --- plan_memory -----------------------------------------------------------------------------


def test_default_limit_is_fraction_of_recommended_working_set() -> None:
    plan = _plan()
    assert plan.memory_limit_bytes == 6 * GIB
    assert plan.model_bytes == 2 * GIB
    assert plan.clamped is False


def test_default_plan_splits_limit_into_weights_scratch_and_kv() -> None:
    plan = _plan()
    scratch = int(6 * GIB * 0.10)
    assert plan.kv_budget_bytes == 6 * GIB - 2 * GIB - scratch
    assert plan.cache_ram_bytes == int(plan.kv_budget_bytes * 0.25)
    assert plan.buffer_cache_bytes == int(6 * GIB * 0.05)


def test_scratch_reserve_has_a_floor_for_small_limits() -> None:
    plan = _plan(requested_limit=3 * GIB, model_bytes=GIB)
    assert plan.kv_budget_bytes == 3 * GIB - GIB - SCRATCH_RESERVE_MIN_BYTES
    assert plan.buffer_cache_bytes == BUFFER_CACHE_MIN_BYTES


def test_explicit_limit_is_used() -> None:
    plan = _plan(requested_limit=8 * GIB)
    assert plan.memory_limit_bytes == 8 * GIB
    assert plan.clamped is False


def test_limit_above_working_set_is_clamped() -> None:
    plan = _plan(requested_limit=40 * GIB)
    assert plan.memory_limit_bytes == DEVICE.recommended_working_set_bytes
    assert plan.clamped is True


def test_limit_equal_to_working_set_is_not_clamped() -> None:
    plan = _plan(requested_limit=12 * GIB)
    assert plan.memory_limit_bytes == 12 * GIB
    assert plan.clamped is False


def test_explicit_kv_budget_below_available_is_kept() -> None:
    plan = _plan(requested_kv_budget=GIB)
    assert plan.kv_budget_bytes == GIB
    assert plan.cache_ram_bytes == int(GIB * 0.25)


def test_explicit_kv_budget_above_available_is_capped() -> None:
    capped = _plan(requested_kv_budget=100 * GIB)
    assert capped.kv_budget_bytes == _plan().kv_budget_bytes


def test_explicit_cache_ram_is_kept_within_kv_budget() -> None:
    plan = _plan(requested_kv_budget=GIB, requested_cache_ram=GIB // 2)
    assert plan.cache_ram_bytes == GIB // 2


def test_explicit_cache_ram_is_capped_by_kv_budget() -> None:
    plan = _plan(requested_kv_budget=GIB, requested_cache_ram=5 * GIB)
    assert plan.cache_ram_bytes == GIB


def test_model_too_big_raises() -> None:
    with pytest.raises(MemoryConfigError, match="cannot hold the model"):
        _plan(model_bytes=7 * GIB)


def test_model_exactly_filling_limit_leaves_no_room_for_scratch() -> None:
    with pytest.raises(MemoryConfigError):
        _plan(requested_limit=4 * GIB, model_bytes=4 * GIB)


def test_clamped_limit_is_what_decides_whether_the_model_fits() -> None:
    with pytest.raises(MemoryConfigError):
        _plan(requested_limit=100 * GIB, model_bytes=12 * GIB)


# --- padded_tokens ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        (0, 256),
        (1, 256),
        (255, 256),
        (256, 256),
        (257, 512),
        (512, 512),
        (513, 768),
    ],
)
def test_padded_tokens(length: int, expected: int) -> None:
    assert padded_tokens(length) == expected


# --- governor --------------------------------------------------------------------------------


class FakePressure:
    def __init__(self, level: Pressure = Pressure.NORMAL) -> None:
        self.current = level

    def level(self) -> Pressure:
        return self.current


KV_PER_TOKEN = 1000
BUDGET = 10_000_000
CACHE_RAM = 4_000_000
LIMIT = 100_000_000


@pytest.fixture
def pressure() -> FakePressure:
    return FakePressure()


@pytest.fixture
def governor(pressure: FakePressure) -> MemoryGovernor:
    plan = MemoryPlan(
        memory_limit_bytes=LIMIT,
        model_bytes=1,
        kv_budget_bytes=BUDGET,
        cache_ram_bytes=CACHE_RAM,
        buffer_cache_bytes=1,
        clamped=False,
    )
    return MemoryGovernor(plan, pressure, KV_PER_TOKEN)  # type: ignore[arg-type]


def _reading(
    *,
    lanes: int = 0,
    prefix: int = 0,
    active: int = 0,
    level: Pressure = Pressure.NORMAL,
    footprint: int = 0,
    swapped: int = 0,
) -> Reading:
    return Reading(
        lanes_bytes=lanes,
        prefix_ram_bytes=prefix,
        active_bytes=active,
        pressure=level,
        footprint_bytes=footprint,
        swapped_bytes=swapped,
    )


def test_reading_kv_used_is_lanes_plus_prefix() -> None:
    assert _reading(lanes=3, prefix=4).kv_used_bytes == 7


def test_governor_exposes_plan_and_budget(governor: MemoryGovernor) -> None:
    assert governor.kv_budget_bytes == BUDGET
    assert governor.plan.cache_ram_bytes == CACHE_RAM


def test_kv_bytes_per_token_is_at_least_one(pressure: FakePressure) -> None:
    plan = MemoryPlan(1, 1, BUDGET, 0, 1, False)
    assert MemoryGovernor(plan, pressure, 0).kv_bytes_per_token == 1  # type: ignore[arg-type]


def test_read_combines_inputs_with_live_pressure(
    governor: MemoryGovernor, pressure: FakePressure
) -> None:
    pressure.current = Pressure.WARNING
    reading = governor.read(lanes_bytes=11, prefix_ram_bytes=22, has_work=True)
    assert reading.lanes_bytes == 11
    assert reading.prefix_ram_bytes == 22
    assert reading.pressure is Pressure.WARNING
    assert reading.active_bytes >= 0


def test_lane_cost_pads_every_row_to_the_longest(governor: MemoryGovernor) -> None:
    assert governor.lane_cost_bytes(3, 300) == 3 * 512 * KV_PER_TOKEN
    assert governor.lane_cost_bytes(1, 1) == KV_ALLOC_STEP_TOKENS * KV_PER_TOKEN
    assert governor.lane_cost_bytes(0, 300) == 0


def test_max_tokens_alone_is_a_whole_number_of_steps(governor: MemoryGovernor) -> None:
    tokens = governor.max_tokens_alone()
    assert tokens == (BUDGET // (KV_PER_TOKEN * KV_ALLOC_STEP_TOKENS)) * KV_ALLOC_STEP_TOKENS
    assert tokens % KV_ALLOC_STEP_TOKENS == 0
    assert governor.lane_cost_bytes(1, tokens) <= BUDGET
    assert governor.lane_cost_bytes(1, tokens + 1) > BUDGET


def test_cache_target_is_cache_ram_when_room_is_plentiful(governor: MemoryGovernor) -> None:
    assert governor.cache_target_bytes(_reading(lanes=1_000_000)) == CACHE_RAM


def test_cache_target_shrinks_with_lane_usage(governor: MemoryGovernor) -> None:
    assert governor.cache_target_bytes(_reading(lanes=BUDGET - 1_000_000)) == 1_000_000


def test_cache_target_never_negative(governor: MemoryGovernor) -> None:
    assert governor.cache_target_bytes(_reading(lanes=BUDGET * 2)) == 0


@pytest.mark.parametrize("level", [Pressure.WARNING, Pressure.CRITICAL])
def test_cache_target_is_zero_under_system_pressure(
    governor: MemoryGovernor, level: Pressure
) -> None:
    assert governor.cache_target_bytes(_reading(level=level)) == 0


def test_assess_ok_when_everything_fits(governor: MemoryGovernor) -> None:
    reading = _reading(lanes=2_000_000, prefix=CACHE_RAM, active=LIMIT // 2)
    assert governor.assess(reading) is Verdict.OK


def test_assess_shrink_when_prefix_exceeds_cache_ram(governor: MemoryGovernor) -> None:
    assert governor.assess(_reading(prefix=CACHE_RAM + 1)) is Verdict.SHRINK_CACHE


def test_assess_shrink_when_lanes_squeeze_the_cache(governor: MemoryGovernor) -> None:
    reading = _reading(lanes=BUDGET - 1_000_000, prefix=2_000_000)
    assert governor.assess(reading) is Verdict.SHRINK_CACHE


def test_assess_shrink_under_warning_if_cache_is_populated(governor: MemoryGovernor) -> None:
    assert governor.assess(_reading(prefix=1, level=Pressure.WARNING)) is Verdict.SHRINK_CACHE


def test_assess_ok_under_warning_with_empty_cache(governor: MemoryGovernor) -> None:
    assert governor.assess(_reading(lanes=1_000_000, level=Pressure.WARNING)) is Verdict.OK


def test_assess_preempt_when_lanes_exceed_budget(governor: MemoryGovernor) -> None:
    assert governor.assess(_reading(lanes=BUDGET + 1)) is Verdict.PREEMPT


def test_assess_shrinks_cache_before_preempting(governor: MemoryGovernor) -> None:
    assert governor.assess(_reading(lanes=BUDGET + 1, prefix=1)) is Verdict.SHRINK_CACHE


def test_assess_preempt_when_critical_and_active_memory_is_high(
    governor: MemoryGovernor,
) -> None:
    active = int(LIMIT * ACTIVE_HIGH_WATERMARK) + 1
    reading = _reading(lanes=1_000_000, active=active, level=Pressure.CRITICAL)
    assert governor.assess(reading) is Verdict.PREEMPT


def test_assess_ok_when_critical_but_active_memory_is_low(governor: MemoryGovernor) -> None:
    reading = _reading(lanes=1_000_000, active=LIMIT // 2, level=Pressure.CRITICAL)
    assert governor.assess(reading) is Verdict.OK


def test_assess_high_active_memory_alone_is_tolerated_without_critical_pressure(
    governor: MemoryGovernor,
) -> None:
    active = int(LIMIT * ACTIVE_HIGH_WATERMARK) + 1
    assert governor.assess(_reading(active=active)) is Verdict.OK
    assert governor.assess(_reading(active=active, level=Pressure.WARNING)) is Verdict.OK


@pytest.mark.parametrize(
    ("level", "allowed"),
    [(Pressure.NORMAL, True), (Pressure.WARNING, True), (Pressure.CRITICAL, False)],
)
def test_admission_allowed(governor: MemoryGovernor, level: Pressure, allowed: bool) -> None:
    assert governor.admission_allowed(_reading(level=level)) is allowed


# --- real system -----------------------------------------------------------------------------


def test_system_pressure_smoke() -> None:
    assert SystemPressure().level() in set(Pressure)


def test_device_memory_detect_smoke() -> None:
    device = DeviceMemory.detect()
    assert device.total_bytes > 1024 * MIB
    assert 0 < device.recommended_working_set_bytes <= device.total_bytes


# --- process ceilings ------------------------------------------------------------------------

HARD = 200_000_000
SWAP = 5_000_000


class FakeProcess:
    def __init__(self, footprint: int) -> None:
        self.footprint = footprint

    def footprint_bytes(self) -> int:
        return self.footprint


class FakeSwap:
    def __init__(self, growth: int) -> None:
        self.growth = growth

    def read(self) -> int:
        return self.growth


def _capped(
    pressure: FakePressure,
    process: FakeProcess | None = None,
    swap: FakeSwap | None = None,
    swap_sample_interval_s: float = SWAP_SAMPLE_INTERVAL_S,
) -> MemoryGovernor:
    plan = MemoryPlan(LIMIT, 1, BUDGET, CACHE_RAM, 1, False)
    return MemoryGovernor(
        plan,  # type: ignore[arg-type]
        pressure,  # type: ignore[arg-type]
        KV_PER_TOKEN,
        ceilings=Ceilings(hard_limit_bytes=HARD, swap_limit_bytes=SWAP),
        process=process,  # type: ignore[arg-type]
        swap=swap,  # type: ignore[arg-type]
        swap_sample_interval_s=swap_sample_interval_s,
    )


def test_governor_without_ceilings_never_sheds(governor: MemoryGovernor) -> None:
    reading = _reading(footprint=10**12, swapped=10**12)
    assert governor.ceilings == Ceilings()
    assert governor.must_shed(reading) is False
    assert governor.admission_allowed(reading) is True


def test_read_reports_what_the_process_is_charged_for(pressure: FakePressure) -> None:
    reading = _capped(pressure, FakeProcess(123), FakeSwap(45)).read(
        lanes_bytes=1, prefix_ram_bytes=2, has_work=True
    )
    assert (reading.footprint_bytes, reading.swapped_bytes) == (123, 0)
    assert reading.system_swapped_bytes == 45


def test_read_without_probes_reports_zero(pressure: FakePressure) -> None:
    reading = _capped(pressure).read(lanes_bytes=1, prefix_ram_bytes=2, has_work=True)
    assert (reading.footprint_bytes, reading.swapped_bytes) == (0, 0)


def test_swap_at_the_limit_is_still_allowed(pressure: FakePressure) -> None:
    capped = _capped(pressure)
    assert capped.over_swap(_reading(swapped=SWAP)) is False
    assert capped.over_swap(_reading(swapped=SWAP + 1)) is True


def test_footprint_watermark_is_below_the_kill_line(pressure: FakePressure) -> None:
    capped = _capped(pressure)
    line = int(HARD * FOOTPRINT_HIGH_WATERMARK)
    assert capped.near_hard_limit(_reading(footprint=line)) is False
    assert capped.near_hard_limit(_reading(footprint=line + 1)) is True


@pytest.mark.parametrize("field", ["footprint", "swapped"])
def test_at_a_ceiling_the_cache_is_dropped_and_admission_stops(
    pressure: FakePressure, field: str
) -> None:
    capped = _capped(pressure)
    reading = _reading(lanes=1000, **{field: HARD})
    assert capped.must_shed(reading) is True
    assert capped.cache_target_bytes(reading) == 0
    assert capped.admission_allowed(reading) is False
    assert capped.assess(reading) is Verdict.PREEMPT


def test_at_a_ceiling_the_prefix_cache_goes_first(pressure: FakePressure) -> None:
    capped = _capped(pressure)
    assert capped.assess(_reading(prefix=1, swapped=SWAP + 1)) is Verdict.SHRINK_CACHE


def test_zero_ceilings_are_not_checked(pressure: FakePressure) -> None:
    plan = MemoryPlan(LIMIT, 1, BUDGET, CACHE_RAM, 1, False)
    free = MemoryGovernor(plan, pressure, KV_PER_TOKEN, ceilings=Ceilings(0, 0))  # type: ignore[arg-type]
    assert free.must_shed(_reading(footprint=10**12, swapped=10**12)) is False


def test_swap_watch_expires_only_after_the_grace_period() -> None:
    watch = SwapWatch(grace_s=10.0)
    assert watch.expired(True, now=100.0) is False
    assert watch.expired(True, now=109.9) is False
    assert watch.expired(True, now=110.0) is True


def test_swap_watch_starts_over_when_the_process_recovers() -> None:
    watch = SwapWatch(grace_s=10.0)
    assert watch.expired(True, now=100.0) is False
    assert watch.expired(False, now=105.0) is False
    assert watch.expired(True, now=111.0) is False
    assert watch.expired(True, now=121.0) is True


class StepClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class CountingSwap:
    def __init__(self) -> None:
        self.calls = 0
        self.growth = 0

    def read(self) -> int:
        self.calls += 1
        return self.growth


def test_sampled_reads_once_per_interval() -> None:
    clock = StepClock()
    swap = CountingSwap()
    sampled = Sampled(swap.read, 0.1, clock)
    swap.growth = 5
    assert sampled.read() == 5
    swap.growth = 9
    clock.now = 0.099
    assert sampled.read() == 5
    assert swap.calls == 1
    clock.now = 0.1
    assert sampled.read() == 9
    assert swap.calls == 2


def test_governor_polls_swap_on_the_timer_not_per_reading(pressure: FakePressure) -> None:
    clock = StepClock()
    swap = CountingSwap()
    plan = MemoryPlan(LIMIT, 1, BUDGET, CACHE_RAM, 1, False)
    governor = MemoryGovernor(
        plan,  # type: ignore[arg-type]
        pressure,  # type: ignore[arg-type]
        KV_PER_TOKEN,
        ceilings=Ceilings(swap_limit_bytes=SWAP),
        swap=swap,  # type: ignore[arg-type]
        clock=clock,
    )
    for _ in range(50):
        governor.read(lanes_bytes=1, prefix_ram_bytes=2, has_work=True)
    assert swap.calls == 1
    swap.growth = SWAP + 1
    clock.now = SWAP_SAMPLE_INTERVAL_S
    reading = governor.read(lanes_bytes=1, prefix_ram_bytes=2, has_work=True)
    assert swap.calls == 2
    assert governor.over_swap(reading) is True


# --- KV accounting and default budget ---------------------------------------------------------


def _kv(tokens: int, heads: int = 2) -> KVCache:
    cache = KVCache()
    cache.update_and_fetch(mx.zeros((1, heads, tokens, 8)), mx.zeros((1, heads, tokens, 8)))
    return cache


def _gdn_state() -> ArraysCache:
    cache = ArraysCache(2)
    cache[0] = mx.zeros((1, 3, 64))
    cache[1] = mx.zeros((1, 4, 16, 16))
    return cache


def test_dense_model_costs_only_per_token() -> None:
    cache: list[Any] = [_kv(256), _kv(256)]
    per_token, per_seq = split_cache_bytes(cache, 256)
    assert per_token == 2 * 2 * 2 * 8 * 4  # layers x (k, v) x heads x dim x float32
    assert per_seq == 0


def test_recurrent_layers_are_a_per_sequence_cost_not_a_per_token_one() -> None:
    state = _gdn_state()
    cache: list[Any] = [_kv(256), state, state]
    per_token, per_seq = split_cache_bytes(cache, 256)
    assert per_token == 2 * 2 * 8 * 4
    assert per_seq == 2 * state.nbytes
    assert split_cache_bytes(cache, 256)[1] == split_cache_bytes([_kv(512), state, state], 512)[1]


def test_a_sliding_window_costs_its_full_window_per_sequence() -> None:
    window = RotatingKVCache(max_size=1024)
    window.update_and_fetch(mx.zeros((1, 2, 256, 8)), mx.zeros((1, 2, 256, 8)))
    per_token, per_seq = split_cache_bytes([window], 256)
    assert per_token == 0
    assert per_seq == 2 * 2 * 8 * 4 * 1024


def _governor(plan: MemoryPlan, per_token: int, state: int) -> MemoryGovernor:
    return MemoryGovernor(plan, SystemPressure(), per_token, state_bytes_per_seq=state)


def test_state_is_charged_once_per_sequence_and_the_context_per_token() -> None:
    plan = _plan(requested_kv_budget=GIB)
    governor = _governor(plan, 1000, 5_000_000)
    assert governor.lane_cost_bytes(3, 256) == 3 * (256 * 1000 + 5_000_000)
    assert governor.lane_cost_bytes(3, 512) - governor.lane_cost_bytes(3, 256) == 3 * 256 * 1000


def test_the_longest_lone_sequence_reflects_the_real_context_of_a_hybrid_model() -> None:
    plan = _plan(requested_kv_budget=GIB)
    hybrid = _governor(plan, 20 * 1024, 64 * MIB)
    wrong = _governor(plan, 265 * 1024, 0)
    assert hybrid.max_tokens_alone() > 8 * wrong.max_tokens_alone()
    assert hybrid.max_tokens_alone() * 20 * 1024 + 64 * MIB <= GIB


def test_a_state_larger_than_the_budget_leaves_no_room_for_tokens() -> None:
    plan = _plan(requested_kv_budget=256 * MIB)
    assert _governor(plan, 1024, 512 * MIB).max_tokens_alone() == 0


def _shape(per_token: int, state: int, seqs: int, length: int) -> KvShape:
    return KvShape(per_token, state, seqs, length)


def test_default_budget_is_every_slot_at_a_typical_context() -> None:
    shape = _shape(20 * 1024, 64 * MIB, 32, 262_144)
    expected = 32 * (KV_TYPICAL_CONTEXT_TOKENS * 20 * 1024 + 64 * MIB)
    assert derive_kv_budget(shape, 44 * GIB) == min(expected, KV_BUDGET_CAP_BYTES)


def test_default_budget_uses_the_model_context_when_it_is_shorter() -> None:
    shape = _shape(1024, 0, 4, 2048)
    assert derive_kv_budget(shape, 44 * GIB) == KV_BUDGET_FLOOR_BYTES
    shape = _shape(1024 * 1024, 0, 4, 2048)
    assert derive_kv_budget(shape, 44 * GIB) == 4 * 2048 * 1024 * 1024


def test_default_budget_is_capped_by_a_quarter_of_the_memory_limit() -> None:
    shape = _shape(144 * 1024, 0, 32, 40_960)
    assert derive_kv_budget(shape, 4 * GIB) == GIB
    assert derive_kv_budget(shape, 44 * GIB) == KV_BUDGET_CAP_BYTES


def test_plan_uses_the_derived_budget_when_none_is_requested() -> None:
    shape = _shape(256 * 1024, 0, 2, 1024)
    plan = _plan(default_kv_shape=shape)
    assert plan.kv_budget_bytes == 512 * MIB
    assert plan.cache_ram_bytes == int(plan.kv_budget_bytes * 0.25)


def test_requested_budget_beats_the_derived_one() -> None:
    shape = _shape(1024 * 1024, 0, 2, 1024)
    assert _plan(default_kv_shape=shape, requested_kv_budget=GIB // 2).kv_budget_bytes == GIB // 2


def test_derived_budget_never_exceeds_what_is_available() -> None:
    plan = _plan(default_kv_shape=_shape(10**9, 0, 32, 8192))
    assert plan.kv_budget_bytes <= 6 * GIB - 2 * GIB - int(6 * GIB * 0.10)


def _probed(model: Any) -> tuple[int, int]:
    cache = make_prompt_cache(model)
    model(mx.zeros((1, KV_ALLOC_STEP_TOKENS), dtype=mx.int32), cache=cache)
    mx.eval([entry.state for entry in cache])
    return split_cache_bytes(cache, KV_ALLOC_STEP_TOKENS)


def test_probe_of_a_dense_model_has_no_sequence_state() -> None:
    per_token, per_seq = _probed(tiny_generic.build_model("llama", bits=None, dtype=mx.float32))
    assert per_token > 0
    assert per_seq == 0


def test_probe_of_a_model_with_recurrent_layers_separates_the_state() -> None:
    per_token, per_seq = _probed(tiny_qwen.build_model("qwen3_5_moe", dtype=mx.float32))
    assert per_seq > 0
    assert per_token > 0
    assert per_seq > 4 * per_token  # the old per-token figure would have folded this in


# --- swap policy -------------------------------------------------------------------------------


def test_an_idle_engine_is_never_held_to_the_swap_limit() -> None:
    policy = SwapPolicy()
    assert not policy.over(_reading(swapped=5 * GIB), limit_bytes=GIB, has_work=False)
    assert not policy.over(_reading(swapped=9 * GIB), limit_bytes=GIB, has_work=False)


def test_growth_during_work_counts_from_the_idle_baseline() -> None:
    policy = SwapPolicy()
    policy.over(_reading(swapped=5 * GIB), limit_bytes=GIB, has_work=False)
    assert not policy.over(_reading(swapped=5 * GIB + GIB), limit_bytes=GIB, has_work=True)
    assert policy.over(_reading(swapped=5 * GIB + GIB + 1), limit_bytes=GIB, has_work=True)


def test_an_idle_engine_whose_own_footprint_grew_is_held_to_the_limit() -> None:
    policy = SwapPolicy()
    policy.over(_reading(footprint=GIB, swapped=0), limit_bytes=GIB, has_work=False)
    grown = _reading(footprint=3 * GIB, swapped=2 * GIB)
    assert policy.over(grown, limit_bytes=GIB, has_work=False)


def test_a_zero_limit_disables_the_swap_check() -> None:
    assert not SwapPolicy().over(_reading(swapped=10**12), limit_bytes=0, has_work=True)


def test_a_reading_carries_the_net_swap_and_keeps_the_system_figure(
    pressure: FakePressure,
) -> None:
    governor = _capped(pressure, FakeProcess(123), FakeSwap(45))
    idle = governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=False)
    assert (idle.swapped_bytes, idle.system_swapped_bytes) == (0, 45)
    busy = governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    assert (busy.swapped_bytes, busy.system_swapped_bytes) == (0, 45)


def test_swap_counted_stays_within_the_own_footprint_growth_while_it_is_flat() -> None:
    policy = SwapPolicy()
    policy.net(_reading(footprint=4 * GIB, swapped=0), has_work=False)
    flat = _reading(footprint=4 * GIB, swapped=50 * GIB)
    assert policy.net(flat, has_work=True) == 0
    assert not policy.over(flat, limit_bytes=GIB, has_work=True)


def test_swap_is_charged_in_full_when_the_engine_grew_as_much_as_the_swap() -> None:
    policy = SwapPolicy()
    policy.net(_reading(footprint=4 * GIB, swapped=0), has_work=False)
    grown = _reading(footprint=4 * GIB + 3 * GIB, swapped=2 * GIB)
    assert policy.over(grown, limit_bytes=GIB, has_work=True)
    assert policy.net(grown, has_work=True) == 2 * GIB


def test_swap_counted_equals_the_own_growth_when_that_is_below_the_system_growth() -> None:
    policy = SwapPolicy()
    policy.net(_reading(footprint=4 * GIB, swapped=0), has_work=False)
    reading = _reading(footprint=4 * GIB + GIB // 4, swapped=9 * GIB)
    assert policy.net(reading, has_work=True) == GIB // 4


def test_a_first_reading_under_work_is_the_footprint_baseline() -> None:
    policy = SwapPolicy()
    assert policy.net(_reading(footprint=8 * GIB, swapped=10 * GIB), has_work=True) == 0
    later = _reading(footprint=8 * GIB + GIB // 2, swapped=10 * GIB)
    assert policy.net(later, has_work=True) == GIB // 2


def test_a_falling_footprint_counts_nothing_and_an_idle_reading_rebases_to_it() -> None:
    policy = SwapPolicy()
    policy.net(_reading(footprint=8 * GIB, swapped=0), has_work=False)
    assert policy.net(_reading(footprint=2 * GIB, swapped=5 * GIB), has_work=True) == 0
    assert policy.net(_reading(footprint=2 * GIB, swapped=5 * GIB), has_work=False) == 0
    regrown = _reading(footprint=2 * GIB + GIB // 2, swapped=9 * GIB)
    assert policy.net(regrown, has_work=True) == GIB // 2


def test_memory_regrown_after_a_fall_under_work_still_counts() -> None:
    policy = SwapPolicy()
    policy.net(_reading(footprint=8 * GIB, swapped=0), has_work=False)
    policy.net(_reading(footprint=2 * GIB, swapped=0), has_work=True)
    regrown = _reading(footprint=8 * GIB, swapped=3 * GIB)
    assert policy.net(regrown, has_work=True) == 3 * GIB


def test_the_governor_counts_foreign_swap_only_up_to_its_own_growth(
    pressure: FakePressure,
) -> None:
    process, swap = FakeProcess(HARD // 4), FakeSwap(0)
    governor = _capped(pressure, process, swap, swap_sample_interval_s=0.0)
    governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=False)
    swap.growth = 50 * GIB
    flat = governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    assert (flat.swapped_bytes, flat.system_swapped_bytes) == (0, 50 * GIB)
    assert governor.admission_allowed(flat)
    process.footprint = HARD // 4 + SWAP + 1
    grown = governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=True)
    assert grown.swapped_bytes == SWAP + 1
    assert not governor.admission_allowed(grown)

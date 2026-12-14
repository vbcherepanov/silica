"""The governor keeps the KV budget inside the hard limit and bounds one prefill pass."""

from __future__ import annotations

import pytest

from silica_engine.memory import (
    ACTIVATION_RESERVE_FRACTION,
    ACTIVATION_RESERVE_PASS_SHARE,
    ACTIVATION_SAFETY_FACTOR,
    MIN_PREFILL_PASS_TOKENS,
    STREAM_LAYER_COPIES,
    UNBOUNDED_BYTES,
    Ceilings,
    MemoryConfigError,
    MemoryGovernor,
    MemoryPlan,
    Pressure,
    ProcessCosts,
    Reading,
)
from silica_engine.prefix_cache import PrefixCache

GIB = 1024**3
HARD = 19 * GIB
KV_PER_TOKEN = 147_456
PLANNED_BUDGET = 11 * GIB
BASELINE = 6 * GIB
BUFFER_CACHE = 1 * GIB
LAYERS = 36
ACTIVATION = 300_000
STATE_PER_SEQ = 64 * 1024 * 1024


class Calm:
    def level(self) -> Pressure:
        return Pressure.NORMAL


def _plan() -> MemoryPlan:
    return MemoryPlan(
        memory_limit_bytes=HARD - GIB,
        model_bytes=4 * GIB,
        kv_budget_bytes=PLANNED_BUDGET,
        cache_ram_bytes=2 * GIB,
        buffer_cache_bytes=BUFFER_CACHE,
        clamped=False,
    )


def _governor(
    *, hard: int = HARD, baseline: int = BASELINE, activation: int = ACTIVATION, state: int = 0
) -> MemoryGovernor:
    return MemoryGovernor(
        _plan(),
        Calm(),  # type: ignore[arg-type]
        KV_PER_TOKEN,
        state_bytes_per_seq=state,
        costs=ProcessCosts(
            baseline_bytes=baseline, kv_layers=LAYERS, activation_bytes_per_token=activation
        ),
        ceilings=Ceilings(hard_limit_bytes=hard),
    )


def test_the_budget_is_cut_to_what_the_hard_limit_leaves() -> None:
    governor = _governor()
    assert governor.kv_budget_bytes < PLANNED_BUDGET
    budget = governor.kv_budget_bytes
    transient = STREAM_LAYER_COPIES * budget // LAYERS
    worst = BASELINE + BUFFER_CACHE + budget + transient + governor.activation_reserve_bytes
    assert worst < HARD


def test_a_roomy_limit_keeps_the_planned_budget() -> None:
    assert _governor(hard=64 * GIB).kv_budget_bytes == PLANNED_BUDGET


def test_without_a_baseline_or_a_hard_limit_the_plan_stands() -> None:
    assert _governor(baseline=0).kv_budget_bytes == PLANNED_BUDGET
    assert _governor(hard=0).kv_budget_bytes == PLANNED_BUDGET


def test_a_limit_the_engine_does_not_fit_in_is_refused() -> None:
    with pytest.raises(MemoryConfigError, match="leaves no room for KV"):
        _governor(baseline=HARD)


def test_a_pass_is_bounded_by_the_activation_reserve() -> None:
    governor = _governor()
    reserve = int(HARD * ACTIVATION_RESERVE_FRACTION)
    expected = int(reserve * ACTIVATION_RESERVE_PASS_SHARE) // (
        ACTIVATION * ACTIVATION_SAFETY_FACTOR
    )
    assert governor.max_prefill_pass_tokens() == expected


def test_a_pass_always_may_process_a_minimum() -> None:
    assert _governor(activation=HARD).max_prefill_pass_tokens() == MIN_PREFILL_PASS_TOKENS


def test_a_pass_is_unbounded_without_a_measured_cost_or_a_limit() -> None:
    assert _governor(activation=0).max_prefill_pass_tokens() is None
    assert _governor(hard=0).max_prefill_pass_tokens() is None


def test_an_entry_costs_its_kv_and_the_recurrent_state() -> None:
    governor = _governor(state=STATE_PER_SEQ)
    assert governor.entry_bytes(1000) == 1000 * KV_PER_TOKEN + STATE_PER_SEQ


def _cache(ram: int, min_tokens: int = 64) -> PrefixCache:
    return PrefixCache(ram_cap_bytes=ram, min_tokens=min_tokens, disk_dir=None, disk_cap_bytes=0)


def test_a_short_sequence_is_not_taken_out_of_its_batch() -> None:
    assert not _cache(GIB).can_take(10, 1000)


def test_an_entry_that_fits_the_ram_cap_is_taken() -> None:
    assert _cache(GIB).can_take(100, GIB)


def test_an_entry_larger_than_the_ram_cap_is_not_taken_without_a_disk() -> None:
    assert not _cache(GIB).can_take(100, GIB + 1)


def _reading(footprint: int, lanes: int = 0) -> Reading:
    return Reading(
        lanes_bytes=lanes,
        prefix_ram_bytes=0,
        active_bytes=0,
        pressure=Pressure.NORMAL,
        footprint_bytes=footprint,
        swapped_bytes=0,
    )


def test_an_idle_engine_may_prefill_far_more_than_the_fixed_reserve() -> None:
    governor = _governor()
    floor = governor.max_prefill_pass_tokens()
    assert floor is not None
    assert governor.prefill_pass_tokens(_reading(BASELINE), 0) > 4 * floor


def test_a_pass_shrinks_to_the_reserve_as_the_footprint_fills_up() -> None:
    governor = _governor()
    assert governor.prefill_pass_tokens(_reading(HARD), 0) == governor.max_prefill_pass_tokens()


def test_the_rebuild_transient_of_the_lanes_is_taken_out_of_the_room() -> None:
    governor = _governor()
    free = governor.prefill_pass_tokens(_reading(BASELINE), 0)
    loaded = governor.prefill_pass_tokens(_reading(BASELINE, lanes=8 * GIB), 8 * GIB)
    assert loaded < free


def test_without_a_footprint_reading_the_fixed_reserve_stands() -> None:
    governor = _governor()
    assert governor.prefill_pass_tokens(_reading(0), 0) == governor.max_prefill_pass_tokens()


def test_lanes_about_to_fill_up_leave_less_room_than_their_current_size_does() -> None:
    governor = _governor()
    now = governor.prefill_pass_tokens(_reading(BASELINE, lanes=GIB), GIB)
    later = governor.prefill_pass_tokens(_reading(BASELINE, lanes=GIB), 10 * GIB)
    assert later < now


def test_an_idle_engine_may_copy_many_finished_rows_out_of_its_lanes() -> None:
    governor = _governor()
    assert (
        governor.extract_room_bytes(_reading(BASELINE), 0) > 4 * governor.activation_reserve_bytes
    )


def test_a_full_engine_may_copy_out_what_the_reserve_leaves_its_prompt_passes() -> None:
    governor = _governor()
    reserve = governor.activation_reserve_bytes
    copies = governor.extract_room_bytes(_reading(HARD), 0)
    assert 0 < copies < reserve
    assert _governor(hard=0).extract_room_bytes(_reading(BASELINE), 0) == UNBOUNDED_BYTES


def test_cache_hits_may_take_what_is_left_after_the_activation_reserve() -> None:
    governor = _governor()
    idle = governor.load_room_bytes(_reading(BASELINE), 0)
    assert idle > governor.activation_reserve_bytes
    assert (
        idle
        == governor.extract_room_bytes(_reading(BASELINE), 0) - governor.activation_reserve_bytes
    )
    assert governor.load_room_bytes(_reading(HARD), 0) == 0
    assert _governor(hard=0).load_room_bytes(_reading(BASELINE), 0) == UNBOUNDED_BYTES


def test_a_prompt_pass_costs_its_tokens_times_the_activation_estimate() -> None:
    governor = _governor()
    assert governor.prefill_activation_bytes(0) == 0
    assert governor.prefill_activation_bytes(2000) == 2 * governor.prefill_activation_bytes(1000)
    assert governor.prefill_activation_bytes(1000) > 0


def test_a_pass_and_the_copies_of_one_step_share_the_reserve_when_memory_is_tight() -> None:
    governor = _governor()
    reading = _reading(HARD)
    tokens = governor.prefill_pass_tokens(reading, 0)
    assert tokens is not None
    pass_bytes = governor.prefill_activation_bytes(tokens)
    copies = governor.extract_room_bytes(reading, 0, pass_bytes)
    assert copies > 0
    assert pass_bytes + copies <= governor.activation_reserve_bytes


def test_a_pass_and_the_copies_of_one_step_share_the_headroom_when_there_is_some() -> None:
    governor = _governor()
    reading = _reading(BASELINE)
    headroom = governor.extract_room_bytes(reading, 0)
    tokens = governor.prefill_pass_tokens(reading, 0)
    assert tokens is not None
    pass_bytes = governor.prefill_activation_bytes(tokens)
    assert pass_bytes > governor.activation_reserve_bytes
    assert pass_bytes + governor.extract_room_bytes(reading, 0, pass_bytes) <= headroom

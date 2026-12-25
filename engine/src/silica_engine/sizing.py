"""Sizes derived from the machine, the model and measurements instead of fixed byte amounts.

`granted_kv` is the contract with the gateway: both sides compute the KV budget an engine grants
under a hard limit with the same integer arithmetic, pinned by `docs/sizing-vectors.json`.

Rounding: every quantity is a whole number of bytes. A share `n/d` of `x` is `x * n // d`
(floor), each share is floored on its own before the shares are added, and the division by
`1 + STREAM_LAYER_COPIES / kv_layers` is `room * kv_layers // (kv_layers + STREAM_LAYER_COPIES)`.
No floating point is involved.

This module must stay importable without MLX: the configuration uses it before the ceiling is
installed.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Final, Protocol


@dataclass(frozen=True, slots=True)
class Share:
    """A rational share `numerator / denominator`, applied with floor division."""

    numerator: int
    denominator: int

    def of(self, amount: int) -> int:
        return amount * self.numerator // self.denominator


class Sizing(enum.StrEnum):
    """`auto` derives every amount; `fixed` keeps the byte amounts measured on a 64 GB machine."""

    AUTO = "auto"
    FIXED = "fixed"


SIZING_MODES: Final = tuple(mode.value for mode in Sizing)
DEFAULT_SIZING: Final = Sizing.AUTO

# The process outgrows the footprint it has right after its imports (tokenizers, guides, Metal
# command buffers): the MLX limit leaves this many times the measured runtime free.
RUNTIME_GROWTH_FACTOR: Final = 2
# Shares of the hard limit kept free of weights and KV (see `memory`).
FOOTPRINT_MARGIN: Final = Share(3, 100)
ACTIVATION_RESERVE: Final = Share(4, 100)
# Shares of the MLX limit.
BUFFER_CACHE: Final = Share(5, 100)
SCRATCH_RESERVE: Final = Share(10, 100)
KV_BUDGET_LIMIT: Final = Share(25, 100)
# A batch operation holds the layer being replaced and its successor together.
STREAM_LAYER_COPIES: Final = 2
# The smallest KV budget worth planning: one sequence of this many tokens.
KV_FLOOR_TOKENS: Final = 1024

# The idle footprint expected of weights that were never loaded: the gateway's prior.
BASELINE_PRIOR: Final = Share(105, 100)
# Expert offload: the share of the room left by the resident weights that a derived KV budget may
# take; the expert cache gets the rest.
OFFLOAD_KV_SHARE: Final = Share(1, 4)

# Machine-scaled amounts; each lands on the former fixed value on a 64 GiB machine.
SWAP_LIMIT: Final = Share(1, 64)  # of physical memory
CEILING_SLACK: Final = Share(1, 64)  # of physical memory, least looseness of a standby ceiling
CEILING_SLACK_MAX: Final = Share(1, 32)  # of physical memory, most looseness
CEILING_SLACK_FACTOR: Final = Share(5, 4)  # of the wanted hard limit
PREFETCH_MAX: Final = Share(1, 16)  # of physical memory
IDLE_SLACK: Final = Share(1, 256)  # of the hard limit
OUTBOX_MAX: Final = Share(1, 2)  # of the measured runtime footprint


def mlx_limit(hard: int, runtime: int) -> int:
    """The MLX memory limit of an engine with `hard` bytes of ceiling and `runtime` bytes of
    footprint before its weights are read."""
    return hard - RUNTIME_GROWTH_FACTOR * runtime


def reserve_bytes(hard: int, limit: int, working_floor: int = 0) -> int:
    """What stays free of weights and KV under the hard limit: margin, activations and the MLX
    buffer cache, or the calibrated working memory when that is larger."""
    own = FOOTPRINT_MARGIN.of(hard) + ACTIVATION_RESERVE.of(hard) + BUFFER_CACHE.of(limit)
    return max(own, working_floor)


def kv_under_hard(hard: int, baseline: int, reserve: int, kv_layers: int) -> int:
    """KV that fits under the hard limit next to the loaded engine, its reserve and the
    transient of rebuilding a lane layer by layer. May be negative."""
    room = hard - baseline - reserve
    if kv_layers <= 0:
        return room
    return room * kv_layers // (kv_layers + STREAM_LAYER_COPIES)


def kv_under_limit(limit: int, weights: int) -> int:
    """KV the MLX limit leaves after the weights and the scratch share. May be negative."""
    return limit - weights - SCRATCH_RESERVE.of(limit)


def kv_room(
    *,
    hard: int,
    weights: int,
    baseline: int,
    runtime: int,
    kv_layers: int,
    working_floor: int = 0,
) -> int:
    """KV that fits under `hard`; negative when the limit does not hold the idle engine."""
    limit = mlx_limit(hard, runtime)
    reserve = reserve_bytes(hard, limit, working_floor)
    return min(kv_under_hard(hard, baseline, reserve, kv_layers), kv_under_limit(limit, weights))


def granted_kv(
    *,
    hard: int,
    weights: int,
    baseline: int,
    runtime: int,
    kv_layers: int,
    working_floor: int = 0,
) -> int:
    """The most KV an engine grants under `hard`, whatever budget it is asked for."""
    return max(
        0,
        kv_room(
            hard=hard,
            weights=weights,
            baseline=baseline,
            runtime=runtime,
            kv_layers=kv_layers,
            working_floor=working_floor,
        ),
    )


def kv_floor(kv_bytes_per_token: int, state_bytes_per_seq: int) -> int:
    """The smallest derived KV budget; 0 when the cost of a token is not known."""
    if kv_bytes_per_token <= 0:
        return 0
    return state_bytes_per_seq + KV_FLOOR_TOKENS * kv_bytes_per_token


def swap_limit(physical: int) -> int:
    return SWAP_LIMIT.of(physical)


def ceiling_slack(wanted: int, physical: int) -> int:
    """How far above a model's hard limit a standby's kernel ceiling may sit."""
    looseness = max(CEILING_SLACK_FACTOR.of(wanted) - wanted, CEILING_SLACK.of(physical))
    return min(looseness, CEILING_SLACK_MAX.of(physical))


def prefetch_max(weights: int, physical: int) -> int:
    return min(weights, PREFETCH_MAX.of(physical))


def idle_slack(hard: int) -> int:
    return IDLE_SLACK.of(hard)


def outbox_max(runtime: int) -> int:
    return OUTBOX_MAX.of(runtime)


def expected_baseline(weights: int, runtime: int) -> int:
    """The idle footprint expected of an engine whose weights were never loaded."""
    return BASELINE_PRIOR.of(weights) + runtime


class Offload(enum.StrEnum):
    """Whether the experts of a mixture-of-experts model stay on disk behind a cache in memory.

    `auto` turns it on only for a model that does not fit under its limit with the smallest KV
    budget; `on` and `off` are the caller's word.
    """

    AUTO = "auto"
    ON = "on"
    OFF = "off"


OFFLOAD_MODES: Final = tuple(mode.value for mode in Offload)
DEFAULT_OFFLOAD: Final = Offload.AUTO


class ExpertShape(Protocol):
    """The experts of a model as its weight files lay them out (`offload.layout.ExpertLayout`)."""

    @property
    def experts_bytes(self) -> int: ...
    @property
    def expert_bytes(self) -> int: ...
    @property
    def layers(self) -> int: ...
    @property
    def experts(self) -> int: ...
    @property
    def experts_per_token(self) -> int: ...
    @property
    def resident_bytes(self) -> int: ...


class OffloadError(ValueError):
    """Expert offload was asked for and cannot be had."""


def expert_cache_floor(
    *, expert_bytes: int, layers: int, experts: int, experts_per_token: int, rows_per_step: int
) -> int:
    """The smallest expert cache a model runs with: what one step of `rows_per_step` rows touches
    in every layer, plus the experts of one whole layer for a prompt pass."""
    per_layer = min(experts, experts_per_token * max(rows_per_step, 1))
    return (layers * per_layer + experts) * expert_bytes


def expert_cache_bytes(
    *,
    hard: int,
    resident: int,
    baseline: int,
    runtime: int,
    kv_layers: int,
    kv: int,
    experts_bytes: int,
    working_floor: int = 0,
) -> int:
    """The largest expert cache under `hard` that still leaves a KV budget of `kv`.

    `resident` is the weights that stay in memory and `baseline` the idle footprint of the engine
    without the cache. An engine whose weights are `resident` plus the result and whose idle
    footprint is `baseline` plus the result grants at least `kv` by `granted_kv`. Never more
    than `experts_bytes`, never below 0.
    """
    limit = mlx_limit(hard, runtime)
    reserve = reserve_bytes(hard, limit, working_floor)
    kv_under = kv
    if kv_layers > 0:
        kv_under = -(-kv * (kv_layers + STREAM_LAYER_COPIES) // kv_layers)
    under_hard = hard - baseline - reserve - kv_under
    under_limit = limit - resident - SCRATCH_RESERVE.of(limit) - kv
    return max(0, min(under_hard, under_limit, experts_bytes))


def expert_slots(cache_bytes: int, *, expert_bytes: int, layers: int, experts: int) -> int:
    """Experts per layer a cache of `cache_bytes` holds when every layer gets the same share."""
    if expert_bytes <= 0 or layers <= 0:
        return 0
    return min(experts, cache_bytes // (layers * expert_bytes))


def expert_rows(
    cache_bytes: int,
    *,
    wanted: int,
    expert_bytes: int,
    layers: int,
    experts: int,
    experts_per_token: int,
) -> int:
    """How many of the `wanted` token rows one step may hold with this cache: every layer keeps
    the experts of that many rows next to one whole layer of experts. A cache that holds every
    expert takes any number; 0 means the cache is below the floor."""
    if expert_bytes <= 0 or layers <= 0 or experts_per_token <= 0:
        return 0
    if cache_bytes >= layers * experts * expert_bytes:
        return wanted
    per_layer = (cache_bytes // expert_bytes - experts) // layers
    return min(wanted, max(per_layer // experts_per_token, 0))


def offload_kv(*, room: int, derived: int, minimum: int) -> int:
    """A derived KV budget next to an expert cache: its usual size, at most `OFFLOAD_KV_SHARE`
    of the room the resident weights leave, never below the smallest budget."""
    return max(minimum, min(derived, OFFLOAD_KV_SHARE.of(max(room, 0))))


@dataclass(frozen=True, slots=True)
class OffloadPlan:
    """How an engine holds its experts. `auto` is true when nobody asked for the mode; `rows`
    is how many sequences one step may decode with the cache (0 while the mode is off)."""

    enabled: bool
    auto: bool
    cache_bytes: int = 0
    kv_bytes: int = 0
    floor_bytes: int = 0
    rows: int = 0


def plan_offload(
    *,
    mode: str,
    requested_cache_bytes: int | None,
    shape: ExpertShape | None,
    hard: int,
    weights: int,
    runtime: int,
    kv_layers: int,
    kv: int,
    kv_explicit: bool,
    min_kv: int,
    rows_per_step: int,
    working_floor: int = 0,
) -> OffloadPlan:
    """Decide the offload of an engine that is not told by a gateway (`mode` is then `auto`).

    `weights` is all weights, `kv` the budget asked for or derived and `min_kv` the smallest one
    the model runs with. The floor of the cache is that of one sequence; `rows_per_step` is the
    number of sequences asked for and the plan lowers it to what the cache holds. Before any
    load the idle footprints are the priors of `expected_baseline`. Raises OffloadError when the
    mode is `on` for a model without experts, or when not even the smallest cache fits under
    `hard`.
    """
    auto = mode == Offload.AUTO
    if mode == Offload.OFF:
        return OffloadPlan(enabled=False, auto=False)
    if shape is None:
        if not auto:
            raise OffloadError("offload is on, but the model has no experts that can stay on disk")
        return OffloadPlan(enabled=False, auto=True)
    if auto:
        full = kv_room(
            hard=hard,
            weights=weights,
            baseline=expected_baseline(weights, runtime),
            runtime=runtime,
            kv_layers=kv_layers,
            working_floor=working_floor,
        )
        if full >= min_kv:
            return OffloadPlan(enabled=False, auto=True)
    resident = shape.resident_bytes
    baseline = expected_baseline(resident, runtime)
    floor = expert_cache_floor(
        expert_bytes=shape.expert_bytes,
        layers=shape.layers,
        experts=shape.experts,
        experts_per_token=shape.experts_per_token,
        rows_per_step=1,
    )

    def cache_for(budget: int) -> int:
        return expert_cache_bytes(
            hard=hard,
            resident=resident,
            baseline=baseline,
            runtime=runtime,
            kv_layers=kv_layers,
            kv=budget,
            experts_bytes=shape.experts_bytes,
            working_floor=working_floor,
        )

    room = kv_room(
        hard=hard,
        weights=resident,
        baseline=baseline,
        runtime=runtime,
        kv_layers=kv_layers,
        working_floor=working_floor,
    )
    budget = kv if kv_explicit else offload_kv(room=room, derived=kv, minimum=min_kv)
    fits = cache_for(budget)
    if fits < floor and not kv_explicit:
        budget = min_kv
        fits = cache_for(budget)
    if fits < floor:
        raise OffloadError(
            f"expert offload needs a cache of {floor} bytes, {fits} fit under the hard limit of "
            f"{hard} bytes next to a KV budget of {budget} bytes"
        )
    if fits == shape.experts_bytes and not kv_explicit:
        # Every expert is held: what the cache cannot use goes back to the KV budget.
        whole = kv_room(
            hard=hard,
            weights=resident + fits,
            baseline=baseline + fits,
            runtime=runtime,
            kv_layers=kv_layers,
            working_floor=working_floor,
        )
        budget = max(budget, min(kv, whole))
    cache = fits
    if requested_cache_bytes is not None:
        cache = max(floor, min(requested_cache_bytes, fits))
    rows = expert_rows(
        cache,
        wanted=rows_per_step,
        expert_bytes=shape.expert_bytes,
        layers=shape.layers,
        experts=shape.experts,
        experts_per_token=shape.experts_per_token,
    )
    return OffloadPlan(
        enabled=True,
        auto=auto,
        cache_bytes=cache,
        kv_bytes=budget,
        floor_bytes=floor,
        rows=max(rows, 1),
    )

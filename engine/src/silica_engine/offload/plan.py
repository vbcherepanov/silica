"""How a cache budget is split over the layers of a paged MoE model.

A layer either holds all its experts (it then needs no lookup and no synchronisation with the
GPU) or a table of `slots` of them, filled from disk on a miss. The plan compares, by the time
they are predicted to cost a token, every split "N layers whole, the others at equal slots" and
takes the cheapest. The prediction uses the miss rate the store measured for each table size
(the stack distances of an LRU give it for every size at once) and falls back to a curve measured
beforehand until a layer has seen enough routes.

Pure arithmetic: no MLX, no I/O.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from silica_engine.sizing import Share

# Hit rate of an LRU of `share` of a layer's experts, measured over decodes of Qwen4-35B-A3B and
# Qwen3.6-35B-A3B (256 experts, 8 per token; bench/results/offload/1222-2147), rounded down. Used
# until a layer has its own measurement; linear in between, exact at both ends.
PRIOR_HIT_CURVE: Final = (
    (Share(0, 1), Share(0, 1)),
    (Share(1, 4), Share(78, 100)),
    (Share(1, 2), Share(93, 100)),
    (Share(3, 4), Share(97, 100)),
    (Share(1, 1), Share(1, 1)),
)
# A new plan replaces the running one only when it is predicted to be this much cheaper: moving
# tables costs reads.
REPLAN_MIN_GAIN: Final = Share(1, 20)

MissRate = Callable[[int, int], float]


class PlanError(ValueError):
    """The budget cannot hold the experts of a single step."""


@dataclass(frozen=True, slots=True)
class Costs:
    """Seconds one paged layer adds to a step: the round trip that brings the routed expert
    numbers to the CPU, and the read of one expert that is not in its table."""

    sync_s: float
    read_s: float


@dataclass(frozen=True, slots=True)
class Plan:
    """`full` layers hold every expert; the others hold `slots` each."""

    layers: int
    experts: int
    full: tuple[int, ...]
    slots: int
    predicted_s: float

    def capacity(self, layer: int) -> int:
        return self.experts if layer in self.full else self.slots

    @property
    def paged(self) -> int:
        return self.layers - len(self.full)

    def slot_count(self) -> int:
        return len(self.full) * self.experts + self.paged * self.slots


def prior_miss_rate(slots: int, experts: int) -> float:
    """The miss rate of a table of `slots` out of `experts` before anything is measured."""
    if slots >= experts:
        return 0.0
    share = slots / experts
    for (low, low_hit), (high, high_hit) in pairwise(PRIOR_HIT_CURVE):
        lo, hi = _ratio(low), _ratio(high)
        if share <= hi:
            lo_hit, hi_hit = _ratio(low_hit), _ratio(high_hit)
            return 1.0 - (lo_hit + (hi_hit - lo_hit) * (share - lo) / (hi - lo))
    return 0.0


def _ratio(share: Share) -> float:
    return share.numerator / share.denominator


def choose(
    *,
    layers: int,
    experts: int,
    top_k: int,
    expert_bytes: int,
    cache_bytes: int,
    min_slots: int,
    costs: Costs,
    miss_rate: MissRate,
) -> Plan:
    """The cheapest split of `cache_bytes`.

    `min_slots` is what one step needs at once in a paged layer. Among the layers, those a table
    of the chosen size serves worst are kept whole (the lower layer first on a tie); among plans
    of equal cost the one with more whole layers wins, since a whole layer cannot miss.
    """
    floor = max(min_slots, top_k)
    total_slots = cache_bytes // expert_bytes
    best: Plan | None = None
    for whole in range(min(layers, total_slots // experts), -1, -1):
        paged = layers - whole
        if paged == 0:
            return Plan(layers, experts, tuple(range(layers)), experts, 0.0)
        slots = min((total_slots - whole * experts) // paged, experts - 1)
        if slots < floor:
            continue
        per_layer = [
            (costs.sync_s + top_k * miss_rate(layer, slots) * costs.read_s, layer)
            for layer in range(layers)
        ]
        # Costliest first, the lower layer first among equals.
        ranked = sorted(per_layer, key=lambda item: (-item[0], item[1]))
        full = tuple(sorted(layer for _, layer in ranked[:whole]))
        predicted = sum(cost for cost, _ in ranked[whole:])
        if best is None or predicted < best.predicted_s:
            best = Plan(layers, experts, full, slots, predicted)
    if best is None:
        raise PlanError(
            f"an expert cache of {cache_bytes} bytes holds {total_slots} experts; one step needs "
            f"{floor} in each of {layers} layers ({floor * layers * expert_bytes} bytes)"
        )
    return best


def worth_replacing(current_s: float, candidate_s: float) -> bool:
    """Whether a plan predicted at `candidate_s` is enough better than one at `current_s`."""
    gain = REPLAN_MIN_GAIN
    return candidate_s * gain.denominator < current_s * (gain.denominator - gain.numerator)

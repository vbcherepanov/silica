"""Queue order with aging: lower priority numbers go first, but waiting makes up for it."""

from __future__ import annotations


def rank(priority: int, arrived_s: float, aging_s: float) -> float:
    """Sort key of a waiting request, lower first.

    A request's effective priority is `priority - waited / aging_s`: it moves up one level for
    every `aging_s` seconds it waits, so steady traffic of a better priority cannot starve it.
    Comparing two requests at any one moment cancels the current time, so the key is fixed at
    arrival: `priority + arrived_s / aging_s`, which lets a plain heap keep the order.
    """
    return priority + arrived_s / aging_s

"""Keeps the weights of an idle engine resident on the GPU between requests.

macOS stops tracking the buffers of a process whose GPU has been quiet for a few seconds, wired
or not, and the next pass pays for bringing them back: 0.4 s for 20 GB of weights on an M2 Max,
against 0.07 s for the pass itself. A tiny evaluation twice a second prevents that. It goes on
for a few minutes after the last request, so an engine nobody uses lets the GPU sleep.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Final

import mlx.core as mx

TOUCH_INTERVAL_S: Final = 0.5
KEEP_WARM_S: Final = 180.0


def touch_gpu() -> None:
    mx.eval(mx.zeros((8,)) + 1)


class KeepWarm:
    """Belongs to the engine thread, which calls `used` after work and `tick` while idle."""

    def __init__(
        self,
        touch: Callable[[], None] = touch_gpu,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._touch = touch
        self._clock = clock
        self._last_used: float | None = None
        self._last_touch = 0.0

    def used(self) -> None:
        self._last_used = self._last_touch = self._clock()

    def wait_s(self, longest: float) -> float:
        """How long an idle loop may sleep before the next `tick`, `longest` at most."""
        if not self._active(self._clock()):
            return longest
        return min(longest, TOUCH_INTERVAL_S)

    def tick(self) -> None:
        now = self._clock()
        if self._active(now) and now - self._last_touch >= TOUCH_INTERVAL_S:
            self._touch()
            self._last_touch = now

    def _active(self, now: float) -> bool:
        return self._last_used is not None and now - self._last_used < KEEP_WARM_S

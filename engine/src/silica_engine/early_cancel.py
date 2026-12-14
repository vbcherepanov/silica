"""Cancels that name a request the engine does not hold (yet).

The gateway sends a Cancel on another goroutine than the Generate it belongs to, so the two frames
can arrive in either order; inside a modality engine a cancel can also land in the moment a job has
left the queue and not yet started. Such a cancel is remembered here, bounded in count and in age,
and applied when the request shows up.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Final

EARLY_CANCEL_TTL_S: Final = 30.0
EARLY_CANCEL_MAX: Final = 1024


class EarlyCancels:
    """A bounded, expiring set of request ids whose cancel arrived first."""

    def __init__(
        self,
        ttl_s: float = EARLY_CANCEL_TTL_S,
        capacity: int = EARLY_CANCEL_MAX,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = ttl_s
        self._capacity = capacity
        self._clock = clock
        self._until: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            self._expire(self._clock())
            return len(self._until)

    def remember(self, request_id: str) -> None:
        now = self._clock()
        with self._lock:
            self._expire(now)
            self._until.pop(request_id, None)
            self._until[request_id] = now + self._ttl_s
            while len(self._until) > self._capacity:
                self._until.popitem(last=False)

    def take(self, request_id: str) -> bool:
        """True, once, when a cancel for this id was remembered and has not expired."""
        with self._lock:
            self._expire(self._clock())
            return self._until.pop(request_id, None) is not None

    def _expire(self, now: float) -> None:
        while self._until:
            oldest = next(iter(self._until.values()))
            if oldest > now:
                return
            self._until.popitem(last=False)

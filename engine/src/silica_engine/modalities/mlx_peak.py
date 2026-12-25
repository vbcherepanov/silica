"""MLX's peak-memory counter, shared between the lifetime reading and per-pass measurements.

MLX keeps one peak for the process. Measuring a single prompt pass resets it, so the lifetime
peak the stats report is carried here across the resets.
"""

from __future__ import annotations

from types import TracebackType

import mlx.core as mx

_carried = 0


def lifetime_peak() -> int:
    """The highest MLX memory since the process started, whatever was measured in between."""
    return max(_carried, int(mx.get_peak_memory()))


class PassPeak:
    """Measures how far one pass raises MLX's memory above what was allocated before it.

    `growth_bytes` includes what the pass leaves allocated, such as the KV it appends: the
    caller knows that amount and subtracts it. The memory still allocated after the pass is
    no measure of it, because MLX returns a pass's last temporaries later.
    """

    __slots__ = ("_before", "growth_bytes")

    def __init__(self) -> None:
        self._before = 0
        self.growth_bytes = 0

    def __enter__(self) -> PassPeak:
        global _carried  # noqa: PLW0603 - the one process-wide counter this module exists for
        _carried = lifetime_peak()
        self._before = int(mx.get_active_memory())
        mx.reset_peak_memory()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.growth_bytes = max(0, int(mx.get_peak_memory()) - self._before)

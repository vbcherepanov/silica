"""Where the time of a decode step with the MTP head goes, for diagnosis.

With the switch on, the passes of the model are also broken down by component (hyper-connections,
MoE, GatedDeltaNet, attention, n-gram block, head): see `component_timing`. They come with the
same log line per answer, under `components` (verify passes by their number of guesses, plain
steps under `plain`).

Off unless `SILICA_STEP_TIMING` is set: to time a part of a step the decoder has to wait for the
GPU where it otherwise lets the head's work overlap with sending tokens, so a timed engine
decodes slower than an untimed one. The figures say how a pass divides, not how fast it is.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Any, Final

from silica_engine.modalities import component_timing

ENV: Final = "SILICA_STEP_TIMING"
OFF_VALUES: Final = ("", "0", "false", "off")
# Parts of a pass, in the order they happen.
VERIFY: Final = "verify"
ACCEPT: Final = "accept"
HEAD: Final = "head"
# Between the end of one pass and the start of the next: detokenising, sending, bookkeeping.
OUTSIDE: Final = "outside"
PARTS: Final = (VERIFY, ACCEPT, HEAD, OUTSIDE)
MS: Final = 1000.0


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() not in OFF_VALUES


class StepTimer:
    """Sums of the parts of the passes of one answer, by the number of guesses of the pass."""

    # Whether the decoder should wait for the GPU between the parts.
    measures: bool = True

    def __init__(self) -> None:
        self._at = 0.0
        self._ended: float | None = None
        self._passes: dict[int, int] = defaultdict(int)
        self._tokens: dict[int, int] = defaultdict(int)
        self._seconds: dict[tuple[int, str], float] = defaultdict(float)
        self._plain_steps = 0
        self._plain_s = 0.0
        # The recorder belongs to the newest timer: a new answer starts from nothing.
        component_timing.RECORDER.reset()

    def start(self, guesses: int) -> None:
        component_timing.RECORDER.key = str(guesses)
        now = time.perf_counter()
        if self._ended is not None:
            self._seconds[guesses, OUTSIDE] += now - self._ended
        self._at = now

    def lap(self, guesses: int, part: str) -> None:
        now = time.perf_counter()
        self._seconds[guesses, part] += now - self._at
        self._at = now

    def end(self, guesses: int, tokens: int) -> None:
        self._passes[guesses] += 1
        self._tokens[guesses] += tokens
        self._ended = time.perf_counter()
        component_timing.RECORDER.key = component_timing.PLAIN

    def plain(self, elapsed_s: float) -> None:
        self._plain_steps += 1
        self._plain_s += elapsed_s
        self._ended = None

    def interrupted(self) -> None:
        self._ended = None
        component_timing.RECORDER.key = component_timing.PLAIN

    def report(self) -> dict[str, Any]:
        """Means in milliseconds per pass, for every number of guesses seen."""
        passes: dict[str, dict[str, float]] = {}
        for guesses in sorted(self._passes):
            count = self._passes[guesses]
            row: dict[str, float] = {
                "passes": count,
                "tokens_per_pass": round(self._tokens[guesses] / count, 3),
            }
            for part in PARTS:
                row[f"{part}_ms"] = round(self._seconds[guesses, part] * MS / count, 3)
            passes[str(guesses)] = row
        plain = self._plain_s * MS / self._plain_steps if self._plain_steps else 0.0
        return {
            "plain_steps": self._plain_steps,
            "plain_ms": round(plain, 3),
            "by_guesses": passes,
            "components": component_timing.RECORDER.report(),
        }

    @property
    def empty(self) -> bool:
        return not self._passes and not self._plain_steps and component_timing.RECORDER.empty


class NoTimer(StepTimer):
    """The timer of an engine that is not asked to time: every call returns at once."""

    measures = False

    def start(self, guesses: int) -> None:
        return

    def lap(self, guesses: int, part: str) -> None:
        return

    def end(self, guesses: int, tokens: int) -> None:
        return

    def plain(self, elapsed_s: float) -> None:
        return

    def interrupted(self) -> None:
        return


def timer() -> StepTimer:
    if not enabled():
        return NoTimer()
    component_timing.install()
    return StepTimer()

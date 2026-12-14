"""Counters the engine reports about draft decoding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DraftStats:
    drafted: int = 0
    accepted: int = 0
    passes: int = 0

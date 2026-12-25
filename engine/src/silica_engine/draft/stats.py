"""Counters the engine reports about draft decoding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DraftStats:
    drafted: int = 0
    accepted: int = 0
    passes: int = 0


@dataclass(slots=True)
class RowStats:
    """What decoding did for one request: plain steps, and the guessing passes of the MTP head."""

    plain_steps: int = 0
    passes: int = 0
    pass_tokens: int = 0
    drafted: int = 0
    accepted: int = 0
    # Passes that ran with the context at or past the decoder's long-context threshold.
    long_passes: int = 0

    @property
    def mean_depth(self) -> float:
        """Tokens guessed per pass."""
        return self.drafted / self.passes if self.passes else 0.0

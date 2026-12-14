"""When drafting pays, and how far to draft.

A verify pass over K draft tokens costs more than a plain step and yields more than one token
only when the drafts are right. The policy measures both sides on the sequence it serves:

* the duration of plain steps, the price of one token without drafting;
* for every verify pass, tokens produced minus the plain steps its duration would have bought.

A pass that does not pay (or finding nothing to draft after paying for the sync) is a failure:
drafting is then paused for a number of tokens that doubles with every consecutive failure, up
to a ceiling. A pass that pays resets the pause. The cost of a hopeless workload is therefore
bounded by one failed attempt per `MAX_BACKOFF_TOKENS` tokens once the pause has grown.
"""

from __future__ import annotations

from typing import Final

MAX_DRAFT_TOKENS: Final = 16
# Length of an attempt whose expected gain is below the bar: it keeps the estimates fresh.
PROBE_DRAFT_TOKENS: Final = 2
INITIAL_ACCEPT_RATE: Final = 0.9
# Extra cost of one more position in a verify pass, in plain steps, until it is measured.
INITIAL_POSITION_COST: Final = 0.5
ESTIMATE_EMA_ALPHA: Final = 0.3
MIN_EXPECTED_GAIN_STEPS: Final = 0.3
PLAIN_EMA_ALPHA: Final = 0.1
PLAIN_WARMUP_STEPS: Final = 4
# A pass has to buy at least this many plain steps to count as paying; sync and timing noise
# would otherwise let hopeless drafting through.
MIN_GAIN_STEPS: Final = 0.5
MIN_BACKOFF_TOKENS: Final = 8
MAX_BACKOFF_TOKENS: Final = 256


class DraftPolicy:
    def __init__(self) -> None:
        self._plain_s = 0.0
        self._plain_samples = 0
        self._accept_rate = INITIAL_ACCEPT_RATE
        self._position_cost = INITIAL_POSITION_COST
        self._cooldown = 0
        self._backoff = MIN_BACKOFF_TOKENS

    @property
    def plain_step_s(self) -> float:
        return self._plain_s

    @property
    def backoff(self) -> int:
        return self._backoff

    def record_plain(self, elapsed_s: float) -> None:
        """One plain step finished; `elapsed_s` is a pipelined step with no sync before it."""
        self._plain_samples += 1
        if self._plain_samples <= PLAIN_WARMUP_STEPS:
            self._plain_s = elapsed_s if self._plain_samples == PLAIN_WARMUP_STEPS else 0.0
            return
        self._plain_s += PLAIN_EMA_ALPHA * (elapsed_s - self._plain_s)

    def tick(self, tokens: int = 1) -> None:
        self._cooldown = max(self._cooldown - tokens, 0)

    def ready(self) -> bool:
        return self._cooldown == 0 and self._plain_s > 0.0

    def limit(self) -> int:
        """Draft length with the best expected gain, in plain steps, under the measured costs.

        A pass with K drafts costs about 1 + K * position_cost plain steps and yields on average
        (1 - p^(K+1)) / (1 - p) tokens when each draft is kept with probability p.
        """
        rate = min(self._accept_rate, 0.99)

        def gain(count: int) -> float:
            tokens = (1.0 - rate ** (count + 1)) / (1.0 - rate)
            return tokens - (1.0 + count * self._position_cost)

        best = max(range(1, MAX_DRAFT_TOKENS + 1), key=gain)
        return best if gain(best) >= MIN_EXPECTED_GAIN_STEPS else PROBE_DRAFT_TOKENS

    def record_verify(self, *, emitted: int, drafted: int, accepted: int, elapsed_s: float) -> None:
        bought = elapsed_s / self._plain_s if self._plain_s > 0.0 else float(emitted)
        if drafted > 0:
            self._accept_rate += ESTIMATE_EMA_ALPHA * (accepted / drafted - self._accept_rate)
            cost = max((bought - 1.0) / drafted, 0.0)
            self._position_cost += ESTIMATE_EMA_ALPHA * (cost - self._position_cost)
        if emitted - bought >= MIN_GAIN_STEPS:
            self._backoff = MIN_BACKOFF_TOKENS
            self._cooldown = 0
        else:
            self.record_failure()

    def record_failure(self) -> None:
        self._cooldown = self._backoff
        self._backoff = min(self._backoff * 2, MAX_BACKOFF_TOKENS)

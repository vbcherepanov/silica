"""Per-sequence constraint state: a grammar matcher that follows the sequence's tokens."""

from __future__ import annotations

import enum
from collections.abc import Collection, Sequence
from typing import Any, Final, Protocol, cast

import mlx.core as mx

from silica_engine.guided.bitmask import allowed_everything, apply_bitmask

BITS_PER_WORD: Final = 32


class Matcher(Protocol):
    """The part of `llguidance.LLMatcher` the engine uses."""

    def consume_token(self, sampled_token: int) -> bool: ...

    def unsafe_compute_mask_ptr(self, trg_pointer: int, trg_byte_size: int) -> None: ...

    def get_error(self) -> str: ...

    def is_error(self) -> bool: ...

    def is_accepting(self) -> bool: ...

    def deep_copy(self) -> Matcher: ...


class Phase(enum.Enum):
    THINKING = "thinking"  # inside the reasoning block: the model is free
    OPENING = "opening"  # first token: the grammar's tokens, or the reasoning opener
    ANSWER = "answer"  # the grammar applies
    DONE = "done"  # the end-of-sequence token was sampled


class Guard:
    """Decides which tokens a sequence may sample next.

    The constraint covers the answer, not the thinking: while the model is inside its reasoning
    block the guard lets everything through, and it starts to follow the grammar with the first
    token after the closing marker. A model that may or may not think (its template does not
    say) is offered the grammar's tokens and the reasoning opener on its first step.

    Tokens arrive one step late in a batched decode (the batch samples token n+1 before token
    n has reached Python), which is why `advance` is called with the previous token at the start
    of the next step, not when a token is sampled.
    """

    def __init__(
        self,
        matcher: Matcher,
        *,
        phase: Phase,
        vocab_size: int,
        eos: Collection[int],
        think_start: int | None,
        think_end: int | None,
    ) -> None:
        self.matcher = matcher
        self.phase = phase
        self.vocab_size = vocab_size
        self.failed: str | None = None
        # The input of the very first step is the last prompt token, which is not the guard's.
        self.primed = False
        self._eos = frozenset(eos)
        self._think_start = think_start
        self._think_end = think_end

    @property
    def constraining(self) -> bool:
        return self.failed is None and self.phase in (Phase.OPENING, Phase.ANSWER)

    def replay(self, tokens: Sequence[int]) -> None:
        """Bring a fresh guard to the state it would have after `tokens` were generated."""
        for token in tokens:
            self.advance(token)

    def advance(self, token: int) -> None:
        """Feed the token the sequence just produced."""
        if self.failed is not None or self.phase is Phase.DONE:
            return
        if token in self._eos:
            self.phase = Phase.DONE
            return
        if self.phase is Phase.THINKING:
            if token == self._think_end:
                self.phase = Phase.ANSWER
            return
        if self.phase is Phase.OPENING:
            if self._think_start is not None and token == self._think_start:
                self.phase = Phase.THINKING
                return
            self.phase = Phase.ANSWER
        if not self.matcher.consume_token(token):
            self.failed = self.matcher.get_error() or "the sampled token does not fit the grammar"

    def fill(self, row: Any) -> None:
        """Write the mask for the next token into `row`, a contiguous int32 row of a bit mask."""
        self.matcher.unsafe_compute_mask_ptr(row.ctypes.data, row.nbytes)
        if self.matcher.is_error():
            self.failed = self.matcher.get_error()
            row[:] = -1
            return
        if self.phase is Phase.OPENING and self._think_start is not None:
            row[self._think_start // BITS_PER_WORD] |= 1 << (self._think_start % BITS_PER_WORD)

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        """As a plain logits processor, for engines that decode one sequence at a time.

        `tokens` holds the prompt and everything generated so far, `logits` one row.
        """
        if self.primed:
            self.advance(cast(int, tokens[-1].item()))
        self.primed = True
        return self._masked(logits)

    def process_last_token(self, token: int, logits: mx.array) -> mx.array:
        """The same, for a batch that hands over just the token sampled last (mlx-vlm's does,
        after one call with the whole prompt). It spares the batch building the history again."""
        self.advance(token)
        self.primed = True
        return self._masked(logits)

    def _masked(self, logits: mx.array) -> mx.array:
        if not self.constraining:
            return logits
        rows = logits.reshape(1, -1)
        bits = allowed_everything(1, rows.shape[-1])
        self.fill(bits[0])
        if self.failed is not None:
            return logits
        return apply_bitmask(rows, bits).reshape(logits.shape)

"""A limit on how long a model may reason: past it the end-of-thinking marker is forced.

Stop strings do not apply inside reasoning, so a model that reasons for 30k tokens cannot be
stopped by the client. With a budget, the engine feeds the model its own end-of-thinking marker
(and the newline the chat template puts after it) as the next tokens, as if it had produced them:
the KV cache stays consistent and generation goes on into the answer.

Two executors share the same rules:

* `Budget` reads the tokens a sequence has emitted and says which token must follow. Batches that
  hand every emitted token to Python (mlx-vlm's) and the MTP pass use it.
* `BudgetProcessor` is a logits processor that keeps the same state in MLX arrays, so a batch that
  samples a step ahead of Python (mlx-lm's) is steered without waiting for a token to arrive.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx

NEWLINE: Final = "\n"
# The template writes `</think>` followed by a blank line or two; more is not a convention.
MAX_SUFFIX_NEWLINES: Final = 2
_JINJA_NEWLINE: Final = r"\\n"


@dataclass(frozen=True, slots=True)
class Markers:
    """The tokens that open and close a reasoning block, and what follows the closing one."""

    start: int
    end: tuple[int, ...]
    suffix: tuple[int, ...] = ()

    @property
    def forced(self) -> tuple[int, ...]:
        """What the engine feeds the model to close the block."""
        return (*self.end, *self.suffix)

    @property
    def closer(self) -> int:
        """The token that ends the block when the model closes it itself."""
        return self.end[-1]


def closing_newlines(template: str | None, think_end: str | None) -> str:
    """The newlines the chat template writes right after the end-of-thinking marker, or ''."""
    if not template or not think_end:
        return ""
    found = re.search(re.escape(think_end) + rf"((?:{_JINJA_NEWLINE}|\n)+)", template)
    if found is None:
        return ""
    count = len(re.findall(_JINJA_NEWLINE + r"|\n", found.group(1)))
    return NEWLINE * min(count, MAX_SUFFIX_NEWLINES)


def markers_of(tokenizer: Any, *, with_suffix: bool = True) -> Markers | None:
    """The reasoning markers of `tokenizer`, None for a model that does not reason in blocks."""
    if not getattr(tokenizer, "has_thinking", False):
        return None
    starts = tuple(getattr(tokenizer, "think_start_tokens", ()) or ())
    ends = tuple(getattr(tokenizer, "think_end_tokens", ()) or ())
    if not starts or not ends:
        return None
    suffix: tuple[int, ...] = ()
    if with_suffix:
        text = closing_newlines(
            getattr(tokenizer, "chat_template", None), getattr(tokenizer, "think_end", None)
        )
        if text:
            suffix = tuple(int(t) for t in tokenizer.encode(text, add_special_tokens=False))
    return Markers(start=int(starts[-1]), end=tuple(int(t) for t in ends), suffix=suffix)


class Budget:
    """The budget of one sequence, in Python.

    `observe` takes every token the sequence emits, in order, and returns the token that must
    come next when the budget forces one. Tokens emitted while the block is open count; the
    markers do not. `first` is the token that must open the reply when the budget is zero and
    the template has opened the block already."""

    def __init__(
        self, limit: int, markers: Markers, *, inside: bool, automatic: bool = False
    ) -> None:
        self.limit = limit
        self.markers = markers
        self.inside = inside
        # Whether the engine derived the limit from the request's length (`auto`).
        self.automatic = automatic
        self._inside_at_start = inside
        self.count = 0
        self.forced_tokens = 0
        self._queue: list[int] = []
        self._pending: int | None = None
        if inside and limit <= 0:
            self._queue = list(markers.forced)

    def processor(self) -> BudgetProcessor:
        """The same budget as a logits processor, for a decode loop that offers no hook after a
        token: it starts from where this one started."""
        return BudgetProcessor(self.limit, self.markers, inside=self._inside_at_start)

    def first(self) -> int | None:
        """The token the reply must start with, before anything was emitted."""
        return self._queue[0] if self._queue else None

    @property
    def forcing(self) -> bool:
        return bool(self._queue)

    @property
    def cut(self) -> bool:
        """Whether the budget ended the block: a token of the closing marker was forced."""
        return self.forced_tokens > 0

    def observe(self, token: int) -> int | None:
        if self._queue and token == self._queue[0]:
            self._queue.pop(0)
            self.forced_tokens += 1
        if token == self.markers.closer:
            self.inside = False
        elif self.inside:
            self.count += 1
        elif token == self.markers.start:
            self.inside = True
            self.count = 0
        if not self._queue and self.inside and self.count >= self.limit:
            self._queue = list(self.markers.forced)
        return self._queue[0] if self._queue else None

    # The interface of mlx-vlm's batch, which calls the object with each emitted token and then
    # asks for the token to put in place of the one it has already sampled.
    def __call__(self, token: int) -> int | None:
        self._pending = self.observe(token)
        return self._pending

    def pop_forced_token_id(self) -> int | None:
        pending, self._pending = getattr(self, "_pending", None), None
        return pending


class FirstToken:
    """A logits processor that forces the first token of a reply and then steps aside.

    A batch samples the first token before it hands any token to the budget, so a budget of zero
    (close the block at once) needs this to reach it. Costs nothing once spent."""

    def __init__(self, token: int) -> None:
        self._token = token
        self._spent = False

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        if self._spent:
            return logits
        self._spent = True
        return _steer(logits, mx.array(self._token, dtype=mx.int32))


def _steer(logits: mx.array, token: mx.array) -> mx.array:
    """`logits` with every token but `token` ruled out."""
    allowed = mx.arange(logits.shape[-1]) == token
    return mx.where(allowed, mx.zeros_like(logits), mx.full(logits.shape, -mx.inf, logits.dtype))


class BudgetProcessor:
    """`Budget` as a logits processor, with its state in arrays: no token is read back.

    The first call carries the prompt; every later one ends in the token the sequence has just
    produced. `replay` brings a fresh processor to where a sequence that restarts (after a
    preemption) had got."""

    def __init__(self, limit: int, markers: Markers, *, inside: bool) -> None:
        self._limit = limit
        self._markers = markers
        self._forced = mx.array(markers.forced, dtype=mx.int32)
        self._length = len(markers.forced)
        self._inside = mx.array(inside)
        self._count = mx.array(0, dtype=mx.int32)
        # Index of the forced token to emit next; -1 when nothing is forced.
        self._next = mx.array(0 if inside and limit <= 0 else -1, dtype=mx.int32)
        self._primed = False

    def checkpoint(self) -> tuple[mx.array, mx.array, mx.array, bool]:
        """The state after the tokens seen so far. A decoder that shows the processor tokens it
        may take back (drafts under verification) keeps one per position."""
        return self._inside, self._count, self._next, self._primed

    def restore(self, saved: tuple[mx.array, mx.array, mx.array, bool]) -> None:
        """Go back to a state `checkpoint` returned: the tokens seen since are forgotten."""
        self._inside, self._count, self._next, self._primed = saved

    def replay(self, tokens: Sequence[int]) -> None:
        """Take in tokens that were generated before, as if the processor had seen them."""
        for token in tokens:
            self._advance(mx.array(token, dtype=mx.int32))

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        if self._primed:
            self._advance(tokens[-1].astype(mx.int32))
        self._primed = True
        wanted = self._forced[mx.maximum(self._next, 0)]
        return mx.where(self._next >= 0, _steer(logits, wanted), logits)

    def _advance(self, token: mx.array) -> None:
        markers = self._markers
        forcing = self._next >= 0
        # A forced token was just emitted: the next one is due.
        following = mx.where(forcing, self._next + 1, self._next)
        following = mx.where(following >= self._length, -1, following)
        closes = token == markers.closer
        opens = (token == markers.start) & ~self._inside & ~closes
        counted = self._inside & ~closes
        self._count = mx.where(opens, 0, self._count + counted.astype(mx.int32))
        self._inside = (self._inside | opens) & ~closes
        start = (following < 0) & self._inside & (self._count >= self._limit)
        self._next = mx.where(start, 0, following)

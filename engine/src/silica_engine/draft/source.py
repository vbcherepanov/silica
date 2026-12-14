"""Where draft tokens come from.

A draft source proposes a continuation of the text so far. It never has to be right: the
model verifies every proposed token, so a bad guess costs time, not correctness. Prompt lookup
is the first source; a draft model or an MTP head plugs in behind the same protocol.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, Protocol

DEFAULT_MAX_NGRAM: Final = 4
DEFAULT_MIN_NGRAM: Final = 2


class DraftSource(Protocol):
    def observe(self, tokens: Sequence[int]) -> None:
        """Tokens that are now part of the text, in order."""
        ...

    def has_candidate(self) -> bool:
        """Cheap check whether `propose` could return anything for the text seen so far."""
        ...

    def propose(self, tail: Sequence[int], limit: int) -> list[int]:
        """Up to `limit` tokens that may follow the text plus `tail` (known, not yet observed)."""
        ...


DraftSourceFactory = Callable[[Sequence[int]], DraftSource]


class PromptLookup:
    """Continues the text with what followed the same n-gram earlier in it.

    Strong wherever output repeats its input: code edits, quotations, structured output,
    summaries that copy phrases. Costs a few dictionary lookups per proposal.
    """

    def __init__(
        self,
        tokens: Sequence[int] = (),
        *,
        max_ngram: int = DEFAULT_MAX_NGRAM,
        min_ngram: int = DEFAULT_MIN_NGRAM,
    ) -> None:
        if not 1 <= min_ngram <= max_ngram:
            raise ValueError("n-gram sizes must satisfy 1 <= min <= max")
        self._max = max_ngram
        self._min = min_ngram
        self._tokens: list[int] = []
        # n -> {n-gram: index of the token that followed it}. An n-gram enters the index
        # only once the token after it is known, so the current suffix never matches itself.
        self._index: dict[int, dict[tuple[int, ...], int]] = {
            n: {} for n in range(min_ngram, max_ngram + 1)
        }
        self.observe(tokens)

    def __len__(self) -> int:
        return len(self._tokens)

    def observe(self, tokens: Sequence[int]) -> None:
        text = self._tokens
        for token in tokens:
            end = len(text)
            for n, table in self._index.items():
                if end >= n:
                    table[tuple(text[end - n : end])] = end
            text.append(token)

    def has_candidate(self) -> bool:
        text = self._tokens
        if len(text) < self._min:
            return False
        return tuple(text[-self._min :]) in self._index[self._min]

    def propose(self, tail: Sequence[int], limit: int) -> list[int]:
        if limit <= 0:
            return []
        text = self._tokens
        known = len(text)
        for n in range(self._max, self._min - 1, -1):
            if known + len(tail) < n:
                continue
            key = tuple([*text[-n:], *tail][-n:])
            start = self._index[n].get(key)
            if start is None:
                continue
            found = text[start : start + limit]
            if found:
                return found
        return []

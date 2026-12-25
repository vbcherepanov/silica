"""Guessing over part of the vocabulary: a cheaper last step for the MTP head.

The head turns its hidden state into a token with the model's own output matrix, one row for each
of the 248,320 tokens, and takes the best. Most of the time the best is among a few common tokens or
a token the text already used. `ShortVocab` multiplies only those rows: the first SHORT_VOCAB_ROWS
token ids (a contiguous prefix of the matrix, read in place), the ids that occur in the last
RECENT_CONTEXT_TOKENS tokens of the context, and the tokens that end an answer.

The model still checks every guess over its whole vocabulary, so the answer does not change; a guess
that would have been the best token outside the rows is simply a worse guess.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL, probe_input, relative_error

SHORT_VOCAB_ROWS: Final = 65_536
RECENT_CONTEXT_TOKENS: Final = 2048
PROBE_SALT: Final = 77
_log = log.get("vision")


@dataclass(frozen=True, slots=True)
class OutputRows:
    """The model's output matrix, as plain arrays: the rows of a quantized or a float matrix."""

    weight: mx.array
    scales: mx.array | None
    biases: mx.array | None
    group_size: int
    bits: int
    mode: str
    full: Callable[[mx.array], mx.array]

    @property
    def vocab(self) -> int:
        return int(self.weight.shape[0])

    def project(self, x: mx.array, rows: slice | mx.array) -> mx.array:
        """`x` multiplied by the chosen rows."""
        weight = self.weight[rows]
        if self.scales is None:
            return x @ weight.T
        return mx.quantized_matmul(
            x,
            weight,
            self.scales[rows],
            None if self.biases is None else self.biases[rows],
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )


def find_rows(language_model: Any) -> OutputRows | None:
    """The output matrix the head multiplies with, or None when it is not a matrix this module
    can take rows of."""
    module = getattr(language_model, "lm_head", None)
    if module is None:
        module = getattr(getattr(language_model, "model", None), "embed_tokens", None)
    if module is None or "weight" not in module or "bias" in module:
        return None
    weight = module["weight"]
    if not isinstance(weight, mx.array) or weight.ndim != 2:
        return None
    quantized = "scales" in module
    full = module.as_linear if hasattr(module, "as_linear") else module
    return OutputRows(
        weight=weight,
        scales=module["scales"] if quantized else None,
        biases=module["biases"] if quantized and "biases" in module else None,
        group_size=int(getattr(module, "group_size", 0)),
        bits=int(getattr(module, "bits", 0)),
        mode=str(getattr(module, "mode", "affine")),
        full=full,
    )


class ShortVocab:
    """Logits with every row outside the chosen ones at minus infinity, from fewer rows."""

    def __init__(self, rows: OutputRows, static_rows: int) -> None:
        self._rows = rows
        self.static = min(static_rows, rows.vocab)

    @property
    def vocab(self) -> int:
        return self._rows.vocab

    def extra_ids(self, recent: Iterable[int], stops: Iterable[int]) -> list[int]:
        """The ids beyond the prefix that the logits must cover, sorted."""
        wanted = {*recent, *stops}
        return sorted(token for token in wanted if self.static <= token < self.vocab)

    def logits(self, extra: list[int]) -> Callable[[mx.array], mx.array]:
        """A stand-in for the output matrix over the prefix and `extra`."""
        rows = self._rows
        index = mx.array(extra, dtype=mx.int32) if extra else None
        prefix = slice(0, self.static)

        def short(hidden: mx.array) -> mx.array:
            head = rows.project(hidden, prefix)
            outside = mx.full(
                (*head.shape[:-1], rows.vocab - self.static), -mx.inf, dtype=head.dtype
            )
            logits = mx.concatenate([head, outside], axis=-1)
            if index is not None:
                logits[..., index] = rows.project(hidden, index)
            return logits

        return short

    def error(self, extra: list[int], hidden_size: int, dtype: mx.Dtype) -> float:
        """How far the rows it covers are from the whole matrix, on a probe (relative)."""
        probe = probe_input((1, 1, hidden_size), dtype, PROBE_SALT)
        covered = mx.concatenate(
            [mx.arange(self.static, dtype=mx.int32), mx.array(extra, mx.int32)]
        )
        whole = self._rows.full(probe)[..., covered]
        short = self.logits(extra)(probe)[..., covered]
        return relative_error([whole], [short])

    @classmethod
    def build(cls, language_model: Any, static_rows: int = SHORT_VOCAB_ROWS) -> ShortVocab | None:
        """Short logits for this model, or None (logged) when its output matrix does not allow
        them or they differ from the whole matrix by more than the fast path's tolerance."""
        rows = find_rows(language_model)
        if rows is None:
            _log.warning("draft_vocab_unsupported", reason="output matrix is not a plain matrix")
            return None
        short = cls(rows, static_rows)
        extra = short.extra_ids([rows.vocab - 1, rows.vocab // 2], ())
        hidden_size = int(language_model.args.hidden_size)
        dtype = rows.weight.dtype if rows.scales is None else rows.scales.dtype
        error = short.error(extra, hidden_size, dtype)
        if error > SELF_CHECK_RTOL:
            _log.warning(
                "draft_vocab_self_check_failed", relative_error=error, tolerance=SELF_CHECK_RTOL
            )
            return None
        return short

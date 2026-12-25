"""Letting the MTP head read the end of the prompt before it guesses.

The head proposes the next token from the model's hidden state and keeps a small cache of its own.
Started empty at the first guess of an answer, it knows nothing of the prompt. The model computes
the hidden state of every prompt token while it reads the prompt anyway; this module keeps those of
the last few hundred tokens (nothing is computed twice) and hands them to the head
(`prefill_from_target_hidden`) once the answer starts guessing. The head's guesses get better; the
tokens of the answer are decided by the model alone, so they do not change.

A prompt that was mostly answered from the prefix cache leaves only its unread end to capture; one
shorter than HEAD_PREFILL_MIN_TOKENS is not worth a head pass, and the head starts empty as before.
"""

from __future__ import annotations

import importlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx

# Prompt tokens the head reads: the more it has seen, the better it guesses, and each one costs a
# little of the head's own pass at the start of an answer.
HEAD_PREFILL_TOKENS: Final = 256
HEAD_PREFILL_MIN_TOKENS: Final = 16
# Tokens the answer may have written before its first guess and still use the prompt: the head then
# misses that many positions between the prompt and its first guess.
HEAD_PREFILL_MAX_GAP: Final = 8
# Prompts read and not yet used by a guess (a request may end before it ever guesses).
MAX_PENDING_TAILS: Final = 16
CAPTURE_KWARGS: Final = {"return_hidden": True}
GENERATE_MODULE: Final = "mlx_vlm.generate.ar"
CAPTURE_FLAG: Final = "silica_tail_capture"
CAPTURE_INSTALLED: Final = "silica_tail_capture_installed"


@dataclass(slots=True)
class PromptTail:
    """The last tokens of a prompt and the model's hidden state at each of them."""

    ids: mx.array  # (1, n)
    hidden: mx.array  # (1, n, hc_count * hidden_size)
    first: int | None = None  # the first token of the answer, once it is known

    @property
    def length(self) -> int:
        return int(self.ids.shape[1])


class PromptTails:
    """Tails of prompts by request, waiting for the first guess of their answer."""

    def __init__(self, limit: int = MAX_PENDING_TAILS) -> None:
        self._limit = limit
        self._tails: OrderedDict[int, PromptTail] = OrderedDict()

    def __len__(self) -> int:
        return len(self._tails)

    def put(self, uid: int, tail: PromptTail) -> None:
        self._tails[uid] = tail
        while len(self._tails) > self._limit:
            self._tails.popitem(last=False)

    def note_first(self, uid: int, token: int) -> None:
        tail = self._tails.get(uid)
        if tail is not None and tail.first is None:
            tail.first = token

    def take(self, uid: int) -> PromptTail | None:
        return self._tails.pop(uid, None)

    def discard(self, uid: int) -> None:
        self._tails.pop(uid, None)

    def clear(self) -> None:
        self._tails.clear()


TAILS: Final = PromptTails()


def _hidden(output: Any) -> mx.array | None:
    states = getattr(output, "hidden_states", None)
    if not states:
        return None
    hidden = states[0]
    return hidden if isinstance(hidden, mx.array) and hidden.ndim == 3 else None


class TailCapture:
    """Stands in for mlx-vlm's `SpeculativePrefill` on a prompt batch: keeps the end of the hidden
    states of each chunk of the prompt and, with the last chunk, files each row's tail."""

    def __init__(self, batch: Any, tails: PromptTails, width: int = HEAD_PREFILL_TOKENS) -> None:
        self.kwargs: dict[str, Any] = {}
        self.chunks: list[mx.array] = []
        self._batch = batch
        self._tails = tails
        self._width = width
        self._ids: mx.array = batch._input_ids
        self._columns = 0

    def append(self, output: Any) -> None:
        hidden = _hidden(output)
        if hidden is None:
            self.chunks.clear()
            self._columns = -1
            return
        self._keep(hidden)

    def _keep(self, hidden: mx.array) -> None:
        if self._columns < 0:
            return
        # A copy of the end: the whole chunk's activations can be released.
        tail = mx.contiguous(hidden[:, -self._width :])
        mx.async_eval(tail)  # type: ignore[no-untyped-call]
        self.chunks.append(tail)
        self._columns += int(hidden.shape[1])
        while len(self.chunks) > 1 and sum(c.shape[1] for c in self.chunks[1:]) >= self._width:
            self.chunks.pop(0)

    def filter(self, keep: list[int]) -> None:
        if not keep:
            self.chunks.clear()
            return
        rows = mx.array(keep, dtype=mx.int32)
        self.chunks = [chunk[rows] for chunk in self.chunks]
        self._ids = self._ids[rows]

    def finish(self, output: Any) -> Any:
        hidden = _hidden(output)
        if hidden is not None and self._columns >= 0 and not self._right_padded():
            self._keep(hidden)
            self._publish()
        self.chunks.clear()
        return output

    def _right_padded(self) -> bool:
        """Whether some row ends in padding (rows of a warm start are cut to their unread ends, and
        such a batch pads on the right): its last columns are not the end of every prompt."""
        padding = self._batch._right_pad_per_row
        return padding is not None and any(padding)

    def _publish(self) -> None:
        batch = self._batch
        total = self._columns
        if int(self._ids.shape[1]) != total or not self.chunks:
            return
        joined = mx.concatenate(self.chunks, axis=1) if len(self.chunks) > 1 else self.chunks[0]
        held = int(joined.shape[1])
        for row, uid in enumerate(batch.uids):
            start = max(int(batch._left_padding_per_row[row]), total - held, total - self._width)
            count = total - start
            if count < HEAD_PREFILL_MIN_TOKENS:
                continue
            self._tails.put(
                int(uid),
                PromptTail(
                    ids=mx.contiguous(self._ids[row : row + 1, total - count :]),
                    hidden=joined[row : row + 1, held - count :],
                ),
            )


def install_tail_capture_hook() -> None:
    """Make prompt batches keep the tails of their prompts, switched off; once per process."""
    ar = importlib.import_module(GENERATE_MODULE)
    batch_class = ar.PromptProcessingBatch
    if getattr(batch_class, CAPTURE_INSTALLED, False):
        return
    original = batch_class.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        if getattr(batch_class, CAPTURE_FLAG, False) and not self._speculative_prefill.kwargs:
            self._speculative_prefill = TailCapture(self, TAILS)

    batch_class.__init__ = init
    setattr(batch_class, CAPTURE_INSTALLED, True)
    setattr(batch_class, CAPTURE_FLAG, False)


def set_tail_capture(enabled: bool) -> None:
    install_tail_capture_hook()
    setattr(importlib.import_module(GENERATE_MODULE).PromptProcessingBatch, CAPTURE_FLAG, enabled)
    if not enabled:
        TAILS.clear()


def tail_capture_enabled() -> bool:
    ar = importlib.import_module(GENERATE_MODULE)
    return bool(getattr(ar.PromptProcessingBatch, CAPTURE_FLAG, False))

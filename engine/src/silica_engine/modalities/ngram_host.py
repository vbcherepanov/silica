"""The n-gram rows of a decode step, worked out on the host.

mlx-vlm computes the table rows of a token from the token history on the GPU, and the table
(`MappedTable`) then reads them back to the host to find the rows in the file: a sync inside the
first PLE layer of every step, behind a small graph that has to run first. The hash is plain
integer arithmetic, so the host can do it as soon as it knows the tokens: it keeps the last
tokens of every answer, learns each token the moment the engine sends it, and gives the layer its
rows without the GPU computing them.

The ids are the model's, not an approximation: for the first `CHECKED_CALLS` calls after load (and
for every call when `ENV_CHECK` is set) the layer also runs mlx-vlm's own code and the two sets of
ids are compared. On the first difference the host path is switched off for the rest of the
process and the layer is left to mlx-vlm.
"""

from __future__ import annotations

import os
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx
import numpy as np

from silica_engine import log
from silica_engine.modalities import ngram_table
from silica_engine.modalities.ngram_table import HashParams, MappedTable

ENV_CHECK: Final = "SILICA_NGRAM_HOST_IDS_CHECK"
OFF_VALUES: Final = ("", "0", "false", "off")
# Calls compared with mlx-vlm's own ids after load: a few dozen steps of a model with a handful
# of PLE layers, past the first token, the first pass with guesses and a first rejection.
CHECKED_CALLS: Final = 256
# Answers whose last tokens are kept at once; an older one is a request that was never closed.
MAX_TRACKED_ANSWERS: Final = 16
EMBEDDING_CLASS: Final = "Qwen4ExpNGramEmbedding"
PLE_CACHE_SLOT: Final = 3
HOST_ATTRIBUTE: Final = "_silica_host_ids"
WRAPPED_FLAG: Final = "_silica_host_ids_wrapped"
_log = log.get("vision")


def check_every_call() -> bool:
    return os.environ.get(ENV_CHECK, "").strip().lower() not in OFF_VALUES


@dataclass(slots=True)
class _Answer:
    """What the host knows of one answer: the tokens the model has read, last ones only."""

    context: deque[int]
    # Tokens of the answer sent so far; the layer's history is right only when this equals the
    # batch's own count.
    sent: int = 0
    # The token the next step reads first, when it is known before the step runs.
    waiting: int | None = None
    prefetched: bool = False


class HostIds:
    """The token history of the answers of a model and the ids computed from it.

    One per model. The decoder tells it what it learns (`begin`, `commit`, `expect`) and which
    answer the next step belongs to (`arm`, `disarm`); the PLE layers ask `rows`.
    """

    def __init__(
        self,
        tables: list[MappedTable],
        layers: dict[int, HashParams],
        *,
        check_all: bool = False,
    ) -> None:
        self.tables = tables
        self.layers = layers
        self.check_all = check_all
        self.disabled = False
        self.checked = 0
        # Calls answered from the host's ids alone.
        self.served = 0
        first = next(iter(layers.values()))
        self._context_len = first.context_len
        self._eos = first.eos_token_id
        self._answers: OrderedDict[int, _Answer] = OrderedDict()
        self._armed: _Answer | None = None

    @property
    def verifying(self) -> bool:
        return self.check_all or self.checked < CHECKED_CALLS

    def begin(self, uid: int, ids: Sequence[int]) -> None:
        """An answer starts after `ids`: the layers see them first, with end-of-sequence ids
        before them, as a fresh cache is filled."""
        size = self._context_len
        tail = [self._eos] * size + [int(token) for token in ids[-size:]]
        self._answers[uid] = _Answer(deque(tail[-size:], maxlen=size))
        self._answers.move_to_end(uid)
        while len(self._answers) > MAX_TRACKED_ANSWERS:
            self._answers.popitem(last=False)

    def forget(self, uid: int) -> None:
        answer = self._answers.pop(uid, None)
        if answer is not None and answer is self._armed:
            self._armed = None

    def commit(self, uid: int, tokens: Sequence[int]) -> None:
        """`tokens` were read by the model and stay in its cache; drafts that were rejected never
        get here, so there is nothing to take back."""
        answer = self._answers.get(uid)
        if answer is None:
            return
        answer.context.extend(int(token) for token in tokens)
        answer.sent += len(tokens)
        answer.waiting = None
        answer.prefetched = False

    def expect(self, uid: int, token: int) -> None:
        """`token` is what the next step reads first: start reading its rows now."""
        answer = self._answers.get(uid)
        if answer is None or self.disabled:
            return
        answer.waiting = int(token)
        answer.prefetched = False
        window = np.array([*answer.context, answer.waiting], dtype=np.int64)
        for params in self.layers.values():
            ids = ngram_table.row_ids(window[-(params.context_len + 1) :], params, 1)
            for table in self.tables:
                table.prefetch(ids)
        answer.prefetched = True

    def arm(self, uid: int, sent: int) -> None:
        """The next step reads the answer `uid`, which has sent `sent` tokens: when the host's
        count differs the history is not trusted and the layers use mlx-vlm's ids."""
        answer = self._answers.get(uid)
        self._armed = answer if answer is not None and answer.sent == sent else None

    def disarm(self) -> None:
        self._armed = None

    def rows(self, layer: int, input_ids: mx.array) -> tuple[np.ndarray[Any, Any], bool] | None:
        """The table rows of the tokens a PLE layer is about to read, shape `(1, tokens, heads)`,
        and whether their first row was read ahead; None where the host does not know them."""
        answer, params = self._armed, self.layers.get(layer)
        if self.disabled or answer is None or params is None or input_ids.shape[0] != 1:
            return None
        count = int(input_ids.shape[-1])
        if answer.waiting is not None and count == 1:
            new = np.array([answer.waiting], dtype=np.int64)
        else:
            new = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        window = np.concatenate([np.asarray(answer.context, dtype=np.int64), new])
        ids = ngram_table.row_ids(window[-(params.context_len + count) :], params, count)
        return ids[None], answer.prefetched and count == 1

    def verified(self, table: MappedTable, host: np.ndarray[Any, Any]) -> bool:
        """Compare the ids the model just gave `table` with `host`; the first difference turns
        the host ids off for good."""
        self.checked += 1
        model = table.last_ids
        if model is not None and np.array_equal(model, host):
            return True
        self.disabled = True
        _log.warning(
            "ngram_host_ids_mismatch",
            checked=self.checked,
            model_shape=None if model is None else list(model.shape),
            host_shape=list(host.shape),
            model_ids=None if model is None else model.reshape(-1)[:8].tolist(),
            host_ids=host.reshape(-1)[:8].tolist(),
        )
        return False


def _wrap(original: Callable[[Any, mx.array, Any], mx.array]) -> Any:
    def call(self: Any, input_ids: mx.array, cache: Any) -> mx.array:
        host: HostIds | None = getattr(self, HOST_ATTRIBUTE, None)
        table = self.ngram_embedding
        if host is None or cache is None or not isinstance(table, MappedTable):
            return original(self, input_ids, cache)
        found = host.rows(int(self.layer_idx), input_ids)
        if found is None:
            return original(self, input_ids, cache)
        ids, ahead = found
        if host.verifying:
            # mlx-vlm's own computation, then the comparison; its embeddings are what this call
            # returns, so a wrong host answer is never used.
            embeddings: mx.array = original(self, input_ids, cache)
            host.verified(table, ids)
            return embeddings
        input_ids = input_ids.astype(mx.int64)
        previous = cache[PLE_CACHE_SLOT]
        if previous is None:
            previous = mx.full((1, self.context_len), self.eos_token_id, dtype=mx.int64)
        cache.update_window(
            PLE_CACHE_SLOT, mx.concatenate([previous, input_ids], axis=-1), self.context_len
        )
        rows = table.lookup(ids, ahead=ahead)
        host.served += 1
        return rows.reshape(*rows.shape[:-2], -1)

    call.silica_host_ids = True  # type: ignore[attr-defined]
    call.silica_original = original  # type: ignore[attr-defined]
    # The read-ahead of prompts looks for its own mark on the method it would wrap.
    call.silica_readahead = getattr(original, "silica_readahead", False)  # type: ignore[attr-defined]
    return call


def _embeddings(model: Any) -> list[Any]:
    return [m for m in model.modules() if type(m).__name__ == EMBEDDING_CLASS]


def install(model: Any, *, check_all: bool | None = None) -> HostIds | None:
    """Give the PLE layers of the language model `model` host-computed ids; None when it has no
    `MappedTable` to read them with (or its layers differ in a way the history cannot serve).

    The layer class is wrapped once per process; only layers carrying a `HostIds` use it."""
    embeddings = _embeddings(model)
    tables = [e.ngram_embedding for e in embeddings if isinstance(e.ngram_embedding, MappedTable)]
    if not embeddings or len(tables) != len(embeddings):
        return None
    layers = {int(e.layer_idx): ngram_table.hash_params(e) for e in embeddings}
    shapes = {(p.context_len, p.eos_token_id, p.ngram_size) for p in layers.values()}
    if len(shapes) != 1:
        return None
    cls = type(embeddings[0])
    if not getattr(cls, WRAPPED_FLAG, False):
        cls.__call__ = _wrap(cls.__call__)
        setattr(cls, WRAPPED_FLAG, True)
    host = HostIds(
        list({id(table): table for table in tables}.values()),
        layers,
        check_all=check_every_call() if check_all is None else check_all,
    )
    for embedding in embeddings:
        setattr(embedding, HOST_ATTRIBUTE, host)
    return host


def remove(model: Any) -> None:
    """Make the PLE layers of `model` compute their ids as mlx-vlm does."""
    for embedding in _embeddings(model):
        if getattr(embedding, HOST_ATTRIBUTE, None) is not None:
            setattr(embedding, HOST_ATTRIBUTE, None)

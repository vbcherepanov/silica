"""Compile the kernels of every verify width, and of the head, before the first request.

Qwen4's quantised verify kernels are specialised for the number of positions of a pass, so the
first pass of each width compiles one (82 ms seen on the first pass of a width, against 27 ms for
the same pass later). `warm_up` runs a few dummy passes on a tiny prompt of its own: its own
cache, its own head state, no request, no history, no counters. What it leaves behind is the
compiled kernels, in the process's pipeline cache.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any, Final

import mlx.core as mx

from silica_engine import log
from silica_engine.modalities.ngram_table import MappedTable

# Any id inside the vocabulary: the passes only have to have the right shapes.
WARMUP_TOKEN: Final = 1
# The prompt the passes continue; long enough for every layer kind to hold something.
WARMUP_PROMPT_TOKENS: Final = 16
# Guesses of the block the head drafts once: two cover its chained step.
WARMUP_DRAFT_GUESSES: Final = 2
_log = log.get("vision")


def _tables(model: Any) -> list[MappedTable]:
    found = (m.ngram_embedding for m in model.modules() if hasattr(m, "ngram_embedding"))
    return list({id(t): t for t in found if isinstance(t, MappedTable)}.values())


def warm_up(model: Any, head: Any, widest: int) -> float:
    """Run verify passes of 1..`widest` guesses and one head step; returns the seconds taken.

    `model` is the language model. Everything the passes touch is restored: the model's rope
    state, the head's cache and position, the n-gram table's counters."""
    if widest < 1:
        return 0.0
    started = time.perf_counter()
    kept = (model._rope_deltas, model._position_ids, head._lm_head_fn)
    try:
        with contextlib.ExitStack() as stack:
            for table in _tables(model):
                stack.enter_context(table.uncounted())
            _run(model, head, widest)
    finally:
        model._rope_deltas, model._position_ids, head._lm_head_fn = kept
        head.reset(model)
        mx.clear_cache()
    elapsed = time.perf_counter() - started
    _log.info("mtp_warmup", widths=widest, ms=round(elapsed * 1000.0, 1))
    return elapsed


def _run(model: Any, head: Any, widest: int) -> None:
    cache = model.make_cache()
    prompt = mx.full((1, WARMUP_PROMPT_TOKENS), WARMUP_TOKEN, dtype=mx.int32)
    model._rope_deltas = None
    model._position_ids = None
    mx.eval(model(prompt, cache=cache).logits)
    first = None
    for guesses in range(1, widest + 1):
        inputs = mx.full((1, guesses + 1), WARMUP_TOKEN, dtype=mx.int32)
        hidden, _, transaction = model.speculative_verify_hidden(inputs, cache)
        best = model.speculative_argmax_from_hidden(hidden)
        # A sampled answer reads the whole logits row instead.
        chosen = mx.argmax(model.speculative_logits_from_hidden(hidden), axis=-1)
        mx.eval(chosen if best is None else (best, chosen))
        transaction.commit([1])
        mx.eval([entry.state for entry in cache])
        first = hidden if first is None else first
    head.reset(model)
    head._next_position = WARMUP_PROMPT_TOKENS - 1
    head.accept_verified_tokens(first, None, 0, [WARMUP_TOKEN], None, greedy=True)
    block = head.draft_block(WARMUP_TOKEN, None, None, WARMUP_DRAFT_GUESSES + 1, None, greedy=True)
    mx.eval(block)

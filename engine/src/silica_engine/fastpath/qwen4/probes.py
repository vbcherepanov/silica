"""Runs of the stock and the fused Qwen4 modules on the same random inputs.

Every function returns the arrays a module produced, in a fixed order, for a single-token step
and for a prefill chunk long enough to take the sorted expert path; the accelerator compares the
traces of the stock module and of its replacement.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen3_5 import language as qwen3_5_language

from silica_engine.fastpath.check import cache_arrays, probe_input

PROBE_BATCH: Final = 2
# Enough routes to take the sorted path of the expert gather (see SWITCH_SORT_THRESHOLD).
PROBE_PREFILL_TOKENS: Final = 40
PROBE_PADDING: Final = 3
PROBE_DECODE_STEPS: Final = 2
GDN_CACHE_SLOTS: Final = 2

Trace = Callable[[Any, mx.Dtype, int], list[mx.array]]


def _shapes() -> list[tuple[int, int]]:
    return [(1, 1), (PROBE_BATCH, PROBE_PREFILL_TOKENS)]


def moe(module: Any, dtype: mx.Dtype, hidden: int) -> list[mx.array]:
    return [
        module(probe_input((batch, tokens, hidden), dtype, salt))
        for salt, (batch, tokens) in enumerate(_shapes())
    ]


def hyper(module: Any, dtype: mx.Dtype, hidden: int) -> list[mx.array]:
    outputs: list[mx.array] = []
    for salt, (batch, tokens) in enumerate(_shapes()):
        outputs.extend(module(probe_input((batch, tokens, hidden), dtype, salt)))
    return outputs


def _gdn_caches() -> list[Callable[[], ArraysCache | None]]:
    return [
        lambda: None,
        lambda: ArraysCache(GDN_CACHE_SLOTS),
        lambda: ArraysCache(GDN_CACHE_SLOTS, left_padding=[0, PROBE_PADDING]),
    ]


def gdn(module: Any, dtype: mx.Dtype, hidden: int) -> list[mx.array]:
    """A prefill chunk and then single steps, with no cache, a fresh one, and a left-padded one."""
    steps = [
        probe_input((PROBE_BATCH, tokens, hidden), dtype, salt)
        for salt, tokens in enumerate([PROBE_PREFILL_TOKENS, *([1] * PROBE_DECODE_STEPS)])
    ]
    outputs: list[mx.array] = []
    for factory in _gdn_caches():
        cache = factory()
        for x in steps:
            mask = qwen3_5_language._create_qwen3_5_ssm_mask(x, cache)
            outputs.append(module(x, mask, cache))
        if cache is not None:
            outputs.extend(cache_arrays([cache]))
    return outputs

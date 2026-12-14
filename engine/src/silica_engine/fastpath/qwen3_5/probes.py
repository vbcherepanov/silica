"""Probe runs comparing rewritten qwen3_5 modules with the stock ones over every call shape."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache

from silica_engine.fastpath.check import cache_arrays, probe_input, relative_error

PROBE_BATCH: Final = 2
PROBE_PREFILL_TOKENS: Final = 8
PROBE_SHORT_PREFILL_TOKENS: Final = 5
PROBE_DECODE_STEPS: Final = 2
PROBE_PADDING: Final = 3
ARRAYS_CACHE_SIZE: Final = 2

# Shapes cover single-token decode, a short prefill, and enough routed pairs to take the sort path.
MLP_SHAPES: Final = (
    (1, 1),
    (1, PROBE_SHORT_PREFILL_TOKENS),
    (PROBE_BATCH, PROBE_PREFILL_TOKENS),
)

CacheFactory = Callable[[], Any]


def _steps(hidden: int, dtype: mx.Dtype) -> list[mx.array]:
    shapes = [(PROBE_BATCH, PROBE_PREFILL_TOKENS)] + [(PROBE_BATCH, 1)] * PROBE_DECODE_STEPS
    return [
        probe_input((batch, tokens, hidden), dtype, salt)
        for salt, (batch, tokens) in enumerate(shapes)
    ]


def _trace(
    module: Any,
    factory: CacheFactory | None,
    steps: Sequence[mx.array],
    mask_fn: Callable[..., Any],
) -> list[mx.array]:
    cache = factory() if factory is not None else None
    outputs: list[mx.array] = []
    for x in steps:
        outputs.append(module(x, mask_fn(x, cache), cache))
        if cache is not None and hasattr(cache, "finalize"):
            cache.finalize()
    return outputs + (cache_arrays([cache]) if cache is not None else [])


def _worst(
    stock: Any,
    fused: Any,
    factories: Sequence[CacheFactory | None],
    mask_fn: Callable[..., Any],
    *,
    hidden: int,
    dtype: mx.Dtype,
) -> float:
    steps = _steps(hidden, dtype)
    return max(
        relative_error(
            _trace(stock, factory, steps, mask_fn), _trace(fused, factory, steps, mask_fn)
        )
        for factory in factories
    )


def _linear_factories() -> list[CacheFactory | None]:
    def with_lengths() -> ArraysCache:
        cache = ArraysCache(ARRAYS_CACHE_SIZE)
        cache.prepare(lengths=[PROBE_PREFILL_TOKENS, PROBE_PREFILL_TOKENS - PROBE_PADDING])
        return cache

    return [
        None,
        lambda: ArraysCache(ARRAYS_CACHE_SIZE),
        with_lengths,
        lambda: ArraysCache(ARRAYS_CACHE_SIZE, left_padding=[0, PROBE_PADDING]),
    ]


def _attention_factories() -> list[CacheFactory | None]:
    return [None, KVCache, lambda: BatchKVCache([0, PROBE_PADDING])]


def decoder_layer(stock: Any, fused: Any) -> float:
    hidden = int(stock.input_layernorm.weight.shape[0])
    dtype = stock.input_layernorm.weight.dtype
    if stock.is_linear:
        factories, mask_fn = _linear_factories(), create_ssm_mask
    else:
        factories, mask_fn = _attention_factories(), create_attention_mask
    return _worst(stock, fused, factories, mask_fn, hidden=hidden, dtype=dtype)


def gated_delta_net(stock: Any, fused: Any) -> float:
    return _worst(
        stock,
        fused,
        _linear_factories(),
        create_ssm_mask,
        hidden=fused.input_dims,
        dtype=fused.dtype,
    )


def attention(stock: Any, fused: Any) -> float:
    return _worst(
        stock,
        fused,
        _attention_factories(),
        create_attention_mask,
        hidden=fused.input_dims,
        dtype=fused.dtype,
    )


def mlp(stock: Any, fused: Any) -> float:
    errors = []
    for salt, (batch, tokens) in enumerate(MLP_SHAPES):
        x = probe_input((batch, tokens, fused.input_dims), fused.dtype, salt)
        errors.append(relative_error([stock(x)], [fused(x)]))
    return max(errors)

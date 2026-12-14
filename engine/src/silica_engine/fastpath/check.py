"""Self-check helpers: compare a rewritten module against the stock one on a fixed probe."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, Final

import mlx.core as mx
from mlx.utils import tree_flatten

SELF_CHECK_RTOL: Final = 2e-2
PROBE_SEED: Final = 20240611
_SCALE_FLOOR: Final = 1e-6


def probe_input(shape: tuple[int, ...], dtype: mx.Dtype, salt: int) -> mx.array:
    key = mx.random.key(PROBE_SEED + salt)
    return mx.random.normal(shape, key=key).astype(dtype)


def cache_arrays(caches: Iterable[Any]) -> list[mx.array]:
    return [
        value
        for cache in caches
        for _, value in tree_flatten(cache.state)
        if isinstance(value, mx.array)
    ]


def relative_error(reference: Sequence[mx.array], candidate: Sequence[mx.array]) -> float:
    """Largest absolute difference over all pairs, relative to the reference magnitude."""
    if len(reference) != len(candidate):
        return float("inf")
    errors: list[mx.array] = []
    for ref, got in zip(reference, candidate, strict=True):
        if ref.shape != got.shape:
            return float("inf")
        ref32 = ref.astype(mx.float32)
        diff = mx.abs(ref32 - got.astype(mx.float32)).max()
        errors.append(diff / (mx.abs(ref32).max() + _SCALE_FLOOR))
    if not errors:
        return 0.0
    mx.eval(errors)
    values = [float(error) for error in errors]
    return float("inf") if any(math.isnan(value) for value in values) else max(values)

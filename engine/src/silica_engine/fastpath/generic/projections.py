"""Merges sibling quantized projections found by tracing into one matmul, in place."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any, Final

import mlx.core as mx
from mlx import nn

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL, probe_input, relative_error
from silica_engine.fastpath.generic.trace import Siblings, trace_siblings
from silica_engine.fastpath.linear import MergedLinear

MERGED_MAX_ROWS: Final = 32
PROBE_DTYPE: Final = mx.bfloat16
PROBE_SHAPES: Final = ((1, 1), (3, 1), (2, 5), (4, 17), (MERGED_MAX_ROWS + 1, 1))


class _Latest:
    """The last merged result, keyed by the identity of the input array that produced it."""

    __slots__ = ("outputs", "source")

    def __init__(self) -> None:
        self.source: mx.array | None = None
        self.outputs: tuple[mx.array, ...] = ()


class SharedProjection(nn.Module):
    """The merged weights of a sibling group; computes every member's output at once."""

    def __init__(self, parts: Sequence[Any]) -> None:
        super().__init__()
        self.merged = MergedLinear(parts)
        self._latest = _Latest()

    @property
    def input_dims(self) -> int:
        return self.merged.input_dims

    @property
    def dtype(self) -> mx.Dtype:
        return self.merged.dtype

    def output(self, index: int, x: mx.array) -> mx.array:
        if not _decoding(x):
            return self.merged.part(x, index)
        latest = self._latest
        if latest.source is not x:
            latest.outputs = self.merged.project(x, merged=True)
            latest.source = x
        return latest.outputs[index]


def _decoding(x: mx.array) -> bool:
    """One token per sequence and few sequences: where one wide matmul beats several."""
    rows = x.size // x.shape[-1]
    return rows <= MERGED_MAX_ROWS and (x.ndim < 3 or x.shape[-2] == 1)


class ProjectionView(nn.Module):
    """Stands in for one member of a merged group; returns that member's slice of the result."""

    def __init__(self, shared: SharedProjection, index: int, *, owner: bool) -> None:
        super().__init__()
        self._shared = shared
        self._index = index
        if owner:
            self.shared = shared

    def __call__(self, x: mx.array) -> mx.array:
        return self._shared.output(self._index, x)


def _child(container: Any, key: str) -> Any:
    return container[int(key)] if isinstance(container, list) else container[key]


def _replace(model: Any, path: str, module: nn.Module) -> None:
    *parents, last = path.split(".")
    container = model
    for key in parents:
        container = _child(container, key)
    if isinstance(container, list):
        container[int(last)] = module
    else:
        container[last] = module


def _self_check(
    originals: Sequence[Any], views: Sequence[ProjectionView], dims: int, dtype: Any
) -> float:
    worst = 0.0
    for salt, (batch, seq) in enumerate(PROBE_SHAPES):
        x = probe_input((batch, seq, dims), dtype, salt)
        reference = [module(x) for module in originals]
        candidate = [view(x) for view in views]
        worst = max(worst, relative_error(reference, candidate))
    return worst


def merge_projections(model: Any) -> tuple[Counter[str], Counter[str]]:
    """Replaces traced sibling projections in place; returns (applied, kept_stock) counters."""
    applied: Counter[str] = Counter()
    kept: Counter[str] = Counter()
    try:
        siblings = trace_siblings(model)
    except Exception as error:  # noqa: BLE001 - an unusual model must stay stock, not crash loading
        log.get("fastpath").warning("trace_failed", error=repr(error))
        kept["projections:trace_failed"] += 1
        return applied, kept
    for group in siblings:
        _merge(model, group, applied, kept)
        mx.clear_cache()
    return applied, kept


def _merge(model: Any, group: Siblings, applied: Counter[str], kept: Counter[str]) -> None:
    if not MergedLinear.compatible(group.modules):
        kept["projections:unsupported_weights"] += 1
        return
    shared = SharedProjection(group.modules)
    shared.eval()
    mx.eval(shared.parameters())
    views = [ProjectionView(shared, i, owner=i == 0) for i in range(len(group.modules))]
    dtype = shared.dtype if mx.issubdtype(shared.dtype, mx.floating) else PROBE_DTYPE
    error = _self_check(group.modules, views, shared.input_dims, dtype)
    if error > SELF_CHECK_RTOL:
        log.get("fastpath").warning(
            "self_check_failed",
            component="projections",
            paths=list(group.paths),
            relative_error=error,
            tolerance=SELF_CHECK_RTOL,
        )
        kept["projections:self_check"] += 1
        return
    for path, view in zip(group.paths, views, strict=True):
        _replace(model, path, view)
    applied["projection_groups"] += 1
    applied["projections_merged"] += len(views)

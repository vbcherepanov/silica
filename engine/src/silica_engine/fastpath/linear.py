"""Sibling projections that read the same input, stored as one weight and run as one matmul."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from itertools import accumulate, pairwise
from math import prod
from typing import Any, Self

import mlx.core as mx
from mlx import nn

SWITCH_PROJECTION_AXIS = 1
# The expert-indexed projection classes of mlx-lm and of mlx-vlm share their names and layout.
SWITCH_MODULES = frozenset({"mlx_lm.models.switch_layers", "mlx_vlm.models.switch_layers"})
QUANTIZED_SWITCH = "QuantizedSwitchLinear"
DENSE_SWITCH = "SwitchLinear"
# Class attribute of a module that computes experts from a table of slots (see `offload`).
PAGED_MARKER = "silica_paged"

_deferred: ContextVar[bool] = ContextVar("silica_fastpath_deferred", default=False)


@contextlib.contextmanager
def deferred() -> Iterator[None]:
    """Inside, merged weights stay lazy graphs: for a caller that loads the result from disk."""
    token = _deferred.set(True)
    try:
        yield
    finally:
        _deferred.reset(token)


def settle(array: mx.array) -> None:
    """Compute a merged weight now so the unmerged ones can be freed, unless `deferred`."""
    if not _deferred.get():
        mx.eval(array)


@dataclass(frozen=True, slots=True)
class QuantSpec:
    bits: int
    group_size: int
    mode: str


def _switch_class(part: Any, name: str) -> bool:
    cls = type(part)
    return cls.__name__ == name and cls.__module__ in SWITCH_MODULES


def _quant_spec(part: Any) -> QuantSpec:
    return QuantSpec(bits=part.bits, group_size=part.group_size, mode=part.mode)


def _same_layout(parts: Sequence[Any], axis: int, keys: tuple[str, ...]) -> bool:
    """True when every part holds the same arrays and they agree everywhere but on `axis`."""
    for key in keys:
        present = [key in part for part in parts]
        if any(present) and not all(present):
            return False
        if not all(present):
            continue
        first = parts[0][key]
        for part in parts[1:]:
            other = part[key]
            if other.dtype != first.dtype or other.ndim != first.ndim:
                return False
            for dim, (size, ref) in enumerate(zip(other.shape, first.shape, strict=True)):
                if dim != axis and size != ref:
                    return False
    return True


@dataclass(frozen=True, slots=True)
class Layout:
    """Where each original output sits inside the merged output."""

    sizes: tuple[int, ...]

    @property
    def offsets(self) -> tuple[int, ...]:
        return (0, *accumulate(self.sizes))

    def split(self, merged: mx.array) -> tuple[mx.array, ...]:
        return tuple(merged[..., lo:hi] for lo, hi in pairwise(self.offsets))


class MergedLinear(nn.Module):
    """`nn.Linear` / `nn.QuantizedLinear` siblings with one input, concatenated on the output."""

    def __init__(self, parts: Sequence[Any]) -> None:
        super().__init__()
        self._spec = _quant_spec(parts[0]) if isinstance(parts[0], nn.QuantizedLinear) else None
        self._layout = Layout(tuple(int(part.weight.shape[0]) for part in parts))
        keys = ("weight", "scales", "biases", "bias")
        for key in keys:
            if key in parts[0]:
                self[key] = mx.concatenate([part[key] for part in parts], axis=0)
                settle(self[key])
        self.freeze()

    @staticmethod
    def compatible(parts: Sequence[Any]) -> bool:
        if len(parts) < 2 or any(type(part) is not type(parts[0]) for part in parts):
            return False
        if type(parts[0]) is nn.QuantizedLinear:
            if len({_quant_spec(part) for part in parts}) != 1:
                return False
            keys: tuple[str, ...] = ("weight", "scales", "biases", "bias")
        elif type(parts[0]) is nn.Linear:
            keys = ("weight", "bias")
        else:
            return False
        return _same_layout(parts, 0, keys)

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def dtype(self) -> mx.Dtype:
        return self["scales"].dtype if self._spec is not None else self["weight"].dtype

    @property
    def input_dims(self) -> int:
        if self._spec is None:
            return int(self["weight"].shape[1])
        return int(self["scales"].shape[1]) * self._spec.group_size

    def _matmul(self, x: mx.array, rows: slice) -> mx.array:
        spec = self._spec
        if spec is None:
            y = x @ self["weight"][rows].T
        else:
            biases = self.get("biases")
            y = mx.quantized_matmul(
                x,
                self["weight"][rows],
                scales=self["scales"][rows],
                biases=None if biases is None else biases[rows],
                transpose=True,
                group_size=spec.group_size,
                bits=spec.bits,
                mode=spec.mode,
            )
        if "bias" in self:
            y = y + self["bias"][rows]
        return y

    def __call__(self, x: mx.array) -> mx.array:
        return self._matmul(x, slice(None))

    def share_storage(self, parts: Sequence[Any]) -> None:
        """Point each of the original `parts` at its rows of the merged weight.

        A slice along the leading axis is a view: the originals' own buffers can then be freed
        and the weights stay in memory once, whoever reads them.
        """
        for part, (low, high) in zip(parts, pairwise(self._layout.offsets), strict=True):
            for key in self.keys():
                part[key] = self[key][low:high]

    def part(self, x: mx.array, index: int) -> mx.array:
        """One original projection on its own rows of the merged weight."""
        lo, hi = self._layout.offsets[index : index + 2]
        return self._matmul(x, slice(lo, hi))

    def joined(self, x: mx.array, *, merged: bool) -> mx.array:
        """All outputs side by side, in the layout of the merged weight."""
        if merged:
            return self(x)
        return mx.concatenate(list(self.project(x, merged=False)), axis=-1)

    def project(self, x: mx.array, *, merged: bool) -> tuple[mx.array, ...]:
        """One output per original projection.

        With `merged` they come from a single matmul. Otherwise each runs on its own rows of
        the merged weight, which is the exact computation of the unmerged module: the matmul
        kernel for several input rows can round differently once the output width changes.
        """
        if merged:
            return self._layout.split(self(x))
        return tuple(self._matmul(x, slice(lo, hi)) for lo, hi in pairwise(self._layout.offsets))


class MergedSwitchLinear(nn.Module):
    """Expert-indexed projections with one input, concatenated on the per-expert output axis.

    `shared` are dense projections (one per part, same sizes) that become one more expert, stored
    after the real ones, so a shared expert runs inside the same gather matmul.
    """

    def __init__(self, parts: Sequence[Any], shared: Sequence[Any] = ()) -> None:
        super().__init__()
        self._spec = _quant_spec(parts[0]) if _switch_class(parts[0], QUANTIZED_SWITCH) else None
        self._layout = Layout(tuple(int(part.weight.shape[1]) for part in parts))
        self._experts = int(parts[0].weight.shape[0])
        self._stacked = bool(shared)
        for key in ("weight", "scales", "biases"):
            if key in parts[0]:
                self[key] = _stack_experts(
                    [part[key] for part in parts], [one[key] for one in shared]
                )
                settle(self[key])
        self.freeze()

    @classmethod
    def from_arrays(
        cls,
        arrays: dict[str, mx.array],
        *,
        sizes: tuple[int, ...],
        spec: QuantSpec | None,
        experts: int,
        stacked: bool,
    ) -> Self:
        """A projection over arrays laid out as the merge would have left them: `experts` rows of
        routed experts, then the shared one when `stacked`. The arrays are taken as they are."""
        merged = cls.__new__(cls)
        nn.Module.__init__(merged)
        merged._spec = spec
        merged._layout = Layout(sizes)
        merged._experts = experts
        merged._stacked = stacked
        for key, value in arrays.items():
            merged[key] = value
        merged.freeze()
        return merged

    @staticmethod
    def compatible(parts: Sequence[Any], shared: Sequence[Any] = ()) -> bool:
        if not parts or (not shared and len(parts) < 2):
            return False
        kind = _switch_kind(parts)
        if kind is None or not _same_layout(parts, SWITCH_PROJECTION_AXIS, kind[0]):
            return False
        return not shared or _shared_fits(parts, shared, *kind)

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def stacked(self) -> bool:
        return self._stacked

    @property
    def spec(self) -> QuantSpec | None:
        return self._spec

    def split(self, merged: mx.array) -> tuple[mx.array, ...]:
        return self._layout.split(merged)

    def share_storage(self, parts: Sequence[Any]) -> None:
        """Point each of the original `parts` at its slice of the merged weight (a view).

        Only the vector kernels of a gather matmul read such a view without copying it; the
        callers that keep the originals use them for single-token steps only.
        """
        if self._stacked:
            raise ValueError("a stacked weight has no per-part views")
        for part, (low, high) in zip(parts, pairwise(self._layout.offsets), strict=True):
            for key in self.keys():
                part[key] = self[key][:, low:high]

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        sorted_indices: bool = False,
        lhs_indices: mx.array | None = None,
    ) -> mx.array:
        spec = self._spec
        if spec is None:
            return mx.gather_mm(
                x,
                self["weight"].swapaxes(-1, -2),
                lhs_indices=lhs_indices,
                rhs_indices=indices,
                sorted_indices=sorted_indices,
            )
        return mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            lhs_indices=lhs_indices,
            rhs_indices=indices,
            transpose=True,
            group_size=spec.group_size,
            bits=spec.bits,
            mode=spec.mode,
            sorted_indices=sorted_indices,
        )

    def shared_project(self, x: mx.array) -> tuple[mx.array, ...]:
        """The shared expert's own matmul, on its rows of the stacked weight (no gather)."""
        outputs = []
        for lo, hi in pairwise(self._layout.offsets):
            weight = self["weight"][self._experts, lo:hi]
            if self._spec is None:
                outputs.append(x @ weight.T)
                continue
            biases = self.get("biases")
            outputs.append(
                mx.quantized_matmul(
                    x,
                    weight,
                    scales=self["scales"][self._experts, lo:hi],
                    biases=None if biases is None else biases[self._experts, lo:hi],
                    transpose=True,
                    group_size=self._spec.group_size,
                    bits=self._spec.bits,
                    mode=self._spec.mode,
                )
            )
        return tuple(outputs)


def _stack_experts(parts: list[mx.array], shared: list[mx.array]) -> mx.array:
    """Experts side by side on the output axis, then the shared expert as one more expert.

    Filled slice by slice into one buffer so that the pieces are never copied twice.
    """
    if not shared:
        return mx.concatenate(parts, axis=SWITCH_PROJECTION_AXIS)
    experts, _, *tail = parts[0].shape
    width = sum(part.shape[SWITCH_PROJECTION_AXIS] for part in parts)
    stacked = mx.zeros((experts + 1, width, *tail), dtype=parts[0].dtype)
    low = 0
    for part, one in zip(parts, shared, strict=True):
        high = low + part.shape[SWITCH_PROJECTION_AXIS]
        stacked[:experts, low:high] = part
        stacked[experts, low:high] = one
        low = high
    return stacked


def _switch_kind(parts: Sequence[Any]) -> tuple[tuple[str, ...], type] | None:
    """Array keys and the dense layer type for parts that can be merged, else None."""
    if any(type(part) is not type(parts[0]) or "bias" in part for part in parts):
        return None
    if _switch_class(parts[0], QUANTIZED_SWITCH):
        one_spec = len({_quant_spec(part) for part in parts}) == 1
        if one_spec and all(getattr(part, "global_scale", None) is None for part in parts):
            return ("weight", "scales", "biases"), nn.QuantizedLinear
        return None
    if _switch_class(parts[0], DENSE_SWITCH):
        return ("weight",), nn.Linear
    return None


def _shared_fits(
    parts: Sequence[Any], shared: Sequence[Any], keys: tuple[str, ...], dense: type
) -> bool:
    if len(shared) != len(parts) or any(type(one) is not dense for one in shared):
        return False
    if dense is nn.QuantizedLinear and any(
        _quant_spec(one) != _quant_spec(parts[0]) for one in shared
    ):
        return False
    for part, one in zip(parts, shared, strict=True):
        if "bias" in one:
            return False
        for key in keys:
            if key not in one or one[key].dtype != part[key].dtype:
                return False
            if tuple(one[key].shape) != (part[key].shape[1], *part[key].shape[2:]):
                return False
    return True


def gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Rows of `x` repeated per route and ordered by expert, the order, and its inverse."""
    *_, top_k = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // top_k], flat[order], inv_order


def scatter_unsort(x: mx.array, inv_order: mx.array, shape: tuple[int, ...]) -> mx.array:
    return mx.unflatten(x[inv_order], 0, shape)


def gather_rows(*shape: int) -> mx.array:
    """Constant row numbers for a gather matmul, so no `arange` kernel runs per token."""
    return _gather_rows(shape)


@cache
def _gather_rows(shape: tuple[int, ...]) -> mx.array:
    rows = mx.arange(prod(shape)).reshape(shape)
    mx.eval(rows)
    return rows


def apply_switch(
    projection: Any, x: mx.array, indices: mx.array, lhs_indices: mx.array | None
) -> mx.array:
    """`QuantizedSwitchLinear` / `SwitchLinear` forward with explicit row numbers.

    Anything the plain forward handles beyond that (bias, global scale) is left to the module.
    """
    if isinstance(projection, MergedSwitchLinear):
        return projection(x, indices, lhs_indices=lhs_indices)
    if _switch_class(projection, QUANTIZED_SWITCH) and projection.global_scale is None:
        if "bias" not in projection:
            return mx.gather_qmm(
                x,
                projection["weight"],
                projection["scales"],
                projection.get("biases"),
                lhs_indices=lhs_indices,
                rhs_indices=indices,
                transpose=True,
                group_size=projection.group_size,
                bits=projection.bits,
                mode=projection.mode,
            )
    elif _switch_class(projection, DENSE_SWITCH) and "bias" not in projection:
        return mx.gather_mm(
            x,
            projection["weight"].swapaxes(-1, -2),
            lhs_indices=lhs_indices,
            rhs_indices=indices,
        )
    return projection(x, indices)

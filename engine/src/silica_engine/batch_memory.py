"""Batch KV operations that never hold two copies of a lane.

mlx-lm rebuilds the cache of a batch lazily when sequences leave (`filter`), join (`extend`)
or are cut out (`split`, `finalize`): the new arrays are evaluated together with the next
forward pass, so until then the old arrays stay alive next to the new ones and a lane of N
bytes needs 2N while its membership changes. The governor budgets one copy, so a lane that
fills the budget walks the process into its hard memory limit the moment its first row
finishes.

Here every layer is evaluated as soon as it is rebuilt, which releases the layer it replaces
before the next one is built. The extra memory is one layer, not the lane.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import mlx.core as mx
from mlx.utils import tree_map


def settle(layer: Any) -> None:
    """Evaluate the arrays of one cache layer, so the arrays it was rebuilt from can go."""
    mx.eval(layer.state)


def _owned(array: Any) -> Any:
    """A copy of `array` that owns its buffer; a slice of the leading axis is only a view of it."""
    if not isinstance(array, mx.array) or array.ndim == 0:
        return array
    return array[mx.arange(array.shape[0])]


def detach(layer: Any) -> None:
    """Make the arrays of an extracted row independent of the batch it came from.

    mlx-lm cuts a row out with plain slices (recurrent state) or slices that are contiguous
    (a KV buffer that is exactly full); both are views, and a view keeps the whole batch array
    alive, so a lane that lost one row would still hold a full copy of itself next to the
    rebuilt one for as long as the row is held."""
    layer.state = tree_map(_owned, layer.state)
    settle(layer)


def filter_layers(layers: list[Any], keep: list[int]) -> None:
    for layer in layers:
        layer.filter(keep)
        settle(layer)


def extend_layers(layers: list[Any], other: list[Any]) -> list[Any]:
    """`layers` extended by the rows of `other`, one layer at a time. `other` is consumed."""
    if not layers:
        return other
    if not other:
        return layers
    for layer in layers:
        incoming = other.pop(0)
        layer.extend(incoming)
        settle(layer)
        del incoming
    return layers


def split_layers(
    layers: list[Any], keep: list[int], take: list[int]
) -> tuple[list[Any], list[Any]]:
    """Cut `take` rows out of `layers`: the layers of the rows that stay (empty when none
    stay) and of the rows taken. Both halves of a layer are built before the next layer."""
    stay: list[Any] = []
    taken: list[Any] = []
    while layers:
        layer = layers.pop(0)
        twin = copy.deepcopy(layer)
        if keep:
            layer.filter(keep)
            settle(layer)
            stay.append(layer)
        twin.filter(take)
        settle(twin)
        taken.append(twin)
        del layer, twin
    return stay, taken


def settled_finalize(layers: list[Any]) -> Callable[[], None]:
    """Make `finalize` of every layer evaluate itself; the returned function undoes it."""
    patched: list[Any] = []
    for layer in layers:
        finalize = getattr(layer, "finalize", None)
        if finalize is None:
            continue

        def run(layer: Any = layer, finalize: Callable[[], None] = finalize) -> None:
            finalize()
            settle(layer)

        layer.finalize = run
        patched.append(layer)

    def restore() -> None:
        for layer in patched:
            vars(layer).pop("finalize", None)

    return restore


class StreamedBatch:
    """Mixin for mlx-lm's `GenerationBatch` and `PromptProcessingBatch`: the same bookkeeping,
    with the KV layers rebuilt one at a time (see the module doc)."""

    prompt_cache: list[Any]

    def filter(self, keep: list[int]) -> None:
        layers, self.prompt_cache = self.prompt_cache, []
        super().filter(keep)  # type: ignore[misc]
        if keep:
            filter_layers(layers, keep)
            self.prompt_cache = layers

    def extend(self, batch: Any) -> None:
        mine, theirs = self.prompt_cache, batch.prompt_cache
        self.prompt_cache, batch.prompt_cache = [], []
        super().extend(batch)  # type: ignore[misc]
        self.prompt_cache = extend_layers(mine, theirs)

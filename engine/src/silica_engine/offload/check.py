"""Exactness check of the expert store, run once at load before anything is served from it.

Every layer is driven through a store whose tables hold a single step's experts, so that each
step overwrites the slots of the one before and a third step reads the first one's experts back.
Three things must then hold:

- the bytes in every slot are the bytes of the expert it is recorded to hold, read again from the
  file by another route (a plain cached read);
- what the kernels compute from the slots is what they compute from a table filled once, by that
  other route, and never overwritten: a write the GPU does not see, or sees late, shows here;
- for the first layer the reference is MLX's own reading of the checkpoint (`mx.load`), which
  does not share the offsets this package derives from the headers.

A failure names the layer and what differed, and the model is not served with experts on disk.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Final

import mlx.core as mx
import numpy as np

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL, probe_input, relative_error
from silica_engine.offload import plan as planning
from silica_engine.offload.layout import ExpertLayout
from silica_engine.offload.store import ExpertStore, OffloadError, Table, raw_bytes

PROBE_SEED: Final = 20241222
# The layers whose reference comes from `mx.load`; one covers the code that reads every layer.
LOADED_REFERENCE_LAYERS: Final = (0,)
_log = log.get("offload")


def _steps(layout: ExpertLayout, layer: int) -> list[np.ndarray]:
    """Routes of the probe: two disjoint sets of experts and the first one once more."""
    top_k = layout.experts_per_token
    rng = np.random.default_rng(PROBE_SEED + layer)
    drawn = rng.permutation(layout.experts)[: 2 * top_k]
    first = drawn[:top_k]
    second = drawn[top_k:] if drawn.size >= 2 * top_k else drawn[::-1][:top_k]
    return [first[None, :], second[None, :], first[None, :]]


def _plain_rows(layout: ExpertLayout, layer: int, experts: Sequence[int]) -> list[np.ndarray]:
    """`[extent][expert]` bytes, read through the file cache with no alignment at all."""
    rows: list[np.ndarray] = []
    for extent in layout.extents[layer]:
        fd = os.open(extent.file, os.O_RDONLY)
        try:
            rows.append(
                np.stack(
                    [
                        np.frombuffer(
                            os.pread(fd, extent.row_bytes, extent.row_offset(expert)),
                            dtype=np.uint8,
                        )
                        for expert in experts
                    ]
                )
            )
        finally:
            os.close(fd)
    return rows


def _loaded_rows(layout: ExpertLayout, layer: int, experts: Sequence[int]) -> list[np.ndarray]:
    """The same rows as MLX reads them from the checkpoint by name."""
    rows: list[np.ndarray] = []
    picked = mx.array(list(experts))
    for extent in layout.extents[layer]:
        name = f"{layout.prefix}.{layer}.mlp.switch_mlp.{extent.projection}.{extent.part}"
        tensors = mx.load(str(extent.file))
        if not isinstance(tensors, dict) or name not in tensors:
            raise OffloadError(f"{extent.file.name} holds no tensor {name}")
        taken = mx.contiguous(tensors[name][picked])
        mx.eval(taken)
        rows.append(raw_bytes(taken).reshape(len(experts), -1).copy())
        del tensors, taken
    return rows


def _reference_table(factory: Any, rows: list[np.ndarray]) -> Table:
    table: Table = factory.allocate(rows[0].shape[0])
    for view, source in zip(table.views, rows, strict=True):
        view[: source.shape[0]] = source
    return table


def _check_layer(
    store: ExpertStore, factory: Any, layout: ExpertLayout, layer: int
) -> tuple[float, bool]:
    steps = _steps(layout, layer)
    experts = sorted({int(expert) for step in steps for expert in step.ravel()})
    position = {expert: index for index, expert in enumerate(experts)}
    loaded = layer in LOADED_REFERENCE_LAYERS
    rows = (_loaded_rows if loaded else _plain_rows)(layout, layer, experts)
    reference = _reference_table(factory, rows)
    got: list[mx.array] = []
    want: list[mx.array] = []
    for salt, step in enumerate(steps):
        x = probe_input((1, factory.input_dims), factory.dtype, PROBE_SEED + salt)
        table, slots = store.resolve(layer, mx.array(step.astype(np.uint32)))
        out = factory.routed(table.payload, x, slots)
        mx.eval(out)
        store.note(table, out)
        got.append(out)
        remapped = np.vectorize(position.__getitem__)(step).astype(np.uint32)
        want.append(factory.routed(reference.payload, x, mx.array(remapped)))
        _check_slots(store, layout, layer, step, slots)
    mx.eval(want)
    error = relative_error(want, got)
    exact = all(bool(mx.array_equal(a, b).item()) for a, b in zip(want, got, strict=True))
    return error, exact


def _check_slots(
    store: ExpertStore, layout: ExpertLayout, layer: int, step: np.ndarray, slots: mx.array
) -> None:
    table = store.table(layer)
    experts = [int(expert) for expert in step.ravel()]
    held = np.array(slots).ravel().tolist()
    for view, source in zip(table.views, _plain_rows(layout, layer, experts), strict=True):
        for index, (expert, slot) in enumerate(zip(experts, held, strict=True)):
            if not np.array_equal(view[slot], source[index]):
                raise OffloadError(
                    f"expert store self-check failed: layer {layer} slot {slot} does not hold "
                    f"the bytes of expert {expert} ({source[index].size} bytes compared)"
                )


def verify(layout: ExpertLayout, factories: Sequence[Any], *, readers: int | None = None) -> bool:
    """Run the check over every layer; True when every output was bit-equal, and an
    `OffloadError` when any is outside the tolerance or a slot holds other bytes."""
    top_k = layout.experts_per_token
    tiny = planning.Plan(layout.layers, layout.experts, (), top_k, 0.0)
    store = ExpertStore(
        layout,
        factories,
        cache_bytes=(layout.layers * top_k + layout.experts) * layout.expert_bytes,
        readers=readers,
        fixed_plan=tiny,
    )
    worst = 0.0
    exact = True
    try:
        for layer in range(layout.layers):
            error, same = _check_layer(store, factories[layer], layout, layer)
            if not error <= SELF_CHECK_RTOL:
                raise OffloadError(
                    f"expert store self-check failed: layer {layer} computes a relative error "
                    f"of {error:.3g} against experts read whole (tolerance {SELF_CHECK_RTOL})"
                )
            worst = max(worst, error)
            exact = exact and same
        evictions = store.stats().evictions
    finally:
        store.close()
        mx.clear_cache()
    if evictions == 0 and layout.experts > top_k:
        raise OffloadError("expert store self-check failed: the probe evicted nothing")
    _log.info(
        "offload_self_check",
        layers=layout.layers,
        relative_error=worst,
        bit_equal=exact,
        evictions=evictions,
        tolerance=SELF_CHECK_RTOL,
    )
    return exact

"""MoE blocks that compute with a table of slots instead of every expert's weights.

Two layouts. The mlx-lm qwen3_5 family runs silica's fused block, whose experts are stored with
gate and up side by side and the shared expert as one more row: `PagedSparseMoeBlock` is that
block reading a table of the same layout. The mlx-vlm Qwen4 classes read `switch_mlp` out of the
block from several places (the block itself, the batch-invariant decode, the speculative verify):
`PagedSwitchGLU` takes the place of `switch_mlp` and answers the one call they all fall back to.

A model is loaded lazily, the paged blocks are installed, and only then are the remaining weights
read; the expert tensors of the checkpoint are never loaded as a whole.
"""

from __future__ import annotations

import dataclasses
import importlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final

import mlx.core as mx
from mlx import nn

from silica_engine import log
from silica_engine.fastpath import kernels
from silica_engine.fastpath.linear import (
    PAGED_MARKER,
    QUANTIZED_SWITCH,
    SWITCH_MODULES,
    MergedLinear,
    MergedSwitchLinear,
    QuantSpec,
    gather_sort,
    scatter_unsort,
)
from silica_engine.fastpath.qwen3_5.modules import (
    SWITCH_SORT_THRESHOLD,
    FusedSparseMoeBlock,
    FusedSwitchGLU,
)
from silica_engine.moe_routing import token_alpha_scores
from silica_engine.offload.layout import PROJECTIONS, ExpertLayout, Extent
from silica_engine.offload.store import ExpertStore, OffloadError, Table, raw_bytes

GATE, UP, DOWN = PROJECTIONS
# safetensors dtype names of the MLX dtypes a table can hold.
FILE_DTYPES: Final[dict[str, mx.Dtype]] = {
    "F32": mx.float32,
    "F16": mx.float16,
    "BF16": mx.bfloat16,
    "U32": mx.uint32,
    "U16": mx.uint16,
    "U8": mx.uint8,
}
VLM_LANGUAGE_MODULE: Final = "mlx_vlm.models.qwen4_exp.language"
VLM_FORWARD_CLASS: Final = "Qwen4ExpBatchInvariantForward"
VLM_SWITCH_HOOK: Final = "_switch_glu"
_log = log.get("offload")


def is_paged(module: Any) -> bool:
    return bool(getattr(type(module), PAGED_MARKER, False))


def _spec(projection: Any) -> QuantSpec | None:
    cls = type(projection)
    if cls.__name__ == QUANTIZED_SWITCH and cls.__module__ in SWITCH_MODULES:
        return QuantSpec(
            bits=projection.bits, group_size=projection.group_size, mode=projection.mode
        )
    return None


def _check_extents(switch: Any, extents: Sequence[Extent], experts: int, layer: int) -> None:
    """The bytes of the checkpoint must be the model's own arrays: same dtype, same row size.

    A model whose expert scales were converted to another dtype after the load would read the
    file's bytes as the wrong numbers.
    """
    for extent in extents:
        array = switch[extent.projection][extent.part]
        expected = FILE_DTYPES.get(extent.dtype)
        if (
            expected != array.dtype
            or array.shape[0] != experts
            or tuple(array.shape[1:]) != extent.row_shape
        ):
            raise OffloadError(
                f"layer {layer} {extent.projection}.{extent.part}: the checkpoint holds "
                f"{extent.dtype} rows of shape {extent.row_shape}, the model expects "
                f"{array.dtype} of shape {tuple(array.shape[1:])}"
            )


def _zeros(shape: tuple[int, ...], dtype: mx.Dtype) -> mx.array:
    array = mx.zeros(shape, dtype=dtype)
    mx.eval(array)
    return array


def _float_dtype(switch: Any, parts: Sequence[str]) -> mx.Dtype:
    key = parts[-1] if len(parts) > 1 else parts[0]
    return switch[GATE][key].dtype


class _Factory:
    """What both layouts share: the shapes of one layer's projections."""

    def __init__(self, switch: Any, extents: Sequence[Extent], layout: ExpertLayout, layer: int):
        _check_extents(switch, extents, layout.experts, layer)
        self._parts = layout.parts
        self._spec = _spec(switch[GATE])
        self._shapes = {
            (projection, part): tuple(switch[projection][part].shape[1:])
            for projection in PROJECTIONS
            for part in self._parts
        }
        self._dtypes = {part: switch[GATE][part].dtype for part in self._parts}
        self.dtype = _float_dtype(switch, self._parts)
        self.input_dims = int(switch[DOWN]["weight"].shape[1])
        self.inter = int(switch[GATE]["weight"].shape[1])

    def adopt(self, table: Table) -> None:
        """Nothing in a table of separate projections belongs to a layer but its slots."""


@dataclass(frozen=True, slots=True)
class SlotSwitch:
    """The three projections of a Qwen4 `SwitchGLU`, over a table of slots."""

    gate: MergedSwitchLinear
    up: MergedSwitchLinear
    down: MergedSwitchLinear


def routed_separate(
    payload: SlotSwitch, activation: Any, x: mx.array, slots: mx.array, *, sort: bool
) -> mx.array:
    """`SwitchGLU` on slot numbers: one output per route, `[*slots.shape, hidden]`.

    Unsorted it is the arithmetic of mlx-vlm's batch-invariant forward, sorted that of the stock
    module on a long pass.
    """
    lead = slots.shape
    flat = slots.reshape(-1, lead[-1])
    rows = mx.expand_dims(x.reshape(-1, x.shape[-1]), (-2, -3))
    idx = flat
    inv_order = None
    if sort:
        rows, idx, inv_order = gather_sort(rows, flat)
    up = payload.up(rows, idx, sorted_indices=sort)
    gate = payload.gate(rows, idx, sorted_indices=sort)
    out = payload.down(activation(up, gate), idx, sorted_indices=sort)
    if inv_order is not None:
        out = scatter_unsort(out, inv_order, flat.shape)
    return out.squeeze(-2).reshape(*lead, -1)


class SeparateTables(_Factory):
    """Tables for the mlx-vlm layout: gate, up and down each on its own."""

    def __init__(self, switch: Any, extents: Sequence[Extent], layout: ExpertLayout, layer: int):
        super().__init__(switch, extents, layout, layer)
        self.activation = switch.activation

    def allocate(self, capacity: int) -> Table:
        arrays: dict[tuple[str, str], mx.array] = {
            key: _zeros((capacity, *shape), self._dtypes[key[1]])
            for key, shape in self._shapes.items()
        }
        projections = {
            projection: MergedSwitchLinear.from_arrays(
                {part: arrays[projection, part] for part in self._parts},
                sizes=(self._shapes[projection, "weight"][0],),
                spec=self._spec,
                experts=capacity,
                stacked=False,
            )
            for projection in PROJECTIONS
        }
        return Table(
            capacity=capacity,
            payload=SlotSwitch(projections[GATE], projections[UP], projections[DOWN]),
            views=tuple(raw_bytes(array).reshape(capacity, -1) for array in arrays.values()),
            arrays=tuple(arrays.values()),
        )

    def routed(self, payload: SlotSwitch, x: mx.array, slots: mx.array) -> mx.array:
        return routed_separate(payload, self.activation, x, slots, sort=False)


class MergedTables(_Factory):
    """Tables for silica's fused block: gate and up side by side, the shared expert in the row
    after the last slot."""

    def __init__(
        self,
        switch: Any,
        shared: Any,
        extents: Sequence[Extent],
        layout: ExpertLayout,
        layer: int,
    ):
        super().__init__(switch, extents, layout, layer)
        self._shared = [shared[projection][part] for projection, part in self._shapes]
        mx.eval(self._shared)
        self._hidden = self._shapes[DOWN, "weight"][0]

    def allocate(self, capacity: int) -> Table:
        rows = capacity + 1
        gate_up = {
            part: _zeros((rows, 2 * self.inter, *self._shapes[GATE, part][1:]), self._dtypes[part])
            for part in self._parts
        }
        down = {
            part: _zeros((rows, *self._shapes[DOWN, part]), self._dtypes[part])
            for part in self._parts
        }
        halves = {part: raw_bytes(gate_up[part]).reshape(rows, 2, -1) for part in self._parts}
        views = (
            *(halves[part][:, 0] for part in self._parts),
            *(halves[part][:, 1] for part in self._parts),
            *(raw_bytes(down[part]).reshape(rows, -1) for part in self._parts),
        )
        payload = FusedSwitchGLU(
            MergedSwitchLinear.from_arrays(
                gate_up,
                sizes=(self.inter, self.inter),
                spec=self._spec,
                experts=capacity,
                stacked=True,
            ),
            MergedSwitchLinear.from_arrays(
                down, sizes=(self._hidden,), spec=self._spec, experts=capacity, stacked=True
            ),
        )
        table = Table(
            capacity=capacity,
            payload=payload,
            views=views,
            arrays=(*gate_up.values(), *down.values()),
        )
        self.adopt(table)
        return table

    def adopt(self, table: Table) -> None:
        for view, shared in zip(table.views, self._shared, strict=True):
            view[table.capacity] = raw_bytes(shared)

    def routed(self, payload: FusedSwitchGLU, x: mx.array, slots: mx.array) -> mx.array:
        return payload(x, slots, sort=False)


class PagedSparseMoeBlock(FusedSparseMoeBlock):
    """`FusedSparseMoeBlock` whose experts come from the store."""

    def __init__(
        self,
        *,
        router: MergedLinear,
        store: ExpertStore,
        layer: int,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        table_dtype: mx.Dtype,
    ) -> None:
        nn.Module.__init__(self)
        self.router = router
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.rescale_trained_top_k = None
        self.fused_kernels = False
        self._fused_hidden = 0
        self._fused_dtype = None
        self._fused_ok = False
        self._store = store
        self._layer = layer
        self._table_dtype = table_dtype

    # The parent keeps its experts as a submodule; here they are whatever table the store holds
    # for the layer now, and never part of the parameters.
    @property
    def switch_mlp(self) -> FusedSwitchGLU:  # type: ignore[override]
        payload: FusedSwitchGLU = self._store.table(self._layer).payload
        return payload

    @staticmethod
    def router_of(block: Any, layer: int) -> MergedLinear:
        """The merged router of a stock block, or an error naming why it cannot be paged."""
        parts = [block.gate, block.shared_expert_gate]
        switch, shared = block.switch_mlp, block.shared_expert
        if (
            block.sharding_group is not None
            or not MergedLinear.compatible(parts)
            or not MergedSwitchLinear.compatible(
                [switch.gate_proj, switch.up_proj], [shared.gate_proj, shared.up_proj]
            )
            or not MergedSwitchLinear.compatible([switch.down_proj], [shared.down_proj])
        ):
            raise OffloadError(
                f"layer {layer}: the block's weights do not fit the fused expert layout"
            )
        router = MergedLinear(parts)
        if router.layout.sizes != (block.num_experts, 1):
            raise OffloadError(f"layer {layer}: unexpected router layout {router.layout.sizes}")
        return router

    def __call__(self, x: mx.array, residual: mx.array | None = None) -> mx.array:
        store = self._store
        table = store.table(self._layer)
        router_out = self.router.joined(x, merged=x.shape[-2] == 1)
        small = router_out.size // router_out.shape[-1] * self.top_k < SWITCH_SORT_THRESHOLD
        paged = not table.identity
        inds, scores = kernels.moe_route(
            router_out,
            num_experts=self.num_experts,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob and self.rescale_trained_top_k is None,
            shared_slot=table.capacity if small and not paged else None,
        )
        if paged:
            table, inds = store.resolve(self._layer, inds, shared=small, whole=not small)
        switch: FusedSwitchGLU = table.payload
        if self.rescale_trained_top_k is not None:
            gates = mx.softmax(router_out[..., : self.num_experts], axis=-1, precise=True)
            scores = token_alpha_scores(scores, self.rescale_trained_top_k, gates)
        native = x.dtype == self._table_dtype
        if small and native and self._fused_experts(x):
            out = switch.fused_decode(
                x,
                inds=inds,
                scores=scores,
                router_out=router_out,
                residual=residual,
                num_experts=self.num_experts,
            )
        else:
            inputs = x if native else x.astype(self._table_dtype)
            routed = switch(inputs, inds, sort=False) if small else switch(inputs, inds)
            shared = None if small else switch.shared(inputs)
            if not native:
                routed = routed.astype(x.dtype)
                shared = None if shared is None else shared.astype(x.dtype)
            out = kernels.moe_combine(
                routed, scores, shared, router_out, residual, num_experts=self.num_experts
            )
        if paged:
            store.note(table, out)
        return out


class PagedSwitchGLU(nn.Module):
    """Stands where mlx-vlm keeps a block's `SwitchGLU`.

    It has none of the attributes mlx-vlm's decode and verify read weights from, so they call it
    instead, with the routes of every row at once.
    """

    def __init__(self, store: ExpertStore, layer: int, factory: SeparateTables) -> None:
        super().__init__()
        self._store = store
        self._layer = layer
        self._glu = factory.activation
        self._table_dtype = factory.dtype
        self.num_experts = store.layout.experts
        # True while the block that owns this module runs its own forward (see `paged_block`).
        self.as_module = False

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """The stock module sorts the routes of a long pass by expert; mlx-vlm's decode and
        verify, which reach this call only through their fallback, never sort."""
        sort = self.as_module and indices.size >= SWITCH_SORT_THRESHOLD
        return self.routed(x, indices, sort=sort)

    def routed(self, x: mx.array, indices: mx.array, *, sort: bool) -> mx.array:
        table = self._store.table(self._layer)
        paged = not table.identity
        slots = indices
        if paged:
            table, slots = self._store.resolve(self._layer, indices, whole=sort)
        native = x.dtype == self._table_dtype
        inputs = x if native else x.astype(self._table_dtype)
        out = routed_separate(table.payload, self._glu, inputs, slots, sort=sort)
        if not native:
            out = out.astype(x.dtype)
        if paged:
            self._store.note(table, out)
        return out


@cache
def paged_block(base: type) -> type:
    """The block class of mlx-vlm, telling its paged `switch_mlp` when the call comes from the
    block's own forward. It keeps the name: the fast path finds the block by it."""

    def call(self: Any, x: mx.array) -> mx.array:
        switch = self.switch_mlp
        switch.as_module = True
        try:
            out: mx.array = base.__call__(self, x)
        finally:
            switch.as_module = False
        return out

    return type(base.__name__, (base,), {"__call__": call})


setattr(PagedSwitchGLU, PAGED_MARKER, True)
setattr(PagedSparseMoeBlock, PAGED_MARKER, True)


@dataclass(frozen=True, slots=True)
class Installed:
    store: ExpertStore
    layout: ExpertLayout
    blocks: int


def _moe_layers(model: Any, layout: ExpertLayout) -> list[tuple[Any, Any]]:
    """`(decoder layer, MoE block)` for every layer of the checkpoint's stack, in order."""
    modules = dict(model.named_modules())
    pattern = re.compile(rf"^{re.escape(layout.prefix)}\.(\d+)$")
    found: dict[int, tuple[Any, Any]] = {}
    for name, module in modules.items():
        match = pattern.match(name)
        block = modules.get(f"{name}.mlp") if match else None
        if match and block is not None:
            found[int(match[1])] = (module, block)
    if sorted(found) != list(range(layout.layers)):
        raise OffloadError(
            f"the model has MoE blocks in layers {sorted(found)}, the checkpoint stores experts "
            f"for {layout.layers} layers under {layout.prefix}"
        )
    return [found[index] for index in range(layout.layers)]


def _routed_layout(layout: ExpertLayout, blocks: Sequence[Any]) -> ExpertLayout:
    """The layout with the number of experts the blocks route to now (it can be configured)."""
    top_k = int(blocks[0].top_k)
    if any(
        int(block.top_k) != top_k or int(block.num_experts) != layout.experts for block in blocks
    ):
        raise OffloadError("the MoE blocks do not all route alike")
    return dataclasses.replace(layout, experts_per_token=top_k)


def vlm_hook_missing() -> str | None:
    """Why this mlx-vlm cannot run a paged Qwen4, or None when it can.

    The decode and the verify of mlx-vlm must hand a module without projection attributes the
    whole call; that is tried here on a recorder, not assumed from a version number.
    """
    try:
        forward = getattr(importlib.import_module(VLM_LANGUAGE_MODULE), VLM_FORWARD_CLASS)
        hook = getattr(forward, VLM_SWITCH_HOOK)
    except (ImportError, AttributeError) as exc:
        return f"{VLM_LANGUAGE_MODULE}:{VLM_FORWARD_CLASS}.{VLM_SWITCH_HOOK} is missing ({exc})"
    seen: list[tuple[Any, Any]] = []

    def recorder(x: Any, indices: Any) -> str:
        seen.append((x, indices))
        return PAGED_MARKER

    x = mx.zeros((1, 1, 1))
    indices = mx.zeros((1, 1, 1), dtype=mx.uint32)
    try:
        answer = hook(None, recorder, x, indices)
    except (AttributeError, TypeError, ValueError) as exc:
        return f"{VLM_FORWARD_CLASS}.{VLM_SWITCH_HOOK} does not fall back to the module ({exc})"
    if answer != PAGED_MARKER or len(seen) != 1:
        return f"{VLM_FORWARD_CLASS}.{VLM_SWITCH_HOOK} does not fall back to the module"
    return None


def text_factories(model: Any, layout: ExpertLayout) -> tuple[ExpertLayout, list[Any]]:
    pairs = _moe_layers(model, layout)
    routed = _routed_layout(layout, [block for _, block in pairs])
    return routed, [
        MergedTables(block.switch_mlp, block.shared_expert, routed.extents[index], routed, index)
        for index, (_, block) in enumerate(pairs)
    ]


def install_text(
    model: Any, layout: ExpertLayout, store: ExpertStore, *, fused_kernels: bool
) -> Installed:
    """Replace the MoE blocks of a lazily loaded mlx-lm model with paged ones."""
    pairs = _moe_layers(model, layout)
    for index, (layer, block) in enumerate(pairs):
        paged = PagedSparseMoeBlock(
            router=PagedSparseMoeBlock.router_of(block, index),
            store=store,
            layer=index,
            num_experts=int(block.num_experts),
            top_k=int(block.top_k),
            norm_topk_prob=bool(block.norm_topk_prob),
            table_dtype=_float_dtype(block.switch_mlp, layout.parts),
        )
        paged.fused_kernels = fused_kernels
        paged.train(block.training)
        layer.mlp = paged
    return Installed(store, layout, len(pairs))


def vision_factories(model: Any, layout: ExpertLayout) -> tuple[ExpertLayout, list[Any]]:
    reason = vlm_hook_missing()
    if reason is not None:
        raise OffloadError(f"this mlx-vlm cannot run with experts on disk: {reason}")
    pairs = _moe_layers(model, layout)
    routed = _routed_layout(layout, [block for _, block in pairs])
    return routed, [
        SeparateTables(block.switch_mlp, routed.extents[index], routed, index)
        for index, (_, block) in enumerate(pairs)
    ]


def install_vision(
    model: Any, layout: ExpertLayout, store: ExpertStore, factories: Sequence[Any]
) -> Installed:
    """Put a `PagedSwitchGLU` where each block of a lazily loaded mlx-vlm model keeps its
    experts."""
    pairs = _moe_layers(model, layout)
    for index, (_, block) in enumerate(pairs):
        block.switch_mlp = PagedSwitchGLU(store, index, factories[index])
        stock: type = type(block)
        block.__class__ = paged_block(stock)
    return Installed(store, layout, len(pairs))


def table_bytes(model: Any) -> int:
    """Bytes of the expert tables a model computes with; they are not among its parameters."""
    stores = {id(store): store for store in _stores(model)}
    return sum(store.nbytes for store in stores.values())


def _stores(model: Any) -> list[ExpertStore]:
    return [module._store for _, module in model.named_modules() if is_paged(module)]


def store_of(model: Any) -> ExpertStore | None:
    stores = _stores(model)
    return stores[0] if stores else None

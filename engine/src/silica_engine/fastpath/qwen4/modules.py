"""Replacement behaviour for the Qwen4 modules of mlx-vlm, for passes of more than one token.

Each fused module is the stock module with its class swapped for a subclass whose `__call__` reads
merged weights. The stock attributes stay where they are, because mlx-vlm's single-token decode
and speculative verify do not call these modules: they read `gate`, `switch_mlp.up_proj`,
`in_proj_qkv` and the like directly. Those attributes are views of the merged weights, so every
weight is in memory once, and the merged arrays are held outside the module's parameter tree so
that parameter counts and saved weights stay those of the checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, Final

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.activations import swiglu
from mlx_vlm.models.qwen3_5 import language as qwen3_5_language
from mlx_vlm.models.qwen4_exp import language as qwen4_language

from silica_engine.fastpath import kernels
from silica_engine.fastpath.linear import (
    PAGED_MARKER,
    MergedLinear,
    MergedSwitchLinear,
    gather_sort,
    scatter_unsort,
)

# SwitchGLU sorts the routes by expert once there are this many (token, expert) pairs.
SWITCH_SORT_THRESHOLD: Final = 64
FUSED_MARKER: Final = "silica_fused"
STATE_ATTRIBUTE: Final = "_silica_merged"


@dataclass(slots=True)
class MoeMerged:
    """Router and shared gate in one matmul; gate and up of the routed and the shared expert.

    `gate_up` is None for a block whose routed experts are paged from disk: its `switch_mlp`
    then computes them from a table of slots and there is nothing here to merge."""

    router: MergedLinear
    gate_up: MergedSwitchLinear | None
    shared_gate_up: MergedLinear


@dataclass(slots=True)
class GdnMerged:
    """The four input projections of a GatedDeltaNet layer in one matmul."""

    in_proj: MergedLinear


@dataclass(slots=True)
class HyperMerged:
    """The low-rank mixing projection and the injection gate of a hyper-connection."""

    projection: MergedLinear


def is_fused(module: Any) -> bool:
    return bool(getattr(type(module), FUSED_MARKER, False))


def merged_state(module: Any) -> Any:
    return getattr(module, STATE_ATTRIBUTE)


def build_moe(block: Any) -> MoeMerged | None:
    switch, shared = block.switch_mlp, block.shared_expert
    router_parts = [block.gate, block.shared_expert_gate]
    shared_parts = [shared.gate_proj, shared.up_proj]
    paged = bool(getattr(type(switch), PAGED_MARKER, False))
    if not (
        MergedLinear.compatible(router_parts)
        and MergedLinear.compatible(shared_parts)
        and (paged or MergedSwitchLinear.compatible([switch.gate_proj, switch.up_proj]))
    ):
        return None
    router = MergedLinear(router_parts)
    if router.layout.sizes != (block.num_experts, 1):
        return None
    return MoeMerged(
        router,
        None if paged else MergedSwitchLinear([switch.gate_proj, switch.up_proj]),
        MergedLinear(shared_parts),
    )


def share_moe(block: Any, merged: MoeMerged) -> None:
    merged.router.share_storage([block.gate, block.shared_expert_gate])
    if merged.gate_up is not None:
        merged.gate_up.share_storage([block.switch_mlp.gate_proj, block.switch_mlp.up_proj])
    merged.shared_gate_up.share_storage(
        [block.shared_expert.gate_proj, block.shared_expert.up_proj]
    )


def build_gdn(layer: Any) -> GdnMerged | None:
    parts = [layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a]
    return GdnMerged(MergedLinear(parts)) if MergedLinear.compatible(parts) else None


def share_gdn(layer: Any, merged: GdnMerged) -> None:
    merged.in_proj.share_storage(
        [layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a]
    )


def build_hyper(module: Any) -> HyperMerged | None:
    if "block_inject_weight" not in module:
        return None
    parts = [module.input_mix_weight_down, module.block_inject_weight]
    return HyperMerged(MergedLinear(parts)) if MergedLinear.compatible(parts) else None


def share_hyper(module: Any, merged: HyperMerged) -> None:
    merged.projection.share_storage([module.input_mix_weight_down, module.block_inject_weight])


def route_stage(block: Any, merged: MoeMerged, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Router logits (with the shared gate as the last column), the experts chosen, their scores."""
    router_out = merged.router(x)
    inds, scores = kernels.moe_route(
        router_out,
        num_experts=block.num_experts,
        top_k=block.top_k,
        norm_topk_prob=block.norm_topk_prob,
    )
    return router_out, inds, scores


def shared_stage(block: Any, merged: MoeMerged, x: mx.array) -> mx.array:
    """The shared expert's output: gate and up in one matmul, then down."""
    gate, up = merged.shared_gate_up.project(x, merged=True)
    shared: mx.array = block.shared_expert.down_proj(swiglu(gate, up))
    return shared


def rows_stage(
    x: mx.array, inds: mx.array, do_sort: bool
) -> tuple[mx.array, mx.array, mx.array | None]:
    """The input shaped for the gather matmuls, one row per route, sorted by expert if asked."""
    x = mx.expand_dims(x, (-2, -3))
    if not do_sort:
        return x, inds, None
    return gather_sort(x, inds)


def experts_stage(
    block: Any, merged: MoeMerged, x: mx.array, idx: mx.array, do_sort: bool
) -> mx.array:
    """Gate and up of the routed experts in one gather matmul, then down."""
    switch = block.switch_mlp
    assert merged.gate_up is not None  # callers route paged blocks elsewhere
    gate, up = merged.gate_up.split(merged.gate_up(x, idx, sorted_indices=do_sort))
    out: mx.array = switch.down_proj(switch.activation(up, gate), idx, sorted_indices=do_sort)
    return out


def restore_stage(out: mx.array, inv_order: mx.array | None, shape: tuple[int, ...]) -> mx.array:
    """One row per route back in the order of the tokens."""
    if inv_order is not None:
        out = scatter_unsort(out, inv_order, shape)
    return out.squeeze(-2)


def combine_stage(
    routed: mx.array,
    scores: mx.array,
    shared: mx.array,
    router_out: mx.array,
    num_experts: int,
) -> mx.array:
    return kernels.moe_combine(routed, scores, shared, router_out, None, num_experts=num_experts)


def routed_rows(block: Any, merged: MoeMerged, x: mx.array, inds: mx.array) -> mx.array:
    """The routed experts' outputs, one row per route."""
    do_sort = inds.size >= SWITCH_SORT_THRESHOLD
    if merged.gate_up is None:
        routed: mx.array = block.switch_mlp.routed(x, inds, sort=do_sort)
        return routed
    rows, idx, inv_order = rows_stage(x, inds, do_sort)
    out = experts_stage(block, merged, rows, idx, do_sort)
    return restore_stage(out, inv_order, inds.shape)


def moe_forward(block: Any, merged: MoeMerged, x: mx.array) -> mx.array:
    """The merged-weight forward of a sparse MoE block, for any number of tokens."""
    router_out, inds, scores = route_stage(block, merged, x)
    shared = shared_stage(block, merged, x)
    routed = routed_rows(block, merged, x, inds)
    return combine_stage(routed, scores, shared, router_out, block.num_experts)


@cache
def fused_moe_class(base: type) -> type:
    def call(self: Any, x: mx.array) -> mx.array:
        return moe_forward(self, merged_state(self), x)

    return type(f"Fused{base.__name__}", (base,), {"__call__": call, FUSED_MARKER: True})


@cache
def fused_gdn_class(base: type) -> type:
    """Same recurrence as mlx-vlm's `Qwen3_5GatedDeltaNet.__call__`; only the projections differ."""
    advance = qwen3_5_language._qwen3_5_advance_lengths_info
    update = qwen3_5_language.gated_delta_update

    def call(self: Any, inputs: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        batch, seq, _ = inputs.shape
        if seq == 1:
            return base.__call__(self, inputs, mask, cache)
        merged: GdnMerged = merged_state(self)
        mixed_qkv, z, b, a = merged.in_proj.project(inputs, merged=True)
        z = z.reshape(batch, seq, -1, self.head_v_dim)
        if cache is not None and cache[0] is not None and cache[0].shape[0] == batch:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )
        if mask is not None:
            if mask.shape[0] != batch:
                mask = None
            else:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache.update_window(0, conv_input, self.conv_kernel_size - 1, lengths=cache.lengths)
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(batch, seq, heads, dim)
            for t, heads, dim in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                strict=True,
            )
        ]
        q, k = self._normalize_qk(q, k)
        out, _ = update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            mask=mask,
            use_kernel=not self.training,
            cache=cache,
        )
        if cache is not None and hasattr(cache, "advance"):
            cache.advance(seq)
            advance(cache, seq)
        return self.out_proj(self.norm(out, z).reshape(batch, seq, -1))

    return type(f"Fused{base.__name__}", (base,), {"__call__": call, FUSED_MARKER: True})


@cache
def fused_hyper_class(base: type) -> type:
    def call(self: Any, hyper_input: mx.array) -> Any:
        merged: HyperMerged = merged_state(self)
        normed = self.hc_norm(hyper_input)
        activate, mix_streams, injection_gate = qwen4_language._qwen4_hyper_pointwise(
            self.hc_count, self.hidden_size
        )
        down, injection = merged.projection.project(normed, merged=True)
        mixed = mix_streams(self.input_mix_weight_up(activate(down)), normed)
        return mixed, hyper_input, injection_gate(injection)

    return type(f"Fused{base.__name__}", (base,), {"__call__": call, FUSED_MARKER: True})

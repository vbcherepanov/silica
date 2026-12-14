"""Replacement modules for the qwen3_5 family: same call signatures, fewer kernels per token."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, Self

import mlx.core as mx
from mlx import nn
from mlx_lm.models import qwen3_5 as stock
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.switch_layers import SwiGLU

from silica_engine.fastpath import kernels, moe_fused
from silica_engine.fastpath.linear import (
    MergedLinear,
    MergedSwitchLinear,
    apply_switch,
    gather_rows,
)
from silica_engine.moe_routing import token_alpha_scores

# SwitchGLU sorts tokens by expert once there are this many (token, expert) pairs.
SWITCH_SORT_THRESHOLD: Final = 64
_UNPADDED_ATTRIBUTE: Final = "_silica_unpadded"


def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, top_k = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // top_k], flat[order], inv_order


def _scatter_unsort(x: mx.array, inv_order: mx.array, shape: tuple[int, ...]) -> mx.array:
    return mx.unflatten(x[inv_order], 0, shape)


class FusedMLP(nn.Module):
    """Dense SwiGLU MLP (also the shared expert) with gate and up projections merged."""

    def __init__(self, gate_up: MergedLinear, down_proj: nn.Module) -> None:
        super().__init__()
        self.gate_up = gate_up
        self.down_proj = down_proj

    @classmethod
    def build(cls, mlp: stock.MLP) -> Self | None:
        parts = [mlp.gate_proj, mlp.up_proj]
        if not MergedLinear.compatible(parts):
            return None
        return cls(MergedLinear(parts), mlp.down_proj)

    @property
    def dtype(self) -> mx.Dtype:
        return self.gate_up.dtype

    @property
    def input_dims(self) -> int:
        return self.gate_up.input_dims

    def __call__(self, x: mx.array, residual: mx.array | None = None) -> mx.array:
        gate, up = self.gate_up.project(x, merged=x.shape[-2] == 1)
        y = self.down_proj(swiglu(gate, up))
        return y if residual is None else residual + y


class FusedSwitchGLU(nn.Module):
    """Routed experts with gate and up merged into one gather matmul.

    When the shared expert has the same shape and quantization it is stored as one more expert
    after the routed ones, so decoding runs it inside the same two gather matmuls.
    """

    def __init__(self, gate_up: MergedSwitchLinear, down_proj: Any) -> None:
        super().__init__()
        self.gate_up = gate_up
        self.down_proj = down_proj

    @classmethod
    def build(cls, switch: Any, shared_expert: Any | None = None) -> Self | None:
        parts = [switch.gate_proj, switch.up_proj]
        if type(switch.activation) is not SwiGLU:
            return None
        if shared_expert is not None:
            shared_parts = [shared_expert.gate_proj, shared_expert.up_proj]
            down = [switch.down_proj]
            shared_down = [shared_expert.down_proj]
            if MergedSwitchLinear.compatible(parts, shared_parts) and MergedSwitchLinear.compatible(
                down, shared_down
            ):
                return cls(
                    MergedSwitchLinear(parts, shared_parts),
                    MergedSwitchLinear(down, shared_down),
                )
        if not MergedSwitchLinear.compatible(parts):
            return None
        return cls(MergedSwitchLinear(parts), switch.down_proj)

    @property
    def stacked(self) -> bool:
        return isinstance(self.down_proj, MergedSwitchLinear) and self.down_proj.stacked

    def __call__(self, x: mx.array, indices: mx.array, *, sort: bool | None = None) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= SWITCH_SORT_THRESHOLD if sort is None else sort
        idx = indices
        inv_order = None
        input_rows = hidden_rows = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        else:
            *lead, slots = indices.shape
            input_rows = gather_rows(*lead, 1)
            hidden_rows = gather_rows(*lead, slots)
        gate, up = self.gate_up.split(
            self.gate_up(x, idx, sorted_indices=do_sort, lhs_indices=input_rows)
        )
        hidden = swiglu(gate, up)
        if do_sort:
            x = self.down_proj(hidden, idx, sorted_indices=True)
        else:
            x = apply_switch(self.down_proj, hidden, idx, hidden_rows)
        if inv_order is not None:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)

    def fused_decode_supported(self, hidden: int, dtype: mx.Dtype, slots: int) -> bool:
        """Whether the two fused expert kernels can serve a stacked, quantized block."""
        spec = self.gate_up.spec
        down = self.down_proj
        if not (self.stacked and isinstance(down, MergedSwitchLinear) and down.stacked):
            return False
        if spec is None or down.spec != spec or "biases" not in self.gate_up:
            return False
        inter = self.gate_up.layout.sizes[0]
        return self.gate_up.layout.sizes == (inter, inter) and moe_fused.supported(
            dtype=dtype,
            bits=spec.bits,
            group_size=spec.group_size,
            mode=spec.mode,
            hidden=hidden,
            inter=inter,
            has_biases=True,
            slots=slots,
        )

    def fused_decode(
        self,
        x: mx.array,
        *,
        inds: mx.array,
        scores: mx.array,
        router_out: mx.array,
        residual: mx.array | None,
        num_experts: int,
    ) -> mx.array:
        """Routed and shared experts plus the combine for a few tokens, in two launches."""
        spec = self.gate_up.spec
        assert spec is not None
        *lead, hidden = x.shape
        tokens = x.size // hidden
        slots = inds.shape[-1]
        gate_up = self.gate_up
        down = self.down_proj
        h = moe_fused.gate_up_swiglu(
            x.reshape(tokens, hidden),
            inds.reshape(tokens, slots),
            gate_up["weight"],
            gate_up["scales"],
            gate_up["biases"],
            bits=spec.bits,
            group_size=spec.group_size,
            inter=gate_up.layout.sizes[0],
        )
        out = moe_fused.down_combine(
            h,
            inds=inds.reshape(tokens, slots),
            scores=scores.reshape(tokens, slots - 1),
            router_out=router_out.reshape(tokens, -1),
            weight=down["weight"],
            scales=down["scales"],
            biases=down["biases"],
            residual=None if residual is None else residual.reshape(tokens, hidden),
            bits=spec.bits,
            group_size=spec.group_size,
            num_experts=num_experts,
        )
        return out.reshape(*lead, hidden)

    def shared(self, x: mx.array) -> mx.array:
        gate, up = self.gate_up.shared_project(x)
        (out,) = self.down_proj.shared_project(swiglu(gate, up))
        return out


class FusedSparseMoeBlock(nn.Module):
    """Router and shared-expert gate share one matmul; the glue around the experts is fused."""

    def __init__(
        self,
        *,
        router: MergedLinear,
        switch_mlp: FusedSwitchGLU,
        shared_expert: FusedMLP | None,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
    ) -> None:
        super().__init__()
        self.router = router
        self.switch_mlp = switch_mlp
        if shared_expert is not None:
            self.shared_expert = shared_expert
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        # Set by moe_routing.apply_rescale: the trained expert count when weights are rescaled.
        self.rescale_trained_top_k: int | None = None
        self.fused_kernels = False
        self._fused_hidden = 0
        self._fused_dtype: Any = None
        self._fused_ok = False

    @classmethod
    def build(cls, block: stock.SparseMoeBlock) -> Self | None:
        if block.sharding_group is not None:
            return None
        parts = [block.gate, block.shared_expert_gate]
        switch = FusedSwitchGLU.build(block.switch_mlp, block.shared_expert)
        if switch is None or not MergedLinear.compatible(parts):
            return None
        shared = None if switch.stacked else FusedMLP.build(block.shared_expert)
        if shared is None and not switch.stacked:
            return None
        router = MergedLinear(parts)
        if router.layout.sizes != (block.num_experts, 1):
            return None
        return cls(
            router=router,
            switch_mlp=switch,
            shared_expert=shared,
            num_experts=block.num_experts,
            top_k=block.top_k,
            norm_topk_prob=block.norm_topk_prob,
        )

    @property
    def dtype(self) -> mx.Dtype:
        return self.router.dtype

    @property
    def input_dims(self) -> int:
        return self.router.input_dims

    def _fused_experts(self, x: mx.array) -> bool:
        if not self.fused_kernels:
            return False
        if self._fused_hidden != x.shape[-1] or self._fused_dtype != x.dtype:
            self._fused_hidden = x.shape[-1]
            self._fused_dtype = x.dtype
            self._fused_ok = self.switch_mlp.fused_decode_supported(
                x.shape[-1], x.dtype, self.top_k + 1
            )
        return self._fused_ok

    def __call__(self, x: mx.array, residual: mx.array | None = None) -> mx.array:
        router_out = self.router.joined(x, merged=x.shape[-2] == 1)
        stacked = self.switch_mlp.stacked
        small = router_out.size // router_out.shape[-1] * self.top_k < SWITCH_SORT_THRESHOLD
        inds, scores = kernels.moe_route(
            router_out,
            num_experts=self.num_experts,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob and self.rescale_trained_top_k is None,
            shared_slot=self.num_experts if stacked and small else None,
        )
        if self.rescale_trained_top_k is not None:
            gates = mx.softmax(router_out[..., : self.num_experts], axis=-1, precise=True)
            scores = token_alpha_scores(scores, self.rescale_trained_top_k, gates)
        if stacked and small and self._fused_experts(x):
            return self.switch_mlp.fused_decode(
                x,
                inds=inds,
                scores=scores,
                router_out=router_out,
                residual=residual,
                num_experts=self.num_experts,
            )
        if stacked and small:
            experts = self.switch_mlp(x, inds, sort=False)
            shared = None
        else:
            experts = self.switch_mlp(x, inds)
            shared = self.switch_mlp.shared(x) if stacked else self.shared_expert(x)
        return kernels.moe_combine(
            experts, scores, shared, router_out, residual, num_experts=self.num_experts
        )


class FusedGatedDeltaNet(nn.Module):
    """GatedDeltaNet whose four input projections run as one matmul."""

    def __init__(self, source: stock.GatedDeltaNet, in_proj: MergedLinear) -> None:
        super().__init__()
        self.hidden_size = source.hidden_size
        self.num_v_heads = source.num_v_heads
        self.num_k_heads = source.num_k_heads
        self.head_k_dim = source.head_k_dim
        self.head_v_dim = source.head_v_dim
        self.key_dim = source.key_dim
        self.value_dim = source.value_dim
        self.conv_kernel_size = source.conv_kernel_size
        self.conv_dim = source.conv_dim
        self.in_proj = in_proj
        self.conv1d = source.conv1d
        self.dt_bias = source.dt_bias
        self.A_log = source.A_log
        self.norm = source.norm
        self.out_proj = source.out_proj
        self._a_log_f32 = source.A_log.astype(mx.float32)
        self._shape = kernels.GdnShape(
            key_heads=self.num_k_heads,
            value_heads=self.num_v_heads,
            head_dim=self.head_k_dim,
            conv_kernel=self.conv_kernel_size,
            eps=source.layer_norm_epsilon,
        )

    @classmethod
    def build(cls, layer: stock.GatedDeltaNet) -> Self | None:
        if layer.sharding_group is not None:
            return None
        parts = [layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a]
        if not MergedLinear.compatible(parts):
            return None
        return cls(layer, MergedLinear(parts))

    @property
    def dtype(self) -> mx.Dtype:
        return self.in_proj.dtype

    @property
    def input_dims(self) -> int:
        return self.in_proj.input_dims

    def __call__(
        self, inputs: mx.array, mask: mx.array | None = None, cache: Any | None = None
    ) -> mx.array:
        batch, seq, _ = inputs.shape
        if self._decodes_in_kernels(inputs, mask, cache):
            return self._decode(inputs, mask, cache)
        qkv, z, b, a = self.in_proj.project(inputs, merged=seq == 1)
        z = z.reshape(batch, seq, self.num_v_heads, self.head_v_dim)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, seq)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(batch, seq, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                strict=True,
            )
        ]

        state = cache[1] if cache is not None else None
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        if cache is not None and getattr(cache, "recording", False) and cache.lengths is None:
            cache.select = self._selector(conv_input, (q, k, v, a, b), state)
        out, state = gated_delta_update(
            q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training
        )
        if cache is not None:
            cache[1] = state
            cache.advance(seq)

        out = self.norm(out, z)
        return self.out_proj(out.reshape(batch, seq, -1))

    def _selector(
        self,
        conv_input: mx.array,
        steps: tuple[mx.array, mx.array, mx.array, mx.array, mx.array],
        state: mx.array | None,
    ) -> Callable[[int], tuple[mx.array, mx.array | None]]:
        """Conv window and recurrent state as they were after the first `count` positions.

        Used to take back the tail of a multi-position pass without running the layer again:
        the recurrence is replayed over the saved inputs only, which is the same arithmetic the
        pass itself ran, so the result equals the state it would have had.
        """
        q, k, v, a, b = steps
        window = self.conv_kernel_size - 1

        def select(count: int) -> tuple[mx.array, mx.array | None]:
            conv = mx.contiguous(conv_input[:, count : count + window, :])
            if count == 0:
                return conv, state
            _, kept = gated_delta_update(
                q[:, :count],
                k[:, :count],
                v[:, :count],
                a[:, :count],
                b[:, :count],
                self.A_log,
                self.dt_bias,
                state,
                None,
                use_kernel=not self.training,
            )
            return conv, kept

        return select

    def _decodes_in_kernels(
        self, inputs: mx.array, mask: mx.array | None, cache: Any | None
    ) -> bool:
        return (
            inputs.shape[1] == 1
            and cache is not None
            and cache.lengths is None
            and self.head_k_dim == self.head_v_dim
            and not self.training
            and kernels.gdn_decode_supported(
                self._shape, inputs.dtype, dt_bias=self.dt_bias, norm_weight=self.norm.weight
            )
        )

    def _decode(self, inputs: mx.array, mask: mx.array | None, cache: Any) -> mx.array:
        batch = inputs.shape[0]
        proj = self.in_proj(inputs)
        conv_state = cache[0]
        if conv_state is None:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )
        state = cache[1]
        if state is None:
            state = mx.zeros(
                (batch, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32
            )
        q, k, v, g, beta, cache[0] = kernels.gdn_front(
            proj,
            conv_state,
            conv_weight=self.conv1d.weight,
            a_log=self._a_log_f32,
            dt_bias=self.dt_bias,
            shape=self._shape,
            mask=mask,
        )
        out, cache[1] = kernels.delta_step(
            q[:, None],
            k[:, None],
            v[:, None],
            g=g[:, None],
            beta=beta[:, None],
            state=state,
        )
        # `ArraysCache.advance` would only decrement a left padding that is zero (or absent) here,
        # which never changes a mask, but costs a kernel per layer and token.
        return self.out_proj(kernels.gdn_back(out, proj, self.norm.weight, self._shape, mask))


def _unpadded(cache: Any) -> bool:
    """True for a batch cache none of whose rows is left-padded.

    Then every row sits at the same position `cache._idx` and no key is masked at decode. The
    answer is remembered on the cache for as long as its `left_padding` array stays the same
    object, which it does until rows are added or removed; so the one device read happens when
    the batch changes, not on every token.
    """
    if not isinstance(cache, BatchKVCache):
        return False
    padding = cache.left_padding
    memo = getattr(cache, _UNPADDED_ATTRIBUTE, None)
    if memo is None or memo[0] is not padding:
        memo = (padding, not any(padding.tolist()))
        setattr(cache, _UNPADDED_ATTRIBUTE, memo)
    return bool(memo[1])


class FusedAttention(nn.Module):
    """Gated full attention whose q, k and v projections run as one matmul."""

    def __init__(self, source: stock.Attention, qkv_proj: MergedLinear) -> None:
        super().__init__()
        self.num_key_value_heads = source.num_key_value_heads
        self.num_attention_heads = source.num_attention_heads
        self.head_dim = source.head_dim
        self.scale = source.scale
        self.qkv_proj = qkv_proj
        self.o_proj = source.o_proj
        self.q_norm = source.q_norm
        self.k_norm = source.k_norm
        self.rope = source.rope

    @classmethod
    def build(cls, layer: stock.Attention) -> Self | None:
        parts = [layer.q_proj, layer.k_proj, layer.v_proj]
        if not MergedLinear.compatible(parts):
            return None
        return cls(layer, MergedLinear(parts))

    @property
    def dtype(self) -> mx.Dtype:
        return self.qkv_proj.dtype

    @property
    def input_dims(self) -> int:
        return self.qkv_proj.input_dims

    def __call__(
        self, x: mx.array, mask: mx.array | str | None = None, cache: Any | None = None
    ) -> mx.array:
        batch, length, _ = x.shape
        q_proj_output, keys, values = self.qkv_proj.project(x, merged=length == 1)
        queries, gate = mx.split(
            q_proj_output.reshape(batch, length, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch, length, -1)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(batch, length, self.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(batch, length, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            offset = cache.offset
            if length == 1 and _unpadded(cache):
                # One token for rows that all sit at the same position: a plain offset replaces
                # the per-row array, and nothing is masked.
                offset = cache._idx  # the position every row shares
                mask = None
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class FusedDecoderLayer(nn.Module):
    """Decoder layer whose MLP also takes over the residual add."""

    def __init__(self, source: stock.DecoderLayer, replaced: dict[str, nn.Module]) -> None:
        super().__init__()
        self.is_linear = source.is_linear
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        for name in ("linear_attn", "self_attn", "mlp"):
            module = replaced.get(name, source.get(name))
            if module is not None:
                self[name] = module
        self._mlp_adds_residual = isinstance(self.mlp, FusedMLP | FusedSparseMoeBlock)

    def __call__(
        self, x: mx.array, mask: mx.array | str | None = None, cache: Any | None = None
    ) -> mx.array:
        attention = self.linear_attn if self.is_linear else self.self_attn
        h = x + attention(self.input_layernorm(x), mask, cache)
        normed = self.post_attention_layernorm(h)
        if self._mlp_adds_residual:
            return self.mlp(normed, residual=h)
        return h + self.mlp(normed)

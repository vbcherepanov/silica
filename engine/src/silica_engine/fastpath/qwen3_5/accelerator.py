"""Accelerator for the qwen3_5 family (GatedDeltaNet + full attention, dense or MoE)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import mlx.core as mx
from mlx_lm.models import qwen3_5 as stock

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL
from silica_engine.fastpath.linear import deferred
from silica_engine.fastpath.qwen3_5 import probes
from silica_engine.fastpath.qwen3_5.modules import (
    FusedAttention,
    FusedDecoderLayer,
    FusedGatedDeltaNet,
    FusedMLP,
    FusedSparseMoeBlock,
)
from silica_engine.fastpath.report import Report


@dataclass(frozen=True, slots=True)
class Fusion:
    name: str
    attribute: str
    stock_type: type
    build: Callable[[Any], Any | None]
    probe: Callable[[Any, Any], float]


FUSIONS: Final = (
    Fusion(
        "gated_delta_net",
        "linear_attn",
        stock.GatedDeltaNet,
        FusedGatedDeltaNet.build,
        probes.gated_delta_net,
    ),
    Fusion("attention", "self_attn", stock.Attention, FusedAttention.build, probes.attention),
    Fusion("moe", "mlp", stock.SparseMoeBlock, FusedSparseMoeBlock.build, probes.mlp),
    Fusion("mlp", "mlp", stock.MLP, FusedMLP.build, probes.mlp),
)


class Qwen35Accelerator:
    name: ClassVar[str] = "qwen3_5"

    def apply(
        self,
        model: Any,
        *,
        fused_moe: bool = False,
        verified: bool = False,
        materialize: bool = True,
    ) -> Report:
        applied: Counter[str] = Counter()
        kept: Counter[str] = Counter()
        found = False
        for text_model in [m for m in model.modules() if isinstance(m, stock.Qwen3_5TextModel)]:
            found = True
            if text_model.pipeline_size != 1:
                kept["model:pipeline_parallel"] += 1
                continue
            for index, layer in enumerate(text_model.layers):
                with nullcontext() if materialize else deferred():
                    replacement = self._accelerate_layer(
                        index,
                        layer,
                        applied,
                        kept,
                        fused_moe=fused_moe,
                        verified=verified,
                        materialize=materialize,
                    )
                if replacement is not None:
                    text_model.layers[index] = replacement
                mx.clear_cache()
        return Report(
            model_type=str(getattr(model, "model_type", "")),
            accelerator=self.name if found else None,
            applied=dict(applied),
            kept_stock=dict(kept),
        )

    @staticmethod
    def _accelerate_layer(
        index: int,
        layer: Any,
        applied: Counter[str],
        kept: Counter[str],
        *,
        fused_moe: bool,
        verified: bool,
        materialize: bool,
    ) -> FusedDecoderLayer | None:
        if type(layer) is not stock.DecoderLayer:
            return None
        replaced: dict[str, Any] = {}
        names: list[str] = []
        for fusion in FUSIONS:
            original: Any = layer.get(fusion.attribute)
            if type(original) is not fusion.stock_type:
                continue
            fused = fusion.build(original)
            if fused is None:
                kept[f"{fusion.name}:unsupported_weights"] += 1
                continue
            if isinstance(fused, FusedSparseMoeBlock):
                fused.fused_kernels = fused_moe
            fused.train(layer.training)
            if materialize:
                mx.eval(fused.parameters())
            if not verified and _failed(index, fusion.name, fusion.probe(original, fused)):
                kept[f"{fusion.name}:self_check"] += 1
                continue
            replaced[fusion.attribute] = fused
            names.append(fusion.name)
        if not replaced:
            return None
        candidate = FusedDecoderLayer(layer, replaced)
        candidate.train(layer.training)
        if not verified and _failed(index, "decoder_layer", probes.decoder_layer(layer, candidate)):
            kept["decoder_layer:self_check"] += 1
            return None
        applied.update(names)
        return candidate


def _failed(index: int, component: str, error: float) -> bool:
    if error <= SELF_CHECK_RTOL:
        return False
    log.get("fastpath").warning(
        "self_check_failed",
        layer=index,
        component=component,
        relative_error=error,
        tolerance=SELF_CHECK_RTOL,
    )
    return True

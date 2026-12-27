"""Accelerator for the Qwen4 classes of mlx-vlm: merged projections and fused MoE glue.

What it rewrites is what the stock modules run for a pass of several tokens, which is the prompt
being read. mlx-vlm decodes a single token, and verifies speculative tokens, through its own
batch-invariant forward that reads the weights out of the modules instead of calling them, so
nothing here changes those passes (they keep working: the stock attributes stay, as views of the
merged weights). `decode` is what points that forward at the merged weights.

Not ported, and why:
- the shared expert as one more expert of the routed gather: it pays only in a step of a few
  tokens, which never reaches these modules;
- the GatedDeltaNet decode kernels: they normalise q and k with an RMS norm and a gate of the
  Qwen3.5 layout, Qwen4 adds the epsilon to the sum of squares and uses its own gated norm;
- the 4-stream residual of the hyper-connections stays in mlx-vlm's compiled pointwise functions;
  in the real checkpoints the merge of the mixing projection and the injection gate is refused
  (`hyper_connection:unsupported_weights`): the first is quantized, the second a dense matrix, and
  `MergedLinear` joins weights of one kind only. The decode forward runs them as two Metal kernels
  that read the stock weights (see `decode` and `hyper_kernels`);
- attention (q, k, v and the indexer projection): QSA selects blocks between the projections.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import mlx.core as mx

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.fastpath.report import Report

LANGUAGE_MODULE: Final = "mlx_vlm.models.qwen4_exp.language"
MODEL_CLASS: Final = "Qwen4ExpModel"
MOE_CLASS: Final = "Qwen4ExpSparseMoeBlock"
GDN_CLASS: Final = "Qwen4ExpGatedDeltaNet"
HYPER_CLASS: Final = "Qwen4ExpGatedResidual"


@dataclass(frozen=True, slots=True)
class Fusion:
    """One kind of module: how to merge its weights, run it, and view the originals into them."""

    name: str
    class_name: str
    attribute: str | None
    build: Callable[[Any], Any | None]
    swap_class: Callable[[type], type]
    share: Callable[[Any, Any], None]
    trace: Callable[[Any, mx.Dtype, int], list[mx.array]]
    probe_input: Callable[[Any], tuple[mx.Dtype, int]]


class Qwen4Accelerator:
    name: ClassVar[str] = "qwen4"

    def apply(
        self,
        model: Any,
        *,
        fused_moe: bool = False,
        verified: bool = False,
        materialize: bool = True,
    ) -> Report:
        del fused_moe
        language = sys.modules.get(LANGUAGE_MODULE)
        if language is None:
            return Report(model_type=_model_type(model))
        text_model_type = getattr(language, MODEL_CLASS)
        applied: Counter[str] = Counter()
        kept: Counter[str] = Counter()
        found = False
        fusions = _fusions()
        for text_model in [m for m in model.modules() if isinstance(m, text_model_type)]:
            found = True
            if fusions is None:
                kept["model:unsupported_mlx_vlm"] += 1
                continue
            if not materialize:
                kept["model:not_materialized"] += 1
                continue
            for index, layer in enumerate(text_model.layers):
                for fusion, module in _targets(fusions, layer):
                    self._fuse(index, fusion, module, verified=verified, applied=applied, kept=kept)
                mx.clear_cache()
        return Report(
            model_type=_model_type(model),
            accelerator=self.name if found else None,
            applied=dict(applied),
            kept_stock=dict(kept),
        )

    @staticmethod
    def _fuse(
        index: int,
        fusion: Fusion,
        module: Any,
        *,
        verified: bool,
        applied: Counter[str],
        kept: Counter[str],
    ) -> None:
        from silica_engine.fastpath.qwen4 import modules  # noqa: PLC0415 - needs mlx-vlm

        if modules.is_fused(module):
            return
        merged = fusion.build(module)
        if merged is None:
            kept[f"{fusion.name}:unsupported_weights"] += 1
            return
        dtype, width = fusion.probe_input(merged)
        reference = [] if verified else fusion.trace(module, dtype, width)
        mx.eval(reference)
        original = type(module)
        module.__class__ = fusion.swap_class(original)
        setattr(module, modules.STATE_ATTRIBUTE, merged)
        if not verified:
            candidate = fusion.trace(module, dtype, width)
            error = relative_error(reference, candidate)
            if error > SELF_CHECK_RTOL:
                log.get("fastpath").warning(
                    "self_check_failed",
                    layer=index,
                    component=fusion.name,
                    relative_error=error,
                    tolerance=SELF_CHECK_RTOL,
                )
                module.__class__ = original
                delattr(module, modules.STATE_ATTRIBUTE)
                kept[f"{fusion.name}:self_check"] += 1
                return
        fusion.share(module, merged)
        applied[fusion.name] += 1


def _model_type(model: Any) -> str:
    config = getattr(model, "config", None)
    return str(getattr(config, "model_type", getattr(model, "model_type", "")))


def _targets(fusions: tuple[Fusion, ...], layer: Any) -> list[tuple[Fusion, Any]]:
    found: list[tuple[Fusion, Any]] = []
    for fusion in fusions:
        if fusion.attribute is not None:
            module = layer.get(fusion.attribute)
            if module is not None and type(module).__name__ == fusion.class_name:
                found.append((fusion, module))
        else:
            for name in ("attn_hyper_connection", "mlp_hyper_connection"):
                module = layer.get(name)
                if module is not None and type(module).__name__ == fusion.class_name:
                    found.append((fusion, module))
    return found


def _fusions() -> tuple[Fusion, ...] | None:
    """The fusions, or None when this mlx-vlm lacks an internal they rely on."""
    try:
        from silica_engine.fastpath.qwen4 import modules, probes  # noqa: PLC0415
    except (ImportError, AttributeError) as exc:
        log.get("fastpath").warning("qwen4_unsupported_mlx_vlm", reason=str(exc))
        return None
    return (
        Fusion(
            "moe",
            MOE_CLASS,
            "mlp",
            modules.build_moe,
            modules.fused_moe_class,
            modules.share_moe,
            probes.moe,
            lambda merged: (merged.router.dtype, merged.router.input_dims),
        ),
        Fusion(
            "gated_delta_net",
            GDN_CLASS,
            "linear_attn",
            modules.build_gdn,
            modules.fused_gdn_class,
            modules.share_gdn,
            probes.gdn,
            lambda merged: (merged.in_proj.dtype, merged.in_proj.input_dims),
        ),
        Fusion(
            "hyper_connection",
            HYPER_CLASS,
            None,
            modules.build_hyper,
            modules.fused_hyper_class,
            modules.share_hyper,
            probes.hyper,
            lambda merged: (merged.projection.dtype, merged.projection.input_dims),
        ),
    )

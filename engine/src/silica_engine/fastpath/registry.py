"""Runs every rewrite that fits a loaded model: family plugins first, then the generic ones."""

from __future__ import annotations

from collections import Counter
from typing import Any, ClassVar, Protocol

from mlx import nn

from silica_engine.fastpath.generic import merge_projections
from silica_engine.fastpath.qwen3_5 import Qwen35Accelerator
from silica_engine.fastpath.qwen4 import Qwen4Accelerator
from silica_engine.fastpath.report import Report


class Accelerator(Protocol):
    """A rewrite for modules of known classes; it finds its targets in the module tree itself."""

    name: ClassVar[str]

    def apply(
        self, model: Any, *, fused_moe: bool, verified: bool, materialize: bool
    ) -> Report: ...


FAMILIES: tuple[Accelerator, ...] = (Qwen35Accelerator(), Qwen4Accelerator())
GENERIC_NAME = "generic"


def accelerate(
    model: Any,
    *,
    generic: bool = False,
    fused_moe: bool = False,
    verified: bool = False,
    materialize: bool = True,
) -> Report:
    """Rewrite `model` in place for faster decoding; anything unrecognised stays as it is.

    `generic` also merges sibling projections found by tracing, in models no plugin knows.
    `fused_moe` runs the routed experts of a few-token step in two fused kernels; measured gain
    over the stock gather matmuls is within a couple of percent, so it stays opt-in.
    `verified` skips the self-check runs of the rewritten modules: the caller has seen the same
    weights pass them with this software on this machine (see `Report.self_checked`).
    `materialize=False` builds the rewritten modules without computing their weights, for a caller
    that loads those weights from elsewhere; it needs `verified`, since nothing can be compared.
    """
    if not materialize and (not verified or generic):
        raise ValueError("materialize=False needs verified=True and no generic merging")
    if not isinstance(model, nn.Module):
        return Report(model_type=str(getattr(model, "model_type", "")))
    applied: Counter[str] = Counter()
    kept: Counter[str] = Counter()
    names: list[str] = []
    for family in FAMILIES:
        report = family.apply(
            model, fused_moe=fused_moe, verified=verified, materialize=materialize
        )
        if report.accelerator is not None:
            names.append(report.accelerator)
        applied.update(report.applied)
        kept.update(report.kept_stock)
    generic_applied, generic_kept = merge_projections(model) if generic else (Counter(), Counter())
    if generic_applied:
        names.append(GENERIC_NAME)
    applied.update(generic_applied)
    kept.update(generic_kept)
    return Report(
        model_type=str(getattr(model, "model_type", "")),
        accelerator="+".join(names) or None,
        applied=dict(applied),
        kept_stock=dict(kept),
    )

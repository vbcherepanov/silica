"""Deciding on and installing the expert offload while an engine loads its model.

The decision is arithmetic on the checkpoint's headers and the engine's limits (`decide`), taken
before any weight is read. The installation works on a lazily loaded model: the paged blocks go
in, the self-check runs, and the caller then reads the weights that are left.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

from silica_engine import jail, log, protocol, sizing
from silica_engine.config import EngineConfig
from silica_engine.memory import KvShape, derive_kv_budget
from silica_engine.modalities import probe
from silica_engine.offload.layout import ExpertLayout, find

if TYPE_CHECKING:
    from silica_engine.offload import blocks

TEXT_CONFIG_KEY: Final = "text_config"
MAX_POSITIONS_KEY: Final = "max_position_embeddings"
CACHE_TAG: Final = "-offload"
# The counts of use a paged model leaves in its cache folder for its next load.
USAGE_FILE: Final = "offload-usage.json"
_log = log.get("offload")


@dataclass(frozen=True, slots=True)
class Decision:
    """Whether the experts stay on disk, and with what. `rows_per_step` is how many rows of a
    step the cache is sized for; the engine admits no more sequences than that at once."""

    plan: sizing.OffloadPlan
    layout: ExpertLayout | None = None
    rows_per_step: int = 0

    @property
    def enabled(self) -> bool:
        return self.plan.enabled and self.layout is not None

    def report(self) -> protocol.OffloadReport | None:
        """What the ready frame says of a model whose experts are all in memory; None for a
        model without experts."""
        if self.layout is None:
            return None
        return protocol.OffloadReport(mode=sizing.Offload.OFF.value, auto=self.plan.auto)

    def apply(self, cfg: EngineConfig) -> EngineConfig:
        """The configuration the engine goes on with: offload resolved to on or off, the KV
        budget the plan left room for (unless one was asked for) and the concurrency the cache
        is sized for."""
        if not self.enabled:
            return dataclasses.replace(cfg, offload=sizing.Offload.OFF.value)
        return dataclasses.replace(
            cfg,
            offload=sizing.Offload.ON.value,
            offload_cache_bytes=self.plan.cache_bytes,
            kv_budget_bytes=(
                cfg.kv_budget_bytes if cfg.kv_budget_bytes is not None else self.plan.kv_bytes
            ),
            max_num_seqs=min(cfg.max_num_seqs, self.rows_per_step),
        )


def cache_tag(cfg: EngineConfig) -> str:
    """Caches written by an engine asked to page its experts stay apart from the others: its
    prompt passes run other kernels, within the tolerance of the self-check."""
    return CACHE_TAG if cfg.offload == sizing.Offload.ON else ""


def usage_path(cfg: EngineConfig) -> Path | None:
    """Where a paged model keeps its counts of use between runs; None without a cache folder."""
    return cfg.cache_dir / USAGE_FILE if cfg.cache_dir is not None else None


def wanted(cfg: EngineConfig) -> bool:
    """Whether a resolved configuration (`Decision.apply`) pages the experts."""
    return cfg.offload == sizing.Offload.ON and cfg.offload_cache_bytes is not None


def _kv_bytes(config: Mapping[str, Any]) -> int:
    text = config.get(TEXT_CONFIG_KEY, config)
    try:
        return probe.kv_bytes_per_token(dict(text))
    except (KeyError, ValueError, TypeError):
        return 0


def _kv_layers(config: Mapping[str, Any]) -> int:
    """Layers that hold keys and values, counted from the configuration before any load."""
    text = config.get(TEXT_CONFIG_KEY, config)
    try:
        return probe._attention_layers(dict(text))
    except (KeyError, ValueError, TypeError):
        return 0


def decide(
    cfg: EngineConfig,
    config: Mapping[str, Any],
    *,
    runtime_bytes: int,
    rows_wanted: int | None = None,
    held_elsewhere_bytes: int = 0,
) -> Decision:
    """Resolve `cfg.offload` for this model under this engine's limits.

    `rows_wanted` is the most rows a step may have (the configured concurrency when not given)
    and `held_elsewhere_bytes` the part of the weight files the engine does not keep in memory
    for other reasons (a table mapped from disk, a head it does not use).
    Raises `sizing.OffloadError` when offload is asked for and cannot be had.
    """
    mode = sizing.Offload(cfg.offload)
    layout = find(cfg.model, config)
    if layout is not None and held_elsewhere_bytes:
        layout = dataclasses.replace(
            layout, resident_bytes=max(layout.resident_bytes - held_elsewhere_bytes, 0)
        )
    if mode is sizing.Offload.OFF:
        return Decision(sizing.OffloadPlan(enabled=False, auto=False), layout)
    hard = jail.policed_limit_bytes(cfg.hard_limit_bytes) or 0
    if layout is None or hard <= 0 or cfg.memory_limit_bytes is None:
        if mode is sizing.Offload.ON:
            raise sizing.OffloadError(
                "offload is on, but the model has no experts that can stay on disk"
                if layout is None
                else "offload is on, but the engine has no hard limit to size the cache under"
            )
        return Decision(sizing.OffloadPlan(enabled=False, auto=True), layout)
    per_token = _kv_bytes(config)
    max_model_len = cfg.max_model_len or max_positions(config)
    derived = (
        derive_kv_budget(
            KvShape(per_token, 0, cfg.max_num_seqs, max_model_len),
            cfg.memory_limit_bytes,
            sizing.Sizing(cfg.sizing),
        )
        if per_token > 0 and max_model_len > 0
        else 0
    )

    plan = sizing.plan_offload(
        mode=mode.value,
        requested_cache_bytes=cfg.offload_cache_bytes,
        shape=layout,
        hard=hard,
        weights=layout.resident_bytes + layout.experts_bytes,
        runtime=runtime_bytes,
        kv_layers=_kv_layers(config),
        kv=cfg.kv_budget_bytes if cfg.kv_budget_bytes is not None else derived,
        kv_explicit=cfg.kv_budget_bytes is not None,
        min_kv=sizing.kv_floor(per_token, 0),
        rows_per_step=rows_wanted or cfg.max_num_seqs,
        working_floor=cfg.working_reserve_bytes or 0,
    )
    if not plan.enabled:
        return Decision(plan, layout)
    _log.info(
        "offload_decided",
        auto=plan.auto,
        cache_bytes=plan.cache_bytes,
        floor_bytes=plan.floor_bytes,
        kv_bytes=plan.kv_bytes,
        rows_per_step=plan.rows,
        experts_bytes=layout.experts_bytes,
        resident_bytes=layout.resident_bytes,
    )
    return Decision(plan, layout, plan.rows)


def max_positions(config: Mapping[str, Any]) -> int:
    """The context length the configuration states; 0 when it states none."""
    text = config.get(TEXT_CONFIG_KEY, config)
    return int(text.get(MAX_POSITIONS_KEY, 0))


@runtime_checkable
class HoldsOffload(Protocol):
    """A handler whose model may have its experts on disk."""

    @property
    def offload(self) -> blocks.Installed | None: ...

    @property
    def offload_report(self) -> protocol.OffloadReport | None: ...


def install(
    model: Any,
    decision: Decision,
    *,
    vision: bool,
    fused_kernels: bool = False,
    readers: int | None = None,
    usage: Path | None = None,
) -> blocks.Installed:
    """Put the paged blocks into a lazily loaded model, after the store passed its self-check.

    Imports MLX; `decide` does not.
    """
    from silica_engine.offload import blocks, check  # noqa: PLC0415
    from silica_engine.offload.store import ExpertStore  # noqa: PLC0415

    layout = decision.layout
    if layout is None or not decision.enabled:
        raise sizing.OffloadError("offload was not decided for this model")
    routed, factories = (
        blocks.vision_factories(model, layout) if vision else blocks.text_factories(model, layout)
    )
    check.verify(routed, factories, readers=readers)
    store = ExpertStore(
        routed,
        factories,
        cache_bytes=decision.plan.cache_bytes,
        rows_per_step=decision.rows_per_step,
        readers=readers,
        auto=decision.plan.auto,
        usage_path=usage,
    )
    store.set_self_check(True)
    if vision:
        return blocks.install_vision(model, routed, store, factories)
    return blocks.install_text(model, routed, store, fused_kernels=fused_kernels)

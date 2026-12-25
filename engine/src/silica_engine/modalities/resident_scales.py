"""Whether the n-gram table keeps its scales and biases in memory.

Resident scales save two page faults per looked-up row; they cost their size in memory for as
long as the model is loaded. With `auto` the choice follows the machine: the scales stay when the
whole plan (weights with them, the KV budget the engine would pick, the working space) fits under
the memory limit, so they never take memory the KV cache was planned to use.
"""

from __future__ import annotations

from dataclasses import dataclass

from silica_engine import log
from silica_engine.modalities.kinds import AUTO

TRUE = "true"
FALSE = "false"


@dataclass(frozen=True, slots=True)
class ScalesDecision:
    resident: bool
    reason: str
    scales_bytes: int
    limit_bytes: int | None

    def fields(self) -> dict[str, object]:
        return {
            "resident": self.resident,
            "reason": self.reason,
            "scales_bytes": self.scales_bytes,
            "memory_limit_bytes": self.limit_bytes,
        }


def resolve_resident_scales(
    setting: str,
    *,
    scales_bytes: int,
    weights_bytes: int,
    kv_budget_bytes: int,
    scratch_bytes: int,
    limit_bytes: int | None,
) -> ScalesDecision:
    """Resolve `auto | true | false`. `weights_bytes` counts the scales as resident."""
    if setting == TRUE:
        return ScalesDecision(True, "set by option", scales_bytes, limit_bytes)
    if setting == FALSE:
        return ScalesDecision(False, "set by option", scales_bytes, limit_bytes)
    if setting != AUTO:
        raise ValueError(f"ngram_resident_scales is {setting!r}, not auto, true or false")
    if limit_bytes is None:
        return ScalesDecision(True, "no memory limit to plan against", scales_bytes, limit_bytes)
    need = weights_bytes + kv_budget_bytes + scratch_bytes
    if need <= limit_bytes:
        return ScalesDecision(True, "plan fits with the scales resident", scales_bytes, limit_bytes)
    return ScalesDecision(
        False,
        f"plan needs {need} bytes with the scales resident, over the limit by {need - limit_bytes}",
        scales_bytes,
        limit_bytes,
    )


def log_decision(decision: ScalesDecision, setting: str) -> None:
    log.get("ngram").info("ngram_resident_scales", setting=setting, **decision.fields())

"""Result of an acceleration pass."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Report:
    """What `accelerate` did: components replaced, and components left as stock with the reason."""

    model_type: str
    accelerator: str | None = None
    applied: Mapping[str, int] = field(default_factory=dict)
    kept_stock: Mapping[str, int] = field(default_factory=dict)

    @property
    def self_checked(self) -> bool:
        """Whether something was replaced and no replacement failed its self-check."""
        return self.changed and not any("self_check" in reason for reason in self.kept_stock)

    @property
    def changed(self) -> bool:
        return any(self.applied.values())

    def fields(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "accelerator": self.accelerator,
            "applied": dict(self.applied),
            "kept_stock": dict(self.kept_stock),
        }

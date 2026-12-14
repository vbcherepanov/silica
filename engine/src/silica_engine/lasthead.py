"""Logits of one position per row, without running the output projection on the others.

A prompt pass normally ends before its last token, which then goes through the model again as a
decode step just to produce the first logits. When the last token rides in the pass instead, the
projection to the vocabulary must still run on that one position only: on every position it
would cost more than the step it replaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx

# Architectures whose `__call__` is exactly `body(tokens, cache)` followed by the tied embedding
# or `lm_head`; any other model keeps the separate step.
SPLIT_MODULES: Final = frozenset(
    {
        "mlx_lm.models.llama",
        "mlx_lm.models.qwen2",
        "mlx_lm.models.qwen3",
        "mlx_lm.models.qwen3_moe",
    }
)


@dataclass(frozen=True, slots=True)
class LastLogits:
    """Runs the body of a model over a prompt and projects only the chosen positions."""

    model: Any

    def __call__(self, tokens: mx.array, cache: list[Any], last: mx.array) -> mx.array:
        """Logits, one row per sequence, at position `last[row]` of `tokens[row]`."""
        hidden = self.model.model(tokens, cache)
        picked = mx.take_along_axis(hidden, last[:, None, None], axis=1)
        if self.model.args.tie_word_embeddings:
            logits = self.model.model.embed_tokens.as_linear(picked)
        else:
            logits = self.model.lm_head(picked)
        return logits[:, 0, :]  # type: ignore[no-any-return]


def last_logits_of(model: Any) -> LastLogits | None:
    """The splitter for `model`, or None when its architecture is not known to be splittable."""
    if type(model).__module__ not in SPLIT_MODULES:
        return None
    return LastLogits(model)

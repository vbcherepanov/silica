"""How many experts a mixture-of-experts model routes each token to, and how the weights are scaled.

Experimental. A model is trained with a fixed number of experts per token (k); `active_experts`
routes to r of them instead, and `token-alpha` rescales the renormalised top-r weights by
`sum(softmax over top-r) / sum(softmax over top-k)` per token so that their total keeps the
magnitude the trained top-k had. The shared expert is untouched. Whether this helps a model's
answers is not established here; the default is the trained behaviour, bit for bit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from silica_engine import log

if TYPE_CHECKING:
    import mlx.core as mx

RESCALE_NONE: Final = "none"
RESCALE_TOKEN_ALPHA: Final = "token-alpha"  # noqa: S105 - a mode name, not a secret
RESCALE_MODES: Final = (RESCALE_NONE, RESCALE_TOKEN_ALPHA)
EXPERT_COUNT_KEYS: Final = ("num_experts", "n_routed_experts", "num_local_experts")
EXPERTS_PER_TOKEN_KEY: Final = "num_experts_per_tok"  # noqa: S105 - a config key
TEXT_CONFIG_KEY: Final = "text_config"
CACHE_TAG_PREFIX: Final = "-moe"
# The second definition of alpha (mass of the trained top-k of the whole softmax): states written
# under the first one, which was a plain renormalisation for fewer experts than trained, differ.
CACHE_TAG_RESCALED: Final = "a2"


class MoeRoutingError(ValueError):
    """The routing options do not fit the model."""


@dataclass(frozen=True, slots=True)
class Experts:
    """The expert counts of a model's config: how many it has and how many it routes to."""

    total: int
    trained_per_token: int


def read_experts(model_dir: Path) -> Experts | None:
    """The expert counts from `config.json`, or None for a model that has no experts."""
    try:
        config: dict[str, Any] = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None
    for section in (config, config.get(TEXT_CONFIG_KEY) or {}):
        total = next((section[key] for key in EXPERT_COUNT_KEYS if key in section), None)
        per_token = section.get(EXPERTS_PER_TOKEN_KEY)
        if isinstance(total, int) and isinstance(per_token, int) and total > 0 and per_token > 0:
            return Experts(total=total, trained_per_token=per_token)
    return None


def validate(model_dir: Path, active: int | None, rescale: str) -> None:
    """Reject options that do not fit the model's config (raises MoeRoutingError)."""
    if rescale not in RESCALE_MODES:
        raise MoeRoutingError(f"moe_rescale must be one of {RESCALE_MODES}, got {rescale!r}")
    if active is None and rescale == RESCALE_NONE:
        return
    experts = read_experts(model_dir)
    if experts is None:
        raise MoeRoutingError(
            "moe_active_experts and moe_rescale need a mixture-of-experts model; "
            f"{model_dir} has no expert counts in its config"
        )
    if active is not None and not 1 <= active <= experts.total:
        raise MoeRoutingError(
            f"moe_active_experts must be within [1, {experts.total}], got {active}"
        )


def cache_tag(model_dir: Path, active: int | None, rescale: str) -> str:
    """A suffix for the names of caches, empty while the routing is the trained one.

    Another number of experts changes every hidden state after the first MoE layer, so keys and
    values written under one setting must never be read under another.
    """
    experts = read_experts(model_dir)
    trained = experts.trained_per_token if experts else None
    if active in (None, trained) and rescale == RESCALE_NONE:
        return ""
    count = active if active is not None else trained
    suffix = CACHE_TAG_RESCALED if rescale == RESCALE_TOKEN_ALPHA else ""
    return f"{CACHE_TAG_PREFIX}{count}{suffix}"


def token_alpha_scores(
    raw: mx.array, trained_top_k: int, gates: mx.array | None = None
) -> mx.array:
    """The weights of the routed experts, renormalised to sum to 1 and scaled by alpha.

    `raw` holds the softmax probabilities of the routed experts on its last axis. Alpha is their
    sum over the probability mass of the `trained_top_k` most probable experts of the whole
    softmax, `gates` (all experts, last axis): fewer routed experts than trained ones then give
    alpha < 1 the way more of them give alpha > 1. Without `gates` the mass is taken from the
    routed experts alone, which is the same whenever at least `trained_top_k` are routed.
    """
    import mlx.core as mx  # noqa: PLC0415 - the config module imports this one; MLX stays out of probes

    probabilities = raw.astype(mx.float32)
    total = probabilities.sum(axis=-1, keepdims=True)
    pool = probabilities if gates is None else gates.astype(mx.float32)
    trained = mx.topk(pool, min(trained_top_k, pool.shape[-1]), axis=-1).sum(axis=-1, keepdims=True)
    return (probabilities / total * (total / trained)).astype(raw.dtype)


def moe_blocks(model: Any) -> list[Any]:
    """The sparse mixture-of-experts blocks of a model (stock or fused)."""
    return [
        module
        for _, module in model.named_modules()
        if hasattr(module, "top_k")
        and hasattr(module, "num_experts")
        and hasattr(module, "switch_mlp")
    ]


def apply_active_experts(model: Any, active: int | None) -> int | None:
    """Route every MoE block to `active` experts; returns the trained number (None: no change).

    Runs before the fast path is built, which reads the number from the block it replaces.
    """
    blocks = moe_blocks(model)
    if active is None:
        return None
    if not blocks:
        raise MoeRoutingError(
            "moe_active_experts: the model has no sparse mixture-of-experts blocks"
        )
    trained = blocks[0].top_k
    for block in blocks:
        if not 1 <= active <= block.num_experts:
            raise MoeRoutingError(
                f"moe_active_experts must be within [1, {block.num_experts}], got {active}"
            )
        block.top_k = active
    log.get("moe_routing").info(
        "active_experts", trained=trained, active=active, blocks=len(blocks)
    )
    return int(trained)


def apply_rescale(model: Any, rescale: str, trained_top_k: int) -> None:
    """Switch the fused MoE blocks to `rescale`; raises if any block is not a fused one."""
    if rescale == RESCALE_NONE:
        return
    blocks = moe_blocks(model)
    if not blocks:
        raise MoeRoutingError("moe_rescale: the model has no sparse mixture-of-experts blocks")
    for block in blocks:
        if not hasattr(block, "rescale_trained_top_k"):
            raise MoeRoutingError(
                "moe_rescale needs the fast path to have replaced every MoE block; "
                "enable it, or the model's blocks are not supported"
            )
        block.rescale_trained_top_k = trained_top_k
    log.get("moe_routing").info("rescale", mode=rescale, trained=trained_top_k, blocks=len(blocks))

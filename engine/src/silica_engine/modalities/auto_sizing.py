"""Amounts a non-chat engine derives from its memory plan instead of fixed byte and token counts.

Every function takes the sizing mode: `fixed` returns the amount the engine always used.
"""

from __future__ import annotations

from typing import Final

from silica_engine import sizing
from silica_engine.memory import MemoryPlan
from silica_engine.sizing import Sizing

MIB: Final = 1024 * 1024
# One job at a time and the cache is cleared between jobs: a large cache only hoards freed
# buffers (a long text-to-speech request peaked at several GiB above its working set).
FIXED_CACHE_BYTES: Final = 256 * MIB
# mlx-vlm keeps two whole-cache snapshots, which one conversation already fills.
FIXED_PREFIX_SNAPSHOTS: Final = 32
# The shortest prompt worth a snapshot of its own; shorter ones never bound the count.
SNAPSHOT_MIN_TOKENS: Final = 256
# The prompt-reading estimate holds for one chunk of one prompt; a pass is given this share of
# the working memory, the rest stays for the image encoder and the decode batch.
PREFILL_WORKING_SHARE: Final = sizing.Share(1, 2)


def cache_bytes(memory_limit_bytes: int, mode: Sizing) -> int:
    """The MLX buffer cache of a non-chat engine."""
    if mode is Sizing.AUTO:
        return sizing.BUFFER_CACHE.of(memory_limit_bytes)
    return FIXED_CACHE_BYTES


def working_bytes(plan: MemoryPlan) -> int:
    """What the plan leaves under the MLX limit besides the weights and the KV budget."""
    return max(0, plan.memory_limit_bytes - plan.model_bytes - plan.kv_budget_bytes)


def snapshot_entries(budget_bytes: int, kv_bytes_per_token: int, mode: Sizing) -> int:
    """How many whole-cache snapshots the prefix cache may hold.

    Automatic sizing lets the memory budget alone decide (mlx-vlm drops the oldest snapshot
    when a new one would exceed it): the count is as many of the shortest snapshots as the
    budget holds, so it never binds first.
    """
    if mode is not Sizing.AUTO or kv_bytes_per_token <= 0:
        return FIXED_PREFIX_SNAPSHOTS
    return max(1, budget_bytes // (SNAPSHOT_MIN_TOKENS * kv_bytes_per_token))


def prefill_step_tokens(
    configured: int,
    *,
    explicit: bool,
    working: int,
    activation_bytes_per_token: int,
    floor: int,
    mode: Sizing,
) -> int:
    """Tokens of a prompt one prefill step reads.

    `configured` is the option's value and the upper step. Automatic sizing lowers it to what
    the working memory holds when the model's activations per prompt token are known; a value
    the user set, fixed sizing, and a model without that estimate keep `configured`.
    """
    if mode is not Sizing.AUTO or explicit or activation_bytes_per_token <= 0 or working <= 0:
        return configured
    fits = PREFILL_WORKING_SHARE.of(working) // activation_bytes_per_token
    return max(min(floor, configured), min(configured, fits))

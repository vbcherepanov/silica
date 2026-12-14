"""Scenario that killed the engine at its hard limit, run as the benchmark runs it: an empty cache
directory, a burst of short chat requests first, then 32 clients with ~3500-token prompts, 8B
model, every finished request spilling its state to disk while the others are still prefilling."""

from __future__ import annotations

import random
from collections.abc import Iterator

import pytest
from harness import EngineProcess, models_root

MODEL = models_root() / "Qwen3-8B-4bit-mlx"
# Exact limits the gateway computes for the 8b model on the 64 GB development machine
# (about 17.0 GiB memory limit, 18.0 GiB hard footprint limit).
MEMORY_LIMIT_BYTES = 18_259_999_978
HARD_LIMIT_BYTES = 19_333_644_288
GIB = 1 << 30
# The gateway's benchmark configuration: KV budget 12 GiB, 128 sequences.
KV_BUDGET_BYTES = 12 * GIB
MAX_NUM_SEQS = 128
CLIENTS = 32
SHORT_CLIENTS = 128
SHORT_TOKENS = 64
# A prompt answered from the cache must skip nearly all of its tokens.
MIN_CACHED_SHARE = 0.9
# Share of the burst's prompts that must be found in the cache afterwards. Rows that finish in
# the same decode step share one step's extraction room, so the rest of them lose their state.
MIN_REUSED_SHARE = 0.25
PROMPT_WORDS = 1500
MAX_TOKENS = 128
WORDS = [
    "river",
    "stone",
    "lantern",
    "harbour",
    "orchard",
    "meadow",
    "window",
    "copper",
    "ladder",
    "marble",
    "feather",
]

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}"),
]


def _prompt(seed: int) -> str:
    rng = random.Random(seed)
    text = " ".join(rng.choice(WORDS) + str(rng.randrange(1000)) for _ in range(PROMPT_WORDS))
    return text + "\n\nList five words from the text above."


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[EngineProcess]:
    process = EngineProcess(
        MODEL,
        "--memory-limit-bytes",
        str(MEMORY_LIMIT_BYTES),
        "--hard-limit-bytes",
        str(HARD_LIMIT_BYTES),
        "--kv-budget-bytes",
        str(KV_BUDGET_BYTES),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        cache_dir=tmp_path_factory.mktemp("prefix-cache"),
    )
    try:
        yield process
    finally:
        process.close()


def test_long_prompts_wait_in_the_queue_and_never_reach_the_hard_limit(
    engine: EngineProcess,
) -> None:
    short_ids = [f"short-{i}" for i in range(SHORT_CLIENTS)]
    for index, request_id in enumerate(short_ids):
        engine.chat(request_id, f"Say hello number {index} in one word.", max_tokens=SHORT_TOKENS)
    assert [o.error for o in engine.wait(*short_ids)] == [None] * SHORT_CLIENTS
    ids = [f"long-{i}" for i in range(CLIENTS)]
    for index, request_id in enumerate(ids):
        engine.chat(request_id, _prompt(index), max_tokens=MAX_TOKENS)
    outcomes = engine.wait(*ids)
    assert [o.error for o in outcomes] == [None] * CLIENTS
    assert {o.fin for o in outcomes} <= {"stop", "length"}
    assert engine.process.poll() is None
    peak = max(stats.footprint_bytes for stats in engine.stats)
    assert 0 < peak < HARD_LIMIT_BYTES


def test_prompts_of_the_burst_are_answered_from_the_cache_afterwards(
    engine: EngineProcess,
) -> None:
    """The states the burst left behind are reused, whichever tier holds them. Rows that finish
    together may lose their state when the memory has no room to copy it out, so not every
    prompt is expected back, but most are."""
    ids = [f"again-{i}" for i in range(CLIENTS)]
    for index, request_id in enumerate(ids):
        engine.chat(request_id, _prompt(index), max_tokens=1)
    outcomes = engine.wait(*ids)
    assert [o.error for o in outcomes] == [None] * CLIENTS
    reused = [
        o
        for o in outcomes
        if o.usage is not None and o.usage.cached_tokens >= MIN_CACHED_SHARE * o.usage.prompt_tokens
    ]
    assert len(reused) >= MIN_REUSED_SHARE * CLIENTS

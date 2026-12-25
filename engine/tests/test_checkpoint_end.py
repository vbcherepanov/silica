"""A long prompt is kept at its end, so that its repeat and the turns that extend it skip it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_text import SchedulerRig, build_model

from silica_engine.prefix_cache import BLOCK_TOKENS
from silica_engine.scheduler import MIN_TOKENS_AFTER_CHECKPOINT

STABLE_TOKENS = 3 * BLOCK_TOKENS
TAIL_TOKENS = 20


def _prompt(seed: int, tail: int) -> list[int]:
    shared = [3 + (i * 7) % 200 for i in range(STABLE_TOKENS)]
    return shared + [3 + (seed * 13 + i) % 200 for i in range(tail)]


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[SchedulerRig]:
    made = SchedulerRig(build_model(), tmp_path)
    yield made
    made.close()


def test_a_repeated_long_prompt_without_a_stable_prefix_reuses_the_state_at_its_end(
    rig: SchedulerRig,
) -> None:
    prompt = _prompt(1, TAIL_TOKENS)
    rig.ask("a", prompt)
    end = len(prompt) - MIN_TOKENS_AFTER_CHECKPOINT
    assert any(len(entry.tokens) == end for entry in rig.cache._entries.values())
    before = rig.cache.counters.cached_tokens
    rig.ask("b", prompt)
    assert rig.cache.counters.cached_tokens - before == end


def test_a_longer_prompt_that_starts_with_an_earlier_one_reuses_its_end_state(
    rig: SchedulerRig,
) -> None:
    prompt = _prompt(1, TAIL_TOKENS)
    rig.ask("a", prompt)
    before = rig.cache.counters.cached_tokens
    rig.ask("b", [*prompt, *range(5, 45)])
    assert rig.cache.counters.cached_tokens - before == len(prompt) - MIN_TOKENS_AFTER_CHECKPOINT


def test_the_end_state_is_kept_once_and_accounted_like_any_checkpoint(rig: SchedulerRig) -> None:
    prompt = _prompt(1, TAIL_TOKENS)
    rig.ask("a", prompt)
    end = len(prompt) - MIN_TOKENS_AFTER_CHECKPOINT
    kept = [e for e in rig.cache._entries.values() if len(e.tokens) == end]
    assert len(kept) == 1
    assert len(rig.cache._entries) == 2, "the end state and the finished sequence, nothing else"
    held = sum(e.nbytes for e in rig.cache._entries.values() if e.cache is not None)
    assert rig.cache.ram_bytes == held


def test_a_prompt_that_is_mostly_a_stable_prefix_keeps_the_stable_checkpoint(
    rig: SchedulerRig,
) -> None:
    prompt = _prompt(1, TAIL_TOKENS)
    rig.ask("a", prompt, STABLE_TOKENS)
    end = len(prompt) - MIN_TOKENS_AFTER_CHECKPOINT
    assert any(len(entry.tokens) == STABLE_TOKENS for entry in rig.cache._entries.values())
    assert all(len(entry.tokens) != end for entry in rig.cache._entries.values())


def test_a_short_prompt_is_not_split(rig: SchedulerRig) -> None:
    rig.ask("a", _prompt(1, 0)[:40])
    assert all(len(entry.tokens) > 40 for entry in rig.cache._entries.values()) or not (
        rig.cache._entries
    )


def test_a_model_that_trims_keeps_no_end_state(tmp_path: Path) -> None:
    made = SchedulerRig(build_model(recurrent=False), tmp_path)
    try:
        prompt = _prompt(1, TAIL_TOKENS)
        made.ask("a", prompt)
        end = len(prompt) - MIN_TOKENS_AFTER_CHECKPOINT
        assert all(len(entry.tokens) != end for entry in made.cache._entries.values())
    finally:
        made.close()

"""Draft decoding through a real engine process: scheduler, wire protocol, stats."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from harness import EngineProcess, small_model_dir

from silica_engine import protocol

MODEL = small_model_dir()
MEMORY_LIMIT = str(6 * 2**30)
SOURCE = """def merge_intervals(intervals):
    ordered = sorted(intervals, key=lambda item: item[0])
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [tuple(item) for item in merged]


def total_length(intervals):
    return sum(end - start for start, end in merge_intervals(intervals))
"""
EDIT = f"Rewrite this file, renaming merge_intervals to coalesce. Output only code.\n\n{SOURCE}"

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}"),
]


def greedy(seed: int | None = None) -> protocol.Sampling:
    return protocol.Sampling(temperature=0.0, seed=seed)


def sampled(seed: int | None) -> protocol.Sampling:
    return protocol.Sampling(temperature=0.8, top_k=20, seed=seed)


@pytest.fixture(scope="module")
def drafting() -> Iterator[EngineProcess]:
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT, "--draft", "lookup")
    try:
        yield process
    finally:
        process.close()


@pytest.fixture(scope="module")
def plain() -> Iterator[EngineProcess]:
    # Drafting is the default; the reference engine for the comparisons must not draft.
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT, "--draft", "off")
    try:
        yield process
    finally:
        process.close()


def stats_when_idle(engine: EngineProcess) -> protocol.Stats:
    return engine.wait_stats(lambda stats: stats.running == 0)


def test_editing_text_is_drafted_and_matches_plain_output(
    drafting: EngineProcess, plain: EngineProcess
) -> None:
    plain.chat("edit", EDIT, max_tokens=160, sampling=greedy())
    (expected,) = plain.wait("edit")
    drafting.chat("edit", EDIT, max_tokens=160, sampling=greedy())
    (out,) = drafting.wait("edit")
    assert out.error is None
    assert out.content == expected.content
    assert out.fin == expected.fin
    assert out.tokens == expected.tokens
    stats = stats_when_idle(drafting)
    assert stats.draft_passes_total > 0
    assert 0 < stats.draft_accepted_total <= stats.draft_tokens_total
    assert stats_when_idle(plain).draft_passes_total == 0


def test_stop_strings_and_logprobs_behave_as_without_drafts(
    drafting: EngineProcess, plain: EngineProcess
) -> None:
    fields = {"max_tokens": 120, "sampling": greedy(), "stop": ["merged.append"], "logprobs": True}
    plain.chat("stop", EDIT, **fields)
    (expected,) = plain.wait("stop")
    drafting.chat("stop", EDIT, **fields)
    (out,) = drafting.wait("stop")
    assert expected.fin == "stop"
    assert out.fin == "stop"
    assert out.content == expected.content
    assert "merged.append" not in out.content
    assert [entry.id for entry in out.logprobs] == [entry.id for entry in expected.logprobs]
    for got, want in zip(out.logprobs, expected.logprobs, strict=True):
        assert got.l == pytest.approx(want.l, abs=0.15)


def test_seeded_sampling_is_not_drafted_unless_asked(drafting: EngineProcess) -> None:
    before = stats_when_idle(drafting).draft_passes_total
    drafting.chat("seeded", EDIT, max_tokens=120, sampling=sampled(seed=7))
    (first,) = drafting.wait("seeded")
    drafting.chat("seeded-again", EDIT, max_tokens=120, sampling=sampled(seed=7))
    (second,) = drafting.wait("seeded-again")
    assert first.content == second.content
    assert stats_when_idle(drafting).draft_passes_total == before


def test_unseeded_sampling_is_drafted(drafting: EngineProcess) -> None:
    before = stats_when_idle(drafting).draft_passes_total
    drafting.chat("free", EDIT, max_tokens=160, sampling=sampled(seed=None))
    (out,) = drafting.wait("free")
    assert out.error is None
    assert out.tokens > 0
    assert stats_when_idle(drafting).draft_passes_total > before


def test_concurrent_requests_leave_solo_mode_and_finish(drafting: EngineProcess) -> None:
    drafting.chat("long", EDIT, max_tokens=200, sampling=greedy())
    while drafting.outcomes.get("long") is None or drafting.outcomes["long"].tokens < 10:
        drafting.pump()
    drafting.chat("late", "Say hi in three words.", max_tokens=12, sampling=greedy())
    long_run, late = drafting.wait("long", "late")
    assert long_run.error is None
    assert late.error is None
    assert long_run.tokens > 10
    assert late.content.strip()

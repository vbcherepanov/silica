"""A request's thinking budget: past it the end-of-thinking marker is forced."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
import structlog
from fake_text import (
    NEWLINE_TOKEN,
    THINK_END,
    THINK_START,
    SchedulerRig,
    build_model,
)

from silica_engine import scheduler as scheduler_module
from silica_engine.prompt import THINKING_INSIDE, THINKING_MAYBE, THINKING_NONE
from silica_engine.protocol import Sampling
from silica_engine.thinking import (
    Budget,
    BudgetProcessor,
    FirstToken,
    Markers,
    closing_newlines,
    markers_of,
)

PROMPT = [3 + (i * 7) % 200 for i in range(20)]
MARKERS = Markers(start=THINK_START, end=(THINK_END,), suffix=(NEWLINE_TOKEN, NEWLINE_TOKEN))
INSIDE: dict[str, Any] = {
    "initial_state": "reasoning",
    "parse_markers": True,
    "thinking": THINKING_INSIDE,
    "max_tokens": 12,
}


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[SchedulerRig]:
    made = SchedulerRig(build_model(), tmp_path, thinking=True)
    yield made
    made.close()


def _channels(rig: SchedulerRig, name: str) -> list[str]:
    return [channel for channel, _ in rig.chunks(name)]


def test_the_budget_forces_the_marker_and_the_answer_follows(rig: SchedulerRig) -> None:
    rig.ask("a", PROMPT, thinking_budget=3, **INSIDE)
    channels = _channels(rig, "a")
    assert channels[:3] == ["reasoning"] * 3
    assert set(channels[3:]) == {"content"}
    assert len(channels) >= 4
    # The forced marker and the two newlines are tokens of the reply like any other.
    assert rig.completion_tokens("a") == INSIDE["max_tokens"]
    assert rig.chunks("a")[3:5] == [("content", f"<{NEWLINE_TOKEN}>")] * 2


def test_a_budget_that_is_not_reached_changes_nothing(rig: SchedulerRig) -> None:
    rig.ask("plain", PROMPT, **INSIDE)
    rig.ask("budget", PROMPT, thinking_budget=1000, **INSIDE)
    assert rig.chunks("budget") == rig.chunks("plain")
    assert rig.completion_tokens("budget") == rig.completion_tokens("plain")


def test_a_budget_of_zero_closes_the_block_at_once(rig: SchedulerRig) -> None:
    rig.ask("a", PROMPT, thinking_budget=0, **INSIDE)
    channels = _channels(rig, "a")
    assert "reasoning" not in channels
    assert channels[0] == "content"
    assert rig.chunks("a")[0] == ("content", f"<{NEWLINE_TOKEN}>")


def test_rows_of_one_batch_keep_their_own_budgets(rig: SchedulerRig) -> None:
    rig.submit("short", PROMPT, thinking_budget=2, **INSIDE)
    rig.submit("long", PROMPT, thinking_budget=5, **INSIDE)
    rig.submit("free", PROMPT, **INSIDE)
    rig.wait("short", "long", "free")
    assert _channels(rig, "short")[:2] == ["reasoning"] * 2
    assert _channels(rig, "short")[2] == "content"
    assert _channels(rig, "long")[:5] == ["reasoning"] * 5
    assert _channels(rig, "long")[5] == "content"
    assert _channels(rig, "free")[:6] == ["reasoning"] * 6


def test_a_request_that_cannot_reason_ignores_the_budget(rig: SchedulerRig) -> None:
    plain: dict[str, Any] = {"max_tokens": 6, "thinking": THINKING_NONE}
    rig.ask("a", PROMPT, **plain)
    rig.ask("b", PROMPT, thinking_budget=0, **plain)
    assert rig.chunks("b") == rig.chunks("a")


def test_a_model_without_thinking_markers_ignores_the_budget(tmp_path: Path) -> None:
    made = SchedulerRig(build_model(), tmp_path, thinking=False)
    try:
        made.ask("a", PROMPT, max_tokens=6)
        made.ask("b", PROMPT, max_tokens=6, thinking_budget=0, thinking=THINKING_INSIDE)
        assert made.chunks("b") == made.chunks("a")
    finally:
        made.close()


# --- the rules, without a model ----------------------------------------------------------


def _replay(budget: Budget, tokens: list[int]) -> list[int | None]:
    return [budget.observe(token) for token in tokens]


def test_the_budget_counts_reasoning_tokens_only() -> None:
    budget = Budget(2, MARKERS, inside=False)
    assert _replay(budget, [40, 41, 42]) == [None, None, None]
    assert budget.observe(THINK_START) is None
    assert budget.observe(40) is None
    assert budget.observe(41) == THINK_END


def test_the_forced_tokens_come_one_after_another() -> None:
    budget = Budget(1, MARKERS, inside=True)
    assert budget.observe(40) == THINK_END
    assert budget.observe(THINK_END) == NEWLINE_TOKEN
    assert budget.observe(NEWLINE_TOKEN) == NEWLINE_TOKEN
    assert budget.observe(NEWLINE_TOKEN) is None
    assert budget.observe(41) is None
    assert budget.forced_tokens == 3


def test_a_model_that_closes_the_block_itself_is_left_alone() -> None:
    budget = Budget(5, MARKERS, inside=True)
    assert _replay(budget, [40, THINK_END, 41, 42, 43, 44, 45, 46]) == [None] * 8


def test_a_budget_of_zero_names_the_first_token() -> None:
    assert Budget(0, MARKERS, inside=True).first() == THINK_END
    assert Budget(0, MARKERS, inside=False).first() is None
    assert Budget(1, MARKERS, inside=True).first() is None


def test_the_budget_objects_follow_the_interface_of_the_vision_batch() -> None:
    budget = Budget(1, MARKERS, inside=True)
    budget(40)
    assert budget.pop_forced_token_id() == THINK_END
    assert budget.pop_forced_token_id() is None


@pytest.mark.parametrize("limit", [0, 1, 3, 50])
@pytest.mark.parametrize("inside", [True, False])
def test_the_processor_forces_what_the_python_budget_forces(limit: int, inside: bool) -> None:
    budget = Budget(limit, MARKERS, inside=inside)
    processor = BudgetProcessor(limit, MARKERS, inside=inside)
    logits = mx.zeros((1, 16))
    context = [11, 12]
    stream = [40, 41, THINK_START, 42, 43, 44, THINK_END, 45]
    forced: int | None = budget.first()
    for step in range(len(stream) + 10):
        out = processor(mx.array(context), logits)
        picked = int(mx.argmax(out, axis=-1).item())
        if forced is not None:
            assert picked == forced, step
            token = forced
        else:
            assert bool(mx.all(out == logits).item()), step
            token = stream[step % len(stream)] if step < len(stream) else 46
        context.append(token)
        forced = budget.observe(token)


def test_a_processor_that_replays_what_was_generated_continues_in_step() -> None:
    first = BudgetProcessor(2, MARKERS, inside=True)
    context = [11, 12]
    logits = mx.zeros((1, 16))
    first(mx.array(context), logits)
    for token in (40, 41):
        context.append(token)
        out = first(mx.array(context), logits)
    assert int(mx.argmax(out, axis=-1).item()) == THINK_END
    again = BudgetProcessor(2, MARKERS, inside=True)
    again.replay([40, 41])
    out = again(mx.array(context), logits)
    assert int(mx.argmax(out, axis=-1).item()) == THINK_END


def test_the_first_token_is_forced_once() -> None:
    processor = FirstToken(THINK_END)
    logits = mx.zeros((1, 16))
    assert int(mx.argmax(processor(mx.array([1]), logits), axis=-1).item()) == THINK_END
    assert bool(mx.all(processor(mx.array([1, THINK_END]), logits) == logits).item())


def test_the_newline_after_the_marker_is_read_from_the_template() -> None:
    assert closing_newlines("a '</think>\\n\\n' b", "</think>") == "\n\n"
    assert closing_newlines("a '</think>\\n' b", "</think>") == "\n"
    assert closing_newlines("a '</think>' b", "</think>") == ""
    assert closing_newlines("a </think>\n\n\n\n b", "</think>") == "\n\n"
    assert closing_newlines(None, "</think>") == ""


def test_markers_come_from_the_tokenizer(rig: SchedulerRig) -> None:
    markers = markers_of(rig.scheduler._tokenizer)
    assert markers == MARKERS
    assert markers_of(rig.scheduler._tokenizer, with_suffix=False) == Markers(
        THINK_START, (THINK_END,)
    )
    assert THINKING_MAYBE != THINKING_NONE


def test_a_finished_request_logs_its_numbers(rig: SchedulerRig) -> None:
    with structlog.testing.capture_logs() as logs:
        rig.ask("a", PROMPT, thinking_budget=3, **INSIDE)
    (line,) = [entry for entry in logs if entry["event"] == "chat_request_stats"]
    assert line["id"] == "a"
    assert line["prompt_tokens"] == len(PROMPT)
    assert line["completion_tokens"] == INSIDE["max_tokens"]
    assert line["cached_tokens"] == 0
    assert line["thinking_budget"] == 3
    assert line["preemptions"] == 0
    assert line["decode_s"] >= 0.0


# --- what the client is told ---------------------------------------------------------------


def test_usage_counts_the_reasoning_tokens_and_says_the_budget_cut_them(rig: SchedulerRig) -> None:
    rig.ask("a", PROMPT, thinking_budget=3, budget_automatic=True, **INSIDE)
    usage = rig.usage("a")
    # Three tokens of reasoning, then the forced marker, which ends the block and is its last token.
    assert usage.reasoning_tokens == 4
    assert usage.reasoning_tokens < usage.completion_tokens
    assert (usage.thinking_budget, usage.thinking_budget_auto, usage.thinking_cut) == (
        3,
        True,
        True,
    )


def test_usage_of_a_budget_that_was_not_reached(rig: SchedulerRig) -> None:
    rig.ask("a", PROMPT, thinking_budget=1000, **INSIDE)
    usage = rig.usage("a")
    # The model closed the block itself: its reasoning tokens and the marker that ended them.
    assert usage.reasoning_tokens == _channels(rig, "a").count("reasoning") + 1
    assert usage.reasoning_tokens < usage.completion_tokens
    assert (usage.thinking_budget, usage.thinking_budget_auto, usage.thinking_cut) == (
        1000,
        False,
        False,
    )


def test_usage_without_a_budget_still_counts_the_reasoning(rig: SchedulerRig) -> None:
    rig.ask("a", PROMPT, **INSIDE)
    usage = rig.usage("a")
    assert usage.reasoning_tokens == _channels(rig, "a").count("reasoning") + 1
    assert (usage.thinking_budget, usage.thinking_budget_auto, usage.thinking_cut) == (
        None,
        False,
        False,
    )


def test_a_request_that_cannot_reason_reports_no_reasoning_and_no_budget(
    rig: SchedulerRig,
) -> None:
    rig.ask(
        "a", PROMPT, max_tokens=6, thinking=THINKING_NONE, thinking_budget=3, budget_automatic=True
    )
    usage = rig.usage("a")
    assert usage.reasoning_tokens == 0
    assert (usage.thinking_budget, usage.thinking_budget_auto, usage.thinking_cut) == (
        None,
        False,
        False,
    )


def test_the_stats_line_says_how_the_reasoning_ended(rig: SchedulerRig) -> None:
    with structlog.testing.capture_logs() as logs:
        rig.ask("a", PROMPT, thinking_budget=3, budget_automatic=True, **INSIDE)
    (line,) = [entry for entry in logs if entry["event"] == "chat_request_stats"]
    assert line["reasoning_tokens"] == 4
    assert line["thinking_budget"] == 3
    assert line["thinking_budget_auto"] is True
    assert line["thinking_cut"] is True


def test_the_python_budget_reports_a_cut_only_after_it_forced_a_token() -> None:
    budget = Budget(2, MARKERS, inside=True, automatic=True)
    assert budget.automatic
    assert not budget.cut
    _replay(budget, [9, 9])
    assert not budget.cut
    _replay(budget, [THINK_END])
    assert budget.cut
    free = Budget(50, MARKERS, inside=True)
    _replay(free, [9, 9, THINK_END, 9])
    assert not free.cut
    assert not free.automatic


# --- drafts stay on under a budget -----------------------------------------------------------

# A prompt that repeats itself, so prompt lookup has something to propose from the first token.
REPEATING = [3 + (i % 5) for i in range(40)]
LONG: dict[str, Any] = {**INSIDE, "max_tokens": 40}


def _rig(tmp_path: Path, name: str, draft: str) -> SchedulerRig:
    return SchedulerRig(build_model(), tmp_path / name, thinking=True, draft=draft)


class Foresight:
    """A draft source that proposes what a reference run wrote after the same prompt."""

    def __init__(self, truth: list[int], known: Any) -> None:
        self._truth = truth
        self._seen = len(known)

    def observe(self, tokens: Any) -> None:
        self._seen += len(tokens)

    def has_candidate(self) -> bool:
        return True

    def propose(self, tail: Any, limit: int) -> list[int]:
        position = self._seen + len(tail)
        return list(self._truth[position : position + limit])


def test_a_budgeted_request_is_drafted_and_reads_the_same_as_without_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = (0, 1, 2, 3, 5, 8, 13, 21, 1000)
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    plain = _rig(tmp_path, "off", "off")
    try:
        for limit in limits:
            plain.ask(f"b{limit}", REPEATING, thinking_budget=limit, **LONG)
        # What the model writes when no budget stops it: right for every budget up to its
        # boundary, wrong from there on, where the marker must come instead of the draft.
        written = [int(text.strip("<>")) for _, text in plain.chunks("b1000")]
        monkeypatch.setattr(
            scheduler_module, "PromptLookup", lambda known: Foresight(REPEATING + written, known)
        )
        drafting = _rig(tmp_path, "on", "lookup")
        try:
            for limit in limits:
                name = f"b{limit}"
                before = drafting.scheduler._draft_stats.accepted
                drafting.ask(name, REPEATING, thinking_budget=limit, **LONG)
                assert drafting.chunks(name) == plain.chunks(name), f"budget {limit}"
                assert drafting.usage(name) == plain.usage(name)
                if limit >= 8:
                    # Drafts were accepted while the request was still reasoning.
                    assert drafting.scheduler._draft_stats.accepted > before, f"budget {limit}"
            assert drafting.scheduler._draft_stats.passes > 0
        finally:
            drafting.close()
        assert plain.scheduler._draft_stats.passes == 0
    finally:
        plain.close()


def test_a_seeded_sampled_request_with_a_budget_repeats_itself(tmp_path: Path) -> None:
    (tmp_path / "on").mkdir()
    rig = _rig(tmp_path, "on", "lookup")
    try:
        seeded = Sampling(temperature=0.8, top_k=20, seed=7)
        for name in ("first", "second"):
            rig.ask(name, REPEATING, thinking_budget=6, sampling=seeded, **LONG)
        assert rig.chunks("first") == rig.chunks("second")
        assert rig.usage("first") == rig.usage("second")
    finally:
        rig.close()

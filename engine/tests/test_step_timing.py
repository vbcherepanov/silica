"""The step timer: off unless asked for, and what it reports."""

from __future__ import annotations

import pytest

from silica_engine.modalities import step_timing


@pytest.mark.parametrize("value", ["", "0", "false", "OFF", " off "])
def test_timing_is_off_unless_the_switch_is_set(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(step_timing.ENV, value)
    assert not step_timing.enabled()
    timer = step_timing.timer()
    assert isinstance(timer, step_timing.NoTimer)
    assert not timer.measures


def test_timing_is_off_without_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(step_timing.ENV, raising=False)
    assert isinstance(step_timing.timer(), step_timing.NoTimer)


def test_a_timer_that_is_off_records_nothing() -> None:
    timer = step_timing.NoTimer()
    timer.start(2)
    timer.lap(2, step_timing.VERIFY)
    timer.end(2, 3)
    timer.plain(0.5)
    timer.interrupted()
    assert timer.empty


def test_the_switch_gives_a_timer_that_measures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(step_timing.ENV, "1")
    timer = step_timing.timer()
    assert timer.measures
    assert not isinstance(timer, step_timing.NoTimer)


def test_the_report_is_means_per_pass_by_the_number_of_guesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([0.0, 0.010, 0.012, 0.020, 0.020, 0.025, 0.040, 0.041, 0.050, 0.050])
    monkeypatch.setattr(step_timing.time, "perf_counter", lambda: next(clock))
    timer = step_timing.StepTimer()
    for tokens in (3, 1):
        timer.start(2)
        timer.lap(2, step_timing.VERIFY)
        timer.lap(2, step_timing.ACCEPT)
        timer.lap(2, step_timing.HEAD)
        timer.end(2, tokens)
    timer.plain(0.018)
    timer.plain(0.022)
    report = timer.report()
    assert report["plain_steps"] == 2
    assert report["plain_ms"] == pytest.approx(20.0)
    row = report["by_guesses"]["2"]
    assert row["passes"] == 2
    assert row["tokens_per_pass"] == pytest.approx(2.0)
    assert row["verify_ms"] == pytest.approx(12.5)
    assert row["accept_ms"] == pytest.approx(1.5)
    assert row["head_ms"] == pytest.approx(8.5)
    # Only the gap between the two passes counts as time outside a pass.
    assert row["outside_ms"] == pytest.approx(2.5)


def test_time_after_other_work_is_not_counted_as_outside_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([0.0, 0.0, 5.0, 5.0])
    monkeypatch.setattr(step_timing.time, "perf_counter", lambda: next(clock))
    timer = step_timing.StepTimer()
    timer.start(1)
    timer.end(1, 1)
    timer.interrupted()
    timer.start(1)
    timer.end(1, 1)
    assert timer.report()["by_guesses"]["1"]["outside_ms"] == 0.0

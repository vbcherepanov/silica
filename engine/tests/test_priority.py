from __future__ import annotations

from pathlib import Path

import pytest

from silica_engine.config import DEFAULT_PRIORITY_AGING_S, ConfigError, EngineConfig
from silica_engine.priority import rank

AGING_S = 10.0


def test_a_better_priority_goes_first_when_both_arrive_together() -> None:
    assert rank(0, 100.0, AGING_S) < rank(1, 100.0, AGING_S)


def test_equal_priorities_keep_arrival_order() -> None:
    assert rank(1, 100.0, AGING_S) < rank(1, 100.5, AGING_S)


def test_a_request_that_waited_one_level_per_interval_beats_a_newer_better_one() -> None:
    waiting = rank(1, 100.0, AGING_S)
    assert rank(0, 100.0 + AGING_S - 1.0, AGING_S) < waiting
    assert waiting < rank(0, 100.0 + AGING_S + 1.0, AGING_S)


def test_a_longer_wait_outranks_more_levels() -> None:
    assert rank(3, 0.0, AGING_S) < rank(0, 3 * AGING_S + 1.0, AGING_S)


def test_aging_interval_is_configurable_and_validated(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    config = EngineConfig(model=tmp_path, socket=tmp_path / "s")
    assert config.priority_aging_s == DEFAULT_PRIORITY_AGING_S
    with pytest.raises(ConfigError, match="priority_aging_s"):
        EngineConfig(model=tmp_path, socket=tmp_path / "s", priority_aging_s=0.0)

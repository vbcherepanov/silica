"""Which reasoning budget a request gets: its own, the server's, or one derived from its length."""

from __future__ import annotations

from fractions import Fraction

import pytest

from silica_engine.thinking_policy import (
    AUTO,
    AUTO_SHARE,
    DEFAULT_SETTING,
    OFF,
    UNLIMITED,
    Resolved,
    automatic_limit,
    parse_setting,
    resolve,
    template_can_reason,
)


def test_the_default_is_automatic_and_takes_half_of_the_output() -> None:
    assert DEFAULT_SETTING == AUTO
    assert Fraction(1, 2) == AUTO_SHARE


@pytest.mark.parametrize(
    ("max_tokens", "limit"), [(16000, 8000), (4096, 2048), (7, 3), (1, 0), (0, 0), (-5, 0)]
)
def test_the_automatic_budget_follows_the_request_length(max_tokens: int, limit: int) -> None:
    assert automatic_limit(max_tokens) == limit
    assert resolve(None, AUTO, max_tokens) == Resolved(limit=limit, automatic=True)
    # Whatever the request's length, the answer keeps at least as many tokens as the reasoning.
    assert limit <= max(max_tokens, 0) - limit


def test_the_request_setting_wins_over_the_server_setting() -> None:
    assert resolve(300, AUTO, 1000) == Resolved(limit=300)
    assert resolve(0, AUTO, 1000) == Resolved(limit=0)
    assert resolve(OFF, AUTO, 1000) == UNLIMITED
    assert resolve(OFF, 2048, 1000) == UNLIMITED
    assert resolve(AUTO, OFF, 1000) == Resolved(limit=500, automatic=True)
    assert resolve(AUTO, 2048, 1000) == Resolved(limit=500, automatic=True)


def test_the_server_setting_applies_to_a_request_without_one() -> None:
    assert resolve(None, OFF, 1000) == UNLIMITED
    assert resolve(None, 2048, 1000) == Resolved(limit=2048)
    assert resolve(None, 0, 1000) == Resolved(limit=0)
    assert UNLIMITED.limit is None
    assert not UNLIMITED.automatic


def test_a_setting_is_auto_off_or_a_count_of_tokens() -> None:
    assert parse_setting("auto") == AUTO
    assert parse_setting(" Off ") == OFF
    assert parse_setting("0") == 0
    assert parse_setting("2048") == 2048
    assert parse_setting("-1") == -1
    for bad in ("", "forever", "1.5"):
        with pytest.raises(ValueError, match="expected"):
            parse_setting(bad)


def test_only_a_template_that_can_open_a_reasoning_block_reasons() -> None:
    switch = "{% if enable_thinking %}<think>{% endif %}"
    effort = "{{ reasoning_effort }}"
    assert not template_can_reason("{{ messages }}", {})
    assert not template_can_reason("", {})
    assert template_can_reason(switch, {})
    assert template_can_reason(switch, {"enable_thinking": True})
    assert not template_can_reason(switch, {"enable_thinking": False})
    assert template_can_reason(effort, {"reasoning_effort": "high"})
    assert not template_can_reason(effort, {"reasoning_effort": "off"})
    assert not template_can_reason(effort, {"reasoning_effort": "none"})

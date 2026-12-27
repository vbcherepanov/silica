"""The text rules of live transcription by re-transcription: what is stable, how ranges join."""

from __future__ import annotations

from itertools import pairwise

import pytest

from silica_engine.modalities.live_text import is_unspaced, join, normalize, stable_length


def _stable(previous: str, current: str) -> str:
    return current[: stable_length(previous, current)]


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        # The last word of a pass is never stable on its own: more audio may extend it.
        ("hello", "hello", ""),
        ("hello wor", "hello world", "hello"),
        ("hello world", "hello world and", "hello world"),
        ("hello", "hello world", "hello"),
        ("hello", "helloween", ""),
        # A revised word and everything after it wait for the next pass.
        ("the cat sat", "the hat sat on", "the"),
        ("ab cd", "ab ce", "ab"),
        ("ab, cd", "ab. cd", "ab"),
        # Nothing in common.
        ("one two", "three four", ""),
        ("", "hello", ""),
        ("hello", "", ""),
        # Apostrophes and hyphens continue a word.
        ("don't stop", "don't stop now", "don't stop"),
        ("don", "don't", ""),
        ("co", "co-operate now", ""),
        # Punctuation after a finished word is a break.
        ("hello", "hello, world", "hello"),
    ],
)
def test_stable_prefix_of_spaced_text(previous: str, current: str, expected: str) -> None:
    assert _stable(previous, current) == expected


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("今天天气", "今天天气很好", "今天天气"),
        ("今天天", "今天天气很好", "今天天"),
        ("我喜欢苹果", "我喜欢苹果汁很好", "我喜欢苹果"),
        ("今天天气很", "今天天汽很好", "今天天"),
        ("こんにちは", "こんにちは世界", "こんにちは"),
        ("สวัสดี", "สวัสดีครับ", "สวัสดี"),
        # Latin inside CJK: the word does not break in the middle.
        ("我用iPh", "我用iPhone手机", "我用"),
    ],
)
def test_stable_prefix_of_unspaced_text(previous: str, current: str, expected: str) -> None:
    assert _stable(previous, current) == expected


def test_a_stable_prefix_never_ends_in_a_space_and_never_shrinks_what_two_passes_share() -> None:
    previous, current = "ab cd ef", "ab cd ef gh"
    end = stable_length(previous, current)
    assert current[:end] == "ab cd ef"
    assert not current[:end].endswith(" ")


def test_a_prefix_released_once_is_a_prefix_of_every_later_agreement() -> None:
    """Passes that only extend one another release a growing prefix, never a revised one."""
    passes = ["the", "the quick", "the quick brown", "the quick brown fox", "the quick brown fox."]
    sent = ""
    for previous, current in pairwise(passes):
        end = stable_length(previous, current)
        assert current[:end].startswith(sent)
        sent = current[:end]
    assert sent == "the quick brown fox"


def test_join_puts_a_space_between_words_only() -> None:
    assert join("hello", "world") == "hello world"
    assert join("hello", ", world") == "hello, world"
    assert join("hello", "") == "hello"
    assert join("", "world") == "world"
    assert join("今天", "天气") == "今天天气"
    assert join("我用", "iPhone") == "我用iPhone"


def test_normalize_collapses_whitespace() -> None:
    assert normalize("  hello \n  world  ") == "hello world"
    assert normalize("") == ""


def test_scripts_without_spaces_are_recognised() -> None:
    assert all(is_unspaced(c) for c in "今こカส")
    assert not any(is_unspaced(c) for c in "aZ1한é")

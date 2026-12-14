from __future__ import annotations

from typing import Any

import pytest
from mlx_lm.generate import make_text_state_machine

from silica_engine.protocol import ToolCall
from silica_engine.textstream import (
    CHANNEL_CONTENT,
    CHANNEL_REASONING,
    Chunk,
    StopMatcher,
    TextPipeline,
)

# --- StopMatcher -----------------------------------------------------------------------------


def _feed_all(matcher: StopMatcher, pieces: list[str]) -> tuple[str, bool]:
    emitted = ""
    for piece in pieces:
        text, hit = matcher.feed(piece)
        emitted += text
        if hit:
            return emitted, True
    return emitted, False


def test_no_stops_passes_text_through() -> None:
    matcher = StopMatcher([])
    assert matcher.feed("anything <|end|>") == ("anything <|end|>", False)
    assert matcher.flush() == ""


def test_empty_stop_strings_are_ignored() -> None:
    matcher = StopMatcher(["", ""])
    assert matcher.feed("abc") == ("abc", False)


def test_stop_inside_one_feed() -> None:
    assert StopMatcher(["END"]).feed("hello END world") == ("hello ", True)


def test_stop_at_the_very_start() -> None:
    assert StopMatcher(["END"]).feed("END tail") == ("", True)


def test_stop_split_across_two_feeds() -> None:
    matcher = StopMatcher(["STOP"])
    assert matcher.feed("go ST") == ("go ", False)
    assert matcher.feed("OP now") == ("", True)


def test_stop_split_across_many_feeds() -> None:
    matcher = StopMatcher(["STOP"])
    assert _feed_all(matcher, ["a", "S", "T", "O", "P", "z"]) == ("a", True)


def test_text_before_stop_in_the_completing_feed_is_emitted() -> None:
    matcher = StopMatcher(["STOP"])
    assert matcher.feed("xS") == ("x", False)
    assert matcher.feed("TOPy") == ("", True)
    matcher = StopMatcher(["XY"])
    assert matcher.feed("aX") == ("a", False)
    assert matcher.feed("Yb") == ("", True)


def test_earliest_match_wins_regardless_of_stop_order() -> None:
    assert StopMatcher(["world", "lo"]).feed("hello world") == ("hel", True)
    assert StopMatcher(["lo", "world"]).feed("hello world") == ("hel", True)


def test_several_stops_any_may_fire() -> None:
    matcher = StopMatcher(["alpha", "beta"])
    assert matcher.feed("x be") == ("x ", False)
    assert matcher.feed("ta") == ("", True)


def test_partial_match_that_fails_is_released() -> None:
    matcher = StopMatcher(["STOP"])
    assert matcher.feed("ST") == ("", False)
    assert matcher.feed("ar") == ("STar", False)


def test_longest_viable_partial_is_held() -> None:
    matcher = StopMatcher(["abcd"])
    assert matcher.feed("xxabc") == ("xx", False)
    assert matcher.feed("d") == ("", True)


def test_flush_releases_held_partial_match() -> None:
    matcher = StopMatcher(["STOP"])
    assert matcher.feed("done ST") == ("done ", False)
    assert matcher.flush() == "ST"
    assert matcher.flush() == ""


def test_flush_after_stop_is_empty() -> None:
    matcher = StopMatcher(["STOP"])
    matcher.feed("aSTOP")
    assert matcher.flush() == ""


def test_single_character_stop() -> None:
    assert StopMatcher(["\n"]).feed("line one\nline two") == ("line one", True)


def test_feed_of_empty_text_keeps_held_text() -> None:
    matcher = StopMatcher(["STOP"])
    matcher.feed("ST")
    assert matcher.feed("") == ("", False)
    assert matcher.flush() == "ST"


def test_overlapping_prefix_is_not_lost() -> None:
    matcher = StopMatcher(["aab"])
    assert _feed_all(matcher, ["a", "a", "a", "b"]) == ("a", True)


def test_multibyte_stop_string() -> None:
    matcher = StopMatcher(["\U0001f600!"])
    assert matcher.feed("ok \U0001f600") == ("ok ", False)
    assert matcher.feed("!") == ("", True)


def test_all_text_is_emitted_exactly_once_when_nothing_matches() -> None:
    matcher = StopMatcher(["XYZ"])
    pieces = ["ab", "X", "Y", "c", "XY", "d", "X"]
    emitted = "".join(matcher.feed(p)[0] for p in pieces) + matcher.flush()
    assert emitted == "".join(pieces)


# --- TextPipeline ----------------------------------------------------------------------------


def _byte_to_unicode() -> dict[int, str]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    codepoints = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(printable, codepoints, strict=True)}


@pytest.fixture(scope="module")
def machine(tokenizer: Any) -> Any:
    return make_text_state_machine(tokenizer)


def _byte_tokens(tokenizer: Any, text: str) -> list[int]:
    """One token per UTF-8 byte, so multi-byte characters are split across tokens."""
    mapping = _byte_to_unicode()
    return [int(tokenizer.convert_tokens_to_ids(mapping[b])) for b in text.encode()]


def _run(
    tokenizer: Any,
    tokens: list[int],
    *,
    machine: Any = None,
    initial_state: str = "normal",
    stop: list[str] | None = None,
    tools: list[dict[str, Any]] | None = None,
    finish: bool = True,
) -> tuple[list[Chunk], TextPipeline]:
    pipeline = TextPipeline(
        tokenizer, machine=machine, initial_state=initial_state, stop=stop or [], tools=tools
    )
    chunks: list[Chunk] = []
    for token in tokens:
        chunks += pipeline.push(token)
    if finish:
        chunks += pipeline.finish()
    return chunks, pipeline


def _channel(chunks: list[Chunk], channel: str) -> str:
    return "".join(text for name, text in chunks if name == channel)


def _encode(tokenizer: Any, text: str) -> list[int]:
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


@pytest.mark.model
def test_plain_content(tokenizer: Any) -> None:
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, "Hello, world!"))
    assert _channel(chunks, CHANNEL_CONTENT) == "Hello, world!"
    assert _channel(chunks, CHANNEL_REASONING) == ""
    assert pipeline.tool_calls == []
    assert pipeline.stopped is False


@pytest.mark.model
def test_without_machine_markers_are_plain_text(tokenizer: Any) -> None:
    text = "a<think>b</think><tool_call>c"
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, text), machine=None)
    assert _channel(chunks, CHANNEL_CONTENT) == text
    assert pipeline.tool_calls == []


@pytest.mark.model
def test_empty_generation_yields_nothing(tokenizer: Any) -> None:
    chunks, pipeline = _run(tokenizer, [])
    assert chunks == []
    assert pipeline.tool_calls == []


@pytest.mark.model
def test_reasoning_and_content_channels(tokenizer: Any, machine: Any) -> None:
    text = "<think>\nlet me think\n</think>\n\nThe answer."
    chunks, _ = _run(tokenizer, _encode(tokenizer, text), machine=machine)
    assert _channel(chunks, CHANNEL_REASONING) == "\nlet me think\n"
    assert _channel(chunks, CHANNEL_CONTENT) == "\n\nThe answer."


@pytest.mark.model
def test_initial_reasoning_state_starts_in_reasoning(tokenizer: Any, machine: Any) -> None:
    chunks, _ = _run(
        tokenizer,
        _encode(tokenizer, "still thinking</think>done"),
        machine=machine,
        initial_state="reasoning",
    )
    assert _channel(chunks, CHANNEL_REASONING) == "still thinking"
    assert _channel(chunks, CHANNEL_CONTENT) == "done"


@pytest.mark.model
def test_markers_split_across_tokens_are_never_emitted(tokenizer: Any, machine: Any) -> None:
    text = "<think>idea</think>result"
    chunks, _ = _run(tokenizer, _byte_tokens(tokenizer, text), machine=machine)
    assert _channel(chunks, CHANNEL_REASONING) == "idea"
    assert _channel(chunks, CHANNEL_CONTENT) == "result"
    assert all("<" not in piece for _, piece in chunks)


@pytest.mark.model
def test_channels_keep_their_order(tokenizer: Any, machine: Any) -> None:
    chunks, _ = _run(
        tokenizer, _encode(tokenizer, "<think>a</think>b<think>c</think>d"), machine=machine
    )
    names = [name for name, _ in chunks]
    assert names[0] == CHANNEL_REASONING
    assert names[-1] == CHANNEL_CONTENT
    assert _channel(chunks, CHANNEL_REASONING) == "ac"
    assert _channel(chunks, CHANNEL_CONTENT) == "bd"


@pytest.mark.model
def test_stop_string_cuts_content_and_marks_stopped(tokenizer: Any) -> None:
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, "Hello STOP world"), stop=["STOP"])
    assert _channel(chunks, CHANNEL_CONTENT) == "Hello "
    assert pipeline.stopped is True


@pytest.mark.model
def test_stop_string_split_across_byte_tokens(tokenizer: Any, machine: Any) -> None:
    chunks, pipeline = _run(
        tokenizer, _byte_tokens(tokenizer, "ab STOP cd"), machine=machine, stop=["STOP"]
    )
    assert _channel(chunks, CHANNEL_CONTENT) == "ab "
    assert pipeline.stopped is True


@pytest.mark.model
def test_nothing_is_emitted_after_a_stop(tokenizer: Any) -> None:
    pipeline = TextPipeline(tokenizer, machine=None, initial_state="normal", stop=["!"], tools=None)
    emitted: list[Chunk] = []
    for token in _encode(tokenizer, "one! two three"):
        emitted += pipeline.push(token)
    emitted += pipeline.finish()
    assert _channel(emitted, CHANNEL_CONTENT) == "one"


@pytest.mark.model
def test_held_back_partial_stop_is_released_at_finish(tokenizer: Any) -> None:
    tokens = _encode(tokenizer, "Hello ST")
    before, pipeline = _run(tokenizer, tokens, stop=["STOP"], finish=False)
    assert _channel(before, CHANNEL_CONTENT) == "Hello "
    tail = pipeline.finish()
    assert _channel(tail, CHANNEL_CONTENT) == "ST"
    assert pipeline.stopped is False


@pytest.mark.model
def test_stop_does_not_apply_to_reasoning(tokenizer: Any, machine: Any) -> None:
    chunks, pipeline = _run(
        tokenizer, _encode(tokenizer, "<think>STOP here</think>ok"), machine=machine, stop=["STOP"]
    )
    assert _channel(chunks, CHANNEL_REASONING) == "STOP here"
    assert _channel(chunks, CHANNEL_CONTENT) == "ok"
    assert pipeline.stopped is False


@pytest.mark.model
def test_tool_call_is_parsed_and_hidden_from_content(tokenizer: Any, machine: Any) -> None:
    text = (
        'Checking.<tool_call>\n{"name": "get_weather", "arguments": {"city": "Kyiv"}}\n</tool_call>'
    )
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, text), machine=machine)
    assert _channel(chunks, CHANNEL_CONTENT) == "Checking."
    assert pipeline.tool_calls == [ToolCall(name="get_weather", arguments='{"city": "Kyiv"}')]


@pytest.mark.model
def test_several_tool_calls(tokenizer: Any, machine: Any) -> None:
    text = (
        '<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>'
        '<tool_call>\n{"name": "b", "arguments": {}}\n</tool_call>'
    )
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, text), machine=machine)
    assert chunks == []
    assert pipeline.tool_calls == [
        ToolCall(name="a", arguments='{"x": 1}'),
        ToolCall(name="b", arguments="{}"),
    ]


@pytest.mark.model
def test_tool_call_streamed_byte_by_byte(tokenizer: Any, machine: Any) -> None:
    text = '<tool_call>\n{"name": "f", "arguments": {"q": "café"}}\n</tool_call>done'
    chunks, pipeline = _run(tokenizer, _byte_tokens(tokenizer, text), machine=machine)
    assert _channel(chunks, CHANNEL_CONTENT) == "done"
    assert pipeline.tool_calls == [ToolCall(name="f", arguments='{"q": "café"}')]


@pytest.mark.model
def test_unterminated_tool_call_is_closed_at_finish(tokenizer: Any, machine: Any) -> None:
    text = '<tool_call>\n{"name": "f", "arguments": {"a": 1}}'
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, text), machine=machine)
    assert chunks == []
    assert pipeline.tool_calls == [ToolCall(name="f", arguments='{"a": 1}')]


@pytest.mark.model
def test_tool_call_after_reasoning(tokenizer: Any, machine: Any) -> None:
    text = '<think>need a tool</think><tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>'
    chunks, pipeline = _run(tokenizer, _encode(tokenizer, text), machine=machine)
    assert _channel(chunks, CHANNEL_REASONING) == "need a tool"
    assert _channel(chunks, CHANNEL_CONTENT) == ""
    assert pipeline.tool_calls == [ToolCall(name="f", arguments="{}")]


@pytest.mark.model
def test_tools_are_forwarded_to_the_parser(tokenizer: Any, machine: Any) -> None:
    tools = [{"type": "function", "function": {"name": "f"}}]
    text = '<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>'
    _, pipeline = _run(tokenizer, _encode(tokenizer, text), machine=machine, tools=tools)
    assert [call.name for call in pipeline.tool_calls] == ["f"]


@pytest.mark.model
def test_unparseable_tool_call_falls_back_to_raw_content(tokenizer: Any, machine: Any) -> None:
    chunks, pipeline = _run(
        tokenizer, _encode(tokenizer, "<tool_call>\nnot json at all\n</tool_call>"), machine=machine
    )
    assert pipeline.tool_calls == []
    assert "not json at all" in _channel(chunks, CHANNEL_CONTENT)


@pytest.mark.model
def test_tool_call_without_name_falls_back_to_raw_content(tokenizer: Any, machine: Any) -> None:
    chunks, pipeline = _run(
        tokenizer,
        _encode(tokenizer, '<tool_call>\n{"arguments": {}}\n</tool_call>'),
        machine=machine,
    )
    assert pipeline.tool_calls == []
    assert '"arguments"' in _channel(chunks, CHANNEL_CONTENT)


@pytest.mark.model
@pytest.mark.parametrize("text", ["\U0001f389", "café", "日本語", "a\U0001f44d\U0001f389b"])
def test_multibyte_characters_split_across_tokens_are_never_broken(
    tokenizer: Any, machine: Any, text: str
) -> None:
    pipeline = TextPipeline(tokenizer, machine=machine, initial_state="normal", stop=[], tools=None)
    emitted: list[str] = []
    for token in _byte_tokens(tokenizer, text):
        emitted += [piece for _, piece in pipeline.push(token)]
    emitted += [piece for _, piece in pipeline.finish()]
    assert "".join(emitted) == text
    assert all("�" not in piece for piece in emitted)


@pytest.mark.model
def test_emoji_bytes_are_held_until_the_character_completes(tokenizer: Any) -> None:
    tokens = _byte_tokens(tokenizer, "\U0001f389")
    assert len(tokens) == 4
    pipeline = TextPipeline(tokenizer, machine=None, initial_state="normal", stop=[], tools=None)
    results = [pipeline.push(token) for token in tokens]
    assert results[:-1] == [[], [], []]
    assert results[-1] == [(CHANNEL_CONTENT, "\U0001f389")]


@pytest.mark.model
@pytest.mark.parametrize("kept", [0, 1, 2, 3])
def test_a_character_cut_by_the_token_limit_leaves_no_replacement_char(
    tokenizer: Any, kept: int
) -> None:
    tokens = _byte_tokens(tokenizer, "ok \U0001f389")
    cut = tokens[: len(tokens) - 4 + kept]
    pipeline = TextPipeline(tokenizer, machine=None, initial_state="normal", stop=[], tools=None)
    emitted = [piece for token in cut for _, piece in pipeline.push(token)]
    emitted += [piece for _, piece in pipeline.finish()]
    assert "".join(emitted) == "ok "


@pytest.mark.model
def test_multibyte_text_with_stop_string(tokenizer: Any, machine: Any) -> None:
    chunks, pipeline = _run(
        tokenizer,
        _byte_tokens(tokenizer, "café \U0001f389 STOP tail"),
        machine=machine,
        stop=["STOP"],
    )
    assert _channel(chunks, CHANNEL_CONTENT) == "café \U0001f389 "
    assert pipeline.stopped is True


@pytest.mark.model
def test_pipelines_do_not_share_detokenizer_state(tokenizer: Any) -> None:
    first = TextPipeline(tokenizer, machine=None, initial_state="normal", stop=[], tools=None)
    second = TextPipeline(tokenizer, machine=None, initial_state="normal", stop=[], tools=None)
    emoji = _byte_tokens(tokenizer, "\U0001f389")
    for token in emoji[:2]:
        first.push(token)
    out = [p for t in _encode(tokenizer, "plain") for _, p in second.push(t)]
    out += [p for _, p in second.finish()]
    assert "".join(out) == "plain"

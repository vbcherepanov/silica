"""Grammars from schemas, tools and custom syntaxes: conformance, errors, tool-call parsing."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from guided_support import allowed_tokens, random_schema, random_walk
from llguidance import LLMatcher, LLTokenizer
from mlx_lm.tool_parsers import json_tools, qwen3_coder

from silica_engine.guided import grammar as gr

pytestmark = pytest.mark.skipif(
    not (Path(__file__).parent / "conftest.py").exists(), reason="never"
)


@pytest.fixture(scope="module")
def vocab(model_path: Path) -> int:
    config = json.loads((model_path / "config.json").read_text())
    return int(config["vocab_size"])


@pytest.fixture(scope="module")
def tokenizer(model_path: Path, vocab: int) -> LLTokenizer:
    config = json.loads((model_path / "config.json").read_text())
    eos = config["eos_token_id"]
    return LLTokenizer(
        (model_path / "tokenizer.json").read_text(),
        n_vocab=vocab,
        eos_token=eos if isinstance(eos, list) else [eos],
    )


def _matcher(tokenizer: LLTokenizer, grammar: str) -> LLMatcher:
    matcher = LLMatcher(tokenizer, grammar, log_level=0)
    assert not matcher.is_error(), matcher.get_error()
    return matcher


@pytest.mark.parametrize("seed", range(40))
def test_random_schemas_are_followed(tokenizer: LLTokenizer, vocab: int, seed: int) -> None:
    rng = random.Random(seed)
    schema = random_schema(rng)
    grammar = gr.schema_grammar(schema)
    assert LLMatcher.validate_grammar(grammar, tokenizer) == ""
    for _ in range(3):
        walk = random_walk(tokenizer, _matcher(tokenizer, grammar), vocab, rng)
        assert walk.finished, f"the grammar of {schema} did not end"
        jsonschema.validate(json.loads(walk.text), schema)


@pytest.mark.parametrize("seed", range(20))
def test_every_prefix_of_a_walk_is_still_a_prefix(
    tokenizer: LLTokenizer, vocab: int, seed: int
) -> None:
    """A document cut off by max_tokens is the beginning of a valid one, never a wrong turn."""
    rng = random.Random(1000 + seed)
    schema = random_schema(rng)
    grammar = gr.schema_grammar(schema)
    walk = random_walk(tokenizer, _matcher(tokenizer, grammar), vocab, rng)
    cut = rng.randint(0, len(walk.tokens))
    replay = _matcher(tokenizer, grammar)
    assert replay.consume_tokens(walk.tokens[:cut])
    assert len(allowed_tokens(replay, vocab)) > 0


def test_json_object_accepts_only_objects(tokenizer: LLTokenizer, vocab: int) -> None:
    matcher = _matcher(tokenizer, gr.json_object_grammar())
    first = {tokenizer.decode_str([int(t)]).strip()[:1] for t in allowed_tokens(matcher, vocab)}
    first.discard("")
    assert first == {"{"}


def test_whitespace_between_tokens_is_bounded(tokenizer: LLTokenizer, vocab: int) -> None:
    matcher = _matcher(tokenizer, gr.json_object_grammar())
    blank = tokenizer.tokenize_str(" " * 8)
    assert matcher.consume_tokens(tokenizer.tokenize_str("{"))
    pieces = 0
    while matcher.consume_tokens(blank):
        pieces += 1
        assert pieces < 10, "whitespace is not bounded"
    assert pieces >= 1


@pytest.mark.parametrize(
    ("schema", "keyword"),
    [
        ({"type": "object", "unevaluatedProperties": False}, "unevaluatedProperties"),
        ({"type": "string", "format": "weird-format"}, "weird-format"),
        ({"$ref": "#/$defs/missing"}, "missing"),
    ],
)
def test_unsupported_schemas_name_the_keyword(
    tokenizer: LLTokenizer, schema: dict[str, Any], keyword: str
) -> None:
    error = LLMatcher.validate_grammar(gr.schema_grammar(schema), tokenizer)
    assert keyword in error


def test_lenient_schemas_ignore_what_they_cannot_enforce(tokenizer: LLTokenizer) -> None:
    schema = {"type": "object", "unevaluatedProperties": False}
    assert LLMatcher.validate_grammar(gr.schema_grammar(schema, lenient=True), tokenizer) == ""


@pytest.mark.parametrize(
    ("syntax", "source", "text", "accepted"),
    [
        (gr.SYNTAX_REGEX, r"\d{3}-\d{4}", "555-1234", True),
        (gr.SYNTAX_REGEX, r"\d{3}-\d{4}", "55-1234", False),
        (gr.SYNTAX_GBNF, 'root ::= "yes" | "no"', "yes", True),
        (gr.SYNTAX_GBNF, 'root ::= "yes" | "no"', "maybe", False),
        (gr.SYNTAX_LARK, 'start: "a" "b"+', "abbb", True),
        (gr.SYNTAX_LARK, 'start: "a" "b"+', "a", False),
    ],
)
def test_custom_grammars(
    tokenizer: LLTokenizer, syntax: str, source: str, text: str, accepted: bool
) -> None:
    matcher = _matcher(tokenizer, gr.custom_grammar(syntax, source))
    consumed = matcher.consume_tokens(tokenizer.tokenize_str(text))
    assert (consumed and matcher.is_accepting()) is accepted


def test_unknown_syntax_is_refused() -> None:
    with pytest.raises(gr.GrammarError, match="syntax"):
        gr.custom_grammar("bnf", "x")


def test_a_broken_gbnf_is_a_grammar_error() -> None:
    with pytest.raises(gr.GrammarError):
        gr.custom_grammar(gr.SYNTAX_GBNF, "root ::= ::=")


# --- tool calls --------------------------------------------------------------------------------

WEATHER: dict[str, Any] = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "units": {"type": "string", "enum": ["c", "f"]},
        "days": {"type": "integer"},
        "precise": {"type": "boolean"},
        "spots": {"type": "array", "items": {"type": "string", "maxLength": 4}, "maxItems": 2},
    },
    "required": ["city", "units"],
}
TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "strict": True, "parameters": WEATHER},
    },
    {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}},
]
MARKERS = gr.ToolMarkers.of("<tool_call>", "</tool_call>", special=True)


def _calls(text: str) -> list[str]:
    return [part.split("</tool_call>")[0] for part in text.split("<tool_call>")[1:]]


def _walk_calls(
    tokenizer: LLTokenizer, vocab: int, fmt: gr.ToolFormat, seed: int, **options: Any
) -> str:
    grammar = gr.tool_calls_grammar(gr.tool_defs(TOOLS), fmt, markers=MARKERS, **options)
    assert LLMatcher.validate_grammar(grammar, tokenizer) == ""
    rng = random.Random(seed)
    walk = random_walk(
        tokenizer, _matcher(tokenizer, grammar), vocab, rng, terminators=("\n</parameter>\n",)
    )
    assert walk.finished
    return walk.text


@pytest.mark.parametrize("seed", range(12))
def test_json_tool_calls_parse_and_validate(tokenizer: LLTokenizer, vocab: int, seed: int) -> None:
    text = _walk_calls(tokenizer, vocab, gr.ToolFormat.JSON, seed, only=None, free_text=False)
    calls = _calls(text)
    assert calls
    for body in calls:
        parsed = json_tools.parse_tool_call(body)
        assert parsed["name"] in {"get_weather", "ping"}
        if parsed["name"] == "get_weather":
            jsonschema.validate(parsed["arguments"], WEATHER)


@pytest.mark.parametrize("seed", range(12))
def test_xml_tool_calls_parse_and_validate(tokenizer: LLTokenizer, vocab: int, seed: int) -> None:
    text = _walk_calls(
        tokenizer, vocab, gr.ToolFormat.XML, seed, only="get_weather", free_text=False
    )
    calls = _calls(text)
    assert calls
    for body in calls:
        parsed = qwen3_coder.parse_tool_call(body, TOOLS)
        assert parsed["name"] == "get_weather"
        jsonschema.validate(parsed["arguments"], WEATHER)


def test_a_named_function_is_the_only_one_offered(tokenizer: LLTokenizer, vocab: int) -> None:
    for seed in range(6):
        text = _walk_calls(tokenizer, vocab, gr.ToolFormat.JSON, seed, only="ping", free_text=False)
        assert all(json_tools.parse_tool_call(c)["name"] == "ping" for c in _calls(text))


def test_a_function_that_is_not_in_tools_is_refused() -> None:
    with pytest.raises(gr.GrammarError, match="nothing"):
        gr.tool_calls_grammar(
            gr.tool_defs(TOOLS),
            gr.ToolFormat.JSON,
            markers=MARKERS,
            only="nothing",
            free_text=False,
        )


@pytest.mark.parametrize("fmt", list(gr.ToolFormat))
def test_free_text_may_come_before_a_call_and_may_replace_it(
    tokenizer: LLTokenizer, vocab: int, fmt: gr.ToolFormat
) -> None:
    grammar = gr.tool_calls_grammar(
        gr.tool_defs(TOOLS), fmt, markers=MARKERS, only=None, free_text=True
    )
    assert LLMatcher.validate_grammar(grammar, tokenizer) == ""
    plain = _matcher(tokenizer, grammar)
    assert plain.consume_tokens(tokenizer.tokenize_str("No tool is needed here."))
    assert plain.is_accepting()
    called = _matcher(tokenizer, grammar)
    assert called.consume_tokens(tokenizer.tokenize_str("Let me check. "))
    assert called.consume_token(tokenizer.tokenize_str("<tool_call>", parse_special=True)[0])
    first = {tokenizer.decode_str([int(t)]) for t in allowed_tokens(called, vocab)}
    assert first, "after the opening tag the grammar must say how the call continues"
    assert not any(text.strip() == "Sure" for text in first)


def test_a_tool_with_an_unusable_name_is_refused() -> None:
    bad = [{"type": "function", "function": {"name": "a b", "parameters": {}}}]
    with pytest.raises(gr.GrammarError, match="name"):
        gr.tool_defs(bad)


def test_a_strict_tool_schema_with_an_unsupported_keyword_is_refused(
    tokenizer: LLTokenizer,
) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "strict": True,
                "parameters": {"type": "object", "unevaluatedProperties": False},
            },
        }
    ]
    grammar = gr.tool_calls_grammar(
        gr.tool_defs(tools), gr.ToolFormat.JSON, markers=MARKERS, only="f", free_text=False
    )
    assert "unevaluatedProperties" in LLMatcher.validate_grammar(grammar, tokenizer)

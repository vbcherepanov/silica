"""Which constraint a request gets, and what the factory refuses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from silica_engine.errors import InvalidRequest
from silica_engine.guided.factory import GuideFactory
from silica_engine.guided.guard import Phase
from silica_engine.modalities.errors import UnsupportedFeature
from silica_engine.prompt import THINKING_INSIDE, THINKING_MAYBE, THINKING_NONE
from silica_engine.protocol import GrammarSpec, JsonSchemaFormat, ResponseFormat

SCHEMA: dict[str, Any] = {"type": "object", "properties": {"a": {"type": "integer"}}}
STRICT = {
    "type": "function",
    "function": {"name": "f", "strict": True, "parameters": {"type": "object"}},
}
LOOSE = {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}}


@pytest.fixture(scope="module")
def factory(model_path: Path, tokenizer: Any) -> GuideFactory:
    made = GuideFactory.create(model_path, tokenizer, 151936)
    assert made is not None
    return made


def plan(factory: GuideFactory, **fields: Any) -> Any:
    fields.setdefault("response_format", None)
    fields.setdefault("grammar", None)
    fields.setdefault("tools", None)
    fields.setdefault("tool_choice", None)
    return factory.plan(**fields)


def schema_format(schema: Any = SCHEMA) -> ResponseFormat:
    return ResponseFormat("json_schema", JsonSchemaFormat(schema=schema))


@pytest.mark.model
def test_a_plain_request_gets_no_constraint(factory: GuideFactory) -> None:
    assert plan(factory) is None
    assert plan(factory, response_format=ResponseFormat("text")) is None
    assert plan(factory, tools=[LOOSE]) is None
    assert plan(factory, tools=[LOOSE], tool_choice="auto") is None
    assert plan(factory, tools=[STRICT], tool_choice="none") is None


@pytest.mark.model
def test_the_same_schema_compiles_once(factory: GuideFactory) -> None:
    first = plan(factory, response_format=schema_format())
    second = plan(factory, response_format=schema_format(dict(SCHEMA)))
    assert first is second
    assert plan(factory, response_format=ResponseFormat("json_object")) is not first


@pytest.mark.model
def test_the_cache_forgets_the_oldest_grammar(model_path: Path, tokenizer: Any) -> None:
    small = GuideFactory.create(model_path, tokenizer, 151936)
    assert small is not None
    small._cache_size = 2
    first = plan(small, response_format=schema_format({"type": "integer", "minimum": 1}))
    plan(small, response_format=schema_format({"type": "integer", "minimum": 2}))
    plan(small, response_format=schema_format({"type": "integer", "minimum": 3}))
    again = plan(small, response_format=schema_format({"type": "integer", "minimum": 1}))
    assert again is not first


@pytest.mark.model
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"response_format": ResponseFormat("yaml")}, "not supported"),
        ({"response_format": ResponseFormat("json_schema")}, "needs a json_schema"),
        (
            {"response_format": schema_format({"type": "object", "unevaluatedProperties": False})},
            "unevaluatedProperties",
        ),
        ({"grammar": GrammarSpec("bnf", "x")}, "syntax"),
        ({"grammar": GrammarSpec("regex", "(")}, "unsupported grammar"),
        (
            {"grammar": GrammarSpec("regex", "a"), "response_format": schema_format()},
            "cannot be combined",
        ),
        (
            {"grammar": GrammarSpec("regex", "a"), "tools": [LOOSE], "tool_choice": "required"},
            "cannot be combined",
        ),
        (
            {"response_format": schema_format(), "tools": [LOOSE], "tool_choice": "required"},
            "cannot be combined",
        ),
        ({"tools": [LOOSE], "tool_choice": "always"}, "tool_choice must be"),
        ({"tools": [LOOSE], "tool_choice": {"type": "function"}}, "must name a function"),
        (
            {"tools": [LOOSE], "tool_choice": {"function": {"name": "missing"}}},
            "missing",
        ),
        (
            {
                "tools": [{"type": "function", "function": {"name": "bad name"}}],
                "tool_choice": "required",
            },
            "name",
        ),
    ],
)
def test_refusals(factory: GuideFactory, fields: dict[str, Any], message: str) -> None:
    with pytest.raises(InvalidRequest, match=message):
        plan(factory, **fields)


@pytest.mark.model
def test_tool_choices_compile(factory: GuideFactory) -> None:
    assert plan(factory, tools=[STRICT, LOOSE], tool_choice="required").kind == "tool_calls"
    named = {"type": "function", "function": {"name": "g"}}
    assert plan(factory, tools=[STRICT, LOOSE], tool_choice=named).kind == "tool_calls"
    assert plan(factory, tools=[STRICT, LOOSE]).kind == "tool_calls"
    either = plan(factory, tools=[STRICT], response_format=schema_format())
    assert either.kind == "json_schema"


@pytest.mark.model
def test_a_model_without_a_tool_format_refuses_forced_calls(
    model_path: Path, tokenizer: Any
) -> None:
    made = GuideFactory.create(model_path, tokenizer, 151936)
    assert made is not None
    made._tool_format = None
    with pytest.raises(UnsupportedFeature, match="tool-call format"):
        plan(made, tools=[LOOSE], tool_choice="required")
    assert plan(made, tools=[LOOSE]) is None
    assert plan(made, response_format=schema_format()) is not None


@pytest.mark.model
def test_guards_start_in_the_phase_the_prompt_dictates(factory: GuideFactory) -> None:
    compiled = plan(factory, response_format=schema_format())
    assert factory.guard(compiled, THINKING_NONE).phase is Phase.ANSWER
    assert factory.guard(compiled, THINKING_INSIDE).phase is Phase.THINKING
    assert factory.guard(compiled, THINKING_MAYBE).phase is Phase.OPENING


@pytest.mark.model
def test_every_sequence_gets_its_own_matcher(factory: GuideFactory) -> None:
    compiled = plan(factory, response_format=schema_format())
    one = factory.guard(compiled, THINKING_NONE)
    two = factory.guard(compiled, THINKING_NONE)
    one.advance(ord("{"))
    assert one.matcher is not two.matcher
    assert not two.matcher.is_accepting()
    assert two.matcher.consume_token(next(iter(factory._tokenizer.tokenize_str("{"))))


@pytest.mark.model
def test_the_advertised_features(factory: GuideFactory) -> None:
    assert factory.capabilities == ["json_object", "json_schema", "grammar"]
    assert factory.supports_tool_calls

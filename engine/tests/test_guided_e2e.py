"""Structured output end to end: a real engine process, a real model, the wire protocol."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import jsonschema
import pytest
from harness import EngineProcess, Outcome, small_model_dir

from silica_engine import protocol

MODEL = small_model_dir()
MEMORY_LIMIT = str(6 * 2**30)
# An explicit max_tokens must fit the KV budget (else insufficient_memory); the tight budget below
# holds 1280 tokens, so a guarded request asks for less than that.
KV_FITTING_MAX_TOKENS = 1000

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}"),
]

PERSON: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 12},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 8}, "maxItems": 3},
    },
    "required": ["name", "age", "tags"],
    "additionalProperties": False,
}
WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "strict": True,
        "description": "Weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "units": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city", "units"],
            "additionalProperties": False,
        },
    },
}
PING_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Ping a host.",
        "parameters": {
            "type": "object",
            "properties": {"host": {"type": "string"}},
            "required": ["host"],
        },
    },
}


def greedy() -> protocol.Sampling:
    return protocol.Sampling(temperature=0.0)


def schema_format(schema: dict[str, Any]) -> protocol.ResponseFormat:
    return protocol.ResponseFormat(
        "json_schema", protocol.JsonSchemaFormat(schema=schema, name="x", strict=True)
    )


@pytest.fixture(scope="module")
def engine() -> Iterator[EngineProcess]:
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT)
    try:
        yield process
    finally:
        process.close()


def ask(
    engine: EngineProcess, request_id: str, text: str, *, thinking: bool = False, **fields: Any
) -> Outcome:
    fields.setdefault("sampling", greedy())
    fields.setdefault("max_tokens", 400)
    engine.chat(request_id, text, chat_template_kwargs={"enable_thinking": thinking}, **fields)
    return engine.wait(request_id)[0]


def test_ready_announces_structured_output(engine: EngineProcess) -> None:
    caps = engine.ready.model.capabilities
    assert caps is not None
    assert caps["structured_output"] == ["json_object", "json_schema", "grammar"]
    assert "generate" in caps["operations"]


@pytest.mark.parametrize("thinking", [False, True])
def test_json_object_is_valid(engine: EngineProcess, thinking: bool) -> None:
    out = ask(
        engine,
        f"obj{thinking}",
        "Describe a cat as a JSON object.",
        thinking=thinking,
        response_format=protocol.ResponseFormat("json_object"),
        max_tokens=1500,
    )
    assert out.fin == "stop"
    assert isinstance(json.loads(out.content), dict)
    assert bool(out.reasoning) is thinking


@pytest.mark.parametrize("thinking", [False, True])
def test_json_schema_is_followed(engine: EngineProcess, thinking: bool) -> None:
    out = ask(
        engine,
        f"schema{thinking}",
        "Invent a person.",
        thinking=thinking,
        response_format=schema_format(PERSON),
        max_tokens=1500,
    )
    assert out.fin == "stop", out
    jsonschema.validate(json.loads(out.content), PERSON)
    assert bool(out.reasoning) is thinking


def test_the_constraint_covers_the_answer_not_the_thinking(engine: EngineProcess) -> None:
    out = ask(
        engine,
        "think",
        "Is 17 prime? Think it over, then answer.",
        thinking=True,
        response_format=schema_format(
            {
                "type": "object",
                "properties": {"prime": {"type": "boolean"}},
                "required": ["prime"],
                "additionalProperties": False,
            }
        ),
        max_tokens=2000,
    )
    assert out.fin == "stop"
    assert out.reasoning
    assert json.loads(out.content) == {"prime": True}


def test_a_regex_grammar(engine: EngineProcess) -> None:
    out = ask(
        engine,
        "regex",
        "Give me a phone number.",
        grammar=protocol.GrammarSpec("regex", r"\d{3}-\d{4}"),
    )
    assert out.fin == "stop"
    assert len(out.content) == 8
    assert out.content[3] == "-"


def test_a_gbnf_grammar(engine: EngineProcess) -> None:
    out = ask(
        engine,
        "gbnf",
        "Answer yes or no: is water wet?",
        grammar=protocol.GrammarSpec("gbnf", 'root ::= ("yes" | "no") "."'),
    )
    assert out.fin == "stop"
    assert out.content in {"yes.", "no."}


def test_max_tokens_cuts_the_document_and_says_so(engine: EngineProcess) -> None:
    out = ask(
        engine,
        "cut",
        "Invent a person.",
        response_format=schema_format(PERSON),
        max_tokens=7,
    )
    assert out.fin == "length"
    assert out.tokens == 7
    with pytest.raises(json.JSONDecodeError):
        json.loads(out.content)
    assert out.content.startswith("{")


def test_a_schema_is_streamed_token_by_token(engine: EngineProcess) -> None:
    engine.chat(
        "stream",
        "Invent a person.",
        chat_template_kwargs={"enable_thinking": False},
        sampling=greedy(),
        response_format=schema_format(PERSON),
        max_tokens=400,
    )
    pieces: list[str] = []
    while True:
        event = engine.read()
        engine._absorb(event)
        if isinstance(event, protocol.Step):
            pieces += [d.t for d in event.d if d.id == "stream" and d.t]
            if any(d.id == "stream" and d.fin for d in event.d):
                break
    assert len(pieces) > 10
    jsonschema.validate(json.loads("".join(pieces)), PERSON)


def test_constrained_and_free_requests_share_the_engine(engine: EngineProcess) -> None:
    free_text = "Name three colours."
    (alone,) = [ask(engine, "alone", free_text, max_tokens=24)]
    ids = ["m-json", "m-free-1", "m-regex", "m-free-2", "m-schema", "m-obj"]
    engine.chat(
        ids[0],
        "Invent a person.",
        sampling=greedy(),
        max_tokens=400,
        chat_template_kwargs={"enable_thinking": False},
        response_format=schema_format(PERSON),
    )
    engine.chat(
        ids[1],
        free_text,
        sampling=greedy(),
        max_tokens=24,
        chat_template_kwargs={"enable_thinking": False},
    )
    engine.chat(
        ids[2],
        "A code.",
        sampling=greedy(),
        max_tokens=40,
        chat_template_kwargs={"enable_thinking": False},
        grammar=protocol.GrammarSpec("regex", r"[A-Z]{4}-\d{2}"),
    )
    engine.chat(
        ids[3],
        free_text,
        sampling=greedy(),
        max_tokens=24,
        chat_template_kwargs={"enable_thinking": False},
    )
    engine.chat(
        ids[4],
        "Another person.",
        sampling=protocol.Sampling(temperature=0.8, seed=3),
        max_tokens=400,
        chat_template_kwargs={"enable_thinking": False},
        response_format=schema_format(PERSON),
    )
    engine.chat(
        ids[5],
        "A dog.",
        sampling=greedy(),
        max_tokens=1500,
        chat_template_kwargs={"enable_thinking": False},
        response_format=protocol.ResponseFormat("json_object"),
    )
    outs = dict(zip(ids, engine.wait(*ids), strict=True))
    jsonschema.validate(json.loads(outs["m-json"].content), PERSON)
    jsonschema.validate(json.loads(outs["m-schema"].content), PERSON)
    assert isinstance(json.loads(outs["m-obj"].content), dict)
    assert len(outs["m-regex"].content) == 7
    assert outs["m-free-1"].content == alone.content
    assert outs["m-free-2"].content == alone.content


def test_cancelling_a_constrained_request(engine: EngineProcess) -> None:
    long_schema = {"type": "array", "items": {"type": "string", "minLength": 3}, "minItems": 200}
    engine.chat(
        "long",
        "List many words.",
        chat_template_kwargs={"enable_thinking": False},
        sampling=protocol.Sampling(temperature=1.0),
        response_format=schema_format(long_schema),
        max_tokens=3000,
    )
    while engine.outcomes.get("long") is None or engine.outcomes["long"].tokens < 5:
        engine.pump()
        started = engine.outcomes.get("long")
        assert started is None or started.finished_at is None, "the request ended on its own"
    engine.send(protocol.Cancel(id="long"))
    (cancelled,) = engine.wait("long")
    assert cancelled.fin == "cancelled"
    out = ask(engine, "after", "Invent a person.", response_format=schema_format(PERSON))
    jsonschema.validate(json.loads(out.content), PERSON)


@pytest.mark.parametrize(
    ("schema", "keyword"),
    [
        ({"type": "object", "unevaluatedProperties": False}, "unevaluatedProperties"),
        ({"type": "string", "format": "weird-format"}, "weird-format"),
    ],
)
def test_an_unsupported_keyword_is_refused_by_name(
    engine: EngineProcess, schema: dict[str, Any], keyword: str
) -> None:
    out = ask(engine, f"bad-{keyword}", "x", response_format=schema_format(schema))
    assert out.error is not None
    assert out.error.status == 400
    assert out.error.code == "invalid_request"
    assert keyword in out.error.message
    assert out.accepted is None


@pytest.mark.parametrize(
    "fields",
    [
        {"response_format": protocol.ResponseFormat("xml")},
        {"response_format": protocol.ResponseFormat("json_schema")},
        {
            "grammar": protocol.GrammarSpec("regex", "a"),
            "response_format": protocol.ResponseFormat("json_object"),
        },
        {"grammar": protocol.GrammarSpec("ebnf-ish", "a")},
        {
            "tool_choice": "required",
            "tools": [WEATHER_TOOL],
            "grammar": protocol.GrammarSpec("regex", "a"),
        },
        {
            "tool_choice": {"type": "function", "function": {"name": "nope"}},
            "tools": [WEATHER_TOOL],
        },
        {"tool_choice": "sometimes", "tools": [WEATHER_TOOL]},
    ],
)
def test_bad_requests_are_refused(engine: EngineProcess, fields: dict[str, Any]) -> None:
    out = ask(engine, f"refused-{abs(hash(str(fields)))}", "x", **fields)
    assert out.error is not None
    assert out.error.status == 400


def test_a_text_response_format_changes_nothing(engine: EngineProcess) -> None:
    plain = ask(engine, "plain", "Name a colour.", max_tokens=16)
    text = ask(
        engine,
        "text",
        "Name a colour.",
        max_tokens=16,
        response_format=protocol.ResponseFormat("text"),
    )
    assert plain.content == text.content


# --- tool calls -------------------------------------------------------------------------------


@pytest.mark.parametrize("thinking", [False, True])
def test_a_required_tool_call_always_parses(engine: EngineProcess, thinking: bool) -> None:
    out = ask(
        engine,
        f"required{thinking}",
        "Hi there!",
        thinking=thinking,
        tools=[WEATHER_TOOL, PING_TOOL],
        tool_choice="required",
        max_tokens=1500,
    )
    assert out.fin == "tool_calls"
    assert out.tool_calls
    for call in out.tool_calls:
        assert call.name in {"get_weather", "ping"}
        json.loads(call.arguments)
        if call.name == "get_weather":
            jsonschema.validate(json.loads(call.arguments), WEATHER_TOOL["function"]["parameters"])


def test_a_named_tool_is_the_one_called(engine: EngineProcess) -> None:
    out = ask(
        engine,
        "named",
        "What is the weather in Rome? Also ping example.org.",
        tools=[WEATHER_TOOL, PING_TOOL],
        tool_choice={"type": "function", "function": {"name": "ping"}},
    )
    assert out.fin == "tool_calls"
    assert {c.name for c in out.tool_calls} == {"ping"}


def test_a_strict_tool_keeps_its_arguments_valid_when_the_model_chooses(
    engine: EngineProcess,
) -> None:
    out = ask(
        engine,
        "auto",
        "What is the weather in Paris in celsius? And ping example.com.",
        tools=[WEATHER_TOOL, PING_TOOL],
    )
    assert out.fin == "tool_calls"
    weather = [c for c in out.tool_calls if c.name == "get_weather"]
    assert weather
    jsonschema.validate(json.loads(weather[0].arguments), WEATHER_TOOL["function"]["parameters"])


def test_a_strict_tool_does_not_force_a_call(engine: EngineProcess) -> None:
    out = ask(engine, "nocall", "Tell me a short joke.", tools=[WEATHER_TOOL], max_tokens=60)
    assert out.tool_calls == []
    assert out.content


def test_tool_choice_none_ignores_the_tools(engine: EngineProcess) -> None:
    out = ask(
        engine,
        "none",
        "What is the weather in Paris?",
        tools=[WEATHER_TOOL],
        tool_choice="none",
        max_tokens=60,
    )
    assert out.error is None
    assert out.tool_calls == []


def test_a_json_answer_or_a_tool_call(engine: EngineProcess) -> None:
    answer = {
        "type": "object",
        "properties": {"answer": {"type": "string", "maxLength": 20}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    out = ask(
        engine,
        "either",
        "What is 2+2?",
        tools=[WEATHER_TOOL],
        response_format=schema_format(answer),
    )
    assert out.fin in {"stop", "tool_calls"}
    if out.fin == "stop":
        jsonschema.validate(json.loads(out.content), answer)


def test_constrained_requests_stay_valid_under_a_tight_kv_budget(engine: EngineProcess) -> None:
    budget = engine.ready.model.kv_bytes_per_token * 1400
    small = EngineProcess(
        MODEL, "--memory-limit-bytes", MEMORY_LIMIT, "--kv-budget-bytes", str(budget)
    )
    schema = {
        "type": "array",
        "items": {"type": "string", "minLength": 2, "maxLength": 6},
        "minItems": 50,
        "maxItems": 50,
    }
    try:
        guarded = [f"guarded-{i}" for i in range(2)]
        for seed, request_id in enumerate(guarded):
            small.chat(
                request_id,
                "List words.",
                chat_template_kwargs={"enable_thinking": False},
                # Seeded: an unseeded sample now and then needs more than the token budget.
                sampling=protocol.Sampling(temperature=0.8, seed=seed),
                response_format=schema_format(schema),
                max_tokens=KV_FITTING_MAX_TOKENS,
            )
        free = [f"free-{i}" for i in range(4)]
        for index, request_id in enumerate(free):
            small.send(
                protocol.Generate(
                    id=request_id,
                    kind="completion",
                    prompt=f"Chapter {index + 1}. A very long story follows.\n\n",
                    max_tokens=700,
                    sampling=protocol.Sampling(temperature=0.8, repetition_penalty=1.1),
                )
            )
        for out in small.wait(*guarded):
            assert out.error is None
            assert out.fin == "stop"
            jsonschema.validate(json.loads(out.content), schema)
        small.wait(*free)
        small.wait_stats(lambda s: s.running == 0)
        assert small.shutdown() == 0
    finally:
        small.close()

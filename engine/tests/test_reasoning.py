"""`reasoning_effort` becomes the chat template arguments the model's template understands."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.parser
import jinja2.sandbox
import pytest

from silica_engine.llamacpp import translate
from silica_engine.modalities.vision import VisionHandler
from silica_engine.prompt import PromptBuilder
from silica_engine.protocol import Generate, Tokenize, decode_op
from silica_engine.reasoning import EFFORT_VALUES, apply_reasoning_effort, template_text

NACE_TEMPLATE = Path(
    "/Volumes/DevSSD/AI/kapitsa/models/nace-ai--Qwen4-35B-A3B-MLX-4bit/chat_template.jinja"
)

# What the nace template checks: efforts xhigh/high/low/off, and enable_thinking.
SWITCHES = """
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('bad effort') -}}
{%- endif -%}
{%- if enable_thinking is not none -%}{%- endif -%}
"""
FULL_SCALE = (
    "{% if reasoning_effort in ('minimal', 'low', 'medium', 'high', 'xhigh') %}x{% endif %}"
)
WITH_NONE = "{% if reasoning_effort == 'none' or reasoning_effort == 'high' %}x{% endif %}"
THINKING_ONLY = "{% if enable_thinking is defined and enable_thinking %}<think>{% endif %}"
NEITHER = "{{ messages[0]['content'] }}"
LEVEL_NO_OFF_WITH_THINKING = (
    "{% if reasoning_effort == 'low' or reasoning_effort == 'high' %}x{% endif %}"
    "{% if enable_thinking is defined %}y{% endif %}"
)


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("none", "off"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ],
)
def test_the_effort_moves_to_the_nearest_level_the_template_names(
    effort: str, expected: str
) -> None:
    assert apply_reasoning_effort(SWITCHES, {}, effort) == {"reasoning_effort": expected}


@pytest.mark.parametrize(
    ("template", "kwargs", "effort", "expected"),
    [
        (FULL_SCALE, {}, "medium", {"reasoning_effort": "medium"}),
        (FULL_SCALE, {}, "minimal", {"reasoning_effort": "minimal"}),
        # No off literal and no enable_thinking: the weakest level it has.
        (FULL_SCALE, {}, "none", {"reasoning_effort": "minimal"}),
        (WITH_NONE, {}, "none", {"reasoning_effort": "none"}),
        (WITH_NONE, {}, "low", {"reasoning_effort": "high"}),
        (LEVEL_NO_OFF_WITH_THINKING, {}, "none", {"enable_thinking": False}),
        (LEVEL_NO_OFF_WITH_THINKING, {}, "medium", {"reasoning_effort": "high"}),
        (THINKING_ONLY, {}, "none", {"enable_thinking": False}),
        (THINKING_ONLY, {}, "minimal", {"enable_thinking": True}),
        (THINKING_ONLY, {}, "xhigh", {"enable_thinking": True}),
        (THINKING_ONLY, {"other": 1}, "high", {"other": 1, "enable_thinking": True}),
        (NEITHER, {"other": 1}, "high", {"other": 1}),
        (NEITHER, {}, "none", {}),
        (None, {"other": 1}, "high", {"other": 1}),
        ("", {}, "none", {}),
    ],
)
def test_a_template_is_asked_only_what_it_has_a_switch_for(
    template: str | None, kwargs: dict[str, Any], effort: str, expected: dict[str, Any]
) -> None:
    assert apply_reasoning_effort(template, kwargs, effort) == expected


@pytest.mark.parametrize("template", [SWITCHES, THINKING_ONLY, NEITHER])
def test_without_an_effort_nothing_changes(template: str) -> None:
    kwargs = {"a": 1}
    assert apply_reasoning_effort(template, kwargs, None) is kwargs


@pytest.mark.parametrize(
    ("kwargs", "effort", "expected"),
    [
        ({"reasoning_effort": "low"}, "xhigh", {"reasoning_effort": "low"}),
        ({"reasoning_effort": "low", "enable_thinking": True}, "none", None),
        ({"enable_thinking": False}, "xhigh", {"enable_thinking": False}),
        ({"enable_thinking": False}, "none", {"enable_thinking": False}),
        # Thinking on is the caller's word; an effort of "none" must not contradict it.
        ({"enable_thinking": True}, "none", {"enable_thinking": True}),
        (
            {"enable_thinking": True},
            "xhigh",
            {"enable_thinking": True, "reasoning_effort": "xhigh"},
        ),
    ],
)
def test_arguments_the_caller_set_win(
    kwargs: dict[str, Any], effort: str, expected: dict[str, Any] | None
) -> None:
    result = apply_reasoning_effort(SWITCHES, kwargs, effort)
    assert result == (expected if expected is not None else kwargs)


def test_explicit_thinking_wins_in_a_template_with_only_that_switch() -> None:
    assert apply_reasoning_effort(THINKING_ONLY, {"enable_thinking": True}, "none") == {
        "enable_thinking": True
    }
    assert apply_reasoning_effort(THINKING_ONLY, {"enable_thinking": False}, "high") == {
        "enable_thinking": False
    }


def test_the_arguments_passed_in_are_not_changed() -> None:
    kwargs: dict[str, Any] = {"a": 1}
    result = apply_reasoning_effort(SWITCHES, kwargs, "high")
    assert kwargs == {"a": 1}
    assert result == {"a": 1, "reasoning_effort": "high"}


def test_an_unknown_effort_is_refused() -> None:
    with pytest.raises(ValueError, match="turbo"):
        apply_reasoning_effort(SWITCHES, {}, "turbo")


def test_named_templates_are_read_as_text() -> None:
    assert template_text({"default": "a", "tool_use": "b"}) == "a"
    assert template_text({"x": "a", "y": "b"}) == "a\nb"
    assert template_text(["a"]) == ""
    assert apply_reasoning_effort({"default": THINKING_ONLY}, {}, "none") == {
        "enable_thinking": False
    }


# --- the real template ----------------------------------------------------------------------------


class _Generation(jinja2.ext.Extension):
    """`{% generation %}` marks the assistant's text for training masks; it renders its body."""

    tags = frozenset({"generation"})

    def parse(self, parser: jinja2.parser.Parser) -> jinja2.nodes.Node:
        next(parser.stream)
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body)


def _render(kwargs: dict[str, Any]) -> str:
    environment = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_Generation]
    )

    def refuse(message: str) -> None:
        raise jinja2.TemplateError(message)

    environment.globals["raise_exception"] = refuse
    template = environment.from_string(NACE_TEMPLATE.read_text())
    return template.render(
        messages=[{"role": "user", "content": "hi"}], add_generation_prompt=True, **kwargs
    )


@pytest.mark.skipif(not NACE_TEMPLATE.is_file(), reason="the nace template is not on this machine")
@pytest.mark.parametrize(
    ("effort", "line"),
    [
        ("none", "off"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ],
)
def test_the_nace_template_renders_every_effort(effort: str, line: str) -> None:
    source = NACE_TEMPLATE.read_text()
    kwargs = apply_reasoning_effort(source, {}, effort)
    assert f"Reasoning effort is set to {line}." in _render(kwargs)


@pytest.mark.skipif(not NACE_TEMPLATE.is_file(), reason="the nace template is not on this machine")
@pytest.mark.parametrize("effort", sorted(EFFORT_VALUES))
@pytest.mark.parametrize(
    "explicit",
    [
        {"enable_thinking": False},
        {"enable_thinking": True},
        {"reasoning_effort": "low"},
        {"enable_thinking": True, "reasoning_effort": "xhigh"},
    ],
)
def test_the_nace_template_never_sees_a_conflicting_pair(
    effort: str, explicit: dict[str, Any]
) -> None:
    source = NACE_TEMPLATE.read_text()
    kwargs = apply_reasoning_effort(source, explicit, effort)
    assert _render(kwargs).startswith("<|im_start|>system\nReasoning effort is set to ")


# --- the wire -------------------------------------------------------------------------------------


def test_the_field_is_decoded_on_generate_and_tokenize() -> None:
    generate = decode_op(
        b'{"op":"generate","id":"1","kind":"chat","messages":[],"reasoning_effort":"xhigh"}'
    )
    assert isinstance(generate, Generate)
    assert generate.reasoning_effort == "xhigh"
    tokenize = decode_op(b'{"op":"tokenize","id":"2","text":"a","reasoning_effort":"none"}')
    assert isinstance(tokenize, Tokenize)
    assert tokenize.reasoning_effort == "none"


def test_the_field_is_optional() -> None:
    op = decode_op(b'{"op":"generate","id":"1","kind":"chat"}')
    assert isinstance(op, Generate)
    assert op.reasoning_effort is None


@pytest.mark.parametrize("value", ['"turbo"', '"HIGH"', "3", "true", '""'])
@pytest.mark.parametrize("op", ["generate", "tokenize"])
def test_a_value_outside_the_set_is_a_protocol_error(op: str, value: str) -> None:
    from silica_engine.protocol import ProtocolError  # noqa: PLC0415

    payload = f'{{"op":"{op}","id":"1","kind":"chat","reasoning_effort":{value}}}'.encode()
    with pytest.raises(ProtocolError, match="reasoning_effort"):
        decode_op(payload)


# --- the three prompt paths -----------------------------------------------------------------------

USER = [{"role": "user", "content": "hi"}]


class _Recording:
    has_chat_template = True
    has_thinking = False
    response_initial_state = None

    def __init__(self, template: Any) -> None:
        self.chat_template = template
        self.seen: list[dict[str, Any]] = []

    def apply_chat_template(self, *_args: Any, **kwargs: Any) -> list[int]:
        self.seen.append(kwargs)
        return [1, 2]

    def __len__(self) -> int:
        return 100


def test_the_text_path_translates_the_effort_for_generate_and_tokenize() -> None:
    tokenizer = _Recording(SWITCHES)
    builder = PromptBuilder(tokenizer, 4096, {"x": 1})
    builder.build(Generate(id="1", kind="chat", messages=USER, reasoning_effort="medium"))
    builder.tokenize(Tokenize(id="2", messages=USER, reasoning_effort="none"))
    assert [seen["reasoning_effort"] for seen in tokenizer.seen] == ["high", "high", "off"]
    assert all(seen["x"] == 1 for seen in tokenizer.seen)


def test_the_text_path_lets_the_requests_own_arguments_win() -> None:
    tokenizer = _Recording(SWITCHES)
    PromptBuilder(tokenizer, 4096, {}).build(
        Generate(
            id="1",
            kind="chat",
            messages=USER,
            reasoning_effort="xhigh",
            chat_template_kwargs={"reasoning_effort": "low"},
        )
    )
    assert {seen["reasoning_effort"] for seen in tokenizer.seen} == {"low"}


def test_a_request_without_an_effort_reaches_the_template_as_before() -> None:
    tokenizer = _Recording(SWITCHES)
    PromptBuilder(tokenizer, 4096, {}).build(Generate(id="1", kind="chat", messages=USER))
    assert all("reasoning_effort" not in seen for seen in tokenizer.seen)


def test_the_vision_path_translates_the_effort() -> None:
    handler = SimpleNamespace(
        _processor=SimpleNamespace(chat_template=THINKING_ONLY),
        _tokenizer=SimpleNamespace(),
        _template_kwargs={"x": 1},
    )
    generate = Generate(id="1", kind="chat", messages=USER, reasoning_effort="none")
    tokenize = Tokenize(id="2", messages=USER, reasoning_effort="low")
    assert VisionHandler._effective_kwargs(handler, generate) == {  # type: ignore[arg-type]
        "x": 1,
        "enable_thinking": False,
    }
    assert VisionHandler._effective_kwargs(handler, tokenize) == {  # type: ignore[arg-type]
        "x": 1,
        "enable_thinking": True,
    }


def test_the_vision_path_falls_back_to_the_tokenizers_template() -> None:
    handler = SimpleNamespace(
        _processor=SimpleNamespace(),
        _tokenizer=SimpleNamespace(chat_template=SWITCHES),
        _template_kwargs={},
    )
    op = Generate(id="1", kind="chat", messages=USER, reasoning_effort="minimal")
    assert VisionHandler._effective_kwargs(handler, op) == {  # type: ignore[arg-type]
        "reasoning_effort": "low"
    }


def test_the_gguf_path_sends_the_translated_arguments_to_llama_server() -> None:
    op = Generate(id="1", kind="chat", messages=USER, reasoning_effort="none")
    body = translate.chat_body(op, 16, {"x": 1}, THINKING_ONLY)
    assert body["chat_template_kwargs"] == {"x": 1, "enable_thinking": False}
    plain = translate.chat_body(Generate(id="1", kind="chat", messages=USER), 16, {}, SWITCHES)
    assert "chat_template_kwargs" not in plain
    unaware = translate.chat_body(op, 16, {}, NEITHER)
    assert "chat_template_kwargs" not in unaware

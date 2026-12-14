"""Turning JSON schemas, grammars and tool definitions into llguidance grammars.

Everything here is pure text work (no tokenizer, no GPU), so it runs on the reader thread and is
testable on its own. A grammar that llguidance rejects raises `GrammarError` with the library's
own message, which names the offending keyword.
"""

from __future__ import annotations

import copy
import enum
import json
import re
from dataclasses import dataclass
from typing import Any, Final

from llguidance import LLMatcher, grammar_from

# Whitespace the model may put between JSON tokens. Bounded, so a model that loops on
# whitespace stops at the limit instead of writing blanks until max_tokens.
JSON_WHITESPACE: Final = r"[\x20\x0A]{0,24}"
SYNTAX_GBNF: Final = "gbnf"
SYNTAX_LARK: Final = "lark"
SYNTAX_REGEX: Final = "regex"
SYNTAXES: Final = (SYNTAX_GBNF, SYNTAX_LARK, SYNTAX_REGEX)
_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,128}")
_INTEGER_PATTERN: Final = r"-?(0|[1-9][0-9]*)"
_NUMBER_PATTERN: Final = r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?"


class GrammarError(ValueError):
    """The request's schema, grammar or tools cannot be turned into a grammar."""


class ToolFormat(enum.Enum):
    """How a model writes a tool call (what its chat template and tool parser expect)."""

    JSON = "json"  # <tool_call>{"name": ..., "arguments": {...}}</tool_call>
    XML = "xml"  # <tool_call><function=name><parameter=key>value</parameter></function>


@dataclass(frozen=True, slots=True)
class ToolMarkers:
    """How the grammar writes the two tags around a tool call.

    A tag that is one special token of the tokenizer must be referenced as a token
    (`<tool_call>`), a tag spelled out in ordinary tokens is a string (`"<tool_call>"`).
    llguidance offers the token for a string that equals a special token's text and then rejects
    it, so the two must not be mixed up.
    """

    opening: str
    closing: str
    is_token: bool

    @classmethod
    def of(cls, opening: str, closing: str, *, special: bool) -> ToolMarkers:
        if special:
            return cls(opening, closing, is_token=True)
        return cls(_literal(opening), _literal(closing), is_token=False)


@dataclass(frozen=True, slots=True)
class ToolDef:
    name: str
    parameters: dict[str, Any]
    strict: bool


def with_guidance(schema: Any, *, lenient: bool = False) -> dict[str, Any]:
    """A copy of `schema` that carries the engine's JSON formatting options.

    The schema's own `x-guidance` wins over these defaults.
    """
    if schema is True:
        schema = {}
    if not isinstance(schema, dict):
        raise GrammarError("a JSON schema must be an object")
    guided = copy.deepcopy(schema)
    own = guided.get("x-guidance")
    options: dict[str, Any] = {"whitespace_pattern": JSON_WHITESPACE}
    if lenient:
        options["lenient"] = True
    if isinstance(own, dict):
        options.update(own)
    guided["x-guidance"] = options
    return guided


def schema_grammar(schema: Any, *, lenient: bool = False) -> str:
    return str(LLMatcher.grammar_from_json_schema(with_guidance(schema, lenient=lenient)))


def json_object_grammar() -> str:
    return schema_grammar({"type": "object"})


def custom_grammar(syntax: str, source: str) -> str:
    if syntax not in SYNTAXES:
        raise GrammarError(f"grammar syntax must be one of {', '.join(SYNTAXES)}")
    try:
        return str(grammar_from(syntax, source))  # type: ignore[arg-type]
    except ValueError as exc:
        raise GrammarError(str(exc)) from exc


def tool_defs(tools: list[dict[str, Any]] | None) -> list[ToolDef]:
    defs: list[ToolDef] = []
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise GrammarError("every tool needs a function with a name")
        name = function["name"]
        if _NAME.fullmatch(name) is None:
            raise GrammarError(f"tool name {name!r} must match {_NAME.pattern}")
        parameters = function.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(parameters, dict):
            raise GrammarError(f"parameters of tool {name!r} must be a JSON schema object")
        defs.append(ToolDef(name, parameters, bool(function.get("strict"))))
    return defs


def _literal(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _inline(schema: Any, *, lenient: bool) -> str:
    return "%json " + json.dumps(with_guidance(schema, lenient=lenient), ensure_ascii=False)


def _json_call(index: int, tool: ToolDef, markers: ToolMarkers) -> list[str]:
    """`<tool_call>{"name": "x", "arguments": {...}}</tool_call>`, as the Qwen template has it."""
    head = _literal(f'\n{{"name": {json.dumps(tool.name)}, "arguments": ')
    arguments = _inline(tool.parameters, lenient=not tool.strict)
    return [f"body_{index}: {head} {arguments} {_literal('}' + chr(10))} {markers.closing}"]


def _xml_value(index: int, key: str, schema: Any) -> tuple[str, list[str]]:
    """The grammar of one parameter value, which the XML format writes as raw text.

    Returns the right-hand side of the value and any rule it needs.
    """
    end = _literal("\n</parameter>\n")
    kind = schema.get("type") if isinstance(schema, dict) else None
    choices = _enum_text(schema)
    simple = {
        "integer": f"/{_INTEGER_PATTERN}/ {end}",
        "number": f"/{_NUMBER_PATTERN}/ {end}",
        "boolean": f'("true" | "false") {end}',
    }
    if choices:
        return f"({' | '.join(_literal(c) for c in choices)}) {end}", []
    if kind in simple:
        return simple[kind], []
    if kind in ("object", "array"):
        return f"{_inline(schema, lenient=True)} {end}", []
    # Text ends where the closing tag starts, whatever the text is.
    rule = f"value_{index}_{key}"
    return rule, [f"{rule}[suffix={end}]: /(.|\\n)*/"]


def _enum_text(schema: Any) -> list[str]:
    """The allowed values of a scalar enum, spelled as the model writes them."""
    values = schema.get("enum") if isinstance(schema, dict) else None
    if not isinstance(values, list) or not all(
        isinstance(v, str | int | float | bool) for v in values
    ):
        return []
    return [json.dumps(v) if isinstance(v, bool) else str(v) for v in values]


def _xml_call(index: int, tool: ToolDef, markers: ToolMarkers) -> list[str]:
    """`<tool_call><function=x><parameter=k>value</parameter></function></tool_call>`."""
    properties = tool.parameters.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    required = tool.parameters.get("required")
    required_names = [r for r in required or [] if isinstance(r, str)]
    names = list(properties) + [r for r in required_names if r not in properties]
    lines: list[str] = []
    parts: list[str] = []
    for position, key in enumerate(names):
        if _NAME.fullmatch(key) is None:
            raise GrammarError(f"parameter name {key!r} of tool {tool.name!r} is not supported")
        value, extra = _xml_value(index, f"{position}", properties.get(key, {}))
        lines.extend(extra)
        rule = f"param_{index}_{position}"
        lines.append(f"{rule}: {_literal(f'<parameter={key}>' + chr(10))} {value}")
        parts.append(rule if key in required_names else f"({rule})?")
    opening = _literal(f"\n<function={tool.name}>\n")
    closing = _literal("</function>\n")
    body = " ".join([opening, *parts, closing, markers.closing])
    lines.append(f"body_{index}: {body}")
    return lines


def tool_calls_grammar(
    tools: list[ToolDef],
    fmt: ToolFormat,
    *,
    markers: ToolMarkers,
    only: str | None,
    free_text: bool,
    answer: Any = None,
) -> str:
    """A grammar for the calls of `tools`.

    `only` restricts it to one function. With `free_text` the model may write ordinary text
    until it opens a call, and may end without one; otherwise at least one call is required.
    `answer`, a JSON schema, adds the other way to answer: a JSON document instead of a call.
    """
    chosen = [t for t in tools if only is None or t.name == only]
    if not chosen:
        raise GrammarError(f"tool_choice names function {only!r}, which is not in tools")
    builder = _json_call if fmt is ToolFormat.JSON else _xml_call
    lines: list[str] = []
    for index, tool in enumerate(chosen):
        lines.extend(builder(index, tool, markers))
    bodies = " | ".join(f"body_{i}" for i in range(len(chosen)))
    lines.append(f"call: {markers.opening} ({bodies})")
    if free_text:
        lines += [
            "start: call_head_hit* tail",
            "call_head_hit: call_head ( " + bodies + " )",
            "tail: TEXT",
            "TEXT: /(.|\\n)*/",
            # A special token cannot end text by matching it, text simply never contains one.
            f"call_head{'' if markers.is_token else '[lazy]'}: TEXT {markers.opening}",
        ]
    elif answer is not None:
        lines += [
            "start: call+ | answer",
            f"answer: {_inline(answer, lenient=False)}",
        ]
    else:
        lines.append("start: call+")
    return LLMatcher.grammar_from_lark("\n".join(lines))

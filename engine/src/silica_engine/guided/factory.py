"""Request fields to compiled grammars, and compiled grammars to per-sequence guards."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from llguidance import LLMatcher, LLParserLimits, LLTokenizer

from silica_engine import log
from silica_engine.errors import InvalidRequest
from silica_engine.guided import grammar as gr
from silica_engine.guided.guard import Guard, Matcher, Phase
from silica_engine.guided.lazy import STRUCTURED_OUTPUT
from silica_engine.modalities.errors import UnsupportedFeature
from silica_engine.prompt import THINKING_INSIDE, THINKING_MAYBE
from silica_engine.protocol import GrammarSpec, ResponseFormat

CACHE_SIZE: Final = 32
# Bounds the memory one hostile grammar can pin: a lexer state costs 1 to 2 kB.
MAX_LEXER_STATES: Final = 50_000
MAX_ERROR_CHARS: Final = 600
CHOICE_AUTO: Final = "auto"
CHOICE_NONE: Final = "none"
CHOICE_REQUIRED: Final = "required"
_TOOL_PARSER_FORMATS: Final = {"json_tools": gr.ToolFormat.JSON, "qwen3_coder": gr.ToolFormat.XML}

_log = log.get("guided")


@dataclass(frozen=True, slots=True)
class Compiled:
    """A grammar ready to be copied into a sequence's guard."""

    key: str
    matcher: Matcher
    kind: str


class GuideFactory:
    """Compiles requests' structured-output fields. Thread-safe; the cache is shared."""

    def __init__(
        self,
        *,
        tokenizer: LLTokenizer,
        vocab_size: int,
        eos: Collection[int],
        think_start: int | None,
        think_end: int | None,
        tool_format: gr.ToolFormat | None,
        markers: gr.ToolMarkers | None,
        cache_size: int = CACHE_SIZE,
    ) -> None:
        self._tokenizer = tokenizer
        self._vocab_size = vocab_size
        self._eos = frozenset(eos)
        self._think_start = think_start
        self._think_end = think_end
        self._tool_format = tool_format
        self._markers = markers
        self._limits = LLParserLimits(max_lexer_states=MAX_LEXER_STATES)
        self._cache: OrderedDict[str, Compiled] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    @classmethod
    def create(cls, model_dir: Path, tokenizer: Any, vocab_size: int) -> GuideFactory | None:
        """The factory for a model, or None when its tokenizer cannot drive a grammar.

        `tokenizer` is the mlx-lm tokenizer wrapper, `vocab_size` the width of the model's logits.
        """
        path = model_dir / "tokenizer.json"
        if not path.is_file():
            return None
        eos = sorted(int(token) for token in tokenizer.eos_token_ids)
        try:
            llg = LLTokenizer(path.read_text(encoding="utf-8"), n_vocab=vocab_size, eos_token=eos)
        except (ValueError, OSError) as exc:
            _log.warning("structured_output_unavailable", error=f"{type(exc).__name__}: {exc}")
            return None
        think_start, think_end = _think_ids(tokenizer)
        parser = getattr(getattr(tokenizer, "tool_parser", None), "__module__", "")
        tool_format = _TOOL_PARSER_FORMATS.get(str(parser).rsplit(".", 1)[-1])
        markers = None
        if tool_format is not None and tokenizer.has_tool_calling:
            opening, closing = str(tokenizer.tool_call_start), str(tokenizer.tool_call_end)
            markers = gr.ToolMarkers.of(
                opening,
                closing,
                special=_is_token(llg, opening) and _is_token(llg, closing),
            )
        return cls(
            tokenizer=llg,
            vocab_size=vocab_size,
            eos=eos,
            think_start=think_start,
            think_end=think_end,
            tool_format=tool_format if markers is not None else None,
            markers=markers,
        )

    @property
    def can_gate_thinking(self) -> bool:
        return self._think_end is not None

    @property
    def capabilities(self) -> list[str]:
        return list(STRUCTURED_OUTPUT)

    @property
    def supports_tool_calls(self) -> bool:
        return self._tool_format is not None

    # --- compiling -------------------------------------------------------------------------

    def plan(
        self,
        *,
        response_format: ResponseFormat | None,
        grammar: GrammarSpec | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
    ) -> Compiled | None:
        """The constraint a request asks for, or None when it asks for none."""
        json_format = _json_format(response_format)
        choice, named = _tool_choice(tool_choice)
        calls = bool(tools) and choice != CHOICE_NONE
        forced = calls and (named is not None or choice == CHOICE_REQUIRED)
        if grammar is not None:
            if json_format is not None or forced:
                raise InvalidRequest(
                    "grammar cannot be combined with response_format or a forced tool_choice"
                )
            return self._cached(
                ("grammar", grammar.syntax, grammar.source),
                "grammar",
                lambda: gr.custom_grammar(grammar.syntax, grammar.source),
            )
        defs = _tool_defs(tools) if calls else []
        if json_format is not None:
            if forced:
                raise InvalidRequest("response_format cannot be combined with a forced tool_choice")
            return self._json(json_format, defs)
        if forced or (defs and any(t.strict for t in defs)):
            return self._calls(defs, named, free_text=not forced)
        return None

    def _json(self, schema: Any, defs: list[gr.ToolDef]) -> Compiled:
        if defs and self._tool_format is not None and self._markers is not None:
            fmt, markers = self._tool_format, self._markers
            return self._cached(
                ("json+calls", schema, _tools_key(defs)),
                "json_schema",
                lambda: gr.tool_calls_grammar(
                    defs, fmt, markers=markers, only=None, free_text=False, answer=schema
                ),
            )
        return self._cached(("json", schema), "json_schema", lambda: gr.schema_grammar(schema))

    def _calls(self, defs: list[gr.ToolDef], named: str | None, *, free_text: bool) -> Compiled:
        if self._tool_format is None or self._markers is None:
            raise UnsupportedFeature(
                "this model's tool-call format cannot be constrained: tool_choice "
                "'required' or a named function, and strict tools, are not available for it"
            )
        fmt, markers = self._tool_format, self._markers
        return self._cached(
            ("calls", _tools_key(defs), named, free_text),
            "tool_calls",
            lambda: gr.tool_calls_grammar(
                defs, fmt, markers=markers, only=named, free_text=free_text
            ),
        )

    def _cached(self, spec: tuple[Any, ...], kind: str, build: Any) -> Compiled:
        key = hashlib.sha256(
            json.dumps(spec, sort_keys=True, default=str, ensure_ascii=False).encode()
        ).hexdigest()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        try:
            text = build()
            error = LLMatcher.validate_grammar(text, self._tokenizer, limits=self._limits)
            if error and not error.startswith("WARNING"):
                raise gr.GrammarError(error)
            matcher = LLMatcher(self._tokenizer, text, log_level=0, limits=self._limits)
            if matcher.is_error():
                raise gr.GrammarError(matcher.get_error())
        except gr.GrammarError as exc:
            raise InvalidRequest(f"unsupported {kind}: {str(exc)[:MAX_ERROR_CHARS]}") from exc
        compiled = Compiled(key=key, matcher=matcher, kind=kind)
        with self._lock:
            self._cache[key] = compiled
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return compiled

    # --- guards ----------------------------------------------------------------------------

    def guard(self, compiled: Compiled, thinking: str) -> Guard:
        """A fresh guard for one sequence."""
        phase = Phase.ANSWER
        if thinking == THINKING_INSIDE:
            if self._think_end is None:
                raise UnsupportedFeature("this model's reasoning block cannot be told apart")
            phase = Phase.THINKING
        elif thinking == THINKING_MAYBE and self._think_end is not None:
            phase = Phase.OPENING
        return Guard(
            compiled.matcher.deep_copy(),
            phase=phase,
            vocab_size=self._vocab_size,
            eos=self._eos,
            think_start=self._think_start,
            think_end=self._think_end,
        )


def _think_ids(tokenizer: Any) -> tuple[int | None, int | None]:
    if not tokenizer.has_thinking:
        return None, None
    try:
        return int(tokenizer.think_start_id), int(tokenizer.think_end_id)
    except (TypeError, ValueError):
        return None, None


def _is_token(llg: LLTokenizer, text: str) -> bool:
    ids = llg.tokenize_str(text, parse_special=True)
    return len(ids) == 1 and bool(llg.is_special_token(ids[0]))


def _json_format(response_format: ResponseFormat | None) -> Any:
    """The JSON schema the response must follow, or None when the format is plain text."""
    if response_format is None or response_format.type == "text":
        return None
    if response_format.type == "json_object":
        return {"type": "object"}
    if response_format.type == "json_schema":
        spec = response_format.json_schema
        if spec is None:
            raise InvalidRequest("response_format of type json_schema needs a json_schema object")
        return spec.schema
    raise InvalidRequest(
        f"response_format type {response_format.type!r} is not supported "
        "(text, json_object, json_schema)"
    )


def _tool_choice(raw: str | dict[str, Any] | None) -> tuple[str, str | None]:
    """The tool_choice mode and, for a forced function, its name."""
    if raw is None:
        return CHOICE_AUTO, None
    if isinstance(raw, str):
        if raw not in (CHOICE_AUTO, CHOICE_NONE, CHOICE_REQUIRED):
            raise InvalidRequest("tool_choice must be auto, none, required or a function")
        return raw, None
    function = raw.get("function")
    name = function.get("name") if isinstance(function, dict) else raw.get("name")
    if not isinstance(name, str) or not name:
        raise InvalidRequest("tool_choice must name a function")
    return CHOICE_REQUIRED, name


def _tool_defs(tools: list[dict[str, Any]] | None) -> list[gr.ToolDef]:
    try:
        return gr.tool_defs(tools)
    except gr.GrammarError as exc:
        raise InvalidRequest(str(exc)) from exc


def _tools_key(defs: list[gr.ToolDef]) -> list[Any]:
    return [[d.name, d.parameters, d.strict] for d in defs]

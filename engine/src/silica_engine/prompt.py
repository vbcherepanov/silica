"""Turning requests into token ids: chat templating, tokenization, validation."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jinja2

from silica_engine.control_tokens import ControlTokens
from silica_engine.errors import ContextLengthExceeded, InvalidRequest, TemplateError
from silica_engine.protocol import Generate, Tokenize
from silica_engine.reasoning import apply_reasoning_effort

STATE_NORMAL: Final = "normal"
STATE_REASONING: Final = "reasoning"
# Whether the model is, or may be, inside a reasoning block when it starts to answer.
THINKING_NONE: Final = "none"
THINKING_INSIDE: Final = "inside"
THINKING_MAYBE: Final = "maybe"
_TEXT_PART_TYPES: Final = frozenset({"text", "input_text", "output_text"})
_CONTEXT_KEYS: Final = ("max_position_embeddings", "n_positions", "n_ctx", "max_seq_len")
_TOKENIZER_LENGTH_SANITY_LIMIT: Final = 10_000_000
# Stands in for the content of the last message when the part of a prompt that does not depend
# on it is looked for.
_STABLE_PREFIX_PROBE: Final = "\ufffe"


def resolve_max_model_len(
    model_config: dict[str, Any], tokenizer_max_length: int | None, override: int | None
) -> int:
    if override is not None:
        return override
    for key in _CONTEXT_KEYS:
        value = model_config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    if tokenizer_max_length and 0 < tokenizer_max_length < _TOKENIZER_LENGTH_SANITY_LIMIT:
        return tokenizer_max_length
    raise ValueError(
        "the model config does not state a context length; pass --max-model-len explicitly"
    )


@dataclass(frozen=True, slots=True)
class BuiltPrompt:
    tokens: list[int]
    initial_state: str
    parse_markers: bool
    echo_text: str | None
    thinking: str = THINKING_NONE
    # Tokens at the start of the prompt that do not depend on the last message: the system
    # prompt, the tool definitions, the earlier turns of the conversation.
    stable_prefix: int = 0


def common_prefix_length(a: Sequence[int | str], b: Sequence[int | str]) -> int:
    limit = min(len(a), len(b))
    for index in range(limit):
        if a[index] != b[index]:
            return index
    return limit


def _flatten_content(content: Any) -> Any:
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise InvalidRequest("message content must be a string or a list of parts")
    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in _TEXT_PART_TYPES:
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            raise InvalidRequest(f"unsupported content part type: {kind!r}")
        text = part.get("text")
        if not isinstance(text, str):
            raise InvalidRequest("text content part has no string 'text'")
        texts.append(text)
    return "".join(texts)


def normalize_tool_calls(calls: Any) -> Any:
    if not isinstance(calls, list):
        raise InvalidRequest("tool_calls must be a list")
    normalized = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise InvalidRequest("each tool call needs a 'function' object")
        function = dict(call["function"])
        arguments = function.get("arguments")
        # Chat templates iterate over arguments as a mapping; the API carries a JSON string.
        if isinstance(arguments, str):
            try:
                function["arguments"] = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise InvalidRequest(f"tool call arguments are not valid JSON: {exc}") from exc
        normalized.append({**call, "function": function})
    return normalized


def normalize_messages(messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not messages:
        raise InvalidRequest("messages must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message.get("role"), str):
            raise InvalidRequest("every message needs a string 'role'")
        item = dict(message)
        # Clients send `content: null` on tool-call turns; chat templates expect a string.
        content = _flatten_content(message.get("content"))
        item["content"] = "" if content is None else content
        if message.get("tool_calls") is not None:
            item["tool_calls"] = normalize_tool_calls(message["tool_calls"])
        normalized.append(item)
    return normalized


def generation_prompt(render: Callable[[bool], str]) -> str:
    """What the template adds after the last message for the model to continue from.

    `render` renders the same messages with or without that addition. Only this part tells
    where the reply starts: `<think>` anywhere before it is text of the conversation."""
    full, closed = render(True), render(False)
    if full.startswith(closed):
        return full[len(closed) :]
    return full[common_prefix_length(full, closed) :]


def initial_state(tokenizer: Any, tokens: list[int]) -> str:
    """The state a reply starts in: inside the reasoning block when `tokens`, the part of the
    prompt that opens the reply, leaves one open."""
    state = STATE_NORMAL
    if tokenizer.has_thinking and tokenizer.rfind_think_start(tokens) > tokenizer.rfind_think_end(
        tokens
    ):
        state = STATE_REASONING
    return str(tokenizer.response_initial_state or state)


def thinking_of(tokenizer: Any, tokens: list[int], state: str) -> str:
    """Where the answer starts relative to the model's reasoning block.

    A template that opens the block (`<think>` last) puts the model inside it; one that
    closes it (`<think></think>` and nothing but blank space after) puts the model past it;
    a template that does nothing leaves the model free to open a block itself.
    """
    if not tokenizer.has_thinking:
        return THINKING_NONE
    if state == STATE_REASONING:
        return THINKING_INSIDE
    end = tokenizer.rfind_think_end(tokens)
    if end > tokenizer.rfind_think_start(tokens) >= 0:
        tail = tokenizer.decode(tokens[end + len(tokenizer.think_end_tokens) :])
        if not tail.strip():
            return THINKING_NONE
    return THINKING_MAYBE


class PromptBuilder:
    """Not thread-safe: owns a tokenizer instance that must not be shared with other threads."""

    def __init__(
        self, tokenizer: Any, max_model_len: int, default_template_kwargs: dict[str, Any]
    ) -> None:
        self._tokenizer = tokenizer
        self._max_model_len = max_model_len
        self._default_kwargs = default_template_kwargs
        self._control = ControlTokens(tokenizer)

    @property
    def max_model_len(self) -> int:
        return self._max_model_len

    def _apply_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        template_kwargs: dict[str, Any] | None,
        effort: str | None,
        *,
        add_generation_prompt: bool,
        continue_final_message: bool,
        tokenize: bool,
    ) -> Any:
        if not self._tokenizer.has_chat_template:
            raise InvalidRequest("this model has no chat template; use /v1/completions")
        kwargs = apply_reasoning_effort(
            getattr(self._tokenizer, "chat_template", None),
            {**self._default_kwargs, **(template_kwargs or {})},
            effort,
        )
        if continue_final_message:
            kwargs["continue_final_message"] = True
            add_generation_prompt = False
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tools=tools or None,
                add_generation_prompt=add_generation_prompt,
                tokenize=tokenize,
                **kwargs,
            )
        except (jinja2.TemplateError, ValueError, TypeError, KeyError) as exc:
            raise TemplateError(f"chat template failed: {exc}") from exc

    def _render_chat(
        self,
        messages: list[dict[str, Any]] | None,
        tools: list[dict[str, Any]] | None,
        template_kwargs: dict[str, Any] | None,
        effort: str | None,
        *,
        add_generation_prompt: bool,
        continue_final_message: bool,
    ) -> list[int]:
        shielded, found = self._control.shield(normalize_messages(messages))
        rendered = self._apply_template(
            shielded,
            tools,
            template_kwargs,
            effort,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            tokenize=not found,
        )
        if found:
            return self._control.encode(str(rendered))
        if not isinstance(rendered, list):
            rendered = rendered["input_ids"]
        return [int(token) for token in rendered]

    def _reply_opening(self, op: Generate) -> list[int]:
        """The tokens that decide whether the reply starts inside a reasoning block."""
        if not self._tokenizer.has_thinking:
            return []
        messages = normalize_messages(op.messages)
        if op.continue_final_message:
            text = str(messages[-1]["content"])
        elif op.add_generation_prompt:
            text = generation_prompt(
                lambda add: str(
                    self._apply_template(
                        messages,
                        op.tools,
                        op.chat_template_kwargs,
                        op.reasoning_effort,
                        add_generation_prompt=add,
                        continue_final_message=False,
                        tokenize=False,
                    )
                )
            )
        else:
            return []
        return [int(token) for token in self._tokenizer.encode(text, add_special_tokens=False)]

    def build(self, op: Generate) -> BuiltPrompt:
        if op.kind == "chat":
            tokens = self._render_chat(
                op.messages,
                op.tools,
                op.chat_template_kwargs,
                op.reasoning_effort,
                add_generation_prompt=op.add_generation_prompt,
                continue_final_message=op.continue_final_message,
            )
            opening = self._reply_opening(op)
            state = initial_state(self._tokenizer, opening)
            built = BuiltPrompt(
                tokens,
                state,
                True,
                None,
                thinking_of(self._tokenizer, opening, state),
                self._stable_prefix(op, tokens),
            )
        elif op.kind == "completion":
            built = self._build_completion(op)
        else:
            raise InvalidRequest(f"unknown kind {op.kind!r}")
        if not built.tokens:
            raise InvalidRequest("the prompt is empty")
        if len(built.tokens) >= self._max_model_len:
            raise ContextLengthExceeded(
                f"the prompt has {len(built.tokens)} tokens, the model's context length is "
                f"{self._max_model_len}"
            )
        return built

    def _stable_prefix(self, op: Generate, tokens: list[int]) -> int:
        """How many leading tokens of `tokens` the last message does not influence: the prompt
        rendered again with that message's content replaced agrees with it that far. Requests
        that differ only in their last message share this prefix, so its KV state is worth
        keeping. 0 when the template cannot tell."""
        if op.continue_final_message or not op.messages:
            return 0
        probe = [*op.messages[:-1], {**op.messages[-1], "content": _STABLE_PREFIX_PROBE}]
        try:
            other = self._render_chat(
                probe,
                op.tools,
                op.chat_template_kwargs,
                op.reasoning_effort,
                add_generation_prompt=op.add_generation_prompt,
                continue_final_message=False,
            )
        except (InvalidRequest, TemplateError):
            # The probe is not the request: a template that refuses it only loses the reuse.
            return 0
        return common_prefix_length(tokens, other)

    def _build_completion(self, op: Generate) -> BuiltPrompt:
        if isinstance(op.prompt, str):
            tokens = [int(t) for t in self._tokenizer.encode(op.prompt)]
            echo = op.prompt if op.echo else None
        elif isinstance(op.prompt, list):
            tokens = op.prompt
            vocab = len(self._tokenizer)
            if any(not 0 <= token < vocab for token in tokens):
                raise InvalidRequest("prompt contains token ids outside the vocabulary")
            echo = self._tokenizer.decode(tokens) if op.echo else None
        else:
            raise InvalidRequest("prompt must be a string or a list of token ids")
        return BuiltPrompt(tokens, STATE_NORMAL, False, echo)

    def tokenize(self, op: Tokenize) -> list[int]:
        if op.messages is not None:
            return self._render_chat(
                op.messages,
                op.tools,
                op.chat_template_kwargs,
                op.reasoning_effort,
                add_generation_prompt=op.add_generation_prompt,
                continue_final_message=False,
            )
        if op.text is None:
            raise InvalidRequest("tokenize needs 'text' or 'messages'")
        encoded = self._tokenizer.encode(op.text, add_special_tokens=op.add_special_tokens)
        return [int(t) for t in encoded]

    def detokenize(self, tokens: list[int]) -> str:
        vocab = len(self._tokenizer)
        if any(not 0 <= token < vocab for token in tokens):
            raise InvalidRequest("tokens contain ids outside the vocabulary")
        text: str = self._tokenizer.decode(tokens)
        return text

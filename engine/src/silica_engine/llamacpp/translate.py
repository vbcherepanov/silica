"""Wire frames to llama-server requests, and llama-server stream chunks to wire deltas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import msgspec

from silica_engine.errors import InvalidRequest
from silica_engine.modalities.errors import UnsupportedFeature
from silica_engine.protocol import (
    Delta,
    DeltaError,
    Generate,
    ResponseFormat,
    Sampling,
    TokenLogprob,
    ToolCall,
    TopLogprob,
    Usage,
)
from silica_engine.protocol import Timing as WireTiming
from silica_engine.reasoning import apply_reasoning_effort

CHANNEL_REASONING: Final = "reasoning"

GBNF: Final = "gbnf"
CHAT_ROUTE: Final = "/v1/chat/completions"
COMPLETION_ROUTE: Final = "/completion"
FINISH_STOP: Final = "stop"
FINISH_LENGTH: Final = "length"
FINISH_TOOLS: Final = "tool_calls"
FINISH_CANCELLED: Final = "cancelled"
FINISH_ERROR: Final = "error"
FINISH_REASONS: Final = {
    "stop": FINISH_STOP,
    "eos": FINISH_STOP,
    "word": FINISH_STOP,
    "length": FINISH_LENGTH,
    "limit": FINISH_LENGTH,
    "tool_calls": FINISH_TOOLS,
}


def sampling_fields(sampling: Sampling | None) -> dict[str, Any]:
    """llama-server names of the sampling fields that were set; the rest keep its defaults."""
    if sampling is None:
        return {}
    pairs = {
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "top_k": sampling.top_k,
        "min_p": sampling.min_p,
        "repeat_penalty": sampling.repetition_penalty,
        "presence_penalty": sampling.presence_penalty,
        "frequency_penalty": sampling.frequency_penalty,
        "seed": sampling.seed,
    }
    fields: dict[str, Any] = {key: value for key, value in pairs.items() if value is not None}
    if sampling.logit_bias:
        fields["logit_bias"] = [[int(token), bias] for token, bias in sampling.logit_bias.items()]
    return fields


def _common(op: Generate) -> dict[str, Any]:
    body: dict[str, Any] = {"stream": True, "cache_prompt": True, **sampling_fields(op.sampling)}
    if op.stop:
        body["stop"] = op.stop
    if op.grammar is not None:
        if op.grammar.syntax != GBNF:
            raise UnsupportedFeature("llama.cpp takes grammars in GBNF only")
        body["grammar"] = op.grammar.source
    return body


def _json_schema(fmt: ResponseFormat) -> Any:
    """The JSON schema a response_format asks for, None for plain text."""
    if fmt.type == "json_object":
        return {"type": "object"}
    if fmt.type == "json_schema" and fmt.json_schema is not None:
        return fmt.json_schema.schema
    if fmt.type == "text":
        return None
    raise InvalidRequest(f"response_format type {fmt.type!r} is not supported")


def chat_kwargs(
    op: Generate, template_kwargs: dict[str, Any], chat_template: str = ""
) -> dict[str, Any]:
    """The chat template arguments of a request: the server's, the request's, its effort."""
    return apply_reasoning_effort(
        chat_template, {**template_kwargs, **(op.chat_template_kwargs or {})}, op.reasoning_effort
    )


def chat_body(
    op: Generate,
    max_tokens: int,
    template_kwargs: dict[str, Any],
    chat_template: str = "",
    *,
    budget: int | None = None,
) -> dict[str, Any]:
    body = _common(op)
    body.update(
        {
            "messages": op.messages,
            "max_tokens": max_tokens,
            "stream_options": {"include_usage": True},
            "prefill_assistant": op.continue_final_message,
        }
    )
    if op.tools:
        body["tools"] = op.tools
        if op.tool_choice is not None:
            body["tool_choice"] = op.tool_choice
    if op.response_format is not None and _json_schema(op.response_format) is not None:
        body["response_format"] = msgspec.to_builtins(op.response_format)
    kwargs = chat_kwargs(op, template_kwargs, chat_template)
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    if budget is not None:
        # llama-server's own reasoning budget for the request: past it the server ends the
        # thinking block itself (0 ends it at once).
        body["thinking_budget_tokens"] = budget
    if op.logprobs or op.top_logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = op.top_logprobs
    return body


def completion_body(op: Generate, prompt: str | list[int], max_tokens: int) -> dict[str, Any]:
    body = _common(op)
    body.update({"prompt": prompt, "n_predict": max_tokens})
    if op.response_format is not None:
        schema = _json_schema(op.response_format)
        if schema is not None:
            body["json_schema"] = schema
    if op.logprobs or op.top_logprobs:
        body["n_probs"] = max(op.top_logprobs, 1)
    return body


def _logprob(entry: dict[str, Any]) -> TokenLogprob:
    top = [
        TopLogprob(
            t=str(item.get("token", "")),
            id=int(item.get("id", -1)),
            l=float(item.get("logprob", 0.0)),
        )
        for item in entry.get("top_logprobs", []) or []
    ]
    return TokenLogprob(
        t=str(entry.get("token", "")),
        id=int(entry.get("id", -1)),
        l=float(entry.get("logprob", 0.0)),
        top=top or None,
    )


@dataclass(slots=True)
class StreamState:
    """What one request has produced so far, and how to turn the next chunk into deltas."""

    request_id: str
    prompt_tokens: int
    echo_text: str = ""
    chat: bool = True
    emitted_tokens: int = 0
    completion_tokens: int = 0
    finish: str | None = None
    cached_tokens: int = 0
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    tools: dict[int, dict[str, str]] = field(default_factory=dict)
    saw_usage: bool = False
    # Pieces streamed on the reasoning channel (llama-server sends one per token), the budget it
    # was given (None: none) and whether the engine derived that budget.
    reasoning_tokens: int = 0
    thinking_budget: int | None = None
    thinking_budget_auto: bool = False

    def feed(self, chunk: dict[str, Any]) -> list[Delta]:
        return self._feed_chat(chunk) if self.chat else self._feed_completion(chunk)

    def _absorb_totals(self, chunk: dict[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.prompt_tokens = int(usage.get("prompt_tokens", self.prompt_tokens))
            self.completion_tokens = int(usage.get("completion_tokens", self.completion_tokens))
            self.saw_usage = True
        timings = chunk.get("timings")
        if isinstance(timings, dict):
            self.cached_tokens = int(timings.get("cache_n", self.cached_tokens))
            self.prompt_ms = float(timings.get("prompt_ms", self.prompt_ms))
            self.decode_ms = float(timings.get("predicted_ms", self.decode_ms))
            if not self.saw_usage:
                self.completion_tokens = int(timings.get("predicted_n", self.completion_tokens))

    def _feed_chat(self, chunk: dict[str, Any]) -> list[Delta]:
        self._absorb_totals(chunk)
        deltas: list[Delta] = []
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            logprobs = [
                _logprob(item) for item in (choice.get("logprobs") or {}).get("content") or []
            ]
            reasoning = delta.get("reasoning_content") or ""
            content = delta.get("content") or ""
            for call in delta.get("tool_calls") or []:
                function = call.get("function") or {}
                slot = self.tools.setdefault(int(call.get("index", 0)), {"name": "", "args": ""})
                slot["name"] += function.get("name") or ""
                slot["args"] += function.get("arguments") or ""
            if reasoning:
                deltas.append(self._piece(CHANNEL_REASONING, reasoning, logprobs))
                logprobs = []
            if content:
                deltas.append(self._piece("content", content, logprobs))
                logprobs = []
            if logprobs:
                deltas.append(self._piece("content", "", logprobs))
            reason = choice.get("finish_reason")
            if reason:
                self.finish = FINISH_REASONS.get(str(reason), FINISH_STOP)
        return deltas

    def _feed_completion(self, chunk: dict[str, Any]) -> list[Delta]:
        self._absorb_totals(chunk)
        if "tokens_predicted" in chunk:
            self.completion_tokens = int(chunk["tokens_predicted"])
            self.prompt_tokens = int(chunk.get("tokens_evaluated", self.prompt_tokens))
            self.cached_tokens = int(chunk.get("tokens_cached", self.cached_tokens))
        deltas: list[Delta] = []
        text = str(chunk.get("content") or "")
        logprobs = [_logprob(item) for item in chunk.get("completion_probabilities") or []]
        if text or logprobs:
            deltas.append(self._piece("content", text, logprobs))
        if chunk.get("stop"):
            self.finish = FINISH_REASONS.get(str(chunk.get("stop_type", "")), FINISH_STOP)
        return deltas

    def _piece(self, channel: str, text: str, logprobs: list[TokenLogprob]) -> Delta:
        self.emitted_tokens += 1
        self.reasoning_tokens += channel == CHANNEL_REASONING
        return Delta(id=self.request_id, c=channel, t=text, n=1, lp=logprobs or None)

    def usage(self) -> Usage:
        # A stream that ended before the server's totals arrived (cancel) still has its own count.
        return Usage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=max(self.completion_tokens, self.emitted_tokens),
            cached_tokens=self.cached_tokens,
            reasoning_tokens=self.reasoning_tokens,
            thinking_budget=self.thinking_budget,
            thinking_budget_auto=self.thinking_budget_auto,
            # llama-server ends the block itself and does not say so: reasoning that filled the
            # budget is taken as ended by it.
            thinking_cut=self.thinking_budget is not None
            and self.reasoning_tokens >= max(self.thinking_budget, 1),
        )

    def final(self, finish: str | None, queue_ms: float) -> Delta:
        """The closing delta; its `n` brings the running token count up to the server's."""
        reason = finish or self.finish or FINISH_STOP
        calls = [
            ToolCall(name=item["name"], arguments=item["args"])
            for _, item in sorted(self.tools.items())
        ]
        if calls and reason == FINISH_STOP:
            reason = FINISH_TOOLS
        return Delta(
            id=self.request_id,
            n=max(self.usage().completion_tokens - self.emitted_tokens, 0),
            fin=reason,
            usage=self.usage(),
            timing=WireTiming(
                queue_ms=max(queue_ms, 0.0), prefill_ms=self.prompt_ms, decode_ms=self.decode_ms
            ),
            tool_calls=calls or None,
        )

    def failure(self, code: str, message: str) -> Delta:
        return Delta(
            id=self.request_id,
            fin=FINISH_ERROR,
            usage=self.usage(),
            err=DeltaError(code=code, message=message),
        )

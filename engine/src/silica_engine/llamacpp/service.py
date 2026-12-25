"""Serves the chat ops of the wire protocol from a llama-server child.

Every `generate` runs on its own worker thread that streams one HTTP response; llama-server
batches them into its slots (continuous batching), so concurrency is real, not serialised here.
"""

from __future__ import annotations

import http.client
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import msgspec

from silica_engine import log
from silica_engine.errors import (
    ContextLengthExceeded,
    InvalidRequest,
    Overloaded,
    RequestRejected,
    ShuttingDown,
    TemplateError,
)
from silica_engine.llamacpp.client import LlamaClient, ServerError, Stream
from silica_engine.llamacpp.translate import (
    CHAT_ROUTE,
    COMPLETION_ROUTE,
    FINISH_CANCELLED,
    StreamState,
    chat_body,
    chat_kwargs,
    completion_body,
)
from silica_engine.modalities.errors import UnsupportedFeature
from silica_engine.protocol import (
    Accepted,
    Cancel,
    Delta,
    Detokenize,
    Generate,
    RequestError,
    Result,
    Step,
    Tokenize,
)
from silica_engine.reasoning import apply_reasoning_effort
from silica_engine.thinking_policy import (
    OFF,
    UNLIMITED,
    BudgetSetting,
    Resolved,
    template_can_reason,
)
from silica_engine.thinking_policy import resolve as resolve_budget

MAX_TOP_LOGPROBS: Final = 20
MS_PER_S: Final = 1000.0
CONTEXT_ERROR_KINDS: Final = ("exceed_context_size_error",)


@dataclass(slots=True)
class Counters:
    """Totals since start; read by the stats thread, written by the workers."""

    prompt_tokens: int = 0
    generation_tokens: int = 0
    running: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def begin(self) -> None:
        with self.lock:
            self.running += 1

    def end(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self.lock:
            self.running -= 1
            self.prompt_tokens += prompt_tokens
            self.generation_tokens += completion_tokens

    def snapshot(self) -> tuple[int, int, int]:
        with self.lock:
            return self.running, self.prompt_tokens, self.generation_tokens


class LlamaService:
    def __init__(
        self,
        *,
        client: LlamaClient,
        emit: Callable[[msgspec.Struct], None],
        max_model_len: int,
        max_waiting: int,
        slots: int,
        template_kwargs: dict[str, Any],
        chat_template: str = "",
        thinking_budget: BudgetSetting = OFF,
    ) -> None:
        self._thinking_budget = thinking_budget
        self._client = client
        self._emit = emit
        self._max_model_len = max_model_len
        self._max_waiting = max_waiting
        self._slots = slots
        self._template_kwargs = template_kwargs
        self._chat_template = chat_template
        self._streams: dict[str, Stream] = {}
        # Ids of generates between dispatch and the end of their worker; a cancel is only
        # recorded for these, so `_cancelled` is bounded by the live requests.
        self._inflight: set[str] = set()
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()
        self._stopping = False
        self.counters = Counters()
        self._log = log.get("llama_service")

    @property
    def stopping(self) -> bool:
        return self._stopping

    def running(self) -> int:
        return self.counters.snapshot()[0]

    def dispatch(self, op: msgspec.Struct) -> None:
        """Handle one op; request-level failures become `error` frames."""
        request_id = getattr(op, "id", "")
        try:
            if isinstance(op, Generate):
                self._generate(op)
            elif isinstance(op, Cancel):
                self.cancel(op.id)
            elif isinstance(op, Tokenize):
                tokens = self._tokenize(op)
                self._emit(
                    Result(
                        id=op.id,
                        tokens=tokens,
                        count=len(tokens),
                        max_model_len=self._max_model_len,
                    )
                )
            elif isinstance(op, Detokenize):
                text = self._client.post("/detokenize", {"tokens": op.tokens}).get("content", "")
                self._emit(Result(id=op.id, text=str(text)))
            else:
                raise UnsupportedFeature(f"{type(op).__name__} is not served by this model")
        except RequestRejected as rejected:
            self._reject(request_id, rejected)
        except ServerError as exc:
            self._reject(request_id, _rejection(exc))
        except OSError as exc:
            self._reject(request_id, RequestRejected(f"llama-server is unreachable: {exc}"))

    def stop(self) -> None:
        self._stopping = True
        with self._lock:
            streams = list(self._streams)
            self._cancelled.update(self._inflight)
        for request_id in streams:
            self._close(request_id)

    def cancel(self, request_id: str) -> None:
        """Mark a live request cancelled; the worker honours it at its next checkpoint.

        The stream may not exist yet (template, tokenize, waiting for a slot), so the mark is
        kept for the worker and any open stream is aborted right away.
        """
        with self._lock:
            if request_id not in self._inflight:
                return
            self._cancelled.add(request_id)
        self._close(request_id)

    def _close(self, request_id: str) -> None:
        with self._lock:
            stream = self._streams.get(request_id)
        if stream is not None:
            stream.abort()

    def _reject(self, request_id: str, rejected: RequestRejected) -> None:
        self._emit(
            RequestError(
                id=request_id,
                code=rejected.code,
                status=int(rejected.status),
                message=rejected.message,
            )
        )

    # -- prompts ---------------------------------------------------------------------------

    def _render(self, op: Generate | Tokenize) -> str:
        """The text the chat template makes of the messages (tools and template arguments)."""
        body: dict[str, Any] = {"messages": op.messages}
        if op.tools:
            body["tools"] = op.tools
        kwargs = apply_reasoning_effort(
            self._chat_template,
            {**self._template_kwargs, **(op.chat_template_kwargs or {})},
            op.reasoning_effort,
        )
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        try:
            rendered = self._client.post("/apply-template", body)
        except ServerError as exc:
            raise TemplateError(exc.message) from exc
        return str(rendered.get("prompt", ""))

    def _count(self, text: str, *, special: bool) -> list[int]:
        reply = self._client.post(
            "/tokenize", {"content": text, "add_special": special, "parse_special": True}
        )
        return [int(token) for token in reply.get("tokens", [])]

    def _tokenize(self, op: Tokenize) -> list[int]:
        if op.messages is not None:
            return self._count(self._render(op), special=False)
        if op.text is None:
            raise InvalidRequest("tokenize needs text or messages")
        return self._count(op.text, special=op.add_special_tokens)

    # -- generation ------------------------------------------------------------------------

    def _generate(self, op: Generate) -> None:
        if self._stopping:
            raise ShuttingDown("the engine is shutting down")
        if not 0 <= op.top_logprobs <= MAX_TOP_LOGPROBS:
            raise InvalidRequest(f"top_logprobs must be within 0..{MAX_TOP_LOGPROBS}")
        if op.max_tokens is not None and op.max_tokens <= 0:
            raise InvalidRequest("max_tokens must be > 0")
        if op.kind == "chat" and not op.add_generation_prompt:
            raise UnsupportedFeature("add_generation_prompt=false needs the MLX engine")
        if self.counters.snapshot()[0] >= self._slots + self._max_waiting:
            raise Overloaded(f"{self._max_waiting} sequences are already waiting")
        arrived = time.monotonic()
        # The count of running requests includes this one from here on, until its worker ends.
        self.counters.begin()
        with self._lock:
            self._inflight.add(op.id)
        threading.Thread(
            target=self._work, args=(op, arrived), name=f"llama-{op.id[:8]}", daemon=True
        ).start()

    def _work(self, op: Generate, arrived: float) -> None:
        prompt_tokens = 0
        completion_tokens = 0
        try:
            prompt_tokens, completion_tokens = self._run(op, arrived)
        except RequestRejected as rejected:
            self._reject(op.id, rejected)
        except ServerError as exc:
            self._reject(op.id, _rejection(exc))
        except Exception as exc:  # noqa: BLE001 - one request must not end the connection
            self._log.exception("generate_failed", id=op.id)
            self._reject(op.id, RequestRejected(f"{type(exc).__name__}: {exc}"))
        finally:
            with self._lock:
                self._streams.pop(op.id, None)
                self._cancelled.discard(op.id)
                self._inflight.discard(op.id)
            self.counters.end(prompt_tokens, completion_tokens)

    def _budget(self, op: Generate, max_tokens: int) -> Resolved:
        """The reasoning budget of a chat request. An automatic one applies only where the chat
        template can open a reasoning block with the request's template arguments."""
        resolved = resolve_budget(op.thinking_budget, self._thinking_budget, max_tokens)
        if not resolved.automatic:
            return resolved
        kwargs = chat_kwargs(op, self._template_kwargs, self._chat_template)
        return resolved if template_can_reason(self._chat_template, kwargs) else UNLIMITED

    def _prepare(self, op: Generate) -> tuple[str, dict[str, Any], int, str, Resolved]:
        """Route, request body, prompt length, the text to echo and the reasoning budget, after
        the context check."""
        chat = op.kind == "chat"
        echo_text = ""
        if chat:
            if not op.messages:
                raise InvalidRequest("kind chat needs messages")
            tokens = self._count(self._render(op), special=False)
            prompt_len = len(tokens)
            prompt: str | list[int] = ""
        else:
            if op.prompt is None or op.prompt in ("", []):
                raise InvalidRequest("kind completion needs a prompt")
            prompt = op.prompt
            if isinstance(prompt, str):
                prompt_len = len(self._count(prompt, special=True))
                echo_text = prompt if op.echo else ""
            else:
                prompt_len = len(prompt)
                if op.echo:
                    echo_text = str(self._client.post("/detokenize", {"tokens": prompt})["content"])
        left = self._max_model_len - prompt_len
        if left < 1 or (op.max_tokens is not None and op.max_tokens > left):
            raise ContextLengthExceeded(
                f"prompt ({prompt_len} tokens) plus max_tokens ({op.max_tokens or 1}) exceeds "
                f"the model's context length of {self._max_model_len}"
            )
        max_tokens = op.max_tokens if op.max_tokens is not None else left
        if chat:
            budget = self._budget(op, max_tokens)
            body = chat_body(
                op, max_tokens, self._template_kwargs, self._chat_template, budget=budget.limit
            )
            return CHAT_ROUTE, body, prompt_len, "", budget
        body = completion_body(op, prompt, max_tokens)
        return COMPLETION_ROUTE, body, prompt_len, echo_text, UNLIMITED

    def _is_cancelled(self, request_id: str) -> bool:
        with self._lock:
            return self._stopping or request_id in self._cancelled

    def _register(self, request_id: str, stream: Stream) -> None:
        """Track the stream as soon as its connection exists, so a cancel can abort the wait."""
        with self._lock:
            self._streams[request_id] = stream
            cancelled = self._stopping or request_id in self._cancelled
        if cancelled:
            stream.abort()

    def _finish_unstarted(
        self, request_id: str, prompt_len: int, state: StreamState, arrived: float
    ) -> tuple[int, int]:
        """End a request cancelled before llama-server produced anything."""
        self._emit(Accepted(id=request_id, prompt_tokens=prompt_len))
        queue_ms = (time.monotonic() - arrived) * MS_PER_S
        self._emit(Step(d=[state.final(FINISH_CANCELLED, queue_ms)]))
        return state.prompt_tokens, state.completion_tokens

    def _run(self, op: Generate, arrived: float) -> tuple[int, int]:
        route, body, prompt_len, echo_text, budget = self._prepare(op)
        state = StreamState(
            op.id,
            prompt_len,
            chat=op.kind == "chat",
            thinking_budget=budget.limit,
            thinking_budget_auto=budget.automatic,
        )
        if self._is_cancelled(op.id):
            return self._finish_unstarted(op.id, prompt_len, state, arrived)
        try:
            stream = self._client.stream(route, body, lambda opened: self._register(op.id, opened))
        except (OSError, http.client.HTTPException):
            # A cancel while waiting for a slot aborts the connection under the request.
            if self._is_cancelled(op.id):
                return self._finish_unstarted(op.id, prompt_len, state, arrived)
            raise
        self._emit(Accepted(id=op.id, prompt_tokens=prompt_len))
        if echo_text:
            self._emit(Step(d=[Delta(id=op.id, t=echo_text)]))
        first_at: float | None = None
        failure: BaseException | None = None
        try:
            for chunk in stream.events():
                if first_at is None:
                    first_at = time.monotonic()
                deltas = state.feed(chunk)
                if deltas:
                    self._emit(Step(d=deltas))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            failure = exc
        finally:
            stream.close()
        with self._lock:
            was_cancelled = op.id in self._cancelled
        queue_ms = ((first_at or time.monotonic()) - arrived) * MS_PER_S - state.prompt_ms
        if was_cancelled:
            self._emit(Step(d=[state.final(FINISH_CANCELLED, queue_ms)]))
        elif failure is not None or state.finish is None:
            reason = f"llama-server stream ended early: {failure or 'no finish reason'}"
            self._emit(Step(d=[state.failure("internal", reason)]))
        else:
            self._emit(Step(d=[state.final(None, queue_ms)]))
        usage = state.usage()
        self._log.info(
            "gguf_request_stats",
            id=op.id,
            fin=FINISH_CANCELLED if was_cancelled else state.finish,
            prompt_tokens=usage.prompt_tokens,
            cached_tokens=usage.cached_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            thinking_budget=usage.thinking_budget,
            thinking_budget_auto=usage.thinking_budget_auto,
            thinking_cut=usage.thinking_cut,
        )
        return state.prompt_tokens, state.completion_tokens


def _rejection(exc: ServerError) -> RequestRejected:
    if exc.kind in CONTEXT_ERROR_KINDS:
        return ContextLengthExceeded(exc.message)
    if exc.status == 400:
        return InvalidRequest(exc.message)
    if exc.status == 503:
        return Overloaded(exc.message)
    return RequestRejected(exc.message)

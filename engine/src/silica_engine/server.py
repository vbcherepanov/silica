"""Socket side of the engine: one connection, a reader thread and a writer thread."""

from __future__ import annotations

import contextlib
import os
import queue
import socket
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final

import msgspec

from silica_engine import log
from silica_engine.errors import (
    ContextLengthExceeded,
    InsufficientMemory,
    InvalidRequest,
    Overloaded,
    RequestRejected,
    ShuttingDown,
)
from silica_engine.modalities.errors import UnsupportedFeature, UnsupportedModality
from silica_engine.modalities.frames import MODALITY_OP_TYPES
from silica_engine.prompt import PromptBuilder
from silica_engine.protocol import (
    Accepted,
    Cancel,
    ConnectionClosed,
    Detokenize,
    Fatal,
    Generate,
    ProtocolError,
    RequestError,
    Result,
    Shutdown,
    Tokenize,
    decode_op,
    encode_frame,
    peek_id,
    read_frame,
)
from silica_engine.sampling import SamplerFactory
from silica_engine.scheduler import Scheduler, Submission
from silica_engine.thinking_policy import OFF, BudgetSetting
from silica_engine.thinking_policy import resolve as resolve_budget

if TYPE_CHECKING:
    from silica_engine.guided.factory import Compiled
    from silica_engine.guided.lazy import Guides

MAX_TOP_LOGPROBS: Final = 20
PARENT_POLL_S: Final = 1.0
ACCEPT_POLL_S: Final = 0.5
OUTBOX_MAX_QUEUED_BYTES: Final = 256 * 1024 * 1024


class Outbox:
    """Serialises frames on the caller's thread and writes them from a dedicated one.

    The engine thread must never wait for the socket. If the reader on the other side stalls
    and more than `max_queued_bytes` pile up, the connection is treated as broken: the queue
    would otherwise grow without bound outside MLX's accounting.
    """

    def __init__(
        self, conn: socket.socket, max_queued_bytes: int = OUTBOX_MAX_QUEUED_BYTES
    ) -> None:
        self._conn = conn
        self._frames: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._max_queued_bytes = max_queued_bytes
        self._queued_bytes = 0
        self._lock = threading.Lock()
        self._broken = False
        self._thread = threading.Thread(target=self._run, name="silica-writer", daemon=True)
        self._log = log.get("outbox")

    def start(self) -> None:
        self._thread.start()

    def send(self, message: msgspec.Struct) -> None:
        if self._broken:
            return
        frame = encode_frame(message)
        with self._lock:
            self._queued_bytes += len(frame)
            overflow = self._queued_bytes > self._max_queued_bytes
        if overflow:
            self._log.error("outbox_overflow", queued_bytes=self._queued_bytes)
            self._break()
            return
        self._frames.put(frame)

    @property
    def queued_bytes(self) -> int:
        return self._queued_bytes

    def _break(self) -> None:
        self._broken = True
        # Wakes the reader, which owns the decision to stop the engine.
        with contextlib.suppress(OSError):
            self._conn.shutdown(socket.SHUT_RDWR)

    def close(self, timeout: float) -> None:
        """Write everything queued so far, then stop."""
        self._frames.put(None)
        self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while True:
            frame = self._frames.get()
            if frame is None:
                return
            with self._lock:
                self._queued_bytes -= len(frame)
            if self._broken:
                continue
            try:
                self._conn.sendall(frame)
            except OSError as exc:
                self._log.warning("socket_write_failed", error=str(exc))
                self._break()


class RequestReader(threading.Thread):
    """Decodes ops, validates requests and hands them to the scheduler in arrival order."""

    def __init__(
        self,
        *,
        conn: socket.socket,
        outbox: Outbox,
        scheduler: Scheduler,
        prompts: PromptBuilder,
        samplers: SamplerFactory,
        max_waiting: int,
        max_tokens_alone: int,
        guides: Guides | None = None,
        thinking_budget: BudgetSetting = OFF,
    ) -> None:
        super().__init__(name="silica-reader", daemon=True)
        self._thinking_budget = thinking_budget
        self._conn = conn
        self._outbox = outbox
        self._scheduler = scheduler
        self._prompts = prompts
        self._samplers = samplers
        self._guides = guides
        self._max_waiting = max_waiting
        self._max_tokens_alone = max_tokens_alone
        self._log = log.get("reader")

    def run(self) -> None:
        try:
            while True:
                payload = read_frame(self._conn)
                if not self._dispatch(payload):
                    return
        except ConnectionClosed:
            self._log.info("gateway_disconnected")
        except (ProtocolError, OSError) as exc:
            self._log.error("connection_failed", error=str(exc))
        finally:
            self._scheduler.stop()

    def _dispatch(self, payload: bytes) -> bool:
        try:
            op = decode_op(payload)
        except ProtocolError as exc:
            request_id = peek_id(payload)
            if request_id is None:
                raise
            self._reject(request_id, InvalidRequest(str(exc)))
            return True
        if isinstance(op, Shutdown):
            return False
        if isinstance(op, Cancel):
            self._scheduler.cancel(op.id)
            return True
        if isinstance(op, MODALITY_OP_TYPES):
            self._reject(
                op.id, UnsupportedModality(f"a chat model does not serve {op.__class__.__name__}")
            )
            return True
        try:
            if isinstance(op, Generate):
                self._generate(op)
            elif isinstance(op, Tokenize):
                tokens = self._prompts.tokenize(op)
                self._outbox.send(
                    Result(
                        id=op.id,
                        tokens=tokens,
                        count=len(tokens),
                        max_model_len=self._prompts.max_model_len,
                    )
                )
            elif isinstance(op, Detokenize):
                self._outbox.send(Result(id=op.id, text=self._prompts.detokenize(op.tokens)))
        except RequestRejected as rejected:
            self._reject(op.id, rejected)
        except Exception as exc:  # noqa: BLE001 - one bad request must not end the connection
            self._log.exception("request_failed", id=op.id)
            self._reject(op.id, RequestRejected(f"{type(exc).__name__}: {exc}"))
        return True

    def _reject(self, request_id: str, rejected: RequestRejected) -> None:
        self._outbox.send(
            RequestError(
                id=request_id,
                code=rejected.code,
                status=int(rejected.status),
                message=rejected.message,
            )
        )

    def _generate(self, op: Generate) -> None:
        if self._scheduler.stopping:
            raise ShuttingDown("the engine is shutting down")
        if not 0 <= op.top_logprobs <= MAX_TOP_LOGPROBS:
            raise InvalidRequest(f"top_logprobs must be within 0..{MAX_TOP_LOGPROBS}")
        self._samplers.validate(op.sampling)
        guide = self._plan_guide(op)
        built = self._prompts.build(op)
        prompt_len = len(built.tokens)
        context_left = self._prompts.max_model_len - prompt_len
        if op.max_tokens is None:
            max_tokens = context_left
        elif op.max_tokens <= 0:
            raise InvalidRequest("max_tokens must be > 0")
        elif op.max_tokens > context_left:
            raise ContextLengthExceeded(
                f"prompt ({prompt_len} tokens) plus max_tokens ({op.max_tokens}) exceeds the "
                f"model's context length of {self._prompts.max_model_len}"
            )
        else:
            max_tokens = op.max_tokens
        memory_left = self._max_tokens_alone - prompt_len
        if memory_left < 1:
            raise InsufficientMemory(
                f"a prompt of {prompt_len} tokens does not fit the KV memory budget "
                f"({self._max_tokens_alone} tokens)"
            )
        if op.max_tokens is not None and op.max_tokens > memory_left:
            # An explicit limit is a promise to the caller; only the implicit default is clamped.
            raise InsufficientMemory(
                f"prompt ({prompt_len} tokens) plus max_tokens ({op.max_tokens}) does not fit "
                f"the KV memory budget of {self._max_tokens_alone} tokens"
            )
        if self._scheduler.backlog >= self._max_waiting:
            raise Overloaded(f"{self._max_waiting} sequences are already waiting")
        allowed = min(max_tokens, memory_left)
        budget = resolve_budget(op.thinking_budget, self._thinking_budget, allowed)
        self._outbox.send(Accepted(id=op.id, prompt_tokens=prompt_len))
        self._scheduler.submit(
            Submission(
                id=op.id,
                tokens=built.tokens,
                max_tokens=allowed,
                initial_state=built.initial_state,
                parse_markers=built.parse_markers,
                echo_text=built.echo_text,
                sampling=op.sampling,
                stop=op.stop or [],
                tools=op.tools,
                logprobs=op.logprobs or op.top_logprobs > 0,
                top_logprobs=op.top_logprobs,
                priority=op.priority,
                arrived=time.monotonic(),
                guide=guide,
                thinking=built.thinking,
                stable_prefix=built.stable_prefix,
                thinking_budget=budget.limit,
                budget_automatic=budget.automatic,
            )
        )

    def _plan_guide(self, op: Generate) -> Compiled | None:
        """Compile the request's structured-output fields; this is where a bad schema is refused."""
        constrained = (
            op.grammar is not None
            or (op.response_format is not None and op.response_format.type != "text")
            or (bool(op.tools) and (op.tool_choice not in (None, "auto", "none")))
        )
        if self._guides is None:
            if constrained:
                raise UnsupportedFeature(
                    "structured output is not available for this model "
                    "(response_format, grammar, forced tool_choice)"
                )
            return None
        return self._guides.plan(
            response_format=op.response_format,
            grammar=op.grammar,
            tools=op.tools,
            tool_choice=op.tool_choice,
        )


class ParentWatch(threading.Thread):
    """Stops the engine when the gateway process is gone, so no model outlives its owner."""

    def __init__(self, parent_pid: int, scheduler: Scheduler) -> None:
        super().__init__(name="silica-parent-watch", daemon=True)
        self._parent_pid = parent_pid
        self._scheduler = scheduler

    def run(self) -> None:
        while True:
            try:
                os.kill(self._parent_pid, 0)
            except ProcessLookupError:
                log.get("parent_watch").warning("parent_gone", pid=self._parent_pid)
                self._scheduler.stop()
                return
            except PermissionError:
                # The process exists but belongs to another user: still alive.
                pass
            time.sleep(PARENT_POLL_S)


def listen(path: Path) -> socket.socket:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o600)
    server.listen(1)
    return server


class Endpoint:
    """Where the gateway connects: a socket the engine binds once the model is loaded, or the
    connection a standby engine already holds. `accept` hands over the one connection, `refuse`
    tells a gateway that is already connected why there will be no `ready`."""

    def __init__(self, path: Path, adopted: socket.socket | None = None) -> None:
        self._path = path
        self._adopted = adopted
        self._server: socket.socket | None = None
        self.handed_over = False

    def accept(self, parent_pid: int | None) -> socket.socket | None:
        self.handed_over = True
        if self._adopted is not None:
            return self._adopted
        self._server = listen(self._path)
        return accept(self._server, parent_pid)

    def refuse(self, message: str) -> None:
        if self._adopted is not None:
            with contextlib.suppress(OSError):
                self._adopted.sendall(encode_frame(Fatal(message=message)))

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._path.unlink(missing_ok=True)


def accept(server: socket.socket, parent_pid: int | None) -> socket.socket | None:
    """Wait for the gateway. Returns None when the parent dies before connecting."""
    server.settimeout(ACCEPT_POLL_S)
    while True:
        try:
            conn, _ = server.accept()
        except TimeoutError:
            if parent_pid is not None:
                try:
                    os.kill(parent_pid, 0)
                except ProcessLookupError:
                    return None
                except PermissionError:
                    pass
            continue
        conn.settimeout(None)
        return conn

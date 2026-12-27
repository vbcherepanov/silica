"""Shared shapes of the modality handlers: jobs, counters, the handler protocol."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import msgspec

from silica_engine.modalities.kinds import Kind

Emit = Callable[[msgspec.Struct], None]


class JobCancelled(Exception):
    """Raised at a checkpoint when the gateway cancelled the request."""


@dataclass(frozen=True, slots=True)
class Prepared[T]:
    """A request that passed validation on the reader thread and waits for the GPU."""

    id: str
    data: T
    priority: int = 0


@dataclass(slots=True)
class Counters:
    requests: int = 0
    errors: int = 0
    cancelled: int = 0
    items: int = 0
    input_tokens: int = 0
    compute_ms: float = 0.0
    images: int = 0
    audio_in_s: float = 0.0
    audio_out_s: float = 0.0
    chars: int = 0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    steps: int = 0
    draft_tokens: int = 0
    draft_accepted: int = 0
    draft_passes: int = 0

    def fields(self, kind: Kind, *, busy: bool, queued: int) -> dict[str, Any]:
        return {
            "kind": kind.value,
            "busy": busy,
            "queued": queued,
            "requests_total": self.requests,
            "errors_total": self.errors,
            "cancelled_total": self.cancelled,
            "items_total": self.items,
            "input_tokens_total": self.input_tokens,
            "compute_ms_total": round(self.compute_ms, 3),
            "images_total": self.images,
            "audio_in_seconds_total": round(self.audio_in_s, 3),
            "audio_out_seconds_total": round(self.audio_out_s, 3),
            "chars_total": self.chars,
        }


@dataclass(slots=True)
class JobContext:
    """What a handler sees while it runs one request."""

    id: str
    emit: Emit
    counters: Counters
    queue_ms: float
    # KV the handler set aside for this request, for the line that compares it with the peak.
    kv_reserved_bytes: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)
    outputs: list[Path] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)

    def checkpoint(self) -> None:
        if self.cancel.is_set():
            raise JobCancelled

    def track_output(self, path: Path) -> None:
        """Files registered here are deleted when the job is cancelled or fails."""
        self.outputs.append(path)

    def release_output(self, path: Path) -> None:
        """The gateway owns the file from now on; releasing twice is harmless."""
        if path in self.outputs:
            self.outputs.remove(path)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0


@dataclass(frozen=True, slots=True)
class Description:
    """What the handler tells the gateway about its model in the `ready` frame."""

    model_bytes: int
    capabilities: dict[str, Any]
    max_model_len: int = 0
    vocab_size: int = 0
    has_chat_template: bool = False
    has_thinking: bool = False
    has_tool_calling: bool = False
    # Requests the handler works on at once, and the memory one token of one of them costs.
    max_concurrency: int = 1
    kv_bytes_per_token: int = 0
    # Layers of the model's prompt cache that hold keys and values; 0 without such a cache.
    kv_layers: int = 0


class Handler(Protocol):
    kind: ClassVar[Kind]
    ops: ClassVar[tuple[type, ...]]

    def describe(self) -> Description: ...

    def prepare(self, op: Any) -> Prepared[Any]:
        """Validate on the reader thread; raise RequestRejected. Must not touch MLX."""
        ...

    def execute(self, job: Prepared[Any], ctx: JobContext) -> None:
        """Run on the engine thread, the only one that evaluates MLX graphs."""
        ...

    def cancelled(self, job: Prepared[Any]) -> msgspec.Struct:
        """The terminal frame for a request cancelled before it started."""
        ...


@dataclass(frozen=True, slots=True)
class RowDone:
    """A request a continuous handler finished with (its terminal frame is already sent)."""

    id: str
    cancelled: bool = False


@runtime_checkable
class ContinuousHandler(Handler, Protocol):
    """A handler that works on several requests at once.

    The engine thread admits requests while `has_room()`, calls `step()` for as long as any are
    active, and sends each request's frames through the context it was started with. The handler
    owns the cancellation check: it looks at `ctx.cancel` of every row on each step.
    """

    @property
    def continuous(self) -> bool: ...

    def bind_memory(self, kv_budget_bytes: int, working_bytes: int = 0) -> None:
        """The memory the gateway reserved for the rows of the batch, and what the plan leaves
        besides the weights and that budget (0: not told)."""
        ...

    def is_row(self, job: Prepared[Any]) -> bool:
        """Whether the job decodes in the batch; the others run through `execute` at once."""
        ...

    def has_room(self) -> bool: ...

    def active(self) -> int: ...

    def start(self, job: Prepared[Any], ctx: JobContext) -> bool:
        """Begin a request; False means it does not fit next to the active ones, retry later."""
        ...

    def step(self) -> list[RowDone]: ...

    def abort(self) -> list[str]:
        """Drop every active request after a failure and return their ids."""
        ...


@runtime_checkable
class SessionHandler(Handler, Protocol):
    """A handler whose requests are long-lived sessions fed by follow-up ops (live transcription).

    The engine thread admits a session like a row (`start`), and steps the sessions in `step`,
    one slice of one session per call, in round robin; ordinary requests of the same handler
    (`is_row` false) still run through `execute` between those steps. `follow_up` is called on
    the reader thread for the ops of `follow_ups`, which belong to a session that was opened
    earlier. It must not block, and it calls the function given to `bind_wake` whenever the engine
    thread has something to do that no queue entry announces. `runnable` counts the sessions
    `step` would work on now: when it is 0 the engine thread sleeps until woken.
    """

    follow_ups: ClassVar[tuple[type, ...]]

    def bind_wake(self, wake: Callable[[], None]) -> None: ...

    def follow_up(self, op: Any) -> None:
        """Validate and queue a follow-up op; raise RequestRejected for an unknown session."""
        ...

    def is_row(self, job: Prepared[Any]) -> bool: ...

    def has_room(self) -> bool: ...

    def active(self) -> int: ...

    def runnable(self) -> int: ...

    def start(self, job: Prepared[Any], ctx: JobContext) -> bool: ...

    def step(self) -> list[RowDone]: ...

    def abort(self) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class MemoryInUse:
    """KV a handler holds right now: for the rows it decodes, and for finished prompts."""

    rows_bytes: int = 0
    prefix_bytes: int = 0
    # Working memory one prompt token costs, as the handler plans with it now; 0: not known.
    activation_bytes_per_token: int = 0


@runtime_checkable
class ReportsMemory(Protocol):
    """A handler that can tell its KV apart from its working memory, so the engine reports the
    working memory alone."""

    def memory_in_use(self) -> MemoryInUse: ...


@runtime_checkable
class BoundsPass(Protocol):
    """A handler whose forward pass is as large as a token budget: it measures what the largest
    pass costs and, given the memory the plan grants a pass, holds its passes to it."""

    def measure_pass(self, headroom_bytes: int = 0) -> int:
        """Bytes the largest pass raises memory by, measured on a smaller one; 0 when unknown.
        `headroom_bytes` is the memory left under the ceiling the engine runs under (0: none);
        the measurement must not raise memory by more than that."""
        ...

    def bind_pass_memory(self, budget_bytes: int) -> None: ...


@dataclass(frozen=True, slots=True)
class MergePolicy:
    """How much work from different clients one merged run may hold, and how long to wait for it."""

    max_items: int
    max_tokens: int
    wait_s: float


@runtime_checkable
class MergingHandler(Handler, Protocol):
    """A handler that answers several waiting requests with one forward pass.

    The engine thread takes the first job, adds queued jobs while they fit `merge_policy`, and
    calls `execute_many` once. Each job gets its own frame; a job that failed or was cancelled is
    returned in the mapping instead, so one bad request never takes the others down.
    """

    @property
    def merge_policy(self) -> MergePolicy: ...

    def size(self, job: Prepared[Any]) -> tuple[int, int]:
        """(items, tokens) the job adds to a merged run."""
        ...

    def execute_many(
        self, entries: Sequence[tuple[Prepared[Any], JobContext]]
    ) -> dict[str, Exception]:
        """Run the jobs together; the result maps job id to the exception that ended that job."""
        ...

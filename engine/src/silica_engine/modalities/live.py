"""Live (incremental-input) transcription: session state, ordering rules and the scheduler.

A session lives on two threads. The reader thread validates the ops of one session (`append`,
`commit`, `close`: sequence numbers, turn numbers, the bound on audio not yet processed) and
queues them in the session's inbox. The engine thread owns everything that touches the model: it
moves audio from the inboxes into the model sessions, steps them one slice at a time in round
robin, and sends the events. A session that fails validation is ended by the engine thread, so
its error frame comes after every event that preceded it.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from silica_engine import log
from silica_engine.errors import Overloaded, RequestRejected
from silica_engine.modalities.base import JobCancelled, JobContext, Prepared, RowDone
from silica_engine.modalities.errors import (
    InvalidRequest,
    LiveBacklogExceeded,
    LiveProtocolError,
    UnknownSession,
)
from silica_engine.modalities.frames import (
    AudioUsage,
    Cancelled,
    ComputeTiming,
    TranscribeAppend,
    TranscribeClose,
    TranscribeCommit,
    TranscribeOpen,
    TranscriptDelta,
    TranscriptEnd,
    TranscriptReady,
    TranscriptTurn,
)
from silica_engine.modalities.live_features import (
    PCM16_BYTES,
    LiveBackendInfo,
    LiveFeatures,
)
from silica_engine.protocol import RequestError

PCM16_FULL_SCALE: Final = 32768.0
# The most engine-thread time one session gets before the next session (or a queued batch
# request) has its turn. A step of a streaming model takes a few milliseconds and a pass of a
# re-transcribing session tens, so a slice ends after one or two of them; 50 ms keeps the
# latency a session adds to the others below the shortest streaming delay (80 ms).
SLICE_S: Final = 0.05
Wake = Callable[[], None]
Clock = Callable[[], float]


@dataclass(frozen=True, slots=True)
class LiveOptions:
    """What a model session is opened with."""

    language: str | None
    delay_ms: int


class LiveModelSession(Protocol):
    """One model-side session; it transcribes one turn at a time. Engine thread only."""

    @property
    def language(self) -> str | None:
        """Language of the current turn: declared, detected, or None."""
        ...

    def room_samples(self) -> int:
        """How many samples `feed` accepts now."""
        ...

    def feed(self, samples: NDArray[np.float32]) -> None: ...

    def finish(self) -> None:
        """No more audio in this turn."""
        ...

    def has_work(self) -> bool:
        """Whether `step` would make progress."""
        ...

    def step(self) -> list[str]:
        """One bounded unit of work; the text it adds to the turn, as append-only pieces."""
        ...

    @property
    def turn_done(self) -> bool: ...

    @property
    def turn_text(self) -> str:
        """The authoritative text of the finished turn."""
        ...

    def start_turn(self) -> None:
        """Forget the finished turn and get ready for the next one."""
        ...

    def release(self) -> None: ...


class LiveBackend(Protocol):
    info: LiveBackendInfo

    def warm_up_live(self) -> None: ...

    def open_live(
        self, options: LiveOptions, checkpoint: Callable[[], None], sessions: Callable[[], int]
    ) -> LiveModelSession:
        """`sessions` tells how many sessions are open, for a backend that shares the engine."""
        ...


@dataclass(slots=True)
class _Audio:
    pcm: bytes
    offset: int = 0

    @property
    def samples(self) -> int:
        return (len(self.pcm) - self.offset) // PCM16_BYTES


@dataclass(frozen=True, slots=True)
class _Commit:
    turn: int


@dataclass(frozen=True, slots=True)
class _Close:
    pass


_Item = _Audio | _Commit | _Close


class LiveSession:
    """State of one session. `accept` runs on the reader thread, the rest on the engine thread."""

    def __init__(
        self,
        session_id: str,
        options: LiveOptions,
        *,
        sample_rate: int,
        max_pending_samples: int,
        wake: Wake,
        clock: Clock,
    ) -> None:
        self.id = session_id
        self.options = options
        self._rate = sample_rate
        self._max_pending = max_pending_samples
        self._wake = wake
        self._clock = clock
        self._lock = threading.Lock()
        self._inbox: deque[_Item] = deque()
        self._pending = 0
        self._next_seq = 0
        self._next_turn = 0
        self._closed = False
        self._failure: RequestRejected | None = None
        # Engine thread only.
        self.ctx: JobContext | None = None
        self.model: LiveModelSession | None = None
        self._finishing: int | None = None
        self._closing = False
        self._turn_samples = 0
        self._turn_emitted = ""
        self._deltas: list[str] = []
        self._turns = 0
        self._audio_s = 0.0
        self.compute_s = 0.0

    # --- reader thread -------------------------------------------------------------------------

    @property
    def failure(self) -> RequestRejected | None:
        return self._failure

    def fail(self, exc: RequestRejected) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = exc
        self._wake()

    def accept(self, op: TranscribeAppend | TranscribeCommit | TranscribeClose) -> None:
        """Validate one follow-up op and queue it. A violation fails the session."""
        try:
            self._accept(op)
        except RequestRejected as exc:
            self.fail(exc)
            return
        self._wake()

    def _accept(self, op: TranscribeAppend | TranscribeCommit | TranscribeClose) -> None:
        match op:
            case TranscribeAppend():
                pcm = _decode_pcm(op.audio)
                with self._lock:
                    if self._ignores():
                        return
                    self._expect_open("transcribe_append")
                    if op.seq != self._next_seq:
                        raise LiveProtocolError(
                            f"transcribe_append seq {op.seq} out of order: "
                            f"expected {self._next_seq}"
                        )
                    samples = len(pcm) // PCM16_BYTES
                    if self._pending + samples > self._max_pending:
                        raise LiveBacklogExceeded(
                            f"more than {self._max_pending / self._rate:g} s of audio is waiting "
                            "to be processed; send slower or raise live_max_pending_seconds"
                        )
                    self._next_seq += 1
                    self._pending += samples
                    if samples:
                        self._inbox.append(_Audio(pcm))
            case TranscribeCommit():
                with self._lock:
                    if self._ignores():
                        return
                    self._expect_open("transcribe_commit")
                    if op.turn != self._next_turn:
                        raise LiveProtocolError(
                            f"transcribe_commit turn {op.turn} out of order: "
                            f"expected {self._next_turn}"
                        )
                    self._next_turn += 1
                    self._inbox.append(_Commit(op.turn))
            case TranscribeClose():
                with self._lock:
                    if self._ignores():
                        return
                    self._expect_open("transcribe_close")
                    self._closed = True
                    self._inbox.append(_Close())

    def _ignores(self) -> bool:
        """Whether the session already failed: later input only repeats the same fault."""
        return self._failure is not None

    def _expect_open(self, op: str) -> None:
        if self._closed:
            raise LiveProtocolError(f"{op} after transcribe_close")

    # --- engine thread -------------------------------------------------------------------------

    def attach(self, ctx: JobContext, model: LiveModelSession) -> None:
        self.ctx = ctx
        self.model = model

    def runnable(self) -> bool:
        """Whether `advance` would do something."""
        model = self.model
        if model is None:
            return False
        with self._lock:
            queued = bool(self._inbox)
        return queued or self._finishing is not None or self._closing or model.has_work()

    def advance(self, deadline: float) -> bool:
        """Work until `deadline` or until nothing is left to do; True once the session ended."""
        started = self._clock()
        try:
            while True:
                progressed = self._drain()
                if self._closing and self._finishing is None:
                    return True
                progressed = self._step() or progressed
                if not progressed or self._clock() >= deadline:
                    return False
        finally:
            self.compute_s += self._clock() - started

    def _peek(self) -> _Item | None:
        with self._lock:
            return self._inbox[0] if self._inbox else None

    def _pop(self) -> None:
        with self._lock:
            self._inbox.popleft()

    def _drain(self) -> bool:
        """Move queued input into the model, up to the next turn boundary."""
        model = self._model()
        progressed = False
        while self._finishing is None and not self._closing:
            item = self._peek()
            if item is None:
                break
            match item:
                case _Audio():
                    taken = self._feed(model, item)
                    progressed = progressed or taken > 0
                    if item.samples > 0:
                        break
                    self._pop()
                case _Commit():
                    model.finish()
                    self._finishing = item.turn
                    self._pop()
                    progressed = True
                case _Close():
                    self._closing = True
                    self._pop()
                    progressed = True
        return progressed

    def _feed(self, model: LiveModelSession, item: _Audio) -> int:
        count = min(item.samples, model.room_samples())
        if count <= 0:
            return 0
        start = item.offset
        end = start + count * PCM16_BYTES
        raw = np.frombuffer(item.pcm, dtype="<i2", count=count, offset=start)
        model.feed(raw.astype(np.float32) / PCM16_FULL_SCALE)
        item.offset = end
        self._turn_samples += count
        with self._lock:
            self._pending -= count
        return count

    def _step(self) -> bool:
        model = self._model()
        if self._finishing is None and not model.has_work():
            return False
        self._emit_delta(model.step())
        if self._finishing is not None and model.turn_done:
            self._complete_turn(model)
        return True

    def _emit_delta(self, pieces: list[str]) -> None:
        text = "".join(pieces)
        if not text:
            return
        self._turn_emitted += text
        self._context().emit(TranscriptDelta(id=self.id, turn=self._current_turn(), text=text))

    def _current_turn(self) -> int:
        return self._finishing if self._finishing is not None else self._turns

    def _complete_turn(self, model: LiveModelSession) -> None:
        ctx = self._context()
        text = model.turn_text
        revised = not text.startswith(self._turn_emitted)
        if not revised and len(text) > len(self._turn_emitted):
            self._emit_delta([text[len(self._turn_emitted) :]])
        duration = self._turn_samples / self._rate
        ctx.emit(
            TranscriptTurn(
                id=self.id,
                turn=self._current_turn(),
                text=text,
                language=model.language,
                duration_s=round(duration, 3),
                usage=AudioUsage(audio_seconds=round(duration, 3)),
                revised=revised,
            )
        )
        ctx.counters.items += 1
        ctx.counters.audio_in_s += duration
        self._audio_s += duration
        self._turns += 1
        self._finishing = None
        self._turn_samples = 0
        self._turn_emitted = ""
        model.start_turn()

    def finish(self) -> TranscriptEnd:
        """The terminal event of a session that ended by `transcribe_close`."""
        ctx = self._context()
        return TranscriptEnd(
            id=self.id,
            turns=self._turns,
            usage=AudioUsage(audio_seconds=round(self._audio_s, 3)),
            timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=round(self.compute_s * 1000, 3)),
            uncommitted_audio_seconds=round(self._turn_samples / self._rate, 3),
        )

    def release(self) -> None:
        model, self.model = self.model, None
        if model is not None:
            model.release()
        with self._lock:
            self._inbox.clear()
            self._pending = 0

    def _model(self) -> LiveModelSession:
        if self.model is None:
            raise RuntimeError(f"live session {self.id} has no model session")
        return self.model

    def _context(self) -> JobContext:
        if self.ctx is None:
            raise RuntimeError(f"live session {self.id} was never started")
        return self.ctx


def _decode_pcm(audio: str) -> bytes:
    try:
        pcm = base64.b64decode(audio, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequest(f"audio is not valid base64: {exc}") from exc
    if len(pcm) % PCM16_BYTES:
        raise InvalidRequest("audio must hold whole PCM16 samples (an even number of bytes)")
    return pcm


@dataclass(frozen=True, slots=True)
class LiveOpenJob:
    """What `prepare` returns for `transcribe_open`: the session, registered but not started."""

    session: LiveSession


class LiveService:
    """The open sessions of one engine and the round robin over them."""

    def __init__(
        self, backend: LiveBackend, features: LiveFeatures, clock: Clock = time.perf_counter
    ) -> None:
        self.backend = backend
        self.features = features
        self.clock = clock
        # Every session from `transcribe_open` to its end, queued or running; reader and engine
        # thread both use it.
        self._registry: dict[str, LiveSession] = {}
        self._lock = threading.Lock()
        # Engine thread only: the running sessions and the order they take turns in.
        self._active: dict[str, LiveSession] = {}
        self._ring: deque[LiveSession] = deque()
        self._wake: Wake = lambda: None
        self._log = log.get("live")

    def bind_wake(self, wake: Wake) -> None:
        """`wake` makes the engine thread look at its sessions; it may be called from any thread."""
        self._wake = wake

    # --- reader thread -------------------------------------------------------------------------

    def prepare(self, op: TranscribeOpen, options: LiveOptions) -> Prepared[LiveOpenJob]:
        session = LiveSession(
            op.id,
            options,
            sample_rate=self.features.sample_rate,
            max_pending_samples=int(self.features.max_pending_seconds * self.features.sample_rate),
            wake=self._wake_engine,
            clock=self.clock,
        )
        with self._lock:
            if op.id in self._registry:
                raise InvalidRequest(f"a live session with id {op.id!r} is already open")
            if len(self._registry) >= self.features.max_sessions:
                raise Overloaded(f"{self.features.max_sessions} live sessions are already open")
            self._registry[op.id] = session
        return Prepared(id=op.id, data=LiveOpenJob(session))

    def _wake_engine(self) -> None:
        self._wake()

    def follow_up(self, op: TranscribeAppend | TranscribeCommit | TranscribeClose) -> None:
        with self._lock:
            session = self._registry.get(op.id)
        if session is None:
            raise UnknownSession(f"no live session {op.id!r} is open")
        session.accept(op)

    # --- engine thread -------------------------------------------------------------------------

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._registry.pop(session_id, None)

    def active(self) -> int:
        return len(self._active)

    def has_room(self) -> bool:
        return len(self._active) < self.features.max_sessions

    def runnable(self) -> int:
        return sum(1 for s in self._active.values() if self._due(s))

    @staticmethod
    def _due(session: LiveSession) -> bool:
        ctx = session.ctx
        return (
            (ctx is not None and ctx.cancel.is_set())
            or session.failure is not None
            or session.runnable()
        )

    def start(self, job: Prepared[LiveOpenJob], ctx: JobContext) -> bool:
        session = job.data.session
        try:
            if session.failure is not None:
                raise session.failure
            model = self.backend.open_live(
                session.options, ctx.checkpoint, lambda: max(1, len(self._active) + 1)
            )
            session.attach(ctx, model)
        except BaseException:
            self.forget(job.id)
            raise
        self._active[job.id] = session
        self._ring.append(session)
        ctx.emit(
            TranscriptReady(
                id=job.id,
                sample_rate=self.features.sample_rate,
                delay_ms=session.options.delay_ms,
                incremental=self.features.incremental,
                max_pending_seconds=self.features.max_pending_seconds,
            )
        )
        return True

    def step(self) -> list[RowDone]:
        """End the sessions that were cancelled or failed, then give the next session one slice."""
        done: list[RowDone] = []
        for session in list(self._active.values()):
            ctx = session.ctx
            if ctx is not None and ctx.cancel.is_set():
                done.append(self._cancel(session))
            elif session.failure is not None:
                done.append(self._error(session, session.failure))
        due = self._next_runnable()
        if due is not None:
            done.extend(self._slice(due))
        return done

    def _next_runnable(self) -> LiveSession | None:
        for _ in range(len(self._ring)):
            session = self._ring[0]
            self._ring.rotate(-1)
            if session.runnable():
                return session
        return None

    def _slice(self, session: LiveSession) -> list[RowDone]:
        try:
            ended = session.advance(self.clock() + SLICE_S)
        except JobCancelled:
            return [self._cancel(session)]
        except Exception as exc:  # noqa: BLE001 - one failed session must not end the others
            self._log.exception("live_session_failed", id=session.id, exc_info=exc)
            return [self._error(session, RequestRejected(f"{type(exc).__name__}: {exc}"))]
        if not ended:
            return []
        self._context(session).emit(session.finish())
        self._drop(session)
        return [RowDone(session.id)]

    def _cancel(self, session: LiveSession) -> RowDone:
        self._context(session).emit(Cancelled(id=session.id))
        self._drop(session)
        return RowDone(session.id, cancelled=True)

    def _error(self, session: LiveSession, exc: RequestRejected) -> RowDone:
        ctx = self._context(session)
        ctx.counters.errors += 1
        ctx.emit(
            RequestError(id=session.id, code=exc.code, status=int(exc.status), message=exc.message)
        )
        self._drop(session)
        return RowDone(session.id)

    @staticmethod
    def _context(session: LiveSession) -> JobContext:
        if session.ctx is None:
            raise RuntimeError(f"live session {session.id} was never started")
        return session.ctx

    def _drop(self, session: LiveSession) -> None:
        self._active.pop(session.id, None)
        with contextlib.suppress(ValueError):
            self._ring.remove(session)
        session.release()
        self.forget(session.id)

    def abort(self) -> list[str]:
        ids = list(self._active)
        for session in list(self._active.values()):
            self._drop(session)
        return ids

    def warm_up(self) -> None:
        self.backend.warm_up_live()

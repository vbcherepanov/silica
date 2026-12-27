"""The loop of a non-chat engine: reader thread, job queue, engine thread, memory monitor.

Requests are validated on the reader thread (cheap, no MLX) and queued; the engine thread runs
them one at a time, because MLX graphs are evaluated on a single thread and one model already
saturates the GPU. A handler that batches (`ContinuousHandler`) is the exception: the engine
thread admits requests into its running batch and steps the batch. A monitor thread watches
memory and the gateway process, and sends `stats`.
"""

from __future__ import annotations

import heapq
import itertools
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import mlx.core as mx
import msgspec

from silica_engine import log
from silica_engine.config import DEFAULT_PRIORITY_AGING_S
from silica_engine.early_cancel import EarlyCancels
from silica_engine.errors import InvalidRequest, Overloaded, RequestRejected
from silica_engine.keepwarm import KeepWarm
from silica_engine.memory import MemoryGovernor, Peaks, Pressure, Reading, SwapWatch
from silica_engine.modalities.base import (
    ContinuousHandler,
    Counters,
    Emit,
    Handler,
    JobCancelled,
    JobContext,
    MemoryInUse,
    MergingHandler,
    Prepared,
    ReportsMemory,
    SessionHandler,
)
from silica_engine.modalities.errors import UnsupportedModality
from silica_engine.modalities.media import remove_quietly
from silica_engine.modalities.mlx_peak import lifetime_peak
from silica_engine.offload.store import ExpertStore
from silica_engine.priority import rank
from silica_engine.protocol import (
    Cancel,
    ConnectionClosed,
    ProtocolError,
    RequestError,
    Shutdown,
    Stats,
    decode_op,
    peek_id,
)
from silica_engine.scheduler import FatalEngineError

WORKER_POLL_S: Final = 0.2
MONITOR_TICK_S: Final = 0.25
MAX_CONSECUTIVE_FAILURES: Final = 3
# A merged run that read fewer tokens than this leaves the MLX buffer cache alone (it is capped
# anyway); freeing it costs about half a millisecond, a tenth of a one-text embedding.
CLEAR_CACHE_MIN_TOKENS: Final = 4096
# Monitor ticks in a row that may fail (a failed task_info or sysctl) before the engine is failed.
MONITOR_MAX_CONSECUTIVE_FAILURES: Final = 5


@dataclass(order=True, slots=True)
class _Entry:
    rank: float
    seq: int
    enqueued: float = field(compare=False)
    job: Prepared[Any] = field(compare=False)


class JobQueue:
    """Priority queue (lower first, FIFO among equals) that supports removal by id.

    Waiting ages a job: it moves up one priority level every `aging_s` seconds, so a steady
    stream of better-priority jobs cannot starve it (see `priority.rank`).
    """

    def __init__(
        self, clock: Callable[[], float] = time.monotonic, aging_s: float = DEFAULT_PRIORITY_AGING_S
    ) -> None:
        self._aging_s = aging_s
        self._heap: list[_Entry] = []
        self._ids: dict[str, _Entry] = {}
        self._cond = threading.Condition()
        self._poked = False
        self._seq = itertools.count()
        self._front = itertools.count(1)
        self._clock = clock

    def __len__(self) -> int:
        with self._cond:
            return len(self._ids)

    def put(self, job: Prepared[Any]) -> None:
        with self._cond:
            now = self._clock()
            entry = _Entry(rank(job.priority, now, self._aging_s), next(self._seq), now, job)
            heapq.heappush(self._heap, entry)
            self._ids[job.id] = entry
            self._cond.notify()

    def poke(self) -> None:
        """Wake a `get` that waits, or make the next one return at once: something other than a
        job needs the engine thread (audio for a live session, a cancel). Any thread."""
        with self._cond:
            self._poked = True
            self._cond.notify()

    def requeue(self, job: Prepared[Any], waited_ms: float) -> None:
        """Put back a job that could not start yet, ahead of its equals, keeping its wait."""
        with self._cond:
            enqueued = self._clock() - waited_ms / 1000.0
            entry = _Entry(
                rank(job.priority, enqueued, self._aging_s), -next(self._front), enqueued, job
            )
            heapq.heappush(self._heap, entry)
            self._ids[job.id] = entry

    def get(
        self, timeout: float, accept: Callable[[Prepared[Any]], bool] | None = None
    ) -> tuple[Prepared[Any], float] | None:
        """The next job (the first one `accept` allows) and how long it waited, in ms; None when
        nothing arrived in time."""
        with self._cond:
            if not self._ids and not self._poked:
                self._cond.wait(timeout)
            self._poked = False
            if accept is not None:
                for entry in sorted(self._heap):
                    if self._ids.get(entry.job.id) is entry and accept(entry.job):
                        del self._ids[entry.job.id]
                        return entry.job, (self._clock() - entry.enqueued) * 1000.0
                return None
            while self._heap:
                entry = heapq.heappop(self._heap)
                if self._ids.get(entry.job.id) is entry:
                    del self._ids[entry.job.id]
                    return entry.job, (self._clock() - entry.enqueued) * 1000.0
            return None

    def take(
        self, accept: Callable[[Prepared[Any]], bool], wait_s: float = 0.0
    ) -> list[tuple[Prepared[Any], float]]:
        """The queued jobs `accept` allows, in queue order, and how long each waited, in ms.

        The scan ends at the first job `accept` refuses, so a job that does not fit is not
        overtaken by a later one. With `wait_s` the call keeps collecting until that time has
        passed or `accept` refuses a job.
        """
        taken: list[tuple[Prepared[Any], float]] = []
        deadline = self._clock() + wait_s
        with self._cond:
            while True:
                refused = False
                for entry in sorted(self._heap):
                    if self._ids.get(entry.job.id) is not entry:
                        continue
                    if not accept(entry.job):
                        refused = True
                        break
                    del self._ids[entry.job.id]
                    taken.append((entry.job, (self._clock() - entry.enqueued) * 1000.0))
                remaining = deadline - self._clock()
                if refused or remaining <= 0:
                    break
                self._cond.wait(remaining)
            if taken:
                self._heap = [e for e in self._heap if self._ids.get(e.job.id) is e]
                heapq.heapify(self._heap)
        return taken

    def remove(self, job_id: str) -> Prepared[Any] | None:
        with self._cond:
            entry = self._ids.pop(job_id, None)
            return entry.job if entry is not None else None

    def drain(self) -> list[Prepared[Any]]:
        with self._cond:
            jobs = [entry.job for entry in self._ids.values()]
            self._ids.clear()
            self._heap.clear()
            return jobs


class ModalityRuntime:
    def __init__(
        self,
        *,
        handler: Handler,
        emit: Emit,
        max_waiting: int,
        stats_interval_s: float,
        governor: MemoryGovernor | None = None,
        parent_pid: int | None = None,
        swap_watch: SwapWatch | None = None,
        priority_aging_s: float = DEFAULT_PRIORITY_AGING_S,
        baseline_bytes: int = 0,
        offload: ExpertStore | None = None,
    ) -> None:
        # The expert cache of a model whose experts stay on disk: its totals go out with stats.
        self._offload = offload
        # Footprint of the loaded, idle engine: what the working memory is measured against.
        self._baseline_bytes = baseline_bytes
        self._peaks = Peaks()
        # Peaks of each request in flight, by id; read and written under `_peaks_lock`, since
        # the monitor and the worker both take readings.
        self._windows: dict[str, Peaks] = {}
        self._peaks_lock = threading.Lock()
        # The governor is read by the monitor and, when a request ends, by the worker.
        self._read_lock = threading.Lock()
        self._in_use = MemoryInUse()
        self._handler = handler
        self._emit = emit
        self._max_waiting = max_waiting
        self._stats_interval_s = stats_interval_s
        self._governor = governor
        self._parent_pid = parent_pid
        self._swap_watch = swap_watch or SwapWatch()
        self._queue = JobQueue(aging_s=priority_aging_s)
        if isinstance(handler, SessionHandler):
            handler.bind_wake(self._queue.poke)
        self._counters = Counters()
        self._stopped = threading.Event()
        self._admitting = threading.Event()
        self._admitting.set()
        self._contexts: dict[str, JobContext] = {}
        self._early_cancels = EarlyCancels()
        self._keep_warm = KeepWarm()
        self._lock = threading.Lock()
        self._fatal: FatalEngineError | None = None
        self._failures = 0
        self._last_stats = 0.0
        self._log = log.get("modalities")
        self._monitor = threading.Thread(
            target=self._monitor_loop, name="silica-monitor", daemon=True
        )

    @property
    def counters(self) -> Counters:
        return self._counters

    @property
    def queued(self) -> int:
        return len(self._queue)

    @property
    def active_jobs(self) -> int:
        with self._lock:
            return len(self._contexts)

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._contexts)

    # --- reader thread -------------------------------------------------------------------------

    def submit(self, op: Any) -> None:
        """Validate and queue one request. Raises RequestRejected."""
        if not isinstance(op, self._handler.ops):
            raise UnsupportedModality(
                f"a {self._handler.kind.value} model does not serve {type(op).__name__}"
            )
        handler = self._handler
        if isinstance(handler, SessionHandler) and isinstance(op, handler.follow_ups):
            # Input of a session that is open: it is neither queued nor refused for memory.
            handler.follow_up(op)
            return
        if not self._admitting.is_set() and not self._admit_after_release():
            raise Overloaded("the engine is at its memory ceiling; retry shortly")
        if len(self._queue) >= self._max_waiting:
            raise Overloaded(f"{self._max_waiting} requests are already waiting")
        job = self._handler.prepare(op)
        if self._early_cancels.take(job.id):
            self._counters.cancelled += 1
            self._emit(self._handler.cancelled(job))
            return
        self._queue.put(job)

    def _warm_up(self) -> None:
        """Run the handler's warm-up once the engine is ready, unless a request is already waiting.

        The engine reports ready first, so a model that is loaded ahead of use is not held back
        by it, and a request that arrives first is its own warm-up. A failure is logged here and
        raised again, with the request, by the first job that needs the same code.
        """
        warm = getattr(self._handler, "warm_up", None)
        if warm is None or len(self._queue) > 0:
            return
        started = time.perf_counter()
        try:
            warm()
        except Exception as exc:  # noqa: BLE001 - logged; the first request reports it
            self._log.error("warm_up_failed", error=f"{type(exc).__name__}: {exc}")
            return
        self._log.info("warm_up_done", ms=round((time.perf_counter() - started) * 1000.0, 1))

    def _admit_after_release(self) -> bool:
        """Re-judge a held-back request after giving the MLX buffer cache back.

        An idle engine holds no job memory, so the cache is the only thing it can free; if the
        process itself is then under its own ceilings the request is taken (one job runs at a
        time, and the swap watch still ends the engine if memory really runs out). System-wide
        pressure alone never turns away an engine that has nothing running.
        """
        governor = self._governor
        if governor is None:
            return True
        if self.busy or self.queued > 0:
            return False
        mx.clear_cache()
        if self._must_shed(governor) and (
            self._offload is None or self._offload.shed() <= 0 or self._must_shed(governor)
        ):
            return False
        self._admitting.set()
        return True

    def _must_shed(self, governor: MemoryGovernor) -> bool:
        reading = self._read_memory()
        return reading is not None and governor.must_shed(reading)

    def cancel(self, job_id: str) -> None:
        waiting = self._queue.remove(job_id)
        if waiting is not None:
            self._counters.cancelled += 1
            self._emit(self._handler.cancelled(waiting))
            return
        with self._lock:
            running = self._contexts.get(job_id)
            if running is None:
                # Not queued and not running: its request has not arrived yet (the frames can
                # come in either order) or the job is between the queue and its start.
                self._early_cancels.remember(job_id)
        if running is not None:
            running.cancel.set()
            self._queue.poke()

    def stop(self) -> None:
        self._stopped.set()
        self._queue.poke()

    # --- engine thread -------------------------------------------------------------------------

    def run(self) -> None:
        """Serve until stopped. Raises FatalEngineError when the process must be restarted."""
        self._monitor.start()
        handler = self._handler
        self._warm_up()
        rows = _row_handler(handler)
        if rows is not None:
            self._run_continuous(rows)
        elif isinstance(handler, MergingHandler):
            self._run_merging(handler)
        else:
            while not self._stopped.is_set():
                item = self._queue.get(WORKER_POLL_S)
                if item is not None:
                    self._run_job(*item)
                else:
                    self._keep_warm.tick()
        for waiting in self._queue.drain():
            self._counters.cancelled += 1
            self._emit(self._handler.cancelled(waiting))
        if self._fatal is not None:
            raise self._fatal

    def _begin(self, job: Prepared[Any], queue_ms: float) -> JobContext:
        ctx = JobContext(id=job.id, emit=self._emit, counters=self._counters, queue_ms=queue_ms)
        with self._lock:
            self._contexts[job.id] = ctx
            if self._early_cancels.take(job.id):
                ctx.cancel.set()
        if self._governor is not None:
            with self._peaks_lock:
                self._windows[job.id] = Peaks()
        self._counters.requests += 1
        return ctx

    def _end(self, job_id: str, *, served: bool = True) -> None:
        """Forget a request. One that was served leaves its `sizing_request` line; one that
        goes back to the queue was not served and leaves none."""
        with self._lock:
            ctx = self._contexts.pop(job_id, None)
        with self._peaks_lock:
            window = self._windows.pop(job_id, None)
        if served and ctx is not None and window is not None:
            self._log_sizing(ctx, window)

    def _log_sizing(self, ctx: JobContext, window: Peaks) -> None:
        """Planned against measured memory of one finished request: the sizing self-check, in
        the fields the chat scheduler logs. The monitor samples between requests' steps, so a
        last reading is taken here: a request shorter than a tick still has one."""
        governor = self._governor
        if governor is None:
            return
        reading = self._read_memory()
        if reading is not None:
            self._note_peaks(reading, extra=window)
        hard = governor.ceilings.hard_limit_bytes
        self._log.info(
            "sizing_request",
            id=ctx.id,
            sizing=governor.sizing.value,
            kv_reserved=ctx.kv_reserved_bytes,
            kv_peak=window.kv_bytes,
            footprint_peak=window.footprint_bytes,
            working_peak=window.working_bytes,
            reserve=governor.reserve_bytes,
            headroom_min=hard - window.footprint_bytes if hard > 0 else None,
        )

    def _run_job(self, job: Prepared[Any], queue_ms: float) -> None:
        ctx = self._begin(job, queue_ms)
        try:
            ctx.checkpoint()
            self._handler.execute(job, ctx)
            self._failures = 0
        except Exception as exc:  # noqa: BLE001 - one failed request must not end the engine
            self._settle(job, ctx, exc)
        finally:
            self._counters.compute_ms += ctx.elapsed_ms()
            self._end(job.id)
            mx.clear_cache()
            self._keep_warm.used()

    def _run_merging(self, handler: MergingHandler) -> None:
        """Serve queued requests in groups: the first one, plus whatever fits next to it."""
        policy = handler.merge_policy
        while not self._stopped.is_set():
            first = self._queue.get(WORKER_POLL_S)
            if first is None:
                self._keep_warm.tick()
                continue
            items, tokens = handler.size(first[0])

            def fits(job: Prepared[Any]) -> bool:
                nonlocal items, tokens
                more_items, more_tokens = handler.size(job)
                if (
                    items + more_items > policy.max_items
                    or tokens + more_tokens > policy.max_tokens
                ):
                    return False
                items += more_items
                tokens += more_tokens
                return True

            self._run_group(handler, [first, *self._queue.take(fits, policy.wait_s)])

    def _run_group(self, handler: MergingHandler, group: list[tuple[Prepared[Any], float]]) -> None:
        started = time.perf_counter()
        entries = [(job, self._begin(job, queue_ms)) for job, queue_ms in group]
        try:
            failed = handler.execute_many(entries)
            if len(failed) < len(entries):
                self._failures = 0
        except Exception as exc:  # noqa: BLE001 - one failed group must not end the engine
            failed = {job.id: exc for job, _ in entries}
        counted = False
        for job, ctx in entries:
            if job.id in failed:
                self._settle(job, ctx, failed[job.id], count_failure=not counted)
                counted = counted or not isinstance(failed[job.id], (JobCancelled, RequestRejected))
            self._end(job.id)
        self._counters.compute_ms += (time.perf_counter() - started) * 1000.0
        if sum(handler.size(job)[1] for job, _ in group) >= CLEAR_CACHE_MIN_TOKENS:
            mx.clear_cache()
        self._keep_warm.used()

    def _settle(
        self, job: Prepared[Any], ctx: JobContext, exc: Exception, *, count_failure: bool = True
    ) -> None:
        """Answer a request that ended in an exception, and count it.

        A group that fails together counts as one failure towards the engine's limit.
        """
        if isinstance(exc, JobCancelled):
            self._counters.cancelled += 1
            self._discard(ctx)
            self._emit(self._handler.cancelled(job))
        elif isinstance(exc, RequestRejected):
            self._counters.errors += 1
            self._discard(ctx)
            self._emit(error_frame(job.id, exc))
        else:
            self._counters.errors += 1
            self._failures += 1 if count_failure else 0
            self._log.exception("request_failed", id=job.id, exc_info=exc)
            self._discard(ctx)
            self._emit(
                RequestError(
                    id=job.id, code="internal", status=500, message=f"{type(exc).__name__}: {exc}"
                )
            )
            if count_failure and self._failures >= MAX_CONSECUTIVE_FAILURES:
                self._fail(f"{self._failures} requests in a row failed; last: {exc}")

    # --- continuous handlers -------------------------------------------------------------------

    @staticmethod
    def _runnable(handler: ContinuousHandler | SessionHandler) -> int:
        """Rows that can take a step now. A session that waits for audio is active but not
        runnable; the engine thread then sleeps in the queue until the audio wakes it."""
        return handler.runnable() if isinstance(handler, SessionHandler) else handler.active()

    def _run_continuous(self, handler: ContinuousHandler | SessionHandler) -> None:
        """Admit at most one request per turn, so rows that already decode lose one step of
        latency to an admission (an image takes tens of milliseconds to encode), not a burst.

        Every turn is one queued request (a batch job or an admission) and then one step of the
        rows, so neither starves the other: a queued job waits for one step at most, and the rows
        wait for one job."""
        while not self._stopped.is_set():
            idle = self._runnable(handler) == 0
            # A full batch still answers what is not a row (tokenize, detokenize) at once.
            accept = None if handler.has_room() else (lambda job: not handler.is_row(job))
            item = self._queue.get(WORKER_POLL_S if idle else 0.0, accept)
            if item is not None:
                if handler.is_row(item[0]):
                    self._admit(handler, *item)
                else:
                    self._run_job(*item)
            if self._runnable(handler) > 0:
                self._advance(handler)
            elif item is None:
                self._keep_warm.tick()
        # Rows still decoding are cancelled, which sends each its terminal frame.
        with self._lock:
            for ctx in self._contexts.values():
                ctx.cancel.set()
        if self._fatal is None:
            while handler.active() > 0:
                self._advance(handler)

    def _admit(
        self, handler: ContinuousHandler | SessionHandler, job: Prepared[Any], queue_ms: float
    ) -> None:
        started = time.perf_counter()
        ctx = self._begin(job, queue_ms)
        try:
            ctx.checkpoint()
            if not handler.start(job, ctx):
                self._counters.requests -= 1
                self._end(job.id, served=False)
                self._queue.requeue(job, queue_ms)
                return
            self._failures = 0
        except Exception as exc:  # noqa: BLE001 - one failed request must not end the engine
            self._settle(job, ctx, exc)
            self._end(job.id)
        finally:
            self._counters.compute_ms += (time.perf_counter() - started) * 1000.0

    def _advance(self, handler: ContinuousHandler | SessionHandler) -> None:
        started = time.perf_counter()
        try:
            done = handler.step()
            self._failures = 0
        except Exception as exc:  # noqa: BLE001 - the batch is dropped, the engine goes on
            self._log.exception("batch_failed", exc_info=exc)
            self._failures += 1
            for job_id in handler.abort():
                with self._lock:
                    ctx = self._contexts.get(job_id)
                self._end(job_id)
                if ctx is not None:
                    self._counters.errors += 1
                    self._emit(
                        RequestError(
                            id=job_id,
                            code="internal",
                            status=500,
                            message=f"{type(exc).__name__}: {exc}",
                        )
                    )
            if self._failures >= MAX_CONSECUTIVE_FAILURES:
                self._fail(f"{self._failures} batches in a row failed; last: {exc}")
            mx.clear_cache()
            return
        finally:
            self._counters.compute_ms += (time.perf_counter() - started) * 1000.0
        for row in done:
            if row.cancelled:
                self._counters.cancelled += 1
            self._end(row.id)
        if done:
            mx.clear_cache()
            self._keep_warm.used()

    @staticmethod
    def _discard(ctx: JobContext) -> None:
        for path in ctx.outputs:
            remove_quietly(path)
        ctx.outputs.clear()

    def _fail(self, message: str) -> None:
        self._fatal = FatalEngineError(message)
        self._stopped.set()
        with self._lock:
            for ctx in self._contexts.values():
                ctx.cancel.set()

    # --- monitor thread ------------------------------------------------------------------------

    def _monitor_loop(self) -> None:
        failures = 0
        while not self._stopped.wait(MONITOR_TICK_S):
            try:
                if not self._monitor_tick():
                    return
                failures = 0
            except Exception as exc:  # noqa: BLE001 - a failed reading must not end the monitor
                failures += 1
                self._log.exception("monitor_tick_failed", failures=failures, exc_info=exc)
                if failures >= MONITOR_MAX_CONSECUTIVE_FAILURES:
                    self._fail(f"the monitor failed {failures} ticks in a row; last: {exc}")
                    return

    def _monitor_tick(self) -> bool:
        """One pass of parent check, memory policing and stats; False once the engine stops."""
        if self._parent_pid is not None and not _alive(self._parent_pid):
            self._log.warning("parent_gone", pid=self._parent_pid)
            self._stopped.set()
            return False
        reading = self._read_memory()
        now = time.monotonic()
        if reading is not None:
            self._note_peaks(reading)
            self._police(reading, now)
        if now - self._last_stats >= self._stats_interval_s:
            self._last_stats = now
            self._emit(self._stats(reading))
        return True

    def _read_memory(self) -> Reading | None:
        if self._governor is None:
            return None
        has_work = self.busy or self.queued > 0
        with self._read_lock:
            return self._governor.read(lanes_bytes=0, prefix_ram_bytes=0, has_work=has_work)

    @property
    def peaks(self) -> Peaks:
        """Highest readings since the engine started: footprint, working memory (footprint
        besides the loaded engine and its KV; needs a baseline) and KV held."""
        return self._peaks

    def _note_peaks(self, reading: Reading, *, extra: Peaks | None = None) -> None:
        """Policing reads the process as a whole; the peaks also need the KV the handler holds,
        so that working memory is reported without it. The reading counts for the engine's
        life, for every request in flight and for `extra`, a request that has just ended."""
        handler = self._handler
        in_use = handler.memory_in_use() if isinstance(handler, ReportsMemory) else MemoryInUse()
        self._in_use = in_use
        held = in_use.rows_bytes + in_use.prefix_bytes
        measured = self._baseline_bytes > 0 and reading.footprint_bytes > 0
        working = reading.footprint_bytes - self._baseline_bytes - held if measured else 0
        with self._peaks_lock:
            noted = [self._peaks, *self._windows.values()]
            if extra is not None:
                noted.append(extra)
            for peaks in noted:
                peaks.footprint_bytes = max(peaks.footprint_bytes, reading.footprint_bytes)
                peaks.kv_bytes = max(peaks.kv_bytes, held)
                if measured:
                    peaks.working_bytes = max(peaks.working_bytes, working)

    def _police(self, reading: Reading, now: float) -> None:
        governor = self._governor
        if governor is None:
            return
        if governor.admission_allowed(reading):
            self._admitting.set()
            self._regrow_offload(reading)
        else:
            self._admitting.clear()
        if self._swap_watch.expired(governor.over_swap(reading), now):
            limit = governor.ceilings.swap_limit_bytes
            self._log.error(
                "swap_limit_exceeded",
                swapped=reading.swapped_bytes,
                system_swapped=reading.system_swapped_bytes,
                limit=limit,
            )
            self._fail(
                f"swap limit exceeded: {reading.swapped_bytes} bytes of swap growth count "
                f"against this engine (system swap grew by {reading.system_swapped_bytes}) "
                f"while it had work (limit {limit})"
            )

    def _regrow_offload(self, reading: Reading) -> None:
        """Let a paged model take back cache it gave up under pressure, while memory is calm and
        nothing runs: like the shed, the tables change only between requests."""
        store = self._offload
        if store is None or self.busy or self.queued > 0:
            return
        if reading.pressure < Pressure.WARNING:
            store.regrow()

    def _stats(self, reading: Reading | None) -> Stats:
        c = self._counters
        return Stats(
            running=self.active_jobs,
            waiting=self.queued,
            kv_used_bytes=self._in_use.rows_bytes,
            kv_budget_bytes=self._governor.kv_budget_bytes if self._governor else 0,
            active_memory_bytes=reading.active_bytes if reading else 0,
            peak_memory_bytes=lifetime_peak(),
            mlx_cache_bytes=int(mx.get_cache_memory()),
            footprint_bytes=reading.footprint_bytes if reading else 0,
            footprint_peak_bytes=self._peaks.footprint_bytes,
            working_peak_bytes=self._peaks.working_bytes,
            kv_peak_bytes=self._peaks.kv_bytes,
            activation_bytes_per_token=self._in_use.activation_bytes_per_token,
            prefix_ram_bytes=self._in_use.prefix_bytes,
            swapped_bytes=reading.swapped_bytes if reading else 0,
            prompt_tokens_total=c.prompt_tokens,
            generation_tokens_total=c.generation_tokens,
            steps_total=c.steps,
            draft_tokens_total=c.draft_tokens,
            draft_accepted_total=c.draft_accepted,
            draft_passes_total=c.draft_passes,
            modality=c.fields(self._handler.kind, busy=self.busy, queued=self.queued),
            offload=self._offload.frame() if self._offload is not None else None,
        )


def _row_handler(handler: Handler) -> ContinuousHandler | SessionHandler | None:
    """The handler as one that steps rows (a batch or live sessions), None when it runs jobs."""
    if isinstance(handler, SessionHandler):
        return handler
    if isinstance(handler, ContinuousHandler) and handler.continuous:
        return handler
    return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class ModalityReader(threading.Thread):
    """Decodes ops from the socket and hands them to the runtime in arrival order."""

    def __init__(
        self,
        *,
        read: Callable[[], bytes],
        send_error: Callable[[str, RequestRejected], None],
        runtime: ModalityRuntime,
    ) -> None:
        super().__init__(name="silica-reader", daemon=True)
        self._read = read
        self._send_error = send_error
        self._runtime = runtime
        self._log = log.get("reader")

    def run(self) -> None:
        try:
            while self._dispatch(self._read()):
                pass
        except ConnectionClosed:
            self._log.info("gateway_disconnected")
        except (ProtocolError, OSError) as exc:
            self._log.error("connection_failed", error=str(exc))
        finally:
            self._runtime.stop()

    def _dispatch(self, payload: bytes) -> bool:
        try:
            op = decode_op(payload)
        except ProtocolError as exc:
            request_id = peek_id(payload)
            if request_id is None:
                raise
            self._send_error(request_id, InvalidRequest(str(exc)))
            return True
        if isinstance(op, Shutdown):
            return False
        if isinstance(op, Cancel):
            self._runtime.cancel(op.id)
            return True
        try:
            self._runtime.submit(op)
        except RequestRejected as rejected:
            self._send_error(op.id, rejected)
        except Exception as exc:  # noqa: BLE001 - one bad request must not end the connection
            self._log.exception("request_failed", id=op.id)
            self._send_error(op.id, RequestRejected(f"{type(exc).__name__}: {exc}"))
        return True


def error_frame(request_id: str, rejected: RequestRejected) -> msgspec.Struct:
    return RequestError(
        id=request_id,
        code=rejected.code,
        status=int(rejected.status),
        message=rejected.message,
    )

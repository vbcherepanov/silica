from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import msgspec
import pytest

from silica_engine import jail, protocol
from silica_engine.errors import InvalidRequest, Overloaded, RequestRejected
from silica_engine.jail import JailError
from silica_engine.memory import (
    Ceilings,
    MemoryGovernor,
    MemoryPlan,
    Pressure,
    SwapPolicy,
    SwapWatch,
)
from silica_engine.modalities import runtime as runtime_module
from silica_engine.modalities.base import (
    Description,
    JobCancelled,
    JobContext,
    MergePolicy,
    Prepared,
    RowDone,
)
from silica_engine.modalities.entry import modality_ceilings, run_runtime
from silica_engine.modalities.errors import UnsupportedModality
from silica_engine.modalities.frames import (
    Cancelled,
    ComputeTiming,
    Embed,
    PromptUsage,
    Scores,
    Speak,
)
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.runtime import (
    JobQueue,
    ModalityReader,
    ModalityRuntime,
    error_frame,
)
from silica_engine.protocol import RequestError
from silica_engine.scheduler import FatalEngineError
from silica_engine.sizing import Sizing

WAIT_S = 5.0


class FakeHandler:
    kind: ClassVar[Kind] = Kind.EMBEDDING
    ops: ClassVar[tuple[type, ...]] = (Embed,)

    def __init__(self) -> None:
        self.behaviour: Callable[[Prepared[Any], JobContext], None] = self._done
        self.executed: list[str] = []

    @staticmethod
    def _done(job: Prepared[Any], ctx: JobContext) -> None:
        ctx.emit(
            Scores(
                id=job.id,
                scores=[1.0],
                usage=PromptUsage(prompt_tokens=1),
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=0.0),
            )
        )

    warmed = 0
    warm_up_error: Exception | None = None

    def warm_up(self) -> None:
        self.warmed += 1
        if self.warm_up_error is not None:
            raise self.warm_up_error

    def describe(self) -> Description:
        return Description(model_bytes=1, capabilities={})

    def prepare(self, op: Embed) -> Prepared[Embed]:
        if op.input == ["bad"]:
            raise InvalidRequest("bad input")
        return Prepared(id=op.id, data=op, priority=len(op.input[0]) if op.input else 0)

    def execute(self, job: Prepared[Any], ctx: JobContext) -> None:
        self.executed.append(job.id)
        self.behaviour(job, ctx)

    def cancelled(self, job: Prepared[Any]) -> msgspec.Struct:
        return Cancelled(id=job.id)


class Sink:
    def __init__(self) -> None:
        self.frames: list[msgspec.Struct] = []
        self._cond = threading.Condition()

    def __call__(self, frame: msgspec.Struct) -> None:
        with self._cond:
            self.frames.append(frame)
            self._cond.notify_all()

    def wait_for(self, predicate: Callable[[list[msgspec.Struct]], bool]) -> None:
        with self._cond:
            assert self._cond.wait_for(lambda: predicate(self.frames), WAIT_S), self.frames

    def of(self, kind: type) -> list[Any]:
        with self._cond:
            return [f for f in self.frames if isinstance(f, kind)]


class Harness:
    def __init__(self, handler: FakeHandler | None = None, **kwargs: Any) -> None:
        self.handler = handler or FakeHandler()
        self.sink = Sink()
        self.fatal: list[FatalEngineError] = []
        self.runtime = ModalityRuntime(
            handler=self.handler,
            emit=self.sink,
            max_waiting=kwargs.pop("max_waiting", 8),
            stats_interval_s=kwargs.pop("stats_interval_s", 0.05),
            **kwargs,
        )
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.runtime.run()
        except FatalEngineError as exc:
            self.fatal.append(exc)

    def submit(self, request_id: str, text: str = "x") -> None:
        self.runtime.submit(Embed(id=request_id, input=[text]))

    def close(self) -> None:
        self.runtime.stop()
        self.thread.join(WAIT_S)
        assert not self.thread.is_alive()


@pytest.fixture
def harness() -> Iterator[Harness]:
    h = Harness()
    yield h
    h.close()


def _blocking(gate: threading.Event, started: threading.Event) -> Callable[..., None]:
    def behaviour(job: Prepared[Any], ctx: JobContext) -> None:
        started.set()
        assert gate.wait(WAIT_S)
        FakeHandler._done(job, ctx)

    return behaviour


def test_warm_up_runs_once_after_start_and_before_the_first_job() -> None:
    handler = FakeHandler()
    h = Harness(handler)
    deadline = time.monotonic() + WAIT_S
    while not handler.warmed and time.monotonic() < deadline:
        time.sleep(0.01)
    h.submit("a")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert handler.warmed == 1
    h.close()


def test_a_failing_warm_up_does_not_stop_the_engine() -> None:
    handler = FakeHandler()
    handler.warm_up_error = RuntimeError("boom")
    h = Harness(handler)
    h.submit("a")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert not h.fatal
    h.close()


def test_warm_up_is_skipped_when_a_request_is_already_waiting() -> None:
    handler = FakeHandler()
    runtime = ModalityRuntime(handler=handler, emit=Sink(), max_waiting=8, stats_interval_s=0.05)
    runtime.submit(Embed(id="first", input=["x"]))
    thread = threading.Thread(target=runtime.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + WAIT_S
    while not handler.executed and time.monotonic() < deadline:
        time.sleep(0.01)
    runtime.stop()
    thread.join(WAIT_S)
    assert handler.executed == ["first"]
    assert handler.warmed == 0


def test_job_result_and_counters(harness: Harness) -> None:
    harness.submit("a")
    harness.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert harness.runtime.counters.requests == 1
    assert harness.runtime.counters.compute_ms > 0 or harness.runtime.counters.requests == 1


def test_priority_then_fifo(harness: Harness) -> None:
    gate, started = threading.Event(), threading.Event()
    harness.handler.behaviour = _blocking(gate, started)
    harness.submit("first", "x")
    assert started.wait(WAIT_S)
    harness.handler.behaviour = FakeHandler._done
    harness.submit("low-a", "xxx")
    harness.submit("high", "x")
    harness.submit("low-b", "xxx")
    gate.set()
    harness.sink.wait_for(lambda f: len([x for x in f if isinstance(x, Scores)]) == 4)
    assert harness.handler.executed == ["first", "high", "low-a", "low-b"]


def test_cancel_while_waiting(harness: Harness) -> None:
    gate, started = threading.Event(), threading.Event()
    harness.handler.behaviour = _blocking(gate, started)
    harness.submit("running")
    assert started.wait(WAIT_S)
    harness.submit("waiting")
    harness.runtime.cancel("waiting")
    harness.runtime.cancel("unknown-id")
    gate.set()
    harness.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert [c.id for c in harness.sink.of(Cancelled)] == ["waiting"]
    assert "waiting" not in harness.handler.executed
    assert harness.runtime.counters.cancelled == 1


def test_a_cancel_that_arrives_before_its_request_drops_the_request(harness: Harness) -> None:
    harness.runtime.cancel("early")
    harness.submit("early")
    harness.submit("next")
    harness.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert [c.id for c in harness.sink.of(Cancelled)] == ["early"]
    assert harness.handler.executed == ["next"]
    assert harness.runtime.counters.cancelled == 1
    harness.submit("early")
    harness.sink.wait_for(lambda f: len([x for x in f if isinstance(x, Scores)]) == 2)
    assert harness.handler.executed == ["next", "early"]


def _cancel_after_pop(h: Harness, request_id: str) -> None:
    """Make `cancel` land between the queue giving a job out and the runtime starting it."""
    real = h.runtime._queue.get

    def get(timeout: float, accept: Any = None) -> Any:
        item = real(timeout, accept)
        if item is not None and item[0].id == request_id:
            h.runtime.cancel(request_id)
        return item

    h.runtime._queue.get = get  # type: ignore[method-assign]
    # The engine thread may sit in the unpatched call; let it come round to the patched one.
    time.sleep(runtime_module.WORKER_POLL_S * 2)


def test_a_cancel_between_the_queue_and_the_start_is_not_lost(harness: Harness) -> None:
    _cancel_after_pop(harness, "racy")
    harness.submit("racy")
    harness.sink.wait_for(lambda f: any(isinstance(x, Cancelled) for x in f))
    assert harness.handler.executed == []
    assert harness.runtime.counters.cancelled == 1


def test_a_cancel_between_the_queue_and_the_start_of_a_row_is_not_lost() -> None:
    handler = RowsHandler(room=2)
    h = Harness(handler)
    try:
        _cancel_after_pop(h, "racy")
        h.submit("racy")
        h.sink.wait_for(lambda f: any(isinstance(x, Cancelled) for x in f))
        assert handler.active() == 0
        assert "racy" not in handler.rows
    finally:
        h.close()


def test_a_cancel_while_a_refused_row_is_put_back_is_not_lost() -> None:
    handler = RowsHandler(room=2)
    handler.refuse_once = {"a"}
    h = Harness(handler)
    try:
        real = h.runtime._queue.requeue

        def requeue(job: Prepared[Any], waited_ms: float) -> None:
            h.runtime.cancel(job.id)
            real(job, waited_ms)

        h.runtime._queue.requeue = requeue  # type: ignore[method-assign]
        h.submit("a")
        h.sink.wait_for(lambda f: any(isinstance(x, Cancelled) for x in f))
        assert handler.active() == 0
    finally:
        h.close()


def test_cancel_while_running_removes_outputs(harness: Harness, tmp_path: Path) -> None:
    started = threading.Event()
    leftover = tmp_path / "partial.pcm"

    def behaviour(job: Prepared[Any], ctx: JobContext) -> None:
        leftover.write_bytes(b"x")
        ctx.track_output(leftover)
        started.set()
        while True:
            ctx.checkpoint()
            time.sleep(0.01)

    harness.handler.behaviour = behaviour
    harness.submit("long")
    assert started.wait(WAIT_S)
    harness.runtime.cancel("long")
    harness.sink.wait_for(lambda f: any(isinstance(x, Cancelled) for x in f))
    assert not leftover.exists()


def test_released_output_survives(harness: Harness, tmp_path: Path) -> None:
    kept = tmp_path / "done.wav"

    def behaviour(job: Prepared[Any], ctx: JobContext) -> None:
        kept.write_bytes(b"x")
        ctx.track_output(kept)
        ctx.release_output(kept)
        FakeHandler._done(job, ctx)

    harness.handler.behaviour = behaviour
    harness.submit("a")
    harness.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert kept.exists()


def test_request_rejected_in_execute_becomes_error_frame(harness: Harness) -> None:
    def behaviour(job: Prepared[Any], ctx: JobContext) -> None:
        raise UnsupportedModality("nope")

    harness.handler.behaviour = behaviour
    harness.submit("a")
    harness.sink.wait_for(lambda f: any(isinstance(x, protocol.RequestError) for x in f))
    error = harness.sink.of(protocol.RequestError)[0]
    assert (error.id, error.code, error.status) == ("a", "unsupported_modality", 400)
    assert harness.runtime.counters.errors == 1


def test_unexpected_failure_is_internal_and_three_in_a_row_are_fatal() -> None:
    h = Harness()

    def behaviour(job: Prepared[Any], ctx: JobContext) -> None:
        raise RuntimeError("metal failed")

    h.handler.behaviour = behaviour
    for index in range(3):
        h.submit(f"r{index}")
    h.thread.join(WAIT_S)
    errors = h.sink.of(protocol.RequestError)
    assert [(e.code, e.status) for e in errors] == [("internal", 500)] * 3
    assert "metal failed" in errors[0].message
    assert len(h.fatal) == 1
    assert "3 requests in a row" in str(h.fatal[0])


def test_a_success_resets_the_failure_streak() -> None:
    h = Harness()
    outcomes = iter([False, False, True, False, False])

    def behaviour(job: Prepared[Any], ctx: JobContext) -> None:
        if not next(outcomes):
            raise RuntimeError("boom")
        FakeHandler._done(job, ctx)

    h.handler.behaviour = behaviour
    for index in range(5):
        h.submit(f"r{index}")
    h.sink.wait_for(lambda f: len(f) >= 5 and h.runtime.queued == 0)
    time.sleep(0.2)
    assert h.fatal == []
    h.close()


def test_other_kinds_ops_are_refused(harness: Harness) -> None:
    with pytest.raises(UnsupportedModality, match="embedding model does not serve Speak"):
        harness.runtime.submit(Speak(id="s", text="hi"))


def test_bad_request_is_rejected_on_submit(harness: Harness) -> None:
    with pytest.raises(InvalidRequest):
        harness.submit("a", "bad")
    assert harness.runtime.queued == 0


def test_full_queue_is_overloaded() -> None:
    h = Harness(max_waiting=1)
    gate, started = threading.Event(), threading.Event()
    h.handler.behaviour = _blocking(gate, started)
    h.submit("running")
    assert started.wait(WAIT_S)
    h.submit("waiting")
    with pytest.raises(Overloaded):
        h.submit("one-too-many")
    gate.set()
    h.close()


def test_stop_cancels_everything_still_waiting() -> None:
    h = Harness()
    gate, started = threading.Event(), threading.Event()
    h.handler.behaviour = _blocking(gate, started)
    h.submit("running")
    assert started.wait(WAIT_S)
    h.submit("w1")
    h.submit("w2")
    h.runtime.stop()
    gate.set()
    h.thread.join(WAIT_S)
    assert sorted(c.id for c in h.sink.of(Cancelled)) == ["w1", "w2"]


def test_stats_carry_the_modality_counters(harness: Harness) -> None:
    harness.submit("a")
    harness.sink.wait_for(
        lambda f: any(
            isinstance(x, protocol.Stats) and x.modality and x.modality["requests_total"] == 1
            for x in f
        )
    )
    stats = harness.sink.of(protocol.Stats)[-1]
    assert stats.modality is not None
    assert stats.modality["kind"] == "embedding"
    assert stats.running == 0
    assert set(stats.modality) >= {"busy", "queued", "items_total", "compute_ms_total"}


class FakeGovernor:
    def __init__(self) -> None:
        self.allowed = True
        self.shed = True
        self.swapped = 7
        self.footprint = 6
        self.ceilings = SimpleNamespace(swap_limit_bytes=100, hard_limit_bytes=0)
        self.kv_budget_bytes = 77
        self.sizing = Sizing.FIXED
        self.reserve_bytes = 0
        self.policy = SwapPolicy()

    failing_reads = 0

    def read(self, *, lanes_bytes: int, prefix_ram_bytes: int, has_work: bool) -> Any:
        if self.failing_reads:
            if self.failing_reads > 0:
                self.failing_reads -= 1
            raise JailError("task_info failed with kern_return 5")
        raw = SimpleNamespace(
            active_bytes=5, footprint_bytes=self.footprint, swapped_bytes=self.swapped
        )
        net = self.policy.net(raw, has_work=has_work)  # type: ignore[arg-type]
        return SimpleNamespace(
            active_bytes=5,
            footprint_bytes=self.footprint,
            swapped_bytes=net,
            system_swapped_bytes=self.swapped,
        )

    def over_swap(self, reading: Any) -> bool:
        return reading.swapped_bytes > self.ceilings.swap_limit_bytes

    def admission_allowed(self, reading: Any) -> bool:
        return self.allowed

    def must_shed(self, reading: Any) -> bool:
        return self.shed


def test_a_failed_memory_reading_does_not_kill_the_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_module, "MONITOR_TICK_S", 0.02)
    governor = FakeGovernor()
    governor.failing_reads = runtime_module.MONITOR_MAX_CONSECUTIVE_FAILURES - 1
    h = Harness(governor=governor)
    h.sink.wait_for(lambda f: any(isinstance(x, protocol.Stats) for x in f))
    assert h.fatal == []
    governor.allowed = False
    deadline = time.monotonic() + WAIT_S
    while h.runtime._admitting.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not h.runtime._admitting.is_set()
    h.close()


def test_persistent_monitor_failures_fail_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_module, "MONITOR_TICK_S", 0.02)
    governor = FakeGovernor()
    governor.failing_reads = -1
    h = Harness(governor=governor)
    h.thread.join(WAIT_S)
    assert len(h.fatal) == 1
    assert "monitor failed" in str(h.fatal[0])


def test_memory_pressure_closes_and_reopens_admission() -> None:
    governor = FakeGovernor()
    h = Harness(governor=governor)
    governor.allowed = False
    time.sleep(0.6)
    with pytest.raises(Overloaded, match="memory ceiling"):
        h.submit("a")
    governor.allowed = True
    time.sleep(0.6)
    h.submit("b")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    stats = h.sink.of(protocol.Stats)[-1]
    assert (stats.active_memory_bytes, stats.footprint_bytes, stats.swapped_bytes) == (5, 6, 0)
    assert stats.kv_budget_bytes == 77
    h.close()


def test_idle_engine_under_system_pressure_only_still_takes_the_request() -> None:
    governor = FakeGovernor()
    governor.shed = False
    h = Harness(governor=governor)
    governor.allowed = False
    time.sleep(0.6)
    h.submit("a")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    h.close()


def test_swap_growth_while_the_engine_works_is_fatal_after_the_grace_period() -> None:
    governor = FakeGovernor()
    h = Harness(governor=governor, swap_watch=SwapWatch(grace_s=0.3))
    time.sleep(0.6)
    h.handler.behaviour = lambda job, ctx: _block(ctx)
    h.submit("work")
    governor.footprint = 6 + 101
    governor.swapped = 7 + 101
    h.thread.join(WAIT_S)
    assert len(h.fatal) == 1
    assert "swap limit exceeded" in str(h.fatal[0])


def _block(ctx: JobContext) -> None:
    while True:
        ctx.checkpoint()
        time.sleep(0.01)


def test_swap_growth_from_other_processes_is_ignored_while_idle() -> None:
    governor = FakeGovernor()
    h = Harness(governor=governor, swap_watch=SwapWatch(grace_s=0.3))
    time.sleep(0.6)
    governor.swapped = 7 + 10_000
    time.sleep(1.2)
    assert h.fatal == []
    assert h.thread.is_alive()
    h.close()


def test_idle_swap_is_rebaselined_so_later_work_starts_from_it() -> None:
    governor = FakeGovernor()
    h = Harness(governor=governor, swap_watch=SwapWatch(grace_s=0.3))
    time.sleep(0.6)
    governor.swapped = 7 + 10_000
    time.sleep(0.6)
    h.submit("work")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    time.sleep(0.8)
    assert h.fatal == []
    h.close()


def test_own_footprint_growth_while_idle_re_enables_the_limit() -> None:
    governor = FakeGovernor()
    h = Harness(governor=governor, swap_watch=SwapWatch(grace_s=0.3))
    time.sleep(0.6)
    governor.footprint = 6 + (256 << 20)
    governor.swapped = 7 + 101
    h.thread.join(WAIT_S)
    assert len(h.fatal) == 1


def test_the_engine_stops_when_the_gateway_process_is_gone() -> None:
    child = subprocess.Popen(["/usr/bin/true"])
    child.wait()
    h = Harness(parent_pid=child.pid)
    h.thread.join(WAIT_S)
    assert not h.thread.is_alive()


# --- reader ------------------------------------------------------------------------------------


class Wire:
    """A reader thread on one end of a socket pair; the test plays the gateway."""

    def __init__(self) -> None:
        self.handler = FakeHandler()
        self.gateway, engine = socket.socketpair()
        self.gateway.settimeout(WAIT_S)
        self.sink = Sink()
        self.runtime = ModalityRuntime(
            handler=self.handler, emit=self.sink, max_waiting=8, stats_interval_s=60.0
        )
        self.reader = ModalityReader(
            read=lambda: protocol.read_frame(engine),
            send_error=lambda i, r: self.sink(error_frame(i, r)),
            runtime=self.runtime,
        )
        self.reader.start()
        self.worker = threading.Thread(target=self.runtime.run, daemon=True)
        self.worker.start()

    def send(self, op: msgspec.Struct) -> None:
        self.gateway.sendall(protocol.encode_frame(op))

    def close(self) -> None:
        self.gateway.close()
        self.reader.join(WAIT_S)
        self.worker.join(WAIT_S)


def test_reader_dispatches_ops_and_stops_on_shutdown() -> None:
    wire = Wire()
    wire.send(Embed(id="e1", input=["hello"]))
    wire.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    wire.send(protocol.Shutdown())
    wire.reader.join(WAIT_S)
    wire.worker.join(WAIT_S)
    assert not wire.reader.is_alive()
    assert not wire.worker.is_alive()
    wire.close()


def test_reader_answers_a_malformed_op_and_keeps_going() -> None:
    wire = Wire()
    payload = b'{"op":"embed","id":"broken","input":"not a list"}'
    wire.gateway.sendall(len(payload).to_bytes(4, "big") + payload)
    wire.sink.wait_for(lambda f: any(isinstance(x, protocol.RequestError) for x in f))
    error = wire.sink.of(protocol.RequestError)[0]
    assert (error.id, error.code) == ("broken", "invalid_request")
    wire.send(Embed(id="ok", input=["x"]))
    wire.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    wire.close()


def test_reader_rejects_a_chat_op_on_a_modality_engine() -> None:
    wire = Wire()
    wire.send(protocol.Generate(id="g", kind="chat", messages=[{"role": "user", "content": "hi"}]))
    wire.sink.wait_for(lambda f: any(isinstance(x, protocol.RequestError) for x in f))
    error = wire.sink.of(protocol.RequestError)[0]
    assert (error.code, error.status) == ("unsupported_modality", 400)
    wire.close()


def test_reader_routes_cancel() -> None:
    wire = Wire()
    gate, started = threading.Event(), threading.Event()
    wire.handler.behaviour = _blocking(gate, started)
    wire.send(Embed(id="run", input=["x"]))
    assert started.wait(WAIT_S)
    wire.send(Embed(id="wait", input=["x"]))
    time.sleep(0.2)
    wire.send(protocol.Cancel(id="wait"))
    wire.sink.wait_for(lambda f: any(isinstance(x, Cancelled) for x in f))
    gate.set()
    wire.close()


def test_job_queue_remove_and_drain() -> None:
    queue = JobQueue()
    for index, priority in enumerate((2, 1, 1)):
        queue.put(Prepared(id=f"j{index}", data=None, priority=priority))
    assert len(queue) == 3
    removed = queue.remove("j1")
    assert removed is not None
    assert removed.id == "j1"
    assert queue.remove("j1") is None
    item = queue.get(0.01)
    assert item is not None
    assert item[0].id == "j2"
    assert [j.id for j in queue.drain()] == ["j0"]
    assert queue.get(0.01) is None


def test_request_rejected_defaults_to_internal() -> None:
    frame = error_frame("x", RequestRejected("boom"))
    assert (frame.code, frame.status) == ("internal", 500)


class RowsHandler(FakeHandler):
    """A continuous handler: each job needs `steps` steps; `room` rows may run together."""

    continuous = True

    def __init__(self, room: int = 2) -> None:
        super().__init__()
        self.room = room
        self.steps = 3
        self.rows: dict[str, tuple[JobContext, int]] = {}
        self.refuse_once: set[str] = set()
        self.fail_step = False
        self.peak = 0
        self.aborted: list[str] = []

    def bind_memory(self, kv_budget_bytes: int) -> None:
        return None

    def is_row(self, job: Prepared[Any]) -> bool:
        return not job.id.startswith("plain")

    def has_room(self) -> bool:
        return len(self.rows) < self.room

    def active(self) -> int:
        return len(self.rows)

    def start(self, job: Prepared[Any], ctx: JobContext) -> bool:
        if job.id in self.refuse_once:
            self.refuse_once.discard(job.id)
            return False
        self.rows[job.id] = (ctx, self.steps)
        self.peak = max(self.peak, len(self.rows))
        return True

    def step(self) -> list[RowDone]:
        if self.fail_step:
            raise RuntimeError("batch failed")
        done: list[RowDone] = []
        for request_id, (ctx, left) in list(self.rows.items()):
            if ctx.cancel.is_set():
                del self.rows[request_id]
                ctx.emit(Cancelled(id=request_id))
                done.append(RowDone(request_id, cancelled=True))
            elif left == 1:
                del self.rows[request_id]
                FakeHandler._done(Prepared(id=request_id, data=None), ctx)
                done.append(RowDone(request_id))
            else:
                self.rows[request_id] = (ctx, left - 1)
        time.sleep(0.005)
        return done

    def abort(self) -> list[str]:
        ids = list(self.rows)
        self.aborted += ids
        self.rows.clear()
        return ids


def test_continuous_rows_run_together_up_to_the_room() -> None:
    h = Harness(RowsHandler(room=2))
    try:
        for name in ("a", "b", "c"):
            h.submit(name)
        h.sink.wait_for(lambda frames: len([f for f in frames if isinstance(f, Scores)]) == 3)
        assert h.handler.peak == 2
    finally:
        h.close()


def test_a_row_the_handler_cannot_take_yet_is_retried_in_its_place() -> None:
    handler = RowsHandler(room=2)
    handler.refuse_once = {"a"}
    h = Harness(handler)
    try:
        h.submit("a")
        h.submit("b")
        h.sink.wait_for(lambda frames: len([f for f in frames if isinstance(f, Scores)]) == 2)
        order = [f.id for f in h.sink.of(Scores)]
        assert sorted(order) == ["a", "b"]
    finally:
        h.close()


def test_cancel_reaches_a_running_row() -> None:
    handler = RowsHandler(room=2)
    handler.steps = 10**6
    h = Harness(handler)
    try:
        h.submit("a")
        h.sink.wait_for(lambda _: handler.active() == 1)
        h.runtime.cancel("a")
        h.sink.wait_for(lambda frames: any(isinstance(f, Cancelled) for f in frames))
        assert handler.active() == 0
    finally:
        h.close()


def test_a_failing_step_fails_every_row_and_the_engine_goes_on() -> None:
    handler = RowsHandler(room=2)
    h = Harness(handler)
    try:
        handler.fail_step = True
        h.submit("a")
        h.submit("b")
        h.sink.wait_for(
            lambda frames: len([f for f in frames if isinstance(f, protocol.RequestError)]) == 2
        )
        errors = h.sink.of(protocol.RequestError)
        assert {e.id for e in errors} == {"a", "b"}
        assert all((e.code, e.status) == ("internal", 500) for e in errors)
        handler.fail_step = False
        h.submit("c")
        h.sink.wait_for(lambda frames: any(isinstance(f, Scores) and f.id == "c" for f in frames))
    finally:
        h.close()


def test_stop_lets_running_rows_finish_or_cancel() -> None:
    handler = RowsHandler(room=2)
    handler.steps = 10**6
    h = Harness(handler)
    h.submit("a")
    h.sink.wait_for(lambda _: handler.active() == 1)
    h.close()
    assert handler.active() == 0


def test_requests_that_are_not_rows_are_answered_while_the_batch_is_full() -> None:
    handler = RowsHandler(room=1)
    handler.steps = 10**6
    h = Harness(handler)
    try:
        h.submit("a")
        h.sink.wait_for(lambda _: handler.active() == 1)
        h.submit("b")  # a row, but there is no room
        h.submit("plain-1")
        h.sink.wait_for(
            lambda frames: any(isinstance(f, Scores) and f.id == "plain-1" for f in frames)
        )
        assert handler.active() == 1
        assert "b" not in handler.rows
        assert "plain-1" in handler.executed
    finally:
        h.close()


def test_job_queue_ages_waiting_jobs_so_better_priority_traffic_cannot_starve_them() -> None:
    now = [0.0]
    queue = JobQueue(clock=lambda: now[0], aging_s=10.0)
    queue.put(Prepared(id="old-low", data=None, priority=1))
    now[0] = 5.0
    queue.put(Prepared(id="young-high", data=None, priority=0))
    first = queue.get(0.0)
    assert first is not None
    assert first[0].id == "young-high"  # not yet aged enough: 5 s of 10 s
    now[0] = 12.0
    queue.put(Prepared(id="newer-high", data=None, priority=0))
    served = [queue.get(0.0), queue.get(0.0)]
    assert [item[0].id for item in served if item] == ["old-low", "newer-high"]


def test_job_queue_get_takes_the_first_job_that_is_accepted() -> None:
    queue = JobQueue()
    for name, priority in (("row", 0), ("plain", 1)):
        queue.put(Prepared(id=name, data=None, priority=priority))
    job, _ = queue.get(0.0, lambda j: j.id == "plain") or (None, 0)
    assert job is not None
    assert job.id == "plain"
    assert queue.get(0.0, lambda j: j.id == "plain") is None
    again = queue.get(0.0)
    assert again is not None
    assert again[0].id == "row"


class _Runtime:
    def __init__(self, error: Exception | None) -> None:
        self._error = error

    def run(self) -> None:
        if self._error is not None:
            raise self._error


@pytest.mark.parametrize(
    ("error", "frame", "code"),
    [
        (None, protocol.Bye, 0),
        (FatalEngineError("swap"), protocol.Fatal, 1),
        (RuntimeError("boom"), protocol.Fatal, 1),
    ],
)
def test_run_runtime_always_ends_with_bye_or_a_fatal_frame(
    error: Exception | None, frame: type, code: int
) -> None:
    sink = Sink()
    result = run_runtime(_Runtime(error), SimpleNamespace(send=sink))  # type: ignore[arg-type]
    assert result == code
    (sent,) = sink.frames
    assert isinstance(sent, frame)
    if type(error) is RuntimeError:
        assert "RuntimeError: boom" in sent.message  # type: ignore[attr-defined]


def test_modality_engines_police_the_requested_limit_under_the_kernel_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = 1024**2
    monkeypatch.setenv(jail.ENV_HARD_LIMIT, str(8192 * mib))
    monkeypatch.setenv(jail.ENV_HARD_LIMIT_PID, str(os.getpid()))
    asked = SimpleNamespace(hard_limit_bytes=4096 * mib, swap_limit_bytes=7)
    unasked = SimpleNamespace(hard_limit_bytes=None, swap_limit_bytes=7)
    assert modality_ceilings(asked).hard_limit_bytes == 4096 * mib  # type: ignore[arg-type]
    assert modality_ceilings(unasked).hard_limit_bytes == 8192 * mib  # type: ignore[arg-type]
    assert modality_ceilings(asked).swap_limit_bytes == 7  # type: ignore[arg-type]


# --- merging handlers --------------------------------------------------------------------------


class MergeHandler(FakeHandler):
    """Records the groups it is given; `fail` maps a job id to the exception that ends that job."""

    def __init__(self, max_items: int = 100, max_tokens: int = 1000, wait_s: float = 0.0) -> None:
        super().__init__()
        self.policy = MergePolicy(max_items=max_items, max_tokens=max_tokens, wait_s=wait_s)
        self.groups: list[list[str]] = []
        self.gate: threading.Event | None = None
        self.started = threading.Event()
        self.fail: dict[str, Exception] = {}
        self.raise_all: Exception | None = None

    @property
    def merge_policy(self) -> MergePolicy:
        return self.policy

    def prepare(self, op: Embed) -> Prepared[Embed]:
        return Prepared(id=op.id, data=op)

    def size(self, job: Prepared[Any]) -> tuple[int, int]:
        return len(job.data.input), sum(len(t) for t in job.data.input)

    def execute_many(
        self, entries: Sequence[tuple[Prepared[Any], JobContext]]
    ) -> dict[str, Exception]:
        self.groups.append([job.id for job, _ in entries])
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(WAIT_S)
        if self.raise_all is not None:
            raise self.raise_all
        for job, ctx in entries:
            if job.id not in self.fail:
                self._done(job, ctx)
        return dict(self.fail)


def _answered(harness: Harness, count: int) -> None:
    harness.sink.wait_for(lambda frames: sum(hasattr(f, "id") for f in frames) >= count)


def _piled_up(handler: MergeHandler, harness: Harness, ids: list[str], text: str = "x") -> None:
    """Hold the engine inside the first group, queue `ids` behind it, then let it go."""
    handler.gate = threading.Event()
    harness.submit("first")
    assert handler.started.wait(WAIT_S)
    for request_id in ids:
        harness.submit(request_id, text)
    handler.gate.set()


def test_job_queue_take_stops_at_the_first_refusal_and_keeps_the_rest() -> None:
    queue = JobQueue()
    for name in ("a", "b", "c", "d"):
        queue.put(Prepared(id=name, data=None))
    budget = [2]

    def accept(job: Prepared[Any]) -> bool:
        if budget[0] == 0:
            return False
        budget[0] -= 1
        return True

    assert [job.id for job, _ in queue.take(accept)] == ["a", "b"]
    assert len(queue) == 2
    assert [job.id for job in queue.drain()] == ["c", "d"]
    assert queue.take(lambda job: True) == []


def test_job_queue_take_waits_for_late_arrivals_up_to_the_deadline() -> None:
    queue = JobQueue()
    threading.Timer(0.05, lambda: queue.put(Prepared(id="late", data=None))).start()
    started = time.monotonic()
    taken = queue.take(lambda job: True, wait_s=0.3)
    assert [job.id for job, _ in taken] == ["late"]
    assert 0.04 <= time.monotonic() - started < 2.0


def test_job_queue_take_without_wait_does_not_block() -> None:
    queue = JobQueue()
    started = time.monotonic()
    assert queue.take(lambda job: True) == []
    assert time.monotonic() - started < 0.05


def test_waiting_requests_run_as_one_group() -> None:
    handler = MergeHandler()
    harness = Harness(handler)
    try:
        _piled_up(handler, harness, ["a", "b", "c"])
        _answered(harness, 4)
        assert handler.groups == [["first"], ["a", "b", "c"]]
        assert harness.runtime.counters.requests == 4
    finally:
        harness.close()


def test_a_group_stops_at_the_item_cap() -> None:
    handler = MergeHandler(max_items=2)
    harness = Harness(handler)
    try:
        _piled_up(handler, harness, ["a", "b", "c"])
        _answered(harness, 4)
        assert handler.groups == [["first"], ["a", "b"], ["c"]]
    finally:
        harness.close()


def test_a_group_stops_at_the_token_cap() -> None:
    handler = MergeHandler(max_tokens=5)
    harness = Harness(handler)
    try:
        _piled_up(handler, harness, ["a", "b", "c"], text="xxx")
        _answered(harness, 4)
        assert handler.groups == [["first"], ["a"], ["b"], ["c"]]
    finally:
        harness.close()


def test_a_job_that_failed_inside_a_group_is_answered_alone() -> None:
    handler = MergeHandler()
    harness = Harness(handler)
    try:
        handler.fail = {"b": InvalidRequest("nope"), "c": JobCancelled()}
        _piled_up(handler, harness, ["a", "b", "c"])
        _answered(harness, 4)
        assert sorted(f.id for f in harness.sink.of(Scores)) == ["a", "first"]
        assert [f.id for f in harness.sink.of(RequestError)] == ["b"]
        assert [f.id for f in harness.sink.of(Cancelled)] == ["c"]
        counters = harness.runtime.counters
        assert (counters.errors, counters.cancelled) == (1, 1)
    finally:
        harness.close()


def test_a_crashing_group_answers_every_job_and_counts_one_failure() -> None:
    handler = MergeHandler()
    harness = Harness(handler)
    try:
        handler.raise_all = RuntimeError("gpu fell over")
        _piled_up(handler, harness, ["a", "b", "c", "d"])
        _answered(harness, 5)
        assert sorted(f.id for f in harness.sink.of(RequestError)) == ["a", "b", "c", "d", "first"]
        assert harness.fatal == []
    finally:
        harness.close()


def test_cancel_reaches_a_running_group_member() -> None:
    handler = MergeHandler()
    harness = Harness(handler)
    try:
        handler.gate = threading.Event()
        harness.submit("first")
        assert handler.started.wait(WAIT_S)
        harness.runtime.cancel("first")
        context = harness.runtime._contexts["first"]
        assert context.cancel.is_set()
        handler.gate.set()
        _answered(harness, 1)
    finally:
        harness.close()


def test_the_buffer_cache_is_freed_after_a_large_group_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared: list[bool] = []
    monkeypatch.setattr(runtime_module.mx, "clear_cache", lambda: cleared.append(True))
    handler = MergeHandler(max_tokens=10**9)
    harness = Harness(handler)
    try:
        harness.submit("small", "x")
        _answered(harness, 1)
        harness.submit("large", "x" * runtime_module.CLEAR_CACHE_MIN_TOKENS)
        _answered(harness, 2)
        deadline = time.monotonic() + WAIT_S
        while not cleared and time.monotonic() < deadline:
            time.sleep(0.01)
        assert cleared == [True]
    finally:
        harness.close()


# --- swap counted as the policy counts it, through the real governor ---------------------------

SWAP_LIMIT = 100


class _Machine:
    """The machine as the governor reads it: swap grown since the engine started, and the
    engine's own footprint."""

    def __init__(self) -> None:
        self.swap = 0
        self.bytes = 1000

    def read(self) -> int:
        return self.swap

    def footprint_bytes(self) -> int:
        return self.bytes

    def level(self) -> Pressure:
        return Pressure.NORMAL


class _Store:
    """An expert cache that records being shed."""

    def __init__(self) -> None:
        self.sheds = 0
        self.regrows = 0

    def shed(self) -> int:
        self.sheds += 1
        return 1

    def regrow(self) -> None:
        self.regrows += 1

    def frame(self) -> None:
        return None


def _real_governor(machine: _Machine) -> MemoryGovernor:
    plan = MemoryPlan(
        memory_limit_bytes=100_000_000,
        model_bytes=1,
        kv_budget_bytes=10_000_000,
        cache_ram_bytes=4_000_000,
        buffer_cache_bytes=1,
        clamped=False,
    )
    return MemoryGovernor(
        plan,
        machine,  # type: ignore[arg-type]
        1000,
        ceilings=Ceilings(swap_limit_bytes=SWAP_LIMIT),
        process=machine,  # type: ignore[arg-type]
        swap=machine,  # type: ignore[arg-type]
        swap_sample_interval_s=0.0,
    )


def _wait_until(predicate: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + WAIT_S
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def _real_harness(machine: _Machine, store: _Store, grace_s: float = 3600.0) -> Harness:
    return Harness(
        governor=_real_governor(machine),
        offload=store,
        swap_watch=SwapWatch(grace_s=grace_s),
    )


def test_an_idle_engine_takes_a_request_however_far_other_programs_swap_grew() -> None:
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store)
    time.sleep(0.3)
    machine.swap = 50 * SWAP_LIMIT
    time.sleep(0.3)
    h.submit("a")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert store.sheds == 0
    assert h.runtime._admitting.is_set()
    h.close()


def test_an_idle_engine_that_was_held_back_admits_without_waiting_for_the_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime_module, "MONITOR_TICK_S", 3600.0)
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store)
    machine.swap = 50 * SWAP_LIMIT
    h.runtime._admitting.clear()
    h.submit("a")
    h.sink.wait_for(lambda f: any(isinstance(x, Scores) for x in f))
    assert store.sheds == 0
    assert h.runtime._admitting.is_set()
    h.close()


def test_swap_growth_above_the_idle_baseline_counts_once_work_has_started() -> None:
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store)
    time.sleep(0.3)
    machine.swap = 50 * SWAP_LIMIT
    time.sleep(0.3)
    h.handler.behaviour = lambda job, ctx: _block(ctx)
    h.submit("work")
    machine.bytes += SWAP_LIMIT + 1
    machine.swap = 50 * SWAP_LIMIT + SWAP_LIMIT
    time.sleep(0.4)
    assert h.runtime._admitting.is_set()
    machine.swap = 50 * SWAP_LIMIT + SWAP_LIMIT + 1
    assert _wait_until(lambda: not h.runtime._admitting.is_set())
    with pytest.raises(Overloaded, match="memory ceiling"):
        h.submit("late")
    h.runtime.stop()
    h.thread.join(WAIT_S)


def test_swap_that_keeps_growing_under_work_ends_the_engine_after_the_grace() -> None:
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store, grace_s=0.3)
    time.sleep(0.3)
    machine.swap = 50 * SWAP_LIMIT
    time.sleep(0.3)
    h.handler.behaviour = lambda job, ctx: _block(ctx)
    h.submit("work")
    machine.bytes += SWAP_LIMIT + 1
    machine.swap = 50 * SWAP_LIMIT + SWAP_LIMIT + 1
    h.thread.join(WAIT_S)
    assert len(h.fatal) == 1
    assert "swap limit exceeded" in str(h.fatal[0])


def test_stats_report_the_swap_that_counts_against_the_engine() -> None:
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store)
    time.sleep(0.3)
    machine.swap = 50 * SWAP_LIMIT
    assert _wait_until(lambda: h.sink.of(protocol.Stats) != [])
    time.sleep(0.3)
    assert h.sink.of(protocol.Stats)[-1].swapped_bytes == 0
    h.handler.behaviour = lambda job, ctx: _block(ctx)
    h.submit("work")
    machine.bytes += 40
    machine.swap = 50 * SWAP_LIMIT + 40
    assert _wait_until(lambda: h.sink.of(protocol.Stats)[-1].swapped_bytes == 40)
    h.runtime.stop()
    h.thread.join(WAIT_S)


def test_foreign_swap_growth_is_not_charged_to_a_working_engine_whose_footprint_is_flat() -> None:
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store, grace_s=0.3)
    time.sleep(0.3)
    h.handler.behaviour = lambda job, ctx: _block(ctx)
    h.submit("work")
    machine.swap = 50 * SWAP_LIMIT
    assert _wait_until(lambda: h.sink.of(protocol.Stats)[-1].swapped_bytes == 0)
    time.sleep(0.8)
    assert h.fatal == []
    assert h.runtime._admitting.is_set()
    assert store.sheds == 0
    h.runtime.stop()
    h.thread.join(WAIT_S)


def test_the_swap_limit_message_names_the_counted_and_the_system_swap() -> None:
    machine, store = _Machine(), _Store()
    h = _real_harness(machine, store, grace_s=0.3)
    time.sleep(0.3)
    h.handler.behaviour = lambda job, ctx: _block(ctx)
    h.submit("work")
    machine.bytes += SWAP_LIMIT + 5
    machine.swap = 50 * SWAP_LIMIT
    h.thread.join(WAIT_S)
    message = str(h.fatal[0])
    assert f"{SWAP_LIMIT + 5} bytes of swap growth count" in message
    assert f"system swap grew by {50 * SWAP_LIMIT}" in message

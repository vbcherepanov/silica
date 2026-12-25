"""Failure scenarios found in review: shutdown, duplicates, swap, outbox, seeds, fatal frames."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import msgspec
import pytest

from silica_engine import protocol
from silica_engine.app import EXIT_FATAL, EXIT_OK, run_scheduler
from silica_engine.batching import PhasedBatchGenerator
from silica_engine.config import EngineConfig
from silica_engine.errors import ShuttingDown
from silica_engine.memory import (
    Ceilings,
    MemoryGovernor,
    MemoryPlan,
    Peaks,
    PeakWindow,
    Pressure,
    Reading,
    Verdict,
)
from silica_engine.prefix_cache import BLOCK_TOKENS, PrefixCache
from silica_engine.sampling import SamplerFactory, SamplingDefaults, SeededSampler
from silica_engine.scheduler import (
    FatalEngineError,
    Lane,
    Scheduler,
    SeqState,
    Submission,
)
from silica_engine.server import Outbox, RequestReader

pytestmark = pytest.mark.model


class Recorder:
    def __init__(self) -> None:
        self.events: list[msgspec.Struct] = []

    def __call__(self, event: msgspec.Struct) -> None:
        self.events.append(event)


class RoomGovernor:
    """A governor that leaves `room` bytes for copying a state out of a lane."""

    def __init__(self, room: int) -> None:
        self.room = room
        self.passes: list[int] = []

    def read(self, **_: Any) -> Any:
        return None

    def open_window(self) -> PeakWindow:
        return PeakWindow()

    def close_window(self, window: PeakWindow) -> Peaks:
        return window.peaks

    def extract_room_bytes(self, _reading: Any, _projected: Any, pass_bytes: int = 0) -> int:
        self.passes.append(pass_bytes)
        return self.room

    def entry_bytes(self, tokens: int) -> int:
        return tokens

    def prefill_activation_bytes(self, tokens: int) -> int:
        return tokens

    def lane_cost_bytes(self, *_: Any) -> int:
        return 0


@pytest.fixture
def build(model_path: Path, tokenizer: Any) -> Callable[..., tuple[Scheduler, Recorder]]:
    def make(governor: Any = None) -> tuple[Scheduler, Recorder]:
        emitted = Recorder()
        scheduler = Scheduler(
            model=None,
            tokenizer=tokenizer,
            config=EngineConfig(model=model_path, socket=Path("unused.sock")),
            governor=governor,
            cache=PrefixCache(
                ram_cap_bytes=0, min_tokens=BLOCK_TOKENS, disk_dir=None, disk_cap_bytes=0
            ),
            samplers=SamplerFactory(SamplingDefaults(), len(tokenizer)),
            emit=emitted,
            prefill_tokens_per_s=1000.0,
        )
        return scheduler, emitted

    return make


def submission(request_id: str = "r1", **fields: Any) -> Submission:
    values: dict[str, Any] = {
        "id": request_id,
        "tokens": [1, 2, 3],
        "max_tokens": 4,
        "initial_state": "normal",
        "parse_markers": False,
        "echo_text": None,
        "sampling": None,
        "stop": [],
        "tools": None,
        "logprobs": False,
        "top_logprobs": 0,
        "priority": 0,
        "arrived": time.monotonic(),
    }
    values.update(fields)
    return Submission(**values)


# --- duplicate ids -------------------------------------------------------------------------------


def test_a_duplicate_request_id_is_rejected_and_the_first_one_is_untouched(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, emitted = build()
    scheduler.submit(submission("same"))
    scheduler.submit(submission("same"))
    scheduler._drain_inbox()
    assert len(scheduler._waiting) == 1
    (error,) = emitted.events
    assert isinstance(error, protocol.RequestError)
    assert (error.id, error.code) == ("same", "invalid_request")
    assert scheduler.backlog == 1


# --- cancel before generate ----------------------------------------------------------------------


def test_a_cancel_that_arrives_before_its_generate_drops_the_request(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, emitted = build()
    scheduler.cancel("early")
    scheduler.submit(submission("early"))
    scheduler._drain_inbox()
    (step,) = emitted.events
    assert isinstance(step, protocol.Step)
    assert [(d.id, d.fin) for d in step.d] == [("early", "cancelled")]
    assert not scheduler._by_id
    assert scheduler.backlog == 0
    # The cancel is spent: the same id may be used again.
    scheduler.submit(submission("early"))
    scheduler._drain_inbox()
    assert "early" in scheduler._by_id


def test_a_cancel_for_another_id_does_not_touch_a_later_request(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, emitted = build()
    scheduler.cancel("other")
    scheduler.submit(submission("mine"))
    scheduler._drain_inbox()
    assert not emitted.events
    assert "mine" in scheduler._by_id


# --- shutdown ------------------------------------------------------------------------------------


def test_requests_that_arrive_while_stopping_get_a_terminal_frame(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, emitted = build()
    scheduler.stop()
    scheduler.submit(submission("late"))
    scheduler._shutdown()
    (step,) = emitted.events
    assert isinstance(step, protocol.Step)
    assert [(d.id, d.fin) for d in step.d] == [("late", "cancelled")]


def test_the_reader_refuses_generate_once_the_engine_is_stopping(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, _ = build()
    sent = Recorder()
    outbox: Any = type("O", (), {"send": staticmethod(sent)})()
    reader = RequestReader(
        conn=None,  # type: ignore[arg-type]
        outbox=outbox,
        scheduler=scheduler,
        prompts=None,  # type: ignore[arg-type]
        samplers=scheduler._samplers,
        max_waiting=8,
        max_tokens_alone=100,
    )
    scheduler.stop()
    op = protocol.Generate(id="g", kind="chat", messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(ShuttingDown):
        reader._generate(op)
    reader._dispatch(protocol.encode_frame(op)[4:])
    (error,) = sent.events
    assert isinstance(error, protocol.RequestError)
    assert error.code == "shutting_down"


# --- swap limit ------------------------------------------------------------------------------


def _reading(swapped: int, footprint: int = 0) -> Any:
    return type("R", (), {"swapped_bytes": swapped, "footprint_bytes": footprint})()


SWAP_LIMIT = 100


class _Swap:
    """What the machine's swap has grown by, as the governor reads it."""

    def __init__(self) -> None:
        self.growth = 0

    def read(self) -> int:
        return self.growth


class _Pressure:
    def level(self) -> Pressure:
        return Pressure.NORMAL


class _Process:
    """The engine's own footprint, as the governor reads it."""

    def __init__(self, footprint: int) -> None:
        self.footprint = footprint

    def footprint_bytes(self) -> int:
        return self.footprint


def _swap_governor(swap: _Swap, process: _Process | None = None) -> MemoryGovernor:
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
        _Pressure(),  # type: ignore[arg-type]
        1000,
        ceilings=Ceilings(swap_limit_bytes=SWAP_LIMIT),
        process=process,  # type: ignore[arg-type]
        swap=swap,  # type: ignore[arg-type]
        swap_sample_interval_s=0.0,
    )


@pytest.fixture
def swap() -> _Swap:
    return _Swap()


def _balance(scheduler: Scheduler) -> Reading:
    return scheduler._balance_memory()


def test_an_idle_engine_is_not_held_back_or_killed_by_other_programs_swap(
    build: Callable[..., tuple[Scheduler, Recorder]], swap: _Swap
) -> None:
    scheduler, _ = build(_swap_governor(swap))
    scheduler._swap_watch._grace_s = 0.0
    wanted = scheduler._governor.cache_target_bytes(Reading(0, 0, 0, Pressure.NORMAL))
    for growth in (5, 5 * SWAP_LIMIT, 50 * SWAP_LIMIT):
        swap.growth = growth
        reading = _balance(scheduler)
        assert reading.swapped_bytes == 0
        assert scheduler._governor.admission_allowed(reading)
        assert scheduler._governor.cache_target_bytes(reading) == wanted
        assert scheduler._cache._ram_cap == wanted


def test_a_busy_engine_sheds_and_dies_when_swap_keeps_growing(
    build: Callable[..., tuple[Scheduler, Recorder]], swap: _Swap
) -> None:
    scheduler, _ = build(_swap_governor(swap))
    scheduler._swap_watch._grace_s = 0.0
    swap.growth = 5 * SWAP_LIMIT
    _balance(scheduler)
    scheduler._running["x"] = object()  # type: ignore[assignment]
    swap.growth = 5 * SWAP_LIMIT + SWAP_LIMIT
    reading = _balance(scheduler)
    assert not scheduler._governor.must_shed(reading)
    swap.growth = 5 * SWAP_LIMIT + SWAP_LIMIT + 1
    with pytest.raises(FatalEngineError):
        _balance(scheduler)


def test_swap_growth_while_busy_blocks_admission_and_the_cache_as_before(
    build: Callable[..., tuple[Scheduler, Recorder]], swap: _Swap
) -> None:
    scheduler, _ = build(_swap_governor(swap))
    scheduler._swap_watch._grace_s = 3600.0
    scheduler._running["x"] = object()  # type: ignore[assignment]
    _balance(scheduler)
    swap.growth = SWAP_LIMIT + 1
    reading = _balance(scheduler)
    assert reading.swapped_bytes == SWAP_LIMIT + 1
    assert not scheduler._governor.admission_allowed(reading)
    assert scheduler._governor.cache_target_bytes(reading) == 0


def test_a_busy_engine_is_charged_only_for_the_swap_its_own_growth_could_cause(
    build: Callable[..., tuple[Scheduler, Recorder]], swap: _Swap
) -> None:
    process = _Process(10_000)
    scheduler, _ = build(_swap_governor(swap, process))
    scheduler._swap_watch._grace_s = 0.0
    _balance(scheduler)
    scheduler._running["x"] = object()  # type: ignore[assignment]
    swap.growth = 50 * SWAP_LIMIT
    reading = _balance(scheduler)
    assert (reading.swapped_bytes, reading.system_swapped_bytes) == (0, 50 * SWAP_LIMIT)
    assert scheduler._governor.admission_allowed(reading)
    process.footprint += SWAP_LIMIT + 1
    with pytest.raises(FatalEngineError, match=f"{SWAP_LIMIT + 1} bytes of swap growth count"):
        _balance(scheduler)


def test_shedding_for_swap_is_logged_when_it_starts_and_stops_only(
    build: Callable[..., tuple[Scheduler, Recorder]],
    swap: _Swap,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = build(_swap_governor(swap))
    scheduler._swap_watch._grace_s = 3600.0
    events: list[str] = []
    monkeypatch.setattr(
        scheduler._log, "warning", lambda event, **_: events.append(event), raising=False
    )
    scheduler._running["x"] = object()  # type: ignore[assignment]
    _balance(scheduler)
    swap.growth = SWAP_LIMIT + 1
    _balance(scheduler)
    _balance(scheduler)
    assert events == ["swap_shedding_started"]
    del scheduler._running["x"]
    swap.growth = 0
    _balance(scheduler)
    swap.growth = 3
    _balance(scheduler)
    assert events == ["swap_shedding_started", "swap_shedding_stopped"]


# --- seeds across preemption ---------------------------------------------------------------------


def test_rewinding_a_seeded_sampler_repeats_the_dropped_draws() -> None:
    factory = SamplerFactory(SamplingDefaults(), 64)
    sampler = factory.sampler(protocol.Sampling(temperature=1.0, seed=7))
    assert isinstance(sampler, SeededSampler)
    logits = mx.zeros((1, 64))
    first = [int(sampler(logits).item()) for _ in range(6)]
    assert sampler.draws == 6
    sampler.rewind(3)
    again = [int(sampler(logits).item()) for _ in range(3)]
    assert again == first[3:]


class FakeGenerator:
    prompt_cache_nbytes = 0
    lingering = 0

    def release_lingering(self) -> int:
        return 0

    def clear_cache_if_due(self) -> None:
        return None

    def remove(self, uids: list[int], return_prompt_caches: bool = False) -> dict[int, Any]:
        return {}

    def close(self) -> None:
        return None


def test_preemption_rolls_a_seeded_sampler_back_to_the_delivered_tokens(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, _ = build(RoomGovernor(room=1 << 30))
    scheduler.submit(submission("s", sampling=protocol.Sampling(temperature=1.0, seed=3)))
    scheduler._drain_inbox()
    (_, _, seq) = scheduler._waiting.pop()
    sampler = seq.sampler
    assert isinstance(sampler, SeededSampler)
    for _ in range(5):
        sampler(mx.zeros((1, 32)))
    seq.generated = [1, 2, 3, 4]
    lane = Lane(generator=FakeGenerator())  # type: ignore[arg-type]
    seq.lane, seq.uid, seq.state = lane, 0, SeqState.DECODING
    lane.seqs[0] = seq
    scheduler._lanes.append(lane)
    scheduler._running[seq.id] = seq
    scheduler._preempt_one()
    assert sampler.draws == 4


class RecordingGenerator(FakeGenerator):
    def __init__(self) -> None:
        self.asked: list[bool] = []

    def remove(self, uids: list[int], return_prompt_caches: bool = False) -> dict[int, Any]:
        self.asked.append(return_prompt_caches)
        return {}


@pytest.mark.parametrize(("room", "copied"), [(1 << 30, True), (0, False)])
def test_a_preempted_sequence_is_copied_out_only_when_the_memory_has_room(
    build: Callable[..., tuple[Scheduler, Recorder]], room: int, copied: bool
) -> None:
    scheduler, _ = build(RoomGovernor(room=room))
    scheduler.submit(submission("p"))
    scheduler._drain_inbox()
    (_, _, seq) = scheduler._waiting.pop()
    generator = RecordingGenerator()
    lane = Lane(generator=generator)  # type: ignore[arg-type]
    seq.lane, seq.uid, seq.state = lane, 0, SeqState.DECODING
    lane.seqs[0] = seq
    scheduler._lanes.append(lane)
    scheduler._running[seq.id] = seq
    scheduler._preempt_one()
    assert generator.asked == [copied]


class LingeringGenerator(FakeGenerator):
    def __init__(self) -> None:
        self.lingering = 3

    def release_lingering(self) -> int:
        released, self.lingering = self.lingering, 0
        return released


def test_finished_rows_waiting_for_room_are_released_before_the_memory_is_over(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    governor = type(
        "G",
        (),
        {
            "read": lambda self, **_: Reading(0, 0, 0, Pressure.NORMAL),
            "cache_target_bytes": lambda self, _: 0,
            "must_shed": lambda self, _: True,
            "assess": lambda self, _: Verdict.OK,
            "ceilings": type("C", (), {"swap_limit_bytes": 0})(),
            "over_swap": lambda self, _: False,
        },
    )()
    scheduler, _ = build(governor)
    generator = LingeringGenerator()
    scheduler._lanes.append(Lane(generator=generator))  # type: ignore[arg-type]
    scheduler._balance_memory()
    assert generator.lingering == 0


class FailingGenerator(FakeGenerator):
    def insert(self, *args: Any, **kwargs: Any) -> list[int]:
        raise RuntimeError("cache does not fit")


def test_a_failure_while_starting_a_request_fails_only_that_request(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, emitted = build(_swap_governor(_Swap()))
    cache: Any = type("C", (), {"lookup": staticmethod(lambda tokens: None)})()
    scheduler._cache = cache
    scheduler.submit(submission("bad"))
    scheduler._drain_inbox()
    (_, _, seq) = scheduler._waiting.pop()
    lane = Lane(generator=FailingGenerator())  # type: ignore[arg-type]
    scheduler._lanes.append(lane)
    scheduler._start(seq, lane)
    (step,) = emitted.events
    assert isinstance(step, protocol.Step)
    assert step.d[0].err is not None
    assert step.d[0].fin == "error"
    assert not scheduler._running
    assert not scheduler._lanes


# --- outbox --------------------------------------------------------------------------------------


def test_a_stalled_reader_breaks_the_connection_instead_of_growing_the_queue() -> None:
    ours, theirs = socket.socketpair()
    ours.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    outbox = Outbox(ours, max_queued_bytes=64 * 1024)
    outbox.start()
    frame = protocol.Fatal(message="x" * 4096)
    for _ in range(200):
        outbox.send(frame)
    assert outbox.queued_bytes <= 64 * 1024 + 8192
    before = outbox.queued_bytes
    outbox.send(frame)
    assert outbox.queued_bytes <= before
    theirs.settimeout(2.0)
    drained = 0
    try:
        while chunk := theirs.recv(65536):
            drained += len(chunk)
    except OSError:
        pass
    assert drained < 200 * 4096
    theirs.close()
    ours.close()


def test_a_healthy_outbox_delivers_everything() -> None:
    ours, theirs = socket.socketpair()
    outbox = Outbox(ours, max_queued_bytes=1 << 20)
    outbox.start()
    for index in range(50):
        outbox.send(protocol.Fatal(message=f"m{index}"))
    outbox.close(2.0)
    ours.shutdown(socket.SHUT_WR)
    received = b""
    while chunk := theirs.recv(65536):
        received += chunk
    assert received.count(b"m4") >= 1
    assert outbox.queued_bytes == 0


# --- fatal frame ---------------------------------------------------------------------------------


class RaisingScheduler:
    def __init__(self, error: BaseException | None) -> None:
        self._error = error

    def run(self) -> None:
        if self._error is not None:
            raise self._error


def test_an_unexpected_error_in_the_loop_ends_with_a_fatal_frame() -> None:
    sent = Recorder()
    closed: list[bool] = []
    outbox: Any = type("O", (), {"send": staticmethod(sent)})()
    code = run_scheduler(
        RaisingScheduler(RuntimeError("Metal out of memory")),  # type: ignore[arg-type]
        outbox,
        close_cache=lambda: closed.append(True),
    )
    assert code == EXIT_FATAL
    (fatal,) = sent.events
    assert isinstance(fatal, protocol.Fatal)
    assert "Metal out of memory" in fatal.message
    assert closed == [True]


def test_a_clean_stop_sends_no_fatal_frame() -> None:
    sent = Recorder()
    outbox: Any = type("O", (), {"send": staticmethod(sent)})()
    code = run_scheduler(
        RaisingScheduler(None),  # type: ignore[arg-type]
        outbox,
        close_cache=lambda: None,
    )
    assert code == EXIT_OK
    assert sent.events == []


class SegmentGenerator(PhasedBatchGenerator):
    """A lane that only records what it is asked to prefill."""

    def __init__(self) -> None:
        self.started: list[list[list[int]]] = []
        self._old_wired_limit = None

    @property
    def lingering(self) -> int:  # type: ignore[override]
        return 0

    @property
    def prompt_cache_nbytes(self) -> int:  # type: ignore[override]
        return 0

    def insert_segments(self, segments: list[list[list[int]]], **_: Any) -> list[int]:
        self.started.extend(segments)
        return [len(self.started) - 1]

    def insert(self, prompts: list[list[int]], **_: Any) -> list[int]:
        self.started.extend([prompt] for prompt in prompts)
        return [len(self.started) - 1]


class AmpleGovernor(RoomGovernor):
    kv_budget_bytes = 1 << 40

    def admission_allowed(self, _: Any) -> bool:
        return True


SHARED = list(range(1000, 1400))


def _shared_scheduler(
    build: Callable[..., tuple[Scheduler, Recorder]], tails: list[int]
) -> tuple[Scheduler, SegmentGenerator]:
    scheduler, _ = build(AmpleGovernor(room=1 << 30))
    scheduler._cache.set_ram_cap(1 << 40)
    generator = SegmentGenerator()
    scheduler._open_lane = lambda: Lane(generator=generator)  # type: ignore[method-assign]
    for index, tail in enumerate(tails):
        scheduler.submit(submission(f"s{index}", tokens=[*SHARED, tail, tail + 1]))
    scheduler._drain_inbox()
    return scheduler, generator


def test_requests_that_share_a_prefix_wait_for_the_first_to_prefill_it(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, generator = _shared_scheduler(build, [7, 8, 9])
    scheduler._admit(_reading(0))
    assert len(generator.started) == 1
    leader = scheduler._running["s0"]
    assert leader.checkpoint_at == len(SHARED)
    assert [len(segment) for segment in generator.started[0]] == [len(SHARED), 2]
    assert len(scheduler._waiting) == 2
    # Once the leader has kept the state of the shared part, the others start.
    leader.checkpoint_at = 0
    scheduler._admit(_reading(0))
    assert len(generator.started) == 3
    assert not scheduler._waiting


def test_followers_start_on_their_own_when_the_leader_goes_away(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, generator = _shared_scheduler(build, [7, 8])
    scheduler._admit(_reading(0))
    assert len(generator.started) == 1
    del scheduler._running["s0"]
    scheduler._admit(_reading(0))
    assert len(generator.started) == 2


def test_requests_with_nothing_in_common_do_not_wait(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, generator = _shared_scheduler(build, [7])
    scheduler.submit(submission("other", tokens=list(range(5000, 5400))))
    scheduler._drain_inbox()
    scheduler._admit(_reading(0))
    assert len(generator.started) == 2


def test_identical_prompts_keep_two_tokens_behind_the_shared_checkpoint(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, _ = build(AmpleGovernor(room=1 << 30))
    scheduler._cache.set_ram_cap(1 << 40)
    generator = SegmentGenerator()
    scheduler._open_lane = lambda: Lane(generator=generator)  # type: ignore[method-assign]
    for index in range(3):
        scheduler.submit(submission(f"i{index}", tokens=list(SHARED)))
    scheduler._drain_inbox()
    scheduler._admit(_reading(0))
    leader = scheduler._running["i0"]
    # With only the last token behind the checkpoint, the prompt would be processed in one pass
    # and no state of exactly `checkpoint_at` tokens would exist.
    assert leader.checkpoint_at == len(SHARED) - 2
    assert [len(segment) for segment in generator.started[0]] == [len(SHARED) - 2, 2]


class _Layer:
    def __init__(self, offset: int) -> None:
        self.offset = offset


class _CopyingGenerator(FakeGenerator):
    def __init__(self, offset: int) -> None:
        self.offset = offset

    def extract_cache(self, uids: list[int]) -> dict[int, Any]:
        return {uid: ([_Layer(self.offset)], []) for uid in uids}


@pytest.mark.parametrize(("held", "kept"), [(BLOCK_TOKENS, 1), (BLOCK_TOKENS + 1, 0)])
def test_a_checkpoint_is_only_kept_from_a_row_that_holds_exactly_its_tokens(
    build: Callable[..., tuple[Scheduler, Recorder]], held: int, kept: int, monkeypatch: Any
) -> None:
    scheduler, _ = build(AmpleGovernor(room=1 << 30))
    scheduler._cache.set_ram_cap(1 << 40)
    scheduler._extract_room = 1 << 40
    inserted: list[list[int]] = []
    monkeypatch.setattr("silica_engine.scheduler.detach", lambda layer: None)
    monkeypatch.setattr(scheduler._cache, "insert", lambda tokens, layers: inserted.append(tokens))
    scheduler.submit(submission("c", tokens=list(range(BLOCK_TOKENS * 2))))
    scheduler._drain_inbox()
    (_, _, seq) = scheduler._waiting.pop()
    lane = Lane(generator=_CopyingGenerator(held))  # type: ignore[arg-type]
    seq.uid, seq.checkpoint_at = 0, BLOCK_TOKENS
    scheduler._save_checkpoint(lane, seq)
    assert len(inserted) == kept
    assert seq.checkpoint_at == 0


class _FlushingGenerator(FakeGenerator):
    """A lane with finished rows that need `steps` decode steps before there is room."""

    early_sink = None

    def __init__(self, steps: int) -> None:
        self.pending = steps
        self.decodes = 0
        self.released = 0

    @property
    def lingering(self) -> int:  # type: ignore[override]
        return self.pending

    def decode(self) -> list[Any]:
        self.decodes += 1
        self.pending = max(self.pending - 1, 0)
        return []

    def release_lingering(self) -> int:
        released, self.pending = self.pending, 0
        self.released += released
        return released


def test_shutdown_flushes_every_lane_before_it_gives_up_anyones_rows(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    scheduler, _ = build(RoomGovernor(room=1 << 30))
    first, second = _FlushingGenerator(1), _FlushingGenerator(3)
    for generator in (first, second):
        scheduler._lanes.append(Lane(generator=generator))  # type: ignore[arg-type]
    scheduler._flush_lingering()
    assert (first.decodes, second.decodes) == (1, 3)
    assert first.released == second.released == 0
    assert not scheduler._lanes


class _SteppingGenerator(FakeGenerator):
    early_sink = None
    prefill_batch_size = 4
    prefill_step_size = 100

    def decode(self) -> list[Any]:
        return []


def test_the_copy_room_is_asked_with_the_prompt_pass_of_the_same_step(
    build: Callable[..., tuple[Scheduler, Recorder]],
) -> None:
    governor = RoomGovernor(room=1000)
    scheduler, _ = build(governor)
    scheduler.submit(submission("p"))
    scheduler._drain_inbox()
    (_, _, seq) = scheduler._waiting.pop()
    seq.state = SeqState.PREFILL
    lane = Lane(generator=_SteppingGenerator())  # type: ignore[arg-type]
    lane.seqs[0] = seq
    scheduler._decode_phase(lane, [])
    # One row prefilling, a chunk of 100 tokens at one byte a token.
    assert governor.passes == [100]
    assert scheduler._extract_room == 1000
    seq.state = SeqState.DECODING
    scheduler._decode_phase(lane, [])
    assert governor.passes == [100, 0]

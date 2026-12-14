"""The scheduler never lets the process footprint reach its hard limit, whatever is submitted.

The machine here is a model of the 8B scenario that was killed by the kernel: 40 prompts of
3500 tokens against a 19.3 GB hard limit. Nothing runs on the GPU; the generators account for
the memory a real lane would hold and for the transients of its operations, and a footprint
above the hard limit is the kernel's SIGKILL.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import msgspec
import pytest

from silica_engine import protocol
from silica_engine.config import EngineConfig
from silica_engine.memory import (
    STREAM_LAYER_COPIES,
    Ceilings,
    DeviceMemory,
    MemoryGovernor,
    MemoryPlan,
    Pressure,
    ProcessCosts,
    padded_tokens,
    plan_memory,
)
from silica_engine.prefix_cache import PrefixCache
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.scheduler import Lane, Scheduler, Submission

pytestmark = pytest.mark.model

GIB: Final = 1024**3
HARD_LIMIT: Final = 19_333_644_288
MODEL_BYTES: Final = 4_607_731_712
# Interpreter, MLX runtime and tokenizers on top of the weights, measured once the engine is idle.
BASELINE: Final = MODEL_BYTES + int(1.3 * GIB)
KV_PER_TOKEN: Final = 147_456
KV_LAYERS: Final = 36
ACTIVATION_PER_TOKEN: Final = 300_000
PROMPT_TOKENS: Final = 3500
NEW_TOKENS: Final = 128
REQUESTS: Final = 40
PREFILL_RATE: Final = 457.0
TOKEN: Final = 100


class Killed(AssertionError):
    """The kernel's SIGKILL: the footprint crossed the hard limit."""


class Machine:
    def __init__(self, hard: int, buffer_cache: int) -> None:
        self.hard = hard
        self.buffer_cache = buffer_cache
        self.lanes: list[Generator] = []
        self.cache: PrefixCache | None = None
        self.peak = 0
        self.kills = 0
        self.peak_batch_tokens = 0

    def footprint(self, extra: int = 0) -> int:
        lanes = sum(lane.kv_bytes for lane in self.lanes)
        prefix = self.cache.ram_bytes if self.cache is not None else 0
        return BASELINE + self.buffer_cache + lanes + prefix + extra

    def spike(self, extra: int) -> None:
        value = self.footprint(extra)
        self.peak = max(self.peak, value)
        if value > self.hard:
            self.kills += 1
            raise Killed(f"footprint {value} is above the hard limit {self.hard}")

    def stream_transient(self, lane_bytes: int) -> int:
        return STREAM_LAYER_COPIES * -(-lane_bytes // KV_LAYERS)


@dataclass(slots=True)
class Row:
    uid: int
    prompt: int
    max_tokens: int
    processed: int = 0
    generated: int = 0

    @property
    def held(self) -> int:
        return self.processed + self.generated

    @property
    def decoding(self) -> bool:
        return self.processed >= self.prompt


@dataclass(slots=True)
class Layer:
    nbytes: int

    @property
    def state(self) -> tuple[()]:
        return ()

    def is_trimmable(self) -> bool:
        return False


@dataclass(slots=True)
class Reply:
    uid: int
    token: int = TOKEN
    finish_reason: str | None = None
    logprobs: Any = None
    prompt_cache: list[Layer] = field(default_factory=list)
    all_tokens: list[int] | None = None
    progress: tuple[int, int] = (0, 0)
    end_of_prompt: bool = False


class Generator:
    """A lane that costs what a real one would, with every operation accounted layer by layer."""

    def __init__(self, machine: Machine, prefill_batch_size: int) -> None:
        self.machine = machine
        self.rows: dict[int, Row] = {}
        self.queue: list[int] = []
        self.prefill_batch_size = prefill_batch_size
        self.prefill_step_size = 32
        self.state_gate: Callable[[int], bool] | None = None
        self.uids = 0

    @property
    def kv_bytes(self) -> int:
        longest = max((row.held for row in self.rows.values() if row.processed), default=0)
        started = sum(1 for row in self.rows.values() if row.processed)
        return started * padded_tokens(longest) * KV_PER_TOKEN if longest else 0

    @property
    def prompt_cache_nbytes(self) -> int:
        return self.kv_bytes

    def clear_cache_if_due(self) -> None:
        return None

    def insert(self, prompts: list[list[int]], **options: Any) -> list[int]:
        (prompt,) = prompts
        self.uids += 1
        row = Row(self.uids, len(prompt), options["max_tokens"][0])
        self.rows[row.uid] = row
        self.queue.append(row.uid)
        return [row.uid]

    def prefill(self) -> list[Reply]:
        active = [self.rows[uid] for uid in self.queue[: self.prefill_batch_size]]
        tokens = 0
        replies: list[Reply] = []
        for row in active:
            step = min(row.prompt - row.processed, self.prefill_step_size)
            row.processed += step
            tokens += step
            replies.append(
                Reply(row.uid, progress=(row.processed, row.prompt), end_of_prompt=row.decoding)
            )
        self.machine.peak_batch_tokens = max(self.machine.peak_batch_tokens, tokens)
        self.machine.spike(tokens * ACTIVATION_PER_TOKEN)
        self.queue = [uid for uid in self.queue if not self.rows[uid].decoding]
        return replies

    def decode(self) -> list[Reply]:
        replies: list[Reply] = []
        extracted = 0
        finished: list[int] = []
        lane_bytes = self.kv_bytes
        for row in [r for r in self.rows.values() if r.decoding]:
            row.generated += 1
            done = row.generated >= row.max_tokens
            reply = Reply(row.uid, finish_reason="length" if done else None)
            if done:
                finished.append(row.uid)
                reply.all_tokens = list(range(row.held))
                if self.state_gate is None or self.state_gate(row.held):
                    entry = row.held * KV_PER_TOKEN
                    extracted += entry
                    reply.prompt_cache = [Layer(entry)]
            replies.append(reply)
        if finished:
            self.machine.spike(extracted + self.machine.stream_transient(lane_bytes))
        for uid in finished:
            del self.rows[uid]
        return replies

    def remove(self, uids: list[int], return_prompt_caches: bool = False) -> dict[int, Any]:
        for uid in uids:
            self.rows.pop(uid, None)
            if uid in self.queue:
                self.queue.remove(uid)
        return {}

    def close(self) -> None:
        if self in self.machine.lanes:
            self.machine.lanes.remove(self)


class Pressure0:
    def level(self) -> Pressure:
        return Pressure.NORMAL


class Process:
    def __init__(self, machine: Machine) -> None:
        self.machine = machine

    def footprint_bytes(self) -> int:
        return self.machine.footprint()


def _plan() -> MemoryPlan:
    return plan_memory(
        DeviceMemory(total_bytes=48 * GIB, recommended_working_set_bytes=40 * GIB),
        model_bytes=MODEL_BYTES,
        requested_limit=HARD_LIMIT - GIB,
        default_fraction=0.5,
        requested_kv_budget=12 * GIB,
        requested_cache_ram=None,
        cache_ram_fraction=0.30,
    )


def _prompt(seed: int, length: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 100_000) for _ in range(length)]


def _submission(index: int, length: int = PROMPT_TOKENS) -> Submission:
    return Submission(
        id=f"r{index}",
        tokens=_prompt(index, length),
        max_tokens=NEW_TOKENS,
        initial_state="normal",
        parse_markers=False,
        echo_text=None,
        sampling=None,
        stop=[],
        tools=None,
        logprobs=False,
        top_logprobs=0,
        priority=0,
        arrived=time.monotonic(),
    )


class Serve:
    """A scheduler over the modelled machine; `run` submits and waits for every request."""

    def __init__(
        self,
        model_path: Path,
        tokenizer: Any,
        *,
        costs: ProcessCosts | None,
        hard: int = HARD_LIMIT,
    ) -> None:
        plan = _plan()
        self.machine = Machine(hard, plan.buffer_cache_bytes)
        self.governor = MemoryGovernor(
            plan,
            Pressure0(),  # type: ignore[arg-type]
            KV_PER_TOKEN,
            costs=costs,
            ceilings=Ceilings(hard_limit_bytes=hard),
            process=Process(self.machine),  # type: ignore[arg-type]
        )
        self.cache = PrefixCache(
            ram_cap_bytes=plan.cache_ram_bytes, min_tokens=64, disk_dir=None, disk_cap_bytes=0
        )
        self.machine.cache = self.cache
        self.events: list[msgspec.Struct] = []
        config = EngineConfig(model=model_path, socket=Path("unused.sock"), max_num_seqs=32)
        self.scheduler = Scheduler(
            model=None,
            tokenizer=tokenizer,
            config=config,
            governor=self.governor,
            cache=self.cache,
            samplers=SamplerFactory(SamplingDefaults(), len(tokenizer)),
            emit=self.events.append,
            prefill_tokens_per_s=PREFILL_RATE,
        )
        self.scheduler._open_lane = self._open_lane  # type: ignore[method-assign]
        self.failure: BaseException | None = None

    def _open_lane(self) -> Lane:
        generator = Generator(self.machine, self.scheduler._config.prefill_batch_size)
        generator.state_gate = self.scheduler._wants_state
        self.machine.lanes.append(generator)
        lane = Lane(generator=generator)  # type: ignore[arg-type]
        self.scheduler._lanes.append(lane)
        return lane

    def finished(self) -> dict[str, protocol.Delta]:
        done: dict[str, protocol.Delta] = {}
        for event in list(self.events):
            if isinstance(event, protocol.Step):
                for delta in event.d:
                    if delta.fin is not None or delta.err is not None:
                        done[delta.id] = delta
        return done

    def run(self, count: int, timeout_s: float = 60.0) -> dict[str, protocol.Delta]:
        def loop() -> None:
            try:
                self.scheduler.run()
            except BaseException as exc:  # noqa: BLE001 - the test reports what ended the loop
                self.failure = exc

        thread = threading.Thread(target=loop)
        thread.start()
        for index in range(count):
            self.scheduler.submit(_submission(index))
        deadline = time.monotonic() + timeout_s
        while thread.is_alive() and len(self.finished()) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        self.scheduler.stop()
        thread.join(timeout=30.0)
        return self.finished()


def _costs(plan: MemoryPlan) -> ProcessCosts:
    return ProcessCosts(
        baseline_bytes=BASELINE,
        kv_layers=KV_LAYERS,
        activation_bytes_per_token=ACTIVATION_PER_TOKEN,
    )


@pytest.fixture
def serve(model_path: Path, tokenizer: Any) -> Callable[..., Serve]:
    def build(*, costs: bool = True, hard: int = HARD_LIMIT) -> Serve:
        return Serve(model_path, tokenizer, costs=_costs(_plan()) if costs else None, hard=hard)

    return build


def test_forty_long_prompts_complete_and_the_footprint_stays_under_the_hard_limit(
    serve: Callable[..., Serve],
) -> None:
    machine = serve()
    done = machine.run(REQUESTS)
    assert machine.failure is None
    assert machine.machine.kills == 0
    assert len(done) == REQUESTS
    assert {delta.fin for delta in done.values()} == {"length"}
    assert machine.machine.kills == 0
    assert machine.machine.peak <= HARD_LIMIT


def test_the_same_load_without_footprint_accounting_is_killed(serve: Callable[..., Serve]) -> None:
    machine = serve(costs=False)
    machine.run(REQUESTS)
    assert machine.machine.kills > 0


def test_a_lone_long_prompt_is_prefilled_in_passes_bigger_than_the_reserve_alone_allows(
    serve: Callable[..., Serve],
) -> None:
    machine = serve()
    floor = machine.governor.max_prefill_pass_tokens()
    assert floor is not None
    done = machine.run(1)
    assert len(done) == 1
    assert machine.machine.kills == 0
    assert machine.machine.peak_batch_tokens > floor


def test_short_prompts_still_batch_up_to_the_sequence_limit(serve: Callable[..., Serve]) -> None:
    machine = serve()
    peak_running = 0

    def watch() -> None:
        nonlocal peak_running
        while len(machine.finished()) < 128:
            peak_running = max(peak_running, len(machine.scheduler._running))
            time.sleep(0.001)

    for index in range(128):
        machine.scheduler.submit(_submission(index, length=30))
    watcher = threading.Thread(target=watch)
    watcher.start()
    thread = threading.Thread(target=machine.scheduler.run)
    thread.start()
    watcher.join(timeout=60.0)
    machine.scheduler.stop()
    thread.join(timeout=30.0)
    assert len(machine.finished()) == 128
    assert peak_running == 32
    assert machine.machine.kills == 0
    assert machine.machine.peak <= HARD_LIMIT

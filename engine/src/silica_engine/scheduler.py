"""The engine loop: admission, length lanes, continuous batching, preemption.

Sequences decode in batches, and a batch pads every row of its KV cache to the longest
sequence in it. Mixing one 30k-token conversation with thirty short ones would therefore cost
thirty-one times 30k tokens of memory. Lanes solve that: a lane is an independent batch, and a
sequence joins the lane where it wastes the least padding. Lanes take turns on the GPU.

Everything here runs on the engine thread, the only thread that evaluates MLX graphs. Other
threads talk to it through `submit`, `cancel` and `stop`.
"""

from __future__ import annotations

import contextlib
import enum
import heapq
import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, cast

import mlx.core as mx
import msgspec
import numpy as np
from mlx_lm.generate import make_text_state_machine
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache

from silica_engine import log
from silica_engine.batch_memory import detach
from silica_engine.batching import PhasedBatchGenerator
from silica_engine.config import DRAFT_LOOKUP, DRAFT_OFF, EngineConfig
from silica_engine.draft import (
    DraftingGenerator,
    DraftPlan,
    DraftStats,
    PromptLookup,
    view_of,
)
from silica_engine.early_cancel import EarlyCancels
from silica_engine.errors import InvalidRequest
from silica_engine.guided.batch import MAX_STATE_DEFER_STEPS
from silica_engine.guided.guard import Guard
from silica_engine.keepwarm import KeepWarm
from silica_engine.memory import (
    MemoryGovernor,
    PeakWindow,
    Pressure,
    Reading,
    SwapPolicy,
    SwapWatch,
    Verdict,
)
from silica_engine.offload import blocks as offload_blocks
from silica_engine.prefix_cache import PrefixCache, common_prefix
from silica_engine.priority import rank
from silica_engine.prompt import THINKING_INSIDE, THINKING_NONE
from silica_engine.protocol import (
    Delta,
    DeltaError,
    RequestError,
    Sampling,
    Stats,
    Step,
    Timing,
    TokenLogprob,
    TopLogprob,
    Usage,
)
from silica_engine.sampling import LogitsProcessor, Sampler, SamplerFactory, SeededSampler
from silica_engine.textstream import CHANNEL_CONTENT, Chunk, TextPipeline
from silica_engine.thinking import Budget, BudgetProcessor, Markers, markers_of

if TYPE_CHECKING:
    from silica_engine.guided.factory import Compiled
    from silica_engine.guided.lazy import Guides

MIN_PREFILL_CHUNK: Final = 32
# How many requests at the head of the queue keep their cache entries in RAM while the room for
# hits is short: the ones that are admitted next.
HIT_LOOKAHEAD: Final = 16
# Waiting requests that share at least this many leading tokens with a request about to start
# wait for its prefill to reach that point instead of prefilling the same tokens themselves.
MIN_SHARED_PREFIX: Final = 256
# How many waiting requests are compared with the one about to start.
SHARE_LOOKAHEAD: Final = 64
# A prompt is split at its stable prefix only if that saves later requests at least this much.
MIN_CHECKPOINT_TOKENS: Final = 64
MIN_TOKENS_AFTER_CHECKPOINT: Final = 2
MAX_PREFILL_CHUNK: Final = 2048
# Measured on Qwen3-1.7B: a chunk costs about as much as context/50 extra tokens.
PREFILL_CONTEXT_DIVISOR: Final = 32
# A prompt whose remainder after a chunk would be at most this share of the chunk is finished in
# that chunk: a tail chunk of a few tokens costs a whole pass over the weights.
PREFILL_TAIL_SHARE: Final = 0.5
RATE_EMA_ALPHA: Final = 0.3
PREEMPT_COOLDOWN_S: Final = 2.0
BLOCKED_POLL_S: Final = 0.05
MAX_CONSECUTIVE_LANE_FAILURES: Final = 3
# An idle engine keeps gathering requests for at most this many quiet periods.
GATHER_MAX_PERIODS: Final = 8

FIN_STOP: Final = "stop"
FIN_LENGTH: Final = "length"
FIN_TOOL_CALLS: Final = "tool_calls"
FIN_CANCELLED: Final = "cancelled"
FIN_ERROR: Final = "error"


def _as_float(value: Any) -> float:
    return float(value)


class FatalEngineError(RuntimeError):
    """The engine cannot keep serving; the process must exit and be restarted."""


class SeqState(enum.Enum):
    WAITING = "waiting"
    PREFILL = "prefill"
    DECODING = "decoding"


@dataclass(frozen=True, slots=True)
class Submission:
    """A validated request, built on the reader thread."""

    id: str
    tokens: list[int]
    max_tokens: int
    initial_state: str
    parse_markers: bool
    echo_text: str | None
    sampling: Sampling | None
    stop: list[str]
    tools: list[dict[str, Any]] | None
    logprobs: bool
    top_logprobs: int
    priority: int
    arrived: float
    guide: Compiled | None = None
    thinking: str = THINKING_NONE
    stable_prefix: int = 0
    # Tokens the reply may reason before the end of the thinking block is forced; None: no limit.
    thinking_budget: int | None = None
    # Whether the engine derived that budget from the request's length.
    budget_automatic: bool = False


@dataclass(slots=True, eq=False)
class Sequence:
    id: str
    prompt: list[int]
    max_tokens: int
    sampler: Sampler
    logits_processors: list[LogitsProcessor]
    pipeline: TextPipeline
    logprobs: bool
    top_logprobs: int
    priority: int
    order: int
    arrived: float
    echo_text: str | None
    plan: DraftPlan | None = None
    guide: Compiled | None = None
    thinking: str = THINKING_NONE
    guard: Guard | None = None
    thinking_budget: BudgetProcessor | None = None
    budget_limit: int | None = None
    budget_automatic: bool = False
    # The same budget followed in Python over the tokens the sequence emitted: what it forced.
    budget_tally: Budget | None = None
    reasoning_tokens: int = 0
    stable_prefix: int = 0
    checkpoint_at: int = 0
    # Tokens its prompt shares with requests that wait for its prefill to get there; the id of the
    # request this one waits for.
    read_ahead: bool = False
    shared_prefix: int = 0
    leader: str = ""
    generated: list[int] = field(default_factory=list)
    state: SeqState = SeqState.WAITING
    lane: Lane | None = None
    uid: int = -1
    cached_tokens: int = 0
    preemptions: int = 0
    cancelled: bool = False
    prefill_progress: int = 0
    admitted_at: float = 0.0
    queue_s: float = 0.0
    prefill_s: float = 0.0
    prefill_started: float = 0.0
    # Memory peaks while the request runs, for the sizing self-check.
    peak_window: PeakWindow | None = None

    @property
    def length(self) -> int:
        return len(self.prompt) + len(self.generated)

    @property
    def remaining(self) -> int:
        return self.max_tokens - len(self.generated)

    def projected_length(self, reserve: int) -> int:
        return self.length + min(self.remaining, reserve)


@dataclass(slots=True, eq=False)
class Lane:
    generator: PhasedBatchGenerator | DraftingGenerator
    seqs: dict[int, Sequence] = field(default_factory=dict)
    decode_step_s: float = 0.0

    def longest(self, reserve: int) -> int:
        return max((s.projected_length(reserve) for s in self.seqs.values()), default=0)

    @property
    def kv_bytes(self) -> int:
        return int(self.generator.prompt_cache_nbytes)


@dataclass(frozen=True, slots=True)
class _Submit:
    submission: Submission


@dataclass(frozen=True, slots=True)
class _Cancel:
    id: str


@dataclass(frozen=True, slots=True)
class _Stop:
    pass


_Command = _Submit | _Cancel | _Stop


@dataclass(slots=True)
class _Counters:
    prompt_tokens: int = 0
    generation_tokens: int = 0
    steps: int = 0
    preemptions: int = 0
    last_step_ms: float = 0.0


def _tokens_held(layers: list[Any]) -> int | None:
    """How many tokens the attention layers of a copied-out state hold; None when no layer
    counts them (recurrent state only)."""
    for layer in layers:
        offset = getattr(layer, "offset", None)
        if offset is not None:
            return int(offset)
    return None


def _needs_checkpoints(model: Any) -> bool:
    """Whether the model's cache cannot be trimmed (recurrent layers), so that prompt prefixes
    must be kept as states of their own."""
    return model is not None and not can_trim_prompt_cache(make_prompt_cache(model))


class Scheduler:
    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        config: EngineConfig,
        governor: MemoryGovernor,
        cache: PrefixCache,
        samplers: SamplerFactory,
        emit: Callable[[msgspec.Struct], None],
        prefill_tokens_per_s: float,
        guides: Guides | None = None,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._config = config
        self._governor = governor
        self._cache = cache
        self._checkpoints = _needs_checkpoints(model)
        self._offload = offload_blocks.store_of(model)
        self._samplers = samplers
        self._guides = guides
        self._emit = emit
        self._prefill_rate = max(prefill_tokens_per_s, 1.0)
        cache.set_prefill_rate(self._prefill_rate)
        self._machine = make_text_state_machine(tokenizer)
        self._markers = markers_of(tokenizer)
        self._answer_markers = markers_of(tokenizer, with_suffix=False)
        self._stop_tokens = [[token] for token in sorted(tokenizer.eos_token_ids)]
        self._log = log.get("scheduler")

        self._inbox: queue.SimpleQueue[_Command] = queue.SimpleQueue()
        self._backlog = 0
        self._backlog_lock = threading.Lock()

        self._waiting: list[tuple[float, int, Sequence]] = []
        self._running: dict[str, Sequence] = {}
        self._by_id: dict[str, Sequence] = {}
        self._lanes: list[Lane] = []
        self._order = 0
        self._stopping = False
        self._stop_requested = threading.Event()
        self._admit_after = 0.0
        self._lane_failures = 0
        self._decode_debt_s = 0.0
        self._extract_room = 0
        self._last_stats = 0.0
        self._swap_watch = SwapWatch()
        self._swap_policy = SwapPolicy(governor.idle_slack_bytes)
        self._swap_shedding = False
        self._counters = _Counters()
        self._draft_stats = DraftStats()
        self._early_cancels = EarlyCancels()
        self._keep_warm = KeepWarm()

    # --- thread-safe entry points --------------------------------------------------------------

    @property
    def backlog(self) -> int:
        """Sequences accepted but not yet running. Safe to read from any thread."""
        return self._backlog

    def submit(self, submission: Submission) -> None:
        with self._backlog_lock:
            self._backlog += 1
        self._inbox.put(_Submit(submission))

    def cancel(self, sequence_id: str) -> None:
        self._inbox.put(_Cancel(sequence_id))

    @property
    def stopping(self) -> bool:
        """Whether `stop` was called; requests arriving after that are not served."""
        return self._stop_requested.is_set()

    def stop(self) -> None:
        self._stop_requested.set()
        self._inbox.put(_Stop())

    def _backlog_done(self) -> None:
        with self._backlog_lock:
            self._backlog -= 1

    # --- main loop -----------------------------------------------------------------------------

    def run(self) -> None:
        """Serve until `stop` is called.

        Raises FatalEngineError when the GPU keeps failing or the swap limit stays broken.
        """
        while not self._stopping:
            self._drain_inbox()
            if self._stopping:
                break
            self._cache.poll()
            reading = self._balance_memory()
            self._admit(reading)
            deltas: list[Delta] = []
            if self._lanes:
                self._step(deltas)
                self._keep_warm.used()
            elif not self._waiting:
                self._cache.persist_one()
            if deltas:
                self._emit(Step(d=deltas))
            self._report(reading)
        self._shutdown()

    def _drain_inbox(self) -> None:
        if self._running or self._lingering():
            timeout: float | None = None
        elif self._waiting:
            timeout = BLOCKED_POLL_S
        else:
            timeout = self._keep_warm.wait_s(self._config.stats_interval_s)
        quiet_s = self._config.admission_gather_ms / 1000.0
        gather_until: float | None = None
        was_idle = not self._running
        while True:
            try:
                command = (
                    self._inbox.get_nowait()
                    if timeout is None
                    else self._inbox.get(timeout=timeout)
                )
            except queue.Empty:
                if was_idle:
                    self._keep_warm.tick()
                return
            timeout = None
            if isinstance(command, _Submit):
                self._enqueue(command.submission)
                if was_idle and quiet_s > 0:
                    now = time.monotonic()
                    if gather_until is None:
                        gather_until = now + quiet_s * GATHER_MAX_PERIODS
                    remaining = gather_until - now
                    if remaining > 0:
                        timeout = min(quiet_s, remaining)
            elif isinstance(command, _Cancel):
                self._cancel(command.id)
            else:
                self._stopping = True
                return

    def _enqueue(self, sub: Submission) -> None:
        if sub.id in self._by_id:
            self._backlog_done()
            self._log.error("duplicate_request_id", id=sub.id)
            self._emit(
                RequestError(
                    id=sub.id,
                    code=InvalidRequest.code,
                    status=int(InvalidRequest.status),
                    message=f"request id {sub.id!r} is already in use",
                )
            )
            return
        pipeline = TextPipeline(
            self._tokenizer,
            machine=self._machine if sub.parse_markers else None,
            initial_state=sub.initial_state,
            stop=sub.stop,
            tools=sub.tools,
        )
        budget = self._budget_of(sub)
        seq = Sequence(
            id=sub.id,
            prompt=sub.tokens,
            max_tokens=sub.max_tokens,
            sampler=self._samplers.sampler(sub.sampling),
            logits_processors=self._samplers.logits_processors(sub.sampling),
            pipeline=pipeline,
            logprobs=sub.logprobs,
            top_logprobs=sub.top_logprobs,
            priority=sub.priority,
            order=self._order,
            arrived=sub.arrived,
            echo_text=sub.echo_text,
            plan=None if sub.guide is not None else self._draft_plan(sub.sampling),
            guide=sub.guide,
            thinking=sub.thinking,
            budget_limit=budget,
            budget_automatic=budget is not None and sub.budget_automatic,
            stable_prefix=sub.stable_prefix,
        )
        markers = self._budget_markers(seq)
        if budget is not None and markers is not None:
            seq.budget_tally = Budget(budget, markers, inside=sub.thinking == THINKING_INSIDE)
        self._order += 1
        self._by_id[seq.id] = seq
        heapq.heappush(self._waiting, (self._rank(seq), seq.order, seq))
        if self._early_cancels.take(seq.id):
            self._cancel(seq.id)

    def _budget_of(self, sub: Submission) -> int | None:
        """The reasoning budget that applies to `sub`: none for a request that cannot reason (the
        template closed the block, or the model has no such block)."""
        if sub.thinking_budget is None or self._markers is None or sub.thinking == THINKING_NONE:
            return None
        return sub.thinking_budget

    def _budget_markers(self, seq: Sequence) -> Markers | None:
        """The tokens that close the block. A constrained answer takes no newline after them: the
        grammar decides what comes first."""
        return self._markers if seq.guide is None else self._answer_markers

    def _rank(self, seq: Sequence) -> float:
        return rank(seq.priority, seq.arrived, self._config.priority_aging_s)

    def _draft_plan(self, sampling: Sampling | None) -> DraftPlan | None:
        """Whether this request may be decoded with drafts.

        A seeded request promises a reproducible token stream; drafting changes which random
        numbers are drawn, so it is skipped unless the operator opted in. Greedy requests are
        unaffected by the seed.
        """
        if self._config.draft == DRAFT_OFF:
            return None
        view = view_of(self._samplers, sampling)
        seeded = sampling is not None and sampling.seed is not None
        if seeded and not view.greedy and not self._config.draft_seeded:
            return None
        return DraftPlan(view)

    # --- memory --------------------------------------------------------------------------------

    def _lanes_bytes(self) -> int:
        return sum(lane.kv_bytes for lane in self._lanes)

    def _projected_lanes_bytes(self) -> int:
        """What the lanes will hold once every sequence admitted to them has its reserve."""
        reserve = self._config.decode_reserve_tokens
        return sum(
            max(
                self._governor.lane_cost_bytes(len(lane.seqs), lane.longest(reserve)),
                lane.kv_bytes,
            )
            for lane in self._lanes
        )

    def _balance_memory(self) -> Reading:
        reading = self._governor.read(
            lanes_bytes=self._lanes_bytes(), prefix_ram_bytes=self._cache.ram_bytes
        )
        reading = self._net_of_foreign_swap(reading)
        self._cache.set_ram_cap(self._governor.cache_target_bytes(reading))
        if reading.pressure >= Pressure.CRITICAL or self._governor.must_shed(reading):
            if self._offload is not None:
                self._offload.shed()
            mx.clear_cache()
        elif self._offload is not None and reading.pressure < Pressure.WARNING:
            self._offload.regrow()
        self._enforce_swap_limit(reading)
        verdict = self._governor.assess(reading)
        if (verdict is Verdict.PREEMPT or self._governor.must_shed(reading)) and self._release():
            # Rows that only wait to have their state copied out give their memory back first.
            return reading
        # While cache entries are still being written out, memory is already on its way back.
        if (
            verdict is Verdict.PREEMPT
            and self._cache.spills_in_flight == 0
            and len(self._running) > 1
        ):
            self._preempt_one()
        return reading

    def _net_of_foreign_swap(self, reading: Reading) -> Reading:
        """The reading with swap counted as the policy counts it, so that shedding and the fatal
        limit agree: another program's swap growth does not hold an idle engine back."""
        net = self._swap_policy.net(reading, has_work=bool(self._running or self._waiting))
        reading = replace(reading, swapped_bytes=net)
        shedding = self._governor.over_swap(reading)
        if shedding != self._swap_shedding:
            self._swap_shedding = shedding
            self._log.warning(
                "swap_shedding_started" if shedding else "swap_shedding_stopped",
                swapped=net,
                limit=self._governor.ceilings.swap_limit_bytes,
            )
        return reading

    def _enforce_swap_limit(self, reading: Reading) -> None:
        """Caches are dropped as soon as the limit is crossed; if that does not bring the
        process back under it, the only way to give the swap back is to exit."""
        over = self._governor.over_swap(reading)
        if not self._swap_watch.expired(over, time.monotonic()):
            return
        limit = self._governor.ceilings.swap_limit_bytes
        self._log.error("swap_limit_exceeded", swapped=reading.swapped_bytes, limit=limit)
        raise FatalEngineError(
            f"swap limit exceeded: system swap grew by {reading.swapped_bytes} bytes since "
            f"this engine started, the limit is {limit}"
        )

    def _preempt_one(self) -> None:
        lane = max(self._lanes, key=lambda candidate: candidate.kv_bytes)
        victim = max(lane.seqs.values(), key=lambda s: (s.length, s.order))
        self._log.warning("preempt", id=victim.id, tokens=victim.length, lane_bytes=lane.kv_bytes)
        self._detach(victim, persist_now=True)
        if isinstance(victim.sampler, SeededSampler):
            # The token the batch had already sampled is dropped; draw that position again.
            victim.sampler.rewind(len(victim.generated))
        victim.state = SeqState.WAITING
        victim.preemptions += 1
        self._counters.preemptions += 1
        with self._backlog_lock:
            self._backlog += 1
        heapq.heappush(self._waiting, (self._rank(victim), victim.order, victim))
        self._admit_after = time.monotonic() + PREEMPT_COOLDOWN_S

    def _detach(self, seq: Sequence, *, persist_now: bool) -> None:
        """Take a running sequence out of its lane, keeping its KV state in the prefix cache."""
        lane = seq.lane
        if lane is None:
            return
        # The copy of the state is made next to the row it came from, when memory is short: only
        # as much of it as the room allows.
        room = self._governor.extract_room_bytes(
            self._governor.read(
                lanes_bytes=self._lanes_bytes(), prefix_ram_bytes=self._cache.ram_bytes
            ),
            self._projected_lanes_bytes(),
        )
        keep = self._governor.entry_bytes(seq.length) <= room
        removed = lane.generator.remove([seq.uid], return_prompt_caches=keep)
        state, tokens = removed.get(seq.uid, (None, None))
        if state and tokens:
            self._cache.insert(list(tokens), list(state), persist_now=persist_now)
        if seq.state is SeqState.PREFILL:
            seq.prefill_s += time.monotonic() - seq.prefill_started
        del lane.seqs[seq.uid]
        del self._running[seq.id]
        seq.lane = None
        self._close_if_empty(lane)

    def _close_if_empty(self, lane: Lane) -> None:
        if lane.seqs or lane not in self._lanes or lane.generator.lingering:
            return
        self._lanes.remove(lane)
        lane.generator.close()

    # --- admission -----------------------------------------------------------------------------

    def _admit(self, reading: Reading) -> None:
        if self._running and (
            time.monotonic() < self._admit_after or not self._governor.admission_allowed(reading)
        ):
            return
        held: list[tuple[float, int, Sequence]] = []
        try:
            self._admit_waiting(held)
        finally:
            for item in held:
                heapq.heappush(self._waiting, item)

    def _admit_waiting(self, held: list[tuple[float, int, Sequence]]) -> None:
        # What the hits started in this pass take while they are read: the footprint does not show
        # it until the next pass, so it is counted here.
        for _, _, ahead in heapq.nsmallest(HIT_LOOKAHEAD, self._waiting):
            if not ahead.read_ahead and not ahead.cancelled:
                ahead.read_ahead = True
                self._cache.read_ahead(ahead.prompt + ahead.generated)
        loading = 0
        while self._waiting and len(self._running) < self._config.max_num_seqs:
            seq = self._waiting[0][2]
            if seq.cancelled:
                heapq.heappop(self._waiting)
                continue
            if self._follows_leader(seq):
                held.append(heapq.heappop(self._waiting))
                continue
            placed, lane = self._place(seq)
            if not placed:
                return
            cost = self._cache_hit_cost(seq)
            if (
                cost
                and loading + cost > self._load_room()
                and self._running
                and not self._free_load_room(loading + cost)
            ):
                return
            # The sequence's own state is part of the lanes' projected size from now on; only
            # the copy that is read back and merged is extra, and it is gone once merged.
            loading += cost - self._cache.materialize_resident(seq.prompt + seq.generated)
            heapq.heappop(self._waiting)
            self._backlog_done()
            self._start(seq, lane)

    def _follows_leader(self, seq: Sequence) -> bool:
        """Whether `seq` still waits for a running request to prefill the tokens they share."""
        if not seq.leader:
            return False
        leader = self._running.get(seq.leader)
        if leader is not None and leader.checkpoint_at:
            return True
        seq.leader = ""
        return False

    def _share_with_waiting(self, seq: Sequence) -> int:
        """How many leading tokens of `seq` the requests in the queue share with it, when there
        are some and the shared part is worth computing once. Those requests start to wait for
        it (see `_follows_leader`)."""
        mine = np.asarray(seq.prompt, dtype=np.uint32)
        sharing: list[tuple[Sequence, int]] = []
        for _, _, other in heapq.nsmallest(SHARE_LOOKAHEAD, self._waiting):
            if other is seq or other.cancelled or other.leader or other.preemptions:
                continue
            common = common_prefix(mine, np.asarray(other.prompt, dtype=np.uint32))
            if common >= MIN_SHARED_PREFIX:
                sharing.append((other, common))
        if not sharing:
            return 0
        shared = min(common for _, common in sharing)
        for other, _ in sharing:
            other.leader = seq.id
        return shared

    def _place(self, seq: Sequence) -> tuple[bool, Lane | None]:
        """Choose a lane for `seq`. Returns (False, None) when it has to wait for memory."""
        reserve = self._config.decode_reserve_tokens
        governor = self._governor
        own_tokens = seq.projected_length(reserve)
        own_cost = governor.lane_cost_bytes(1, own_tokens)

        join: tuple[int, Lane] | None = None
        # Entries being written to disk keep their RAM until the write is done.
        projected_total = self._cache.spilling_bytes
        for lane in self._lanes:
            longest = lane.longest(reserve)
            current = governor.lane_cost_bytes(len(lane.seqs), longest)
            projected_total += max(current, lane.kv_bytes)
            joined = governor.lane_cost_bytes(len(lane.seqs) + 1, max(longest, own_tokens))
            delta = joined - current
            if join is None or delta < join[0]:
                join = (delta, lane)

        options: list[tuple[int, Lane | None]] = []
        may_open = len(self._lanes) < self._config.max_lanes
        waste_limit = int(self._config.lane_waste_fraction * governor.kv_budget_bytes)
        if join is not None and join[0] - own_cost <= waste_limit:
            options.append(join)
        if may_open:
            options.append((own_cost, None))
        if join is not None and join not in options:
            options.append(join)

        room = governor.kv_budget_bytes - projected_total
        for cost, target in options:
            if cost <= room:
                return True, target
        if not self._running:
            # Validation guarantees a lone sequence fits; nothing else can free memory.
            return True, None
        return False, None

    def _busy_outside(self, generator: DraftingGenerator) -> int:
        """Sequences running or waiting anywhere in the engine except in `generator`."""
        return len(self._running) + len(self._waiting) - generator.active

    def _open_lane(self) -> Lane:
        generator: PhasedBatchGenerator | DraftingGenerator
        if self._config.draft == DRAFT_LOOKUP:
            drafting = DraftingGenerator(
                self._model,
                stop_tokens=self._stop_tokens,
                completion_batch_size=self._config.max_num_seqs,
                prefill_batch_size=self._config.prefill_batch_size,
                sources=PromptLookup,
                busy_elsewhere=lambda: self._busy_outside(drafting),
                stats=self._draft_stats,
            )
            generator = drafting
        else:
            generator = PhasedBatchGenerator(
                self._model,
                stop_tokens=self._stop_tokens,
                completion_batch_size=self._config.max_num_seqs,
                prefill_batch_size=self._config.prefill_batch_size,
            )
        generator.state_gate = self._wants_state
        generator.state_wait = self._could_want_state
        lane = Lane(generator=generator)
        self._lanes.append(lane)
        return lane

    def _wants_state(self, tokens: int) -> bool:
        """Whether the KV state of a sequence that just finished is worth copying out of its
        lane: the prefix cache would keep it, and the copies made in this decode step still
        fit the room reserved for them. A state nobody wants is never materialized."""
        nbytes = self._governor.entry_bytes(tokens)
        if nbytes > self._extract_room or not self._cache.can_take(tokens, nbytes):
            return False
        self._extract_room -= nbytes
        return True

    def _cache_hit_cost(self, seq: Sequence) -> int:
        """Memory that starting `seq` from the cache takes while its state is read and merged."""
        return self._cache.materialize_cost(seq.prompt + seq.generated)

    def _load_room(self) -> int:
        """What the memory leaves for cache hits right now. When the hits do not fit, the request
        waits for sequences to finish: they free the memory."""
        reading = self._governor.read(
            lanes_bytes=self._lanes_bytes(), prefix_ram_bytes=self._cache.ram_bytes
        )
        return self._governor.load_room_bytes(reading, self._projected_lanes_bytes())

    def _free_load_room(self, needed: int) -> bool:
        """Make `needed` bytes of room for cache hits by giving back the RAM copies of cache
        entries that are on disk as well and that no waiting request would use: a hit is worth
        more than a copy nobody is about to ask for. True when the room is there afterwards."""
        if not self._cache.reclaimable_bytes():
            return False
        wanted: set[str] = set()
        for _, _, waiting in heapq.nsmallest(HIT_LOOKAHEAD, self._waiting):
            if not waiting.cancelled:
                wanted |= self._cache.entry_ids(waiting.prompt + waiting.generated)
        if not self._cache.release_ram(needed - self._load_room(), wanted):
            return False
        mx.clear_cache()
        return needed <= self._load_room()

    def _could_want_state(self, tokens: int) -> bool:
        """Whether the state of a sequence that just finished would be kept if the memory had
        room for its copy: it then waits in its lane for a step that has the room."""
        return self._cache.can_take(tokens, self._governor.entry_bytes(tokens))

    def _release(self) -> bool:
        """Drop every finished row that waits in a lane for room to be copied out."""
        released = sum(lane.generator.release_lingering() for lane in self._lanes)
        if released:
            self._log.warning("lingering_released", rows=released)
            mx.clear_cache()
        return released > 0

    def _lingering(self) -> bool:
        return any(lane.generator.lingering for lane in self._lanes)

    def _start(self, seq: Sequence, lane: Lane | None) -> None:
        tokens = seq.prompt + seq.generated
        hit = self._cache.lookup(tokens)
        reused = hit.reused_tokens if hit is not None else 0
        now = time.monotonic()
        if seq.preemptions == 0:
            seq.cached_tokens = reused
            seq.queue_s = now - seq.arrived
            seq.admitted_at = now
            if seq.peak_window is None:
                seq.peak_window = self._governor.open_window()
            self._counters.prompt_tokens += len(seq.prompt)
        if lane is None:
            lane = self._open_lane()
        processors = list(seq.logits_processors)
        if seq.guide is not None and self._guides is not None:
            # A fresh guard follows the tokens already generated, so a restart after a
            # preemption continues the grammar where it left off.
            seq.guard = self._guides.guard(seq.guide, seq.thinking)
            seq.guard.replay(seq.generated)
            processors.append(seq.guard)
        markers = self._budget_markers(seq)
        if seq.budget_limit is not None and markers is not None:
            # Replayed like the guard: a restart after a preemption carries on where it left off.
            seq.thinking_budget = BudgetProcessor(
                seq.budget_limit, markers, inside=seq.thinking == THINKING_INSIDE
            )
            seq.thinking_budget.replay(seq.generated)
            processors.insert(len(seq.logits_processors), seq.thinking_budget)
        options: dict[str, Any] = {
            "max_tokens": [seq.remaining],
            "caches": [hit.cache] if hit is not None else None,
            "all_tokens": [tokens[:reused]],
            "samplers": [seq.sampler],
            "logits_processors": [processors],
        }
        if isinstance(lane.generator, DraftingGenerator):
            options["plans"] = [seq.plan]
        if hit is None and not seq.generated:
            seq.shared_prefix = self._share_with_waiting(seq)
        checkpoint = self._checkpoint_for(seq, lane, reused)
        if seq.shared_prefix and not checkpoint:
            self._release_followers(seq)
        try:
            if checkpoint:
                (uid,) = lane.generator.insert_segments(
                    [[tokens[reused:checkpoint], tokens[checkpoint:]]], **options
                )
            else:
                (uid,) = lane.generator.insert([tokens[reused:]], **options)
        except Exception as exc:  # noqa: BLE001 - a bad cache entry must fail one request only
            self._reject_start(seq, lane, exc)
            return
        seq.uid = uid
        seq.lane = lane
        seq.checkpoint_at = checkpoint
        seq.state = SeqState.PREFILL
        seq.prefill_started = now
        seq.prefill_progress = 0
        lane.seqs[uid] = seq
        self._running[seq.id] = seq

    def _checkpoint_for(self, seq: Sequence, lane: Lane, reused: int) -> int:
        """Where to stop the prefill of `seq` and keep its state, or 0.

        A cache that cannot be trimmed serves a request only if everything in it is a prefix of
        the request, so the state after a finished sequence helps nothing but its own repeat.
        The state after the part of the prompt that the last message does not influence helps
        every request that starts with it: same system prompt, same tools, same earlier turns.
        When the last message is most of the prompt, the state at the end of the prompt is kept
        instead: the request that comes again, or a longer one that starts with it, skips it all."""
        # Two tokens at least stay behind the checkpoint: with only the last one left the prompt
        # is processed in a single pass, and no state of exactly `at` tokens exists to keep.
        last_at = len(seq.prompt) - MIN_TOKENS_AFTER_CHECKPOINT
        at = seq.stable_prefix
        if seq.shared_prefix:
            at = min(max(at, seq.shared_prefix), last_at)
        elif last_at - at > max(at - reused, 0):
            # The last message is the bulk of the prompt (a document, a single long question):
            # the state at the end of the prompt serves its repeat and the turns that extend it,
            # and saves more than the little that comes before the message.
            at = last_at
        if (
            not (self._checkpoints or seq.shared_prefix)
            or seq.generated
            or at < reused + MIN_CHECKPOINT_TOKENS
            or at > last_at
        ):
            return 0
        return at if self._cache.can_take(at, self._governor.entry_bytes(at)) else 0

    def _release_followers(self, seq: Sequence) -> None:
        """The requests that waited for `seq` to prefill their shared tokens start on their own."""
        for _, _, other in self._waiting:
            if other.leader == seq.id:
                other.leader = ""

    def _save_checkpoint(self, lane: Lane, seq: Sequence) -> None:
        """Keep the state of `seq` after the stable prefix of its prompt, now that it is there."""
        at, seq.checkpoint_at = seq.checkpoint_at, 0
        nbytes = self._governor.entry_bytes(at)
        if nbytes > self._extract_room:
            return
        found = lane.generator.extract_cache([seq.uid]).get(seq.uid)
        if found is None:
            return
        layers = list(found[0])
        held = _tokens_held(layers)
        if held is not None and held != at:
            # The row is already past the checkpoint: a state of other length under this key
            # would make a request that reuses it feed some tokens twice.
            self._log.warning("checkpoint_skipped", id=seq.id, wanted=at, held=held)
            return
        for layer in layers:
            detach(layer)
        self._extract_room -= nbytes
        self._cache.insert(seq.prompt[:at], layers)

    def _reject_start(self, seq: Sequence, lane: Lane, exc: Exception) -> None:
        self._log.error("start_failed", id=seq.id, error=f"{type(exc).__name__}: {exc}")
        self._close_if_empty(lane)
        self._by_id.pop(seq.id, None)
        delta = Delta(id=seq.id, err=DeltaError(code="internal", message=f"could not start: {exc}"))
        self._seal(seq, FIN_ERROR, delta)
        self._emit(Step(d=[delta]))

    # --- stepping ------------------------------------------------------------------------------

    def _tune_prefill(self, lane: Lane, decoding: bool) -> None:
        """Size the prefill chunk by time, not tokens.

        A long prompt must not freeze streams that are already decoding, and a single GPU
        command buffer that runs for seconds gets killed by the macOS GPU watchdog. Every
        chunk also pays a cost proportional to the context already processed, so the chunk
        grows with the context: tiny chunks on a long prompt would spend most of the time
        on that overhead.
        """
        prefilling = [s for s in lane.seqs.values() if s.state is SeqState.PREFILL]
        if not prefilling:
            return
        pass_tokens = self._governor.prefill_pass_tokens(
            self._governor.read(
                lanes_bytes=self._lanes_bytes(), prefix_ram_bytes=self._cache.ram_bytes
            ),
            self._projected_lanes_bytes(),
        )
        row_limit = self._config.prefill_batch_size
        if pass_tokens is not None:
            # Activations of a pass grow with rows times chunk: the memory reserved for them
            # bounds that product, first by fewer rows joining, then by a shorter chunk.
            row_limit = max(1, min(row_limit, pass_tokens // MIN_PREFILL_CHUNK))
        lane.generator.prefill_batch_size = row_limit
        rows = min(len(prefilling), row_limit)
        per_second = self._prefill_rate / rows
        budget_ms = (
            self._config.max_decode_stall_ms if decoding else self._config.max_prefill_chunk_ms
        )
        context = max(s.prefill_progress + s.cached_tokens for s in prefilling)
        floor = max(MIN_PREFILL_CHUNK, context // PREFILL_CONTEXT_DIVISOR)
        ceiling = max(
            MIN_PREFILL_CHUNK,
            min(MAX_PREFILL_CHUNK, int(per_second * self._config.max_prefill_chunk_ms / 1000.0)),
        )
        chunk = min(max(floor, int(per_second * budget_ms / 1000.0)), ceiling)
        remaining = max(s.length - s.cached_tokens - s.prefill_progress - 1 for s in prefilling)
        if chunk < remaining <= chunk * (1.0 + PREFILL_TAIL_SHARE):
            chunk = min(remaining, MAX_PREFILL_CHUNK)
        if pass_tokens is not None:
            chunk = max(1, min(chunk, pass_tokens // rows))
        lane.generator.prefill_step_size = chunk

    def _step(self, deltas: list[Delta]) -> None:
        decoding = any(s.state is SeqState.DECODING for s in self._running.values())
        if not decoding:
            self._decode_debt_s = 0.0
        for turn, lane in enumerate(list(self._lanes)):
            if turn > 0:
                # The memory moved while the previous lane ran: read it again before this chunk.
                self._balance_memory()
            if lane not in self._lanes:
                continue
            prefill_only = all(s.state is SeqState.PREFILL for s in lane.seqs.values())
            if prefill_only and decoding and self._decode_debt_s > 0:
                # Streams that are already producing text get their share of the GPU first.
                continue
            self._tune_prefill(lane, decoding)
            try:
                decode_s, generation_responses = self._decode_phase(lane, deltas)
                if not lane.seqs:
                    self._close_if_empty(lane)
                    continue
                started = time.perf_counter()
                prompt_responses = lane.generator.prefill()
                prefill_s = time.perf_counter() - started
            except Exception as exc:  # noqa: BLE001 - a GPU failure must not take down other lanes
                self._fail_lane(lane, exc, deltas)
                continue
            elapsed = decode_s + prefill_s
            self._lane_failures = 0
            self._counters.steps += 1
            self._counters.last_step_ms = elapsed * 1000.0
            if prefill_only and decoding:
                share = self._config.prefill_share
                self._decode_debt_s += elapsed * (1.0 - share) / share
            elif generation_responses:
                self._decode_debt_s = max(0.0, self._decode_debt_s - elapsed)
            prefilled = self._on_prompt_progress(lane, prompt_responses)
            self._update_rates(lane, decode_s, prefill_s, prefilled, bool(generation_responses))
            self._close_if_empty(lane)

    def _decode_phase(self, lane: Lane, deltas: list[Delta]) -> tuple[float, list[Any]]:
        """Decode, then write the tokens out before the lane spends time on prompts."""
        # The prompt pass that follows this decode step was sized against the same headroom, and
        # copies made now stay: they take what that pass leaves.
        generator = lane.generator
        prefilling = sum(1 for s in lane.seqs.values() if s.state is SeqState.PREFILL)
        planned = 0
        if prefilling:
            rows = min(prefilling, generator.prefill_batch_size)
            planned = self._governor.prefill_activation_bytes(rows * generator.prefill_step_size)
        self._extract_room = self._governor.extract_room_bytes(
            self._governor.read(
                lanes_bytes=self._lanes_bytes(), prefix_ram_bytes=self._cache.ram_bytes
            ),
            self._projected_lanes_bytes(),
            planned,
        )
        early: list[Any] = []

        def deliver_early(responses: list[Any]) -> None:
            early.extend(responses)
            self._deliver(lane, responses, deltas)

        generator.early_sink = deliver_early
        started = time.perf_counter()
        responses = generator.decode()
        elapsed = time.perf_counter() - started
        self._deliver(lane, responses, deltas)
        generator.clear_cache_if_due()
        return elapsed, early + responses

    def _deliver(self, lane: Lane, responses: list[Any], deltas: list[Delta]) -> None:
        """Turn the tokens of a decode step into deltas and send them."""
        for response in responses:
            seq = lane.seqs.get(response.uid)
            if seq is not None:
                self._on_token(lane, seq, response, deltas)
            elif response.prompt_cache and response.all_tokens:
                # A finished sequence whose state had no room at its last step.
                self._cache.insert(list(response.all_tokens), list(response.prompt_cache))
        if deltas:
            self._emit(Step(d=list(deltas)))
            deltas.clear()

    def _on_prompt_progress(self, lane: Lane, responses: list[Any]) -> int:
        processed = 0
        now = time.monotonic()
        for response in responses:
            seq = lane.seqs.get(response.uid)
            if seq is None:
                continue
            done = int(response.progress[0])
            processed += max(done - seq.prefill_progress, 0)
            seq.prefill_progress = done
            if seq.checkpoint_at and response.end_of_segment and not response.end_of_prompt:
                self._save_checkpoint(lane, seq)
            if response.end_of_prompt and seq.state is SeqState.PREFILL:
                seq.state = SeqState.DECODING
                seq.prefill_s += now - seq.prefill_started
        return processed

    def _update_rates(
        self, lane: Lane, decode_s: float, prefill_s: float, prefilled: int, decoded: bool
    ) -> None:
        if decoded:
            lane.decode_step_s += RATE_EMA_ALPHA * (decode_s - lane.decode_step_s)
        if prefilled > 0 and prefill_s > 0:
            self._prefill_rate += RATE_EMA_ALPHA * (prefilled / prefill_s - self._prefill_rate)
            self._cache.set_prefill_rate(self._prefill_rate)

    def _on_token(self, lane: Lane, seq: Sequence, response: Any, deltas: list[Delta]) -> None:
        token = int(response.token)
        seq.generated.append(token)
        if len(seq.generated) == 1 and seq.preemptions == 0:
            self._log_first_token(seq)
        self._counters.generation_tokens += 1
        finish: str | None = response.finish_reason
        failure = seq.guard.failed if seq.guard is not None else None
        if failure is not None and finish is None:
            finish = FIN_ERROR
        chunks, finish = self._route_token(seq, token, finish)

        logprobs = None
        if seq.logprobs and response.finish_reason != FIN_STOP:
            logprobs = [self._logprob(response.logprobs, token, seq.top_logprobs)]

        first = len(deltas)
        if chunks:
            for channel, text in chunks:
                deltas.append(Delta(id=seq.id, c=channel, t=text))
        else:
            deltas.append(Delta(id=seq.id))
        deltas[first].n = 1
        deltas[first].lp = logprobs

        if finish is not None:
            if finish == FIN_ERROR and failure is not None:
                self._log.error("constraint_failed", id=seq.id, error=failure)
                message = f"constraint failed: {failure}"
                deltas[-1].err = DeltaError(code="internal", message=message)
            self._finish(lane, seq, response, finish, deltas[-1])

    def _route_token(
        self, seq: Sequence, token: int, finish: str | None
    ) -> tuple[list[Chunk], str | None]:
        """The text a token adds, and how the sequence ends if it does."""
        chunks: list[Chunk] = []
        seq.reasoning_tokens += seq.pipeline.reasoning
        if seq.budget_tally is not None:
            seq.budget_tally.observe(token)
        if seq.echo_text is not None:
            chunks.append((CHANNEL_CONTENT, seq.echo_text))
            seq.echo_text = None
        if finish == FIN_STOP:
            # The end-of-sequence token itself is never shown.
            chunks += seq.pipeline.finish()
        else:
            chunks += seq.pipeline.push(token)
            if seq.pipeline.stopped:
                finish = FIN_STOP
            elif finish == FIN_LENGTH:
                chunks += seq.pipeline.finish()
        return chunks, finish

    def _log_first_token(self, seq: Sequence) -> None:
        now = time.monotonic()
        self._log.debug(
            "first_token",
            id=seq.id,
            prompt_tokens=len(seq.prompt),
            queue_ms=round(seq.queue_s * 1000.0, 1),
            prefill_ms=round((now - seq.prefill_started) * 1000.0, 1),
            ttft_ms=round((now - seq.arrived) * 1000.0, 1),
            running=len(self._running),
            waiting=len(self._waiting),
            lanes=len(self._lanes),
        )

    def _logprob(self, logprobs: mx.array, token: int, top: int) -> TokenLogprob:
        decode = self._tokenizer.decode
        chosen = TokenLogprob(t=decode([token]), id=token, l=_as_float(logprobs[token].item()))
        if top > 0:
            indices = mx.argpartition(-logprobs, kth=top - 1)[:top]
            ids = cast(list[int], indices.tolist())
            values = cast(list[float], logprobs[indices].tolist())
            # A grammar mask leaves fewer than `top` finite entries; minus infinity is no logprob.
            finite = [pair for pair in zip(ids, values, strict=True) if math.isfinite(pair[1])]
            ranked = sorted(finite, key=lambda pair: -pair[1])
            chosen.top = [TopLogprob(t=decode([i]), id=i, l=v) for i, v in ranked]
        return chosen

    def _finish(self, lane: Lane, seq: Sequence, response: Any, reason: str, last: Delta) -> None:
        if response.finish_reason is None:
            # Ended by a stop string: the batch does not know yet.
            self._detach(seq, persist_now=False)
        else:
            if response.prompt_cache and response.all_tokens:
                self._cache.insert(list(response.all_tokens), list(response.prompt_cache))
            del lane.seqs[seq.uid]
            del self._running[seq.id]
            seq.lane = None
        del self._by_id[seq.id]
        if reason == FIN_STOP and seq.pipeline.tool_calls:
            reason = FIN_TOOL_CALLS
        self._seal(seq, reason, last)

    def _seal(self, seq: Sequence, reason: str, delta: Delta) -> None:
        total = time.monotonic() - seq.arrived
        delta.fin = reason
        cut = seq.budget_tally is not None and seq.budget_tally.cut
        delta.usage = Usage(
            prompt_tokens=len(seq.prompt),
            completion_tokens=len(seq.generated),
            cached_tokens=seq.cached_tokens,
            reasoning_tokens=seq.reasoning_tokens,
            thinking_budget=seq.budget_limit,
            thinking_budget_auto=seq.budget_automatic,
            thinking_cut=cut,
        )
        delta.timing = Timing(
            queue_ms=seq.queue_s * 1000.0,
            prefill_ms=seq.prefill_s * 1000.0,
            decode_ms=max(total - seq.queue_s - seq.prefill_s, 0.0) * 1000.0,
        )
        if seq.pipeline.tool_calls:
            delta.tool_calls = seq.pipeline.tool_calls
        self._log.info(
            "chat_request_stats",
            id=seq.id,
            fin=reason,
            prompt_tokens=len(seq.prompt),
            cached_tokens=seq.cached_tokens,
            completion_tokens=len(seq.generated),
            queue_s=round(seq.queue_s, 4),
            prefill_s=round(seq.prefill_s, 4),
            decode_s=round(max(total - seq.queue_s - seq.prefill_s, 0.0), 4),
            preemptions=seq.preemptions,
            reasoning_tokens=seq.reasoning_tokens,
            thinking_budget=seq.budget_limit,
            thinking_budget_auto=seq.budget_automatic,
            thinking_cut=cut,
        )
        self._log_sizing(seq)

    def _log_sizing(self, seq: Sequence) -> None:
        """Planned against measured memory of one finished request: the sizing self-check."""
        if seq.peak_window is None:
            return
        peaks = self._governor.close_window(seq.peak_window)
        seq.peak_window = None
        hard = self._governor.ceilings.hard_limit_bytes
        self._log.info(
            "sizing_request",
            id=seq.id,
            sizing=self._governor.sizing.value,
            kv_reserved=self._governor.lane_cost_bytes(1, len(seq.prompt) + seq.max_tokens),
            kv_peak=peaks.kv_bytes,
            footprint_peak=peaks.footprint_bytes,
            working_peak=peaks.working_bytes,
            reserve=self._governor.reserve_bytes,
            headroom_min=hard - peaks.footprint_bytes if hard > 0 else None,
        )

    # --- cancellation and failure --------------------------------------------------------------

    def _cancel(self, sequence_id: str) -> None:
        seq = self._by_id.pop(sequence_id, None)
        if seq is None:
            # Its Generate may still be on the way: the two frames can arrive in either order.
            self._early_cancels.remember(sequence_id)
            return
        if seq.state is SeqState.WAITING:
            seq.cancelled = True
            if seq.read_ahead:
                self._cache.cancel_read_ahead(seq.prompt + seq.generated)
            self._backlog_done()
        else:
            self._detach(seq, persist_now=False)
        delta = Delta(id=seq.id)
        self._seal(seq, FIN_CANCELLED, delta)
        self._emit(Step(d=[delta]))

    def _fail_lane(self, lane: Lane, exc: Exception, deltas: list[Delta]) -> None:
        self._log.error(
            "lane_failed", error=f"{type(exc).__name__}: {exc}", sequences=len(lane.seqs)
        )
        for seq in lane.seqs.values():
            del self._running[seq.id]
            del self._by_id[seq.id]
            seq.lane = None
            delta = Delta(
                id=seq.id,
                err=DeltaError(code="internal", message=f"generation failed: {exc}"),
            )
            self._seal(seq, FIN_ERROR, delta)
            deltas.append(delta)
        lane.seqs.clear()
        with contextlib.suppress(RuntimeError):
            lane.generator.close()
        self._lanes.remove(lane)
        mx.clear_cache()
        self._lane_failures += 1
        if self._lane_failures >= MAX_CONSECUTIVE_LANE_FAILURES:
            if deltas:
                self._emit(Step(d=deltas))
            raise FatalEngineError(
                f"{self._lane_failures} consecutive GPU failures: {exc}"
            ) from exc

    def _shutdown(self) -> None:
        # Requests that slipped in between the stop and now get a terminal frame as well.
        while True:
            try:
                command = self._inbox.get_nowait()
            except queue.Empty:
                break
            if isinstance(command, _Submit):
                self._enqueue(command.submission)
        deltas: list[Delta] = []
        for seq in list(self._running.values()):
            self._detach(seq, persist_now=False)
            delta = Delta(id=seq.id)
            self._seal(seq, FIN_CANCELLED, delta)
            deltas.append(delta)
        for _, _, seq in self._waiting:
            if not seq.cancelled:
                delta = Delta(id=seq.id)
                self._seal(seq, FIN_CANCELLED, delta)
                deltas.append(delta)
        self._waiting.clear()
        self._by_id.clear()
        if deltas:
            self._emit(Step(d=deltas))
        self._flush_lingering()

    def _flush_lingering(self) -> None:
        """Copy out the state of rows that finished and still wait for room, now that the
        running ones are gone: nothing will step their lane again, and the state would be lost."""
        for lane in list(self._lanes):
            for _ in range(MAX_STATE_DEFER_STEPS + 1):
                if not lane.generator.lingering:
                    break
                try:
                    self._decode_phase(lane, [])
                except Exception as exc:  # noqa: BLE001 - the cache must still be closed
                    self._log.warning(
                        "lingering_flush_failed", error=f"{type(exc).__name__}: {exc}"
                    )
                    break
            # Only this lane's rows: the lanes after it still have steps to run.
            released = lane.generator.release_lingering()
            if released:
                self._log.warning("lingering_released", rows=released)
            self._close_if_empty(lane)

    # --- stats ---------------------------------------------------------------------------------

    def _report(self, reading: Reading) -> None:
        now = time.monotonic()
        if now - self._last_stats < self._config.stats_interval_s:
            return
        self._last_stats = now
        cache = self._cache
        self._emit(
            Stats(
                running=len(self._running),
                waiting=self._backlog,
                lanes=len(self._lanes),
                kv_used_bytes=reading.kv_used_bytes,
                kv_budget_bytes=self._governor.kv_budget_bytes,
                active_memory_bytes=reading.active_bytes,
                peak_memory_bytes=int(mx.get_peak_memory()),
                mlx_cache_bytes=int(mx.get_cache_memory()),
                footprint_bytes=reading.footprint_bytes,
                footprint_peak_bytes=self._governor.peaks.footprint_bytes,
                working_peak_bytes=self._governor.peaks.working_bytes,
                kv_peak_bytes=self._governor.peaks.kv_bytes,
                activation_bytes_per_token=self._governor.costs.activation_bytes_per_token,
                swapped_bytes=reading.swapped_bytes,
                prefix_ram_bytes=cache.ram_bytes,
                prefix_ram_entries=cache.ram_entries,
                prefix_disk_bytes=cache.disk_bytes,
                prefix_disk_entries=cache.disk_entries,
                prefix_queries_total=cache.counters.queries,
                prefix_hits_total=cache.counters.hits,
                prefix_cached_tokens_total=cache.counters.cached_tokens,
                spills_total=cache.counters.spills,
                disk_loads_total=cache.counters.disk_loads,
                prefix_dropped_total=cache.counters.dropped,
                prefix_deferred_total=cache.counters.deferred,
                prefix_disk_full_total=cache.counters.disk_full,
                preemptions_total=self._counters.preemptions,
                prompt_tokens_total=self._counters.prompt_tokens,
                generation_tokens_total=self._counters.generation_tokens,
                steps_total=self._counters.steps,
                last_step_ms=self._counters.last_step_ms,
                draft_tokens_total=self._draft_stats.drafted,
                draft_accepted_total=self._draft_stats.accepted,
                draft_passes_total=self._draft_stats.passes,
                offload=self._offload.frame() if self._offload is not None else None,
            )
        )

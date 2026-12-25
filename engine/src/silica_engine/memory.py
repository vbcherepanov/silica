"""Memory accounting for Apple Silicon unified memory.

CPU and GPU share one pool on M-series chips, so a KV cache that grows without a bound pushes
the whole machine into swap and, past the GPU working-set limit, makes Metal fail command
buffers. This module turns three signals into decisions: our own KV bookkeeping, what MLX
reports as allocated, and the pressure level the kernel reports for the whole system.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import enum
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Final

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, RotatingKVCache

from silica_engine import sizing as sizes
from silica_engine.jail import ProcessMemory, SwapGrowth
from silica_engine.sizing import Sizing

MIB: Final = 1024 * 1024
KV_ALLOC_STEP_TOKENS: Final = 256  # mlx-lm KV caches grow in steps of this many tokens
SCRATCH_RESERVE_FRACTION: Final = 0.10
SCRATCH_RESERVE_MIN_BYTES: Final = 512 * MIB
BUFFER_CACHE_FRACTION: Final = 0.05
BUFFER_CACHE_MIN_BYTES: Final = 256 * MIB
# Default KV budget: every sequence slot at a typical context, within a floor and a cap.
KV_TYPICAL_CONTEXT_TOKENS: Final = 8192
KV_BUDGET_FLOOR_BYTES: Final = 256 * MIB
KV_BUDGET_CAP_BYTES: Final = 8 * 1024 * MIB
KV_BUDGET_LIMIT_FRACTION: Final = 0.25
# An idle engine whose footprint grew by more than this is not idle any more.
IDLE_FOOTPRINT_SLACK_BYTES: Final = 64 * MIB
ACTIVE_HIGH_WATERMARK: Final = 0.95
FOOTPRINT_HIGH_WATERMARK: Final = 0.95
SWAP_GRACE_S: Final = 10.0
# The swap sysctl costs ~15 us a call; the limit is checked against a reading this old at most.
SWAP_SAMPLE_INTERVAL_S: Final = 0.1
# A batch operation (rows leaving, joining, being cut out) rebuilds the KV cache one layer at a
# time (batch_memory): the layer being replaced and its successor are alive together.
STREAM_LAYER_COPIES: Final = 2
# Stands for "no limit" where a number of bytes is expected.
UNBOUNDED_BYTES: Final = 1 << 62
# Kept free of everything the governor accounts for, as a share of the hard limit: the
# interpreter's allocations, Metal command buffers, fragmentation.
FOOTPRINT_MARGIN_FRACTION: Final = 0.03
# Activations of one prompt-processing pass, and the KV state of rows copied out of a lane for
# the prefix cache in one decode step, may use this share of the hard limit together.
ACTIVATION_RESERVE_FRACTION: Final = 0.04
# Of that reserve, the share a prompt pass may count on when there is no headroom beyond it; the
# rest is for the copies. With headroom, both are sized against it (see `extract_room_bytes`).
ACTIVATION_RESERVE_PASS_SHARE: Final = 0.5
# The probe measures activations on a short prompt; longer passes cost somewhat more per token.
ACTIVATION_SAFETY_FACTOR: Final = 2
MIN_PREFILL_PASS_TOKENS: Final = 64


class MemoryConfigError(RuntimeError):
    pass


class Pressure(enum.IntEnum):
    """Values of the kern.memorystatus_vm_pressure_level sysctl."""

    NORMAL = 1
    WARNING = 2
    CRITICAL = 4


class SystemPressure:
    """Reads the kernel's system-wide memory pressure level."""

    _SYSCTL_NAME: Final = b"kern.memorystatus_vm_pressure_level"

    def __init__(self) -> None:
        path = ctypes.util.find_library("c")
        self._libc = ctypes.CDLL(path, use_errno=True) if path else None

    def level(self) -> Pressure:
        if self._libc is None:
            return Pressure.NORMAL
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = self._libc.sysctlbyname(
            self._SYSCTL_NAME, ctypes.byref(value), ctypes.byref(size), None, 0
        )
        if rc != 0:
            return Pressure.NORMAL
        try:
            return Pressure(value.value)
        except ValueError:
            return Pressure.NORMAL


@dataclass(frozen=True, slots=True)
class DeviceMemory:
    total_bytes: int
    recommended_working_set_bytes: int

    @classmethod
    def detect(cls) -> DeviceMemory:
        info = mx.device_info()
        total = int(info["memory_size"])
        return cls(
            total_bytes=total,
            recommended_working_set_bytes=int(info.get("max_recommended_working_set_size", total)),
        )


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    memory_limit_bytes: int
    model_bytes: int
    kv_budget_bytes: int
    cache_ram_bytes: int
    buffer_cache_bytes: int
    clamped: bool


@dataclass(frozen=True, slots=True)
class KvShape:
    """What one sequence costs: bytes per token and bytes that do not grow with the context."""

    kv_bytes_per_token: int
    state_bytes_per_seq: int
    max_num_seqs: int
    max_model_len: int


def derive_kv_budget(shape: KvShape, memory_limit_bytes: int, sizing: Sizing = Sizing.FIXED) -> int:
    """The KV budget used when none is requested. Fixed sizing: all sequence slots at a typical
    context, within a floor and a cap. Automatic sizing: a share of the limit, never less than
    one short sequence costs; admission bounds the sequences, not a count times a context."""
    if sizing is Sizing.AUTO:
        floor = sizes.kv_floor(shape.kv_bytes_per_token, shape.state_bytes_per_seq)
        return max(sizes.KV_BUDGET_LIMIT.of(memory_limit_bytes), floor)
    tokens = min(shape.max_model_len, KV_TYPICAL_CONTEXT_TOKENS)
    wanted = shape.max_num_seqs * (tokens * shape.kv_bytes_per_token + shape.state_bytes_per_seq)
    cap = min(KV_BUDGET_CAP_BYTES, int(memory_limit_bytes * KV_BUDGET_LIMIT_FRACTION))
    return min(max(wanted, KV_BUDGET_FLOOR_BYTES), max(cap, KV_BUDGET_FLOOR_BYTES))


def split_cache_bytes(cache: list[Any], tokens: int) -> tuple[int, int]:
    """`(bytes per token, bytes per sequence)` of a prompt cache that holds `tokens` positions.

    Key/value layers grow with the context. Recurrent layers keep one state however long the
    sequence is, and a sliding window stops growing at its size: both are per-sequence costs.
    """
    per_token = 0
    per_sequence = 0
    for entry in cache:
        size = int(entry.nbytes)
        if isinstance(entry, ArraysCache):
            per_sequence += size
        elif isinstance(entry, RotatingKVCache):
            held = entry.keys.shape[-2] if entry.keys is not None else 0
            per_sequence += size * entry.max_size // held if held else 0
        else:
            per_token += size // tokens
    return per_token, per_sequence


# The recurrent cache of mlx-lm and of mlx-vlm are two classes of one name.
RECURRENT_CACHE_NAME: Final = "ArraysCache"


def kv_layer_count(cache: Iterable[Any]) -> int:
    """How many entries of a prompt cache hold keys and values, which grow with the context.

    A lane is rebuilt layer by layer, and its bytes sit in these layers alone: the recurrent
    layers of a hybrid model keep one small state each, so counting them would make a layer's
    share of the lane, and with it the transient of rebuilding one, look smaller than it is.
    """
    return sum(
        1
        for entry in cache
        if all(base.__name__ != RECURRENT_CACHE_NAME for base in type(entry).__mro__)
    )


def scratch_bytes(limit: int, sizing: Sizing = Sizing.FIXED) -> int:
    """Working memory kept free of weights and KV in an engine with `limit` bytes."""
    if sizing is Sizing.AUTO:
        return sizes.SCRATCH_RESERVE.of(limit)
    return max(SCRATCH_RESERVE_MIN_BYTES, int(limit * SCRATCH_RESERVE_FRACTION))


def plan_memory(
    device: DeviceMemory,
    *,
    model_bytes: int,
    requested_limit: int | None,
    default_fraction: float,
    requested_kv_budget: int | None,
    requested_cache_ram: int | None,
    cache_ram_fraction: float,
    default_kv_shape: KvShape | None = None,
    sizing: Sizing = Sizing.FIXED,
) -> MemoryPlan:
    """Split the memory limit into weights, KV budget and scratch space."""
    ceiling = device.recommended_working_set_bytes
    limit = requested_limit if requested_limit is not None else int(ceiling * default_fraction)
    clamped = limit > ceiling
    limit = min(limit, ceiling)

    scratch = scratch_bytes(limit, sizing)
    available = limit - model_bytes - scratch
    if available <= 0:
        raise MemoryConfigError(
            f"memory limit {limit // MIB} MiB cannot hold the model "
            f"({model_bytes // MIB} MiB) plus {scratch // MIB} MiB of working space"
        )
    wanted = requested_kv_budget
    if wanted is None and default_kv_shape is not None:
        wanted = derive_kv_budget(default_kv_shape, limit, sizing)
    kv_budget = available if wanted is None else min(wanted, available)
    cache_ram = (
        int(kv_budget * cache_ram_fraction)
        if requested_cache_ram is None
        else min(requested_cache_ram, kv_budget)
    )
    buffer_cache = (
        sizes.BUFFER_CACHE.of(limit)
        if sizing is Sizing.AUTO
        else max(BUFFER_CACHE_MIN_BYTES, int(limit * BUFFER_CACHE_FRACTION))
    )
    return MemoryPlan(
        memory_limit_bytes=limit,
        model_bytes=model_bytes,
        kv_budget_bytes=kv_budget,
        cache_ram_bytes=cache_ram,
        buffer_cache_bytes=buffer_cache,
        clamped=clamped,
    )


def apply_limits(plan: MemoryPlan, device: DeviceMemory) -> None:
    """Install the plan into MLX. Must run before any generation starts."""
    mx.set_memory_limit(plan.memory_limit_bytes)
    mx.set_cache_limit(plan.buffer_cache_bytes)
    # Wiring keeps weights and KV resident: without it macOS compresses or swaps idle
    # pages of the shared pool and the next token pays for bringing them back. Wired pages
    # cannot be taken back by the system, so no more is wired than this engine was given.
    mx.set_wired_limit(min(plan.memory_limit_bytes, device.recommended_working_set_bytes))


def padded_tokens(length: int) -> int:
    """Tokens a KV cache actually allocates for a sequence of `length` tokens."""
    steps = (length + KV_ALLOC_STEP_TOKENS - 1) // KV_ALLOC_STEP_TOKENS
    return max(steps, 1) * KV_ALLOC_STEP_TOKENS


class Verdict(enum.Enum):
    OK = "ok"
    SHRINK_CACHE = "shrink_cache"
    PREEMPT = "preempt"


@dataclass(frozen=True, slots=True)
class Reading:
    lanes_bytes: int
    prefix_ram_bytes: int
    active_bytes: int
    pressure: Pressure
    footprint_bytes: int = 0
    # Swap growth that counts against this engine (`SwapPolicy.net`); every limit judges this.
    swapped_bytes: int = 0
    # Growth of the whole machine's swap since the engine started, for stats and logs only.
    system_swapped_bytes: int = 0

    @property
    def kv_used_bytes(self) -> int:
        return self.lanes_bytes + self.prefix_ram_bytes


@dataclass(frozen=True, slots=True)
class Ceilings:
    """Limits on the whole process, as opposed to the MLX plan inside it.

    `hard_limit_bytes` is the footprint at which the kernel kills the process (0: none).
    `swap_limit_bytes` is how much the system's swap may grow while this engine runs (0: any).
    """

    hard_limit_bytes: int = 0
    swap_limit_bytes: int = 0


class Sampled:
    """Calls `read` at most once per `interval_s`; in between it returns the last value."""

    def __init__(
        self,
        read: Callable[[], int],
        interval_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._interval_s = interval_s
        self._clock = clock
        self._value = 0
        self._taken_at: float | None = None

    def read(self) -> int:
        now = self._clock()
        if self._taken_at is None or now - self._taken_at >= self._interval_s:
            self._value = self._read()
            self._taken_at = now
        return self._value


@dataclass(frozen=True, slots=True)
class ProcessCosts:
    """What the process costs besides the KV of the sequences it serves.

    `baseline_bytes` is the footprint of the loaded, idle engine (weights, interpreter, no
    buffer cache); `kv_layers` the number of cache layers a sequence has;
    `activation_bytes_per_token` the working memory one token of a prompt-processing pass
    needs. With a baseline the governor keeps the KV budget inside what the hard limit leaves.
    `runtime_bytes` is the footprint before the weights were read, `working_floor_bytes` the
    working memory earlier runs of this model were measured to need (0: not measured).
    """

    baseline_bytes: int = 0
    kv_layers: int = 0
    activation_bytes_per_token: int = 0
    runtime_bytes: int = 0
    working_floor_bytes: int = 0


@dataclass(slots=True)
class Peaks:
    """Highest readings over some stretch of the engine's life.

    `working_bytes` is the footprint besides the loaded engine and the KV it accounts for:
    activations, copies in flight, buffers. It needs a baseline to be measured at all.
    """

    footprint_bytes: int = 0
    working_bytes: int = 0
    kv_bytes: int = 0

    def note(self, reading: Reading, baseline_bytes: int) -> None:
        self.footprint_bytes = max(self.footprint_bytes, reading.footprint_bytes)
        self.kv_bytes = max(self.kv_bytes, reading.kv_used_bytes)
        if baseline_bytes > 0 and reading.footprint_bytes > 0:
            working = reading.footprint_bytes - baseline_bytes - reading.kv_used_bytes
            self.working_bytes = max(self.working_bytes, working)


@dataclass(slots=True, eq=False)
class PeakWindow:
    """Peaks since the window was opened; the governor feeds it until it is closed."""

    peaks: Peaks = field(default_factory=Peaks)


class MemoryGovernor:
    """Decides when the engine must give memory back, and how much."""

    def __init__(
        self,
        plan: MemoryPlan,
        pressure: SystemPressure,
        kv_bytes_per_token: int,
        *,
        state_bytes_per_seq: int = 0,
        costs: ProcessCosts | None = None,
        ceilings: Ceilings | None = None,
        process: ProcessMemory | None = None,
        swap: SwapGrowth | None = None,
        swap_sample_interval_s: float = SWAP_SAMPLE_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        sizing: Sizing = Sizing.FIXED,
    ) -> None:
        self._plan = plan
        self._sizing = sizing
        self._peaks = Peaks()
        self._windows: set[PeakWindow] = set()
        self._pressure = pressure
        self._ceilings = ceilings if ceilings is not None else Ceilings()
        self._process = process
        self._swap = Sampled(swap.read, swap_sample_interval_s, clock) if swap is not None else None
        # Readings come from the monitor and the worker threads; the baseline moves with each.
        self._swap_lock = threading.Lock()
        self._swap_policy = SwapPolicy(self.idle_slack_bytes)
        self.kv_bytes_per_token = max(kv_bytes_per_token, 1)
        self.state_bytes_per_seq = max(state_bytes_per_seq, 0)
        self._costs = costs if costs is not None else ProcessCosts()
        self._kv_budget = self._fit_kv_budget()

    @property
    def ceilings(self) -> Ceilings:
        return self._ceilings

    @property
    def plan(self) -> MemoryPlan:
        return self._plan

    @property
    def kv_budget_bytes(self) -> int:
        """KV the engine may hold at once: the planned budget, cut down to what is left under
        the hard limit once the weights, the buffer cache and the transients are paid for."""
        return self._kv_budget

    @property
    def sizing(self) -> Sizing:
        return self._sizing

    @property
    def costs(self) -> ProcessCosts:
        return self._costs

    @property
    def peaks(self) -> Peaks:
        """Highest readings since the engine started."""
        return self._peaks

    def open_window(self) -> PeakWindow:
        window = PeakWindow()
        self._windows.add(window)
        return window

    def close_window(self, window: PeakWindow) -> Peaks:
        self._windows.discard(window)
        return window.peaks

    @property
    def idle_slack_bytes(self) -> int:
        """Footprint growth below which an engine without work still counts as idle."""
        hard = self._ceilings.hard_limit_bytes
        if self._sizing is Sizing.AUTO and hard > 0:
            return sizes.idle_slack(hard)
        return IDLE_FOOTPRINT_SLACK_BYTES

    @property
    def reserve_bytes(self) -> int:
        """What the fitted KV budget leaves free under the hard limit besides the loaded
        engine: margin, activations and buffer cache, or the calibrated working memory."""
        hard = self._ceilings.hard_limit_bytes
        if hard <= 0:
            return 0
        if self._sizing is Sizing.AUTO:
            return sizes.reserve_bytes(
                hard, self._plan.memory_limit_bytes, self._costs.working_floor_bytes
            )
        return (
            self._plan.buffer_cache_bytes
            + int(hard * FOOTPRINT_MARGIN_FRACTION)
            + self.activation_reserve_bytes
        )

    @property
    def activation_reserve_bytes(self) -> int:
        hard = self._ceilings.hard_limit_bytes
        return int(hard * ACTIVATION_RESERVE_FRACTION) if hard > 0 else 0

    @property
    def pass_reserve_bytes(self) -> int:
        """The part of the activation reserve one prompt pass may always count on."""
        return self._pass_reserve_bytes

    @property
    def _pass_reserve_bytes(self) -> int:
        return int(self.activation_reserve_bytes * ACTIVATION_RESERVE_PASS_SHARE)

    @property
    def _copy_reserve_bytes(self) -> int:
        return self.activation_reserve_bytes - self._pass_reserve_bytes

    def max_prefill_pass_tokens(self) -> int | None:
        """Most prompt tokens one forward pass may process, rows times chunk, when memory is
        tight; None: no bound."""
        per_token = self._costs.activation_bytes_per_token * ACTIVATION_SAFETY_FACTOR
        reserve = self._pass_reserve_bytes
        if per_token <= 0 or reserve <= 0:
            return None
        return max(MIN_PREFILL_PASS_TOKENS, reserve // per_token)

    def _headroom_bytes(self, reading: Reading, projected_lanes_bytes: int) -> int | None:
        """What the hard limit leaves over the footprint the process will have once the lanes
        hold every sequence admitted to them (`projected_lanes_bytes`: their padded, reserved
        size, more than they hold now), its margin and the transient of rebuilding them. None
        without a hard limit or a footprint reading."""
        hard = self._ceilings.hard_limit_bytes
        if hard <= 0 or reading.footprint_bytes <= 0:
            return None
        lanes = max(projected_lanes_bytes, reading.lanes_bytes)
        return (
            hard
            - int(hard * FOOTPRINT_MARGIN_FRACTION)
            - (reading.footprint_bytes - reading.lanes_bytes + lanes)
            - self._stream_transient_bytes(lanes)
        )

    def prefill_pass_tokens(self, reading: Reading, projected_lanes_bytes: int) -> int | None:
        """Most prompt tokens one forward pass may process right now: the headroom, never less
        than the fixed reserve guarantees. An idle engine may therefore take a long prompt in
        big passes; a full one in small ones."""
        floor = self.max_prefill_pass_tokens()
        headroom = self._headroom_bytes(reading, projected_lanes_bytes)
        if floor is None or headroom is None:
            return floor
        # A processed token also stays behind as KV in its lane.
        per_token = (
            self._costs.activation_bytes_per_token * ACTIVATION_SAFETY_FACTOR
            + self.kv_bytes_per_token
        )
        room = headroom - self.activation_reserve_bytes
        return max(floor, room // per_token)

    def load_room_bytes(self, reading: Reading, projected_lanes_bytes: int) -> int:
        """How much memory cache hits may take while they are read and merged into a lane: what
        the hard limit leaves over once the activations of the next step are paid for."""
        headroom = self._headroom_bytes(reading, projected_lanes_bytes)
        if headroom is None:
            return UNBOUNDED_BYTES
        return max(headroom - self.activation_reserve_bytes, 0)

    def extract_room_bytes(
        self, reading: Reading, projected_lanes_bytes: int, pass_bytes: int = 0
    ) -> int:
        """How much KV state may be copied out of the lanes in one decode step, for the prefix
        cache: copies exist next to the rows they came from until those rows leave.

        `pass_bytes` is what the prompt pass of the same step is going to use. The copies get
        what the headroom leaves after it, and at least their own part of the reserve, so that
        the two together stay inside the headroom, or inside the reserve when there is none."""
        if self._ceilings.hard_limit_bytes <= 0:
            return UNBOUNDED_BYTES
        headroom = self._headroom_bytes(reading, projected_lanes_bytes)
        if headroom is None:
            return self._copy_reserve_bytes
        return max(self._copy_reserve_bytes, headroom - pass_bytes)

    def prefill_activation_bytes(self, tokens: int) -> int:
        """Working memory of a prompt pass over `tokens` tokens, sized as the pass limit does."""
        return int(tokens * self._costs.activation_bytes_per_token * ACTIVATION_SAFETY_FACTOR)

    def entry_bytes(self, tokens: int) -> int:
        """KV state of one sequence of `tokens` tokens when it is copied out of its lane."""
        return tokens * self.kv_bytes_per_token + self.state_bytes_per_seq

    def _stream_transient_bytes(self, lane_bytes: int) -> int:
        layers = self._costs.kv_layers
        if layers <= 0:
            return 0
        return STREAM_LAYER_COPIES * -(-lane_bytes // layers)

    def _fit_kv_budget(self) -> int:
        """The KV budget such that weights, KV, buffer cache and transients stay under the hard
        limit. Without a baseline or a hard limit there is nothing to fit against."""
        hard = self._ceilings.hard_limit_bytes
        planned = self._plan.kv_budget_bytes
        if hard <= 0 or self._costs.baseline_bytes <= 0:
            return planned
        if self._sizing is Sizing.AUTO:
            return self._fit_kv_budget_automatically(hard, planned)
        fixed = (
            self._costs.baseline_bytes
            + self._plan.buffer_cache_bytes
            + int(hard * FOOTPRINT_MARGIN_FRACTION)
            + self.activation_reserve_bytes
        )
        # The stream transient grows with the lane: solve budget + transient(budget) = room.
        room = hard - fixed
        layers = self._costs.kv_layers
        scale = 1.0 + (STREAM_LAYER_COPIES / layers if layers > 0 else 0.0)
        fitted = min(planned, int(room / scale))
        if fitted <= 0:
            kept = fixed - self._costs.baseline_bytes
            raise MemoryConfigError(
                f"hard limit {hard // MIB} MiB leaves no room for KV: the loaded engine takes "
                f"{self._costs.baseline_bytes // MIB} MiB, and {kept // MIB} MiB more are kept "
                "for buffers, transients and margin"
            )
        return fitted

    def _fit_kv_budget_automatically(self, hard: int, planned: int) -> int:
        """The same fit in the integer arithmetic shared with the gateway (`sizing.granted_kv`),
        with the calibrated working memory as a floor of the reserve."""
        reserve = self.reserve_bytes
        fitted = min(
            planned,
            sizes.kv_under_hard(hard, self._costs.baseline_bytes, reserve, self._costs.kv_layers),
        )
        if fitted <= 0:
            raise MemoryConfigError(
                f"hard limit {hard // MIB} MiB leaves no room for KV: the loaded engine takes "
                f"{self._costs.baseline_bytes // MIB} MiB, and {reserve // MIB} MiB more are "
                "kept for buffers, transients and margin"
            )
        return fitted

    def read(self, *, lanes_bytes: int, prefix_ram_bytes: int, has_work: bool) -> Reading:
        """One reading of the process. `has_work`: the engine runs or holds requests, so swap
        growth may be its own; without it, swap of other programs is not counted."""
        reading = self._read(lanes_bytes=lanes_bytes, prefix_ram_bytes=prefix_ram_bytes)
        with self._swap_lock:
            net = self._swap_policy.net(reading, has_work=has_work)
        reading = replace(reading, swapped_bytes=net, system_swapped_bytes=reading.swapped_bytes)
        baseline = self._costs.baseline_bytes
        self._peaks.note(reading, baseline)
        for window in self._windows:
            window.peaks.note(reading, baseline)
        return reading

    def _read(self, *, lanes_bytes: int, prefix_ram_bytes: int) -> Reading:
        return Reading(
            lanes_bytes=lanes_bytes,
            prefix_ram_bytes=prefix_ram_bytes,
            active_bytes=int(mx.get_active_memory()),
            pressure=self._pressure.level(),
            footprint_bytes=self._process.footprint_bytes() if self._process else 0,
            swapped_bytes=self._swap.read() if self._swap else 0,
        )

    def over_swap(self, reading: Reading) -> bool:
        limit = self._ceilings.swap_limit_bytes
        return limit > 0 and reading.swapped_bytes > limit

    def near_hard_limit(self, reading: Reading) -> bool:
        limit = self._ceilings.hard_limit_bytes
        return limit > 0 and reading.footprint_bytes > limit * FOOTPRINT_HIGH_WATERMARK

    def must_shed(self, reading: Reading) -> bool:
        """The process as a whole is at one of its ceilings: give memory back now."""
        return self.over_swap(reading) or self.near_hard_limit(reading)

    def lane_cost_bytes(self, num_seqs: int, longest_tokens: int) -> int:
        """KV bytes of a batch: every row is padded to the longest sequence."""
        per_seq = padded_tokens(longest_tokens) * self.kv_bytes_per_token + self.state_bytes_per_seq
        return num_seqs * per_seq

    def max_tokens_alone(self) -> int:
        """Longest sequence that fits the KV budget when it runs alone."""
        room = max(self._kv_budget - self.state_bytes_per_seq, 0)
        steps = room // (self.kv_bytes_per_token * KV_ALLOC_STEP_TOKENS)
        return int(steps) * KV_ALLOC_STEP_TOKENS

    def cache_target_bytes(self, reading: Reading) -> int:
        """How much RAM the prefix cache may keep given the current state."""
        if reading.pressure >= Pressure.WARNING or self.must_shed(reading):
            return 0
        room = self._kv_budget - reading.lanes_bytes
        return max(0, min(self._plan.cache_ram_bytes, room))

    def assess(self, reading: Reading) -> Verdict:
        over_budget = reading.kv_used_bytes > self._kv_budget
        over_active = reading.active_bytes > self._plan.memory_limit_bytes * ACTIVE_HIGH_WATERMARK
        if reading.prefix_ram_bytes > self.cache_target_bytes(reading):
            return Verdict.SHRINK_CACHE
        if reading.lanes_bytes > self._kv_budget:
            return Verdict.PREEMPT
        if reading.pressure >= Pressure.CRITICAL and (over_budget or over_active):
            return Verdict.PREEMPT
        if self.must_shed(reading):
            return Verdict.PREEMPT
        return Verdict.OK

    def admission_allowed(self, reading: Reading) -> bool:
        """New sequences are held back while the system or this process is short of memory."""
        return reading.pressure < Pressure.CRITICAL and not self.must_shed(reading)


class SwapWatch:
    """Tells when the swap limit has been broken for longer than shedding could explain."""

    def __init__(self, grace_s: float = SWAP_GRACE_S) -> None:
        self._grace_s = grace_s
        self._since: float | None = None

    def expired(self, over: bool, now: float) -> bool:
        if not over:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= self._grace_s


class SwapPolicy:
    """Whether swap growth counts against an engine right now.

    Swap is measured for the whole machine, so it moves with every other program. An engine
    with nothing to do and an unchanged footprint cannot be the cause: its baseline follows
    the reading and nothing is enforced. Once it has work, or its footprint grew, swap above
    that baseline counts, but never more than the footprint grew since the same baseline: an
    engine cannot push out more memory than it took.
    """

    def __init__(self, slack_bytes: int = IDLE_FOOTPRINT_SLACK_BYTES) -> None:
        self._slack_bytes = slack_bytes
        self._floor = 0
        # Footprint recorded with the baseline: the last idle reading, or the very first one
        # when the engine starts under work, so that everything it allocates afterwards counts.
        self._base_footprint: int | None = None

    def net(self, reading: Reading, *, has_work: bool) -> int:
        """The swap growth that counts against this engine: zero while it is idle and its
        footprint is unchanged or smaller (the baseline then follows the reading), else the
        growth above that baseline, capped by the footprint growth above its baseline. A
        footprint that falls under work lowers its baseline, so memory the engine regrows
        afterwards counts. Call once per reading, since an idle call moves the baseline."""
        footprint = reading.footprint_bytes
        if self._base_footprint is None:
            self._base_footprint = footprint
        grown = footprint > self._base_footprint + self._slack_bytes
        if not (has_work or grown):
            self._floor = reading.swapped_bytes
            self._base_footprint = footprint
            return 0
        self._base_footprint = min(self._base_footprint, footprint)
        swapped = max(reading.swapped_bytes - self._floor, 0)
        if footprint <= 0:
            return swapped
        return min(swapped, footprint - self._base_footprint)

    def over(self, reading: Reading, *, limit_bytes: int, has_work: bool) -> bool:
        if limit_bytes <= 0:
            return False
        return self.net(reading, has_work=has_work) > limit_bytes

"""Routed experts of a MoE model kept on disk, with a table of the recently used ones per layer.

Each layer has a table of slots in MLX memory, laid out as the model's kernels read their weights.
A step names the experts it routes to; the store answers with their slot numbers, after reading
the missing ones from the checkpoint straight into the slots of the least recently used. A layer
whose table holds every expert maps an expert to the slot of the same number and is never asked.

Reads go around the file cache (F_NOCACHE, page-aligned) so that everything the store holds is
MLX memory the memory governor counts; nothing is mapped from the file.
"""

from __future__ import annotations

import fcntl
import json
import mmap
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

import mlx.core as mx
import numpy as np

from silica_engine import loader, log, protocol, sizing
from silica_engine.offload import plan as planning
from silica_engine.offload.layout import ExpertLayout
from silica_engine.sizing import Share

# What the store keeps of its budget when the process must give memory back.
SHED_KEEP: Final = Share(3, 4)
# A budget given up comes back in steps of the size it was given up in, each after the store has
# served as many tokens as a layer has experts; the wait grows by this factor every time a step
# back is followed by another shed, so lasting pressure is not answered with reads over and over.
REGROW_BACKOFF: Final = 2
# How much of the use counted in earlier runs is carried into the next: the experts a model
# routes to follow the texts it is given, and those change.
USAGE_CARRY: Final = Share(1, 2)
USAGE_VERSION: Final = 1
# The steps of the round-trip measurement, in passes over the layers.
SYNC_PROBE_PASSES: Final = 4
READ_PROBE_REPEATS: Final = 2
NEVER: Final = 0
PINNED: Final = np.iinfo(np.int64).max
_log = log.get("offload")


class OffloadError(RuntimeError):
    """The model cannot be served with its experts on disk."""


@dataclass(slots=True)
class Table:
    """The slots of one layer. `views[i][slot]` is the writable byte row of extent `i`;
    `payload` is what the model's block computes with."""

    capacity: int
    payload: Any
    views: tuple[np.ndarray, ...]
    arrays: tuple[mx.array, ...]
    identity: bool = False
    # The last output computed from this table: it is evaluated before a slot is overwritten.
    pending: list[mx.array] = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        return sum(int(array.nbytes) for array in self.arrays)


class TableFactory(Protocol):
    """Builds the tables of one layer in the layout of its block."""

    def allocate(self, capacity: int) -> Table: ...

    def adopt(self, table: Table) -> None:
        """Make a table allocated for another layer this layer's (its fixed rows)."""


@dataclass(frozen=True, slots=True)
class Totals:
    hits: int
    misses: int
    evictions: int
    bytes_read: int
    read_s: float
    sync_s: float
    tokens: int
    prefetch_reads: int
    prefetch_used: int
    cache_bytes: int
    slots_per_layer: tuple[int, ...]
    stream_rows: int = 0
    stream_layers: int = 0
    replans: int = 0
    step_s: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 1.0


@dataclass(slots=True)
class _Counters:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bytes_read: int = 0
    experts_read: int = 0
    read_s: float = 0.0
    sync_s: float = 0.0
    tokens: int = 0
    stream_rows: int = 0
    stream_layers: int = 0
    replans: int = 0
    step_s: float = 0.0


@dataclass(slots=True)
class _LayerState:
    """Which expert sits in which slot, when each was last routed to, and how deep in the order
    of recent use each route found its expert (the miss rate of every table size follows)."""

    slot_of: np.ndarray
    owner: np.ndarray
    last_used: np.ndarray
    depth: np.ndarray
    # Steps that routed to each expert, with what earlier runs left (see USAGE_CARRY).
    counts: np.ndarray
    routes: int = 0


def raw_bytes(array: mx.array) -> np.ndarray:
    """The evaluated array's own buffer as writable bytes, whatever its dtype."""
    return np.frombuffer(memoryview(array).cast("B"), dtype=np.uint8)


def measure_sync(steps: int, width: int, experts: int, top_k: int) -> float:
    """Seconds one read of a layer's routing choices on the CPU adds to a step that would
    otherwise be queued on the GPU without waiting: a chain of layers shaped like a router (a
    product of `width`, the `top_k` of `experts` scores), run with and without the read."""
    key = mx.random.key(0)
    mix = mx.random.normal((width, width), key=key) / width
    router = mx.random.normal((width, experts), key=key)
    start = mx.ones((1, width))
    mx.eval(mix, router, start)

    def run(sync: bool) -> float:
        current = start
        started = time.perf_counter()
        for _ in range(steps):
            current = mx.tanh(current @ mix)
            chosen = mx.argpartition(-(current @ router), kth=top_k - 1, axis=-1)[..., :top_k]
            if sync:
                chosen = mx.array(np.array(chosen, copy=False))
            current = current + mx.take(router, chosen.reshape(-1), axis=1).sum(axis=1)
        mx.eval(current)
        return time.perf_counter() - started

    run(True)
    run(False)
    return max(run(True) - run(False), 0.0) / steps


@dataclass(slots=True)
class _MissCost:
    """What one miss adds to a decode step, from the steps themselves: the slope of the time the
    paged layers of a step took over the misses it had. It counts what the read alone does not:
    the GPU slows down after waiting for the disk."""

    steps: int = 0
    misses: float = 0.0
    misses_squared: float = 0.0
    seconds: float = 0.0
    product: float = 0.0

    def add(self, misses: int, seconds: float) -> None:
        self.steps += 1
        self.misses += misses
        self.misses_squared += misses * misses
        self.seconds += seconds
        self.product += misses * seconds

    def slope(self) -> float | None:
        spread = self.steps * self.misses_squared - self.misses * self.misses
        if spread <= 0:
            return None
        return max((self.steps * self.product - self.misses * self.seconds) / spread, 0.0)


class ExpertStore:
    def __init__(
        self,
        layout: ExpertLayout,
        factories: Sequence[TableFactory],
        *,
        cache_bytes: int,
        rows_per_step: int = 1,
        readers: int | None = None,
        auto: bool = False,
        fixed_plan: planning.Plan | None = None,
        usage_path: Path | None = None,
        warm: bool = True,
    ) -> None:
        if len(factories) != layout.layers:
            raise OffloadError(
                f"{len(factories)} paged blocks for a checkpoint of {layout.layers} MoE layers"
            )
        self._layout = layout
        self._factories = tuple(factories)
        self._rows = max(rows_per_step, 1)
        self._auto = auto
        self._fixed = fixed_plan
        self._lock = threading.RLock()
        self._local = threading.local()
        self._buffers: list[mmap.mmap] = []
        self._buffers_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            readers or os.cpu_count() or 1, thread_name_prefix="expert-read"
        )
        self._files: dict[Path, tuple[int, int]] = {}
        self._scratch_bytes = (
            loader._round_up(max(extent.row_bytes for extent in layout.extents[0]))
            + 2 * loader.IO_ALIGN_BYTES
        )
        self._counters = _Counters()
        self._tick = NEVER
        self._states = [self._fresh_state(0) for _ in range(layout.layers)]
        self._tables: list[Table] = []
        self._stream: Table | None = None
        self._stream_holds: int | None = None
        self._self_check = False
        self._lead = -1
        self._last_paged = -1
        self._step_started = 0.0
        self._step_misses = 0
        self._step_plain = False
        self._miss_cost = _MissCost()
        self._closed = False
        self._usage_path = usage_path
        self._granted = cache_bytes
        self._regrow_wait = layout.experts
        self._regrow_at = 0
        self._regrown_at: int | None = None
        try:
            self._open_files()
            self._costs = self._measure_costs()
            self._load_usage()
            self._plan = self._choose(cache_bytes)
            self._budget = cache_bytes
            self._replan_at = layout.experts
            self._build()
            if warm:
                self._warm()
        except BaseException:
            self.close()
            raise

    # -- the model's side ------------------------------------------------------------------

    @property
    def layout(self) -> ExpertLayout:
        return self._layout

    @property
    def plan(self) -> planning.Plan:
        return self._plan

    def table(self, layer: int) -> Table:
        return self._tables[layer]

    def row_capacity(self) -> int:
        """Rows one step can route in every paged layer without falling back to a whole-layer
        read, were all their experts different."""
        return min(table.capacity for table in self._tables) // self._layout.experts_per_token

    def resolve(
        self, layer: int, inds: mx.array, *, shared: bool = False, whole: bool = False
    ) -> tuple[Table, mx.array]:
        """The table to compute with and `inds` rewritten as its slot numbers.

        Blocks until every routed expert is in the table. A pass that routes to more experts than
        the table holds gets a table shaped like the whole layer (slot = expert), which lasts
        until the next such pass; so does a pass the caller sorts by expert (`whole`), because
        MLX picks the kernel of a sorted pass by the number of rows in the table, and only a
        table of the layer's own size computes what a model held in memory does, bit for bit.
        With `shared` one more column names the row after the last slot.
        """
        with self._lock:
            started = time.perf_counter()
            read_before = self._counters.read_s
            if layer == self._lead:
                self._step_started = started
                self._step_misses = self._counters.misses
                self._step_plain = True
                if self._counters.tokens >= self._replan_at:
                    self._replan()
            table = self._tables[layer]
            mx.eval(inds, *table.pending)
            ids = np.array(inds, copy=False).astype(np.intp)
            needed = np.unique(ids)
            rows = ids.size // ids.shape[-1]
            if whole or needed.size > table.capacity:
                own = table
                table = self._stream_layer(layer, needed)
                self._keep_latest(layer, own, table, ids)
                slots = ids
                self._step_plain = False
                self._counters.stream_rows += rows
            else:
                slots = self._acquire(layer, table, ids, needed)
                if layer == self._lead:
                    self._counters.tokens += rows
            if shared:
                tail = np.full((*slots.shape[:-1], 1), table.capacity, dtype=slots.dtype)
                slots = np.concatenate([slots, tail], axis=-1)
            out = mx.array(slots.astype(np.uint32))
            ended = time.perf_counter()
            self._counters.sync_s += ended - started - (self._counters.read_s - read_before)
            if layer == self._last_paged:
                # The span of the paged layers of one pass: what the step spent between its
                # first routing choice and its last, reads and syncs included.
                self._counters.step_s += ended - self._step_started
                if self._step_plain:
                    self._miss_cost.add(
                        self._counters.misses - self._step_misses, ended - self._step_started
                    )
            return table, out

    def acquire(self, layer: int, expert_ids: np.ndarray) -> np.ndarray:
        """Slot numbers of `expert_ids` in the layer's table, reading the missing ones first."""
        with self._lock:
            table = self._tables[layer]
            ids = np.asarray(expert_ids).astype(np.intp)
            needed = np.unique(ids)
            if needed.size > table.capacity:
                raise OffloadError(
                    f"{needed.size} experts asked of layer {layer}, whose table holds "
                    f"{table.capacity}"
                )
            mx.eval(table.pending)
            return self._acquire(layer, table, ids, needed)

    def stream_layer(self, layer: int) -> Table:
        """Every expert of the layer in a transient table (slot = expert), outside the cache."""
        with self._lock:
            return self._stream_layer(layer)

    @staticmethod
    def note(table: Table, output: mx.array) -> None:
        """Remember what was computed from `table`, to finish it before the table changes."""
        table.pending = [output]

    # -- the governor's side ---------------------------------------------------------------

    @property
    def nbytes(self) -> int:
        stream = self._stream.nbytes if self._stream is not None else 0
        return sum(table.nbytes for table in self._tables) + stream

    @property
    def cache_bytes(self) -> int:
        return self._budget

    def floor_bytes(self) -> int:
        layout = self._layout
        return sizing.expert_cache_floor(
            expert_bytes=layout.expert_bytes,
            layers=layout.layers,
            experts=layout.experts,
            experts_per_token=layout.experts_per_token,
            rows_per_step=self._rows,
        )

    def resize(self, cache_bytes: int) -> int:
        """Re-plan for a new budget (never below one step's experts); returns the budget kept.
        The budget is the store's to keep: what it sheds under pressure comes back up to it."""
        with self._lock:
            self._granted = max(cache_bytes, self.floor_bytes())
            return self._set_budget(self._granted)

    def _set_budget(self, cache_bytes: int) -> int:
        budget = max(cache_bytes, self.floor_bytes())
        self._budget = budget
        self._adopt(self._choose(budget))
        return budget

    def shed(self) -> int:
        """Give memory back under pressure: the transient table, then a share of the cache."""
        with self._lock:
            before = self.nbytes
            self.release_stream()
            tokens = self._counters.tokens
            regrown = self._regrown_at
            if regrown is not None and tokens - regrown < self._regrow_wait:
                # The step back did not last: the next one waits longer.
                self._regrow_wait *= REGROW_BACKOFF
            else:
                self._regrow_wait = self._layout.experts
            self._regrown_at = None
            self._regrow_at = tokens + self._regrow_wait
            self._set_budget(SHED_KEEP.of(self._budget))
            mx.clear_cache()
            return max(before - self.nbytes, 0)

    def regrow(self) -> int:
        """Take back one step of a budget given up under pressure; the caller asks while memory
        is calm. Nothing happens until the store has served its wait in tokens since the shed
        (or the last step back). Returns the budget in force."""
        with self._lock:
            tokens = self._counters.tokens
            if self._budget >= self._granted or tokens < self._regrow_at:
                return self._budget
            keep = SHED_KEEP
            target = min(self._budget * keep.denominator // keep.numerator, self._granted)
            self._regrown_at = tokens
            self._regrow_at = tokens + self._regrow_wait
            budget = self._set_budget(target)
            _log.info("offload_regrown", cache_bytes=budget, granted_bytes=self._granted)
            return budget

    def release_stream(self) -> None:
        with self._lock:
            if self._stream is not None:
                mx.eval(self._stream.pending)
            self._stream = None
            self._stream_holds = None

    def stats(self) -> Totals:
        counters = self._counters
        return Totals(
            hits=counters.hits,
            misses=counters.misses,
            evictions=counters.evictions,
            bytes_read=counters.bytes_read,
            read_s=counters.read_s,
            sync_s=counters.sync_s,
            tokens=counters.tokens,
            prefetch_reads=0,
            prefetch_used=0,
            cache_bytes=self._budget,
            slots_per_layer=tuple(table.capacity for table in self._tables),
            stream_rows=counters.stream_rows,
            stream_layers=counters.stream_layers,
            replans=counters.replans,
            step_s=counters.step_s,
        )

    def set_self_check(self, result: bool) -> None:
        self._self_check = result

    def frame(self) -> protocol.OffloadStats:
        """The `offload` object of a stats frame."""
        counters = self._counters
        return protocol.OffloadStats(
            hits=counters.hits,
            misses=counters.misses,
            evictions=counters.evictions,
            bytes_read=counters.bytes_read,
            read_s=counters.read_s,
            sync_s=counters.sync_s,
            tokens=counters.tokens,
            step_s=counters.step_s,
            cache_bytes=self._budget,
            slots_per_layer=self._plan.slots,
        )

    def report(self, resident_bytes: int) -> protocol.OffloadReport:
        """The `offload` object of the ready frame's memory report."""
        return protocol.OffloadReport(
            mode=sizing.Offload.ON.value,
            auto=self._auto,
            cache_bytes=self._budget,
            slots_per_layer=self._plan.slots,
            resident_bytes=resident_bytes,
            read_bytes_per_s=self._layout.expert_bytes / max(self._costs.read_s, 1e-9),
            self_check=self._self_check,
            full_layers=len(self._plan.full),
            paged_layers=self._plan.paged,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.save_usage()
        self._pool.shutdown(wait=True)
        self._tables = []
        self._stream = None
        for buffer in self._buffers:
            buffer.close()
        self._buffers = []
        for fd, _ in self._files.values():
            os.close(fd)
        self._files = {}

    # -- planning --------------------------------------------------------------------------

    def _fresh_state(self, capacity: int) -> _LayerState:
        experts = self._layout.experts
        return _LayerState(
            slot_of=np.full(experts, -1, dtype=np.intp),
            owner=np.full(capacity, -1, dtype=np.intp),
            last_used=np.full(experts, NEVER, dtype=np.int64),
            depth=np.zeros(experts + 1, dtype=np.int64),
            counts=np.zeros(experts, dtype=np.int64),
        )

    def _miss_rate(self, layer: int, slots: int) -> float:
        state = self._states[layer]
        experts = self._layout.experts
        if state.routes < experts * self._layout.experts_per_token:
            return planning.prior_miss_rate(slots, experts)
        return 1.0 - float(state.depth[:slots].sum()) / state.routes

    def _read_cost(self) -> float:
        """What a miss costs a step: the slope the steps show once they have had as many as a
        layer has experts, never below what the reads themselves took."""
        counters = self._counters
        read = self._costs.read_s
        if counters.experts_read >= self._layout.experts_per_token:
            read = counters.read_s / counters.experts_read
        slope = self._miss_cost.slope()
        if slope is None or self._miss_cost.steps < self._layout.experts:
            return read
        return max(slope, read)

    def _choose(self, cache_bytes: int) -> planning.Plan:
        if self._fixed is not None:
            return self._fixed
        layout = self._layout
        # A model that is not held whole keeps room for the table of a prompt pass, which takes
        # one layer whole at a time.
        whole = cache_bytes >= layout.experts_bytes
        try:
            return planning.choose(
                layers=layout.layers,
                experts=layout.experts,
                top_k=layout.experts_per_token,
                expert_bytes=layout.expert_bytes,
                cache_bytes=cache_bytes if whole else cache_bytes - layout.layer_bytes,
                min_slots=layout.experts_per_token * self._rows,
                costs=planning.Costs(self._costs.sync_s, self._read_cost()),
                miss_rate=self._miss_rate,
            )
        except planning.PlanError as exc:
            raise OffloadError(str(exc)) from exc

    def _predicted(self, plan: planning.Plan) -> float:
        top_k = self._layout.experts_per_token
        read = self._read_cost()
        return sum(
            self._costs.sync_s + top_k * self._miss_rate(layer, plan.slots) * read
            for layer in range(plan.layers)
            if layer not in plan.full
        )

    def _replan(self) -> None:
        """Called when the routes seen have doubled: take a plan the measurements favour."""
        self._replan_at = max(self._counters.tokens, self._replan_at) * 2
        self.save_usage()
        candidate = self._choose(self._budget)
        current = self._predicted(self._plan)
        if (candidate.full, candidate.slots) == (self._plan.full, self._plan.slots):
            return
        if not planning.worth_replacing(current, candidate.predicted_s):
            return
        _log.info(
            "offload_replanned",
            full_layers=len(candidate.full),
            slots=candidate.slots,
            predicted_ms=candidate.predicted_s * 1e3,
            was_full_layers=len(self._plan.full),
            was_slots=self._plan.slots,
            was_predicted_ms=current * 1e3,
            tokens=self._counters.tokens,
        )
        self._counters.replans += 1
        self._adopt(candidate)

    # -- use across runs -------------------------------------------------------------------

    def _load_usage(self) -> None:
        """Start the counts of use from what an earlier run of this model left, if anything:
        a file of another shape, or one that cannot be read, is as good as none."""
        path = self._usage_path
        if path is None:
            return
        layout = self._layout
        try:
            saved = json.loads(path.read_text())
            counts = np.asarray(saved["counts"], dtype=np.int64)
            fits = saved["version"] == USAGE_VERSION and counts.shape == (
                layout.layers,
                layout.experts,
            )
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            _log.warning("offload_usage_unreadable", path=str(path), reason=str(exc))
            return
        if not fits or bool((counts < 0).any()):
            _log.warning("offload_usage_ignored", path=str(path), reason="another model's shape")
            return
        carry = USAGE_CARRY
        for state, row in zip(self._states, counts, strict=True):
            state.counts = row * carry.numerator // carry.denominator

    def save_usage(self) -> None:
        """Write the counts of use beside the model's caches, for the next load to warm from."""
        path = self._usage_path
        if path is None:
            return
        with self._lock:
            counts = [state.counts.tolist() for state in self._states]
        body = json.dumps({"version": USAGE_VERSION, "counts": counts})
        scratch = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            scratch.write_text(body)
            os.replace(scratch, path)
        except OSError as exc:
            _log.warning("offload_usage_not_saved", path=str(path), reason=str(exc))

    def _warm(self) -> None:
        """Fill every paged table before the first request: the experts earlier runs routed to
        most, the lowest numbers first among equals (so also without a history). The least used
        of them are the first to make room."""
        started = time.perf_counter()
        filled = 0
        for layer, table in enumerate(self._tables):
            if table.identity:
                continue
            state = self._states[layer]
            order = np.argsort(-state.counts, kind="stable")[: table.capacity]
            slots = np.arange(order.size, dtype=np.intp)
            self._read(layer, table, order, slots, burst=True)
            state.slot_of[order] = slots
            state.owner[: order.size] = order
            # Most used last: it is the last the table gives up.
            state.last_used[order[::-1]] = self._tick + 1 + slots
            filled += int(order.size)
        if filled:
            self._tick += max(table.capacity for table in self._tables)
            _log.info(
                "offload_warmed",
                experts=filled,
                from_history=self._usage_path is not None
                and any(bool(state.counts.any()) for state in self._states),
                ms=(time.perf_counter() - started) * 1e3,
            )

    def _build(self) -> None:
        plan = self._plan
        self._tables = []
        for layer in range(plan.layers):
            self._tables.append(self._new_table(layer, plan.capacity(layer), None))
        self._set_lead()
        if self._lead >= 0 and self._fixed is None:
            # The table of a prompt pass is part of the budget: it is held from the start, so
            # that the footprint of the idle engine already counts it.
            self._stream = self._factories[self._lead].allocate(self._layout.experts)
            self._stream.identity = True

    def _adopt(self, plan: planning.Plan) -> None:
        """Move to `plan`: tables that shrink go first, so the memory they free pays for those
        that grow."""
        order = sorted(
            range(plan.layers),
            key=lambda layer: plan.capacity(layer) - self._tables[layer].capacity,
        )
        shrank = False
        for layer in order:
            old = self._tables[layer]
            capacity = plan.capacity(layer)
            if capacity == old.capacity:
                continue
            shrank = shrank or capacity < old.capacity
            mx.eval(old.pending)
            self._tables[layer] = self._new_table(layer, capacity, old)
            del old
            if shrank:
                mx.clear_cache()
        self._plan = plan
        self._set_lead()

    def _set_lead(self) -> None:
        paged = [layer for layer, table in enumerate(self._tables) if not table.identity]
        self._lead = paged[0] if paged else -1
        self._last_paged = paged[-1] if paged else -1

    def _new_table(self, layer: int, capacity: int, old: Table | None) -> Table:
        """A table of `capacity` for the layer: whole and filled from disk, or paged and seeded
        with the most recently used experts of the table it replaces."""
        experts = self._layout.experts
        table = self._factories[layer].allocate(capacity)
        state = self._states[layer]
        fresh = self._fresh_state(capacity)
        fresh.last_used, fresh.depth, fresh.routes = state.last_used, state.depth, state.routes
        fresh.counts = state.counts
        if capacity >= experts:
            table.identity = True
            everyone = np.arange(experts, dtype=np.intp)
            self._read(layer, table, everyone, everyone, burst=True)
            fresh.slot_of, fresh.owner = everyone, everyone.copy()
        elif old is not None:
            held = np.flatnonzero(state.slot_of >= 0)
            keep = held[np.argsort(-state.last_used[held], kind="stable")][:capacity]
            for view, source in zip(table.views, old.views, strict=True):
                view[: keep.size] = source[state.slot_of[keep]]
            fresh.slot_of[keep] = np.arange(keep.size, dtype=np.intp)
            fresh.owner[: keep.size] = keep
        self._states[layer] = fresh
        return table

    # -- the cache -------------------------------------------------------------------------

    def _acquire(self, layer: int, table: Table, ids: np.ndarray, needed: np.ndarray) -> np.ndarray:
        state = self._states[layer]
        self._tick += 1
        seen = state.last_used[needed]
        # Experts routed to since this one was: its depth in the order of recent use.
        depth = (state.last_used[None, :] > seen[:, None]).sum(axis=1)
        depth[seen == NEVER] = self._layout.experts
        np.add.at(state.depth, depth, 1)
        state.counts[needed] += 1
        state.routes += int(needed.size)
        missing = needed[state.slot_of[needed] < 0]
        self._counters.hits += int(needed.size - missing.size)
        self._counters.misses += int(missing.size)
        if missing.size:
            self._admit(layer, table, state, needed, missing)
        state.last_used[needed] = self._tick
        slots: np.ndarray = state.slot_of[ids]
        return slots

    def _keep_latest(self, layer: int, table: Table, stream: Table, ids: np.ndarray) -> None:
        """After a pass over the whole-layer table, leave in the layer's own table the experts
        its last positions routed to, as many as it holds: the next step most likely asks for
        them, and here they cost a copy, not a read."""
        state = self._states[layer]
        latest = ids.reshape(-1)[::-1]
        experts, first = np.unique(latest, return_index=True)
        chosen = experts[np.argsort(first, kind="stable")][: table.capacity]
        self._tick += 1
        missing = chosen[state.slot_of[chosen] < 0]
        if missing.size:
            self._admit(layer, table, state, chosen, missing, source=stream)
        state.last_used[chosen] = self._tick

    def _admit(
        self,
        layer: int,
        table: Table,
        state: _LayerState,
        needed: np.ndarray,
        missing: np.ndarray,
        *,
        source: Table | None = None,
    ) -> None:
        """Put the `missing` experts in the slots used longest ago, none of them one of `needed`:
        read from disk, or copied from the rows a whole-layer `source` holds them in."""
        owner = state.owner
        age = np.where(owner < 0, -1, state.last_used[np.maximum(owner, 0)])
        present = state.slot_of[needed]
        age[present[present >= 0]] = PINNED
        if missing.size < age.size:
            victims = np.argpartition(age, missing.size - 1)[: missing.size]
        else:
            victims = np.arange(age.size, dtype=np.intp)
        evicted = owner[victims]
        evicted = evicted[evicted >= 0]
        self._counters.evictions += int(evicted.size)
        state.slot_of[evicted] = -1
        if source is None:
            self._read(layer, table, missing, victims)
        else:
            for view, rows in zip(table.views, source.views, strict=True):
                view[victims] = rows[missing]
        owner[victims] = missing
        state.slot_of[missing] = victims

    def _stream_layer(self, layer: int, needed: np.ndarray | None = None) -> Table:
        """The shared whole-layer table with the `needed` experts of `layer` in their own rows
        (every expert when none are named). Rows of experts not asked for keep what an earlier
        pass left there, so a table read in part is never taken for the whole layer."""
        experts = self._layout.experts
        if self._stream is None:
            self._stream = self._factories[layer].allocate(experts)
            self._stream.identity = True
            self._stream_holds = None
        stream = self._stream
        if self._stream_holds != layer:
            mx.eval(stream.pending)
            stream.pending = []
            self._factories[layer].adopt(stream)
            wanted = np.arange(experts, dtype=np.intp) if needed is None else needed
            # What the layer's own table holds is copied from it; the disk gives the rest.
            source = self._tables[layer]
            held = self._states[layer].slot_of[wanted]
            cached = held >= 0
            if cached.any():
                for view, own in zip(stream.views, source.views, strict=True):
                    view[wanted[cached]] = own[held[cached]]
            self._read(layer, stream, wanted[~cached], wanted[~cached], burst=True)
            self._stream_holds = layer if needed is None else None
            self._counters.stream_layers += 1
        return stream

    # -- the disk --------------------------------------------------------------------------

    def _open_files(self) -> None:
        for extents in self._layout.extents:
            for extent in extents:
                if extent.file in self._files:
                    continue
                fd = os.open(extent.file, os.O_RDONLY)
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                self._files[extent.file] = (fd, os.fstat(fd).st_size)

    def _scratch(self) -> mmap.mmap:
        buffer: mmap.mmap | None = getattr(self._local, "buffer", None)
        if buffer is None:
            buffer = mmap.mmap(-1, self._scratch_bytes)
            self._local.buffer = buffer
            with self._buffers_lock:
                self._buffers.append(buffer)
        return buffer

    def _load(self, layer: int, table: Table, task: tuple[int, int, int]) -> None:
        """Read the tensors of one projection of an expert into a slot: `task` is the expert,
        the slot and the projection's place among the layer's."""
        expert, slot, group = task
        scratch = self._scratch()
        parts = len(self._layout.parts)
        chosen = slice(group * parts, (group + 1) * parts)
        extents = self._layout.extents[layer][chosen]
        for view, extent in zip(table.views[chosen], extents, strict=True):
            fd, size = self._files[extent.file]
            lead = loader._read_aligned(
                fd, scratch, extent.row_offset(expert), extent.row_bytes, size
            )
            view[slot] = np.frombuffer(scratch, dtype=np.uint8, count=extent.row_bytes, offset=lead)

    def _read(
        self,
        layer: int,
        table: Table,
        experts: np.ndarray,
        slots: np.ndarray,
        *,
        burst: bool = False,
    ) -> None:
        """Read `experts` of the layer into `slots`. A `burst` (a whole layer, a table being
        filled) counts as bytes read and not as time per miss: its reads overlap as the few of
        a decode step do not, and would make a miss look cheaper than it is."""
        started = time.perf_counter()
        pairs = list(zip(experts.tolist(), slots.tolist(), strict=True))
        # One task per projection: the reads of a lone expert overlap too.
        groups = len(self._layout.extents[layer]) // len(self._layout.parts)
        tasks = [(expert, slot, group) for expert, slot in pairs for group in range(groups)]
        try:
            for _ in self._pool.map(lambda task: self._load(layer, table, task), tasks):
                pass
        except (OSError, loader.SafetensorsError) as exc:
            raise OffloadError(
                f"reading experts of layer {layer} from the checkpoint failed: {exc}"
            ) from exc
        self._counters.bytes_read += len(pairs) * self._layout.expert_bytes
        if burst:
            return
        self._counters.read_s += time.perf_counter() - started
        self._counters.experts_read += len(pairs)

    def _measure_costs(self) -> planning.Costs:
        """What a round trip and the read of an expert cost here, measured before any plan."""
        layout = self._layout
        width = layout.extents[0][0].row_shape[0]
        sync = measure_sync(
            layout.layers * SYNC_PROBE_PASSES, width, layout.experts, layout.experts_per_token
        )
        top_k = layout.experts_per_token
        table = self._factories[0].allocate(top_k)
        burst = np.arange(top_k, dtype=np.intp)
        elapsed = 0.0
        for _ in range(READ_PROBE_REPEATS):
            started = time.perf_counter()
            self._read(0, table, burst, burst)
            elapsed = time.perf_counter() - started
        self._counters = _Counters()
        costs = planning.Costs(sync_s=sync, read_s=elapsed / top_k)
        _log.info(
            "offload_costs_measured", sync_us=costs.sync_s * 1e6, read_expert_us=costs.read_s * 1e6
        )
        return costs

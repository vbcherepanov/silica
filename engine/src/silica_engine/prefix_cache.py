"""Two-tier prefix cache: KV state of finished sequences, in RAM and on the SSD.

A new prompt that starts with tokens we have already processed reuses their KV state instead
of running prefill again. Entries are found through a chain of block hashes (the hash of block
k covers every token before it), so a lookup costs a few dictionary probes regardless of how
many entries exist. RAM is the fast tier; under memory pressure entries move to safetensors
files on disk, where they also survive a restart.

All public methods must be called from the engine thread. File and SQLite work happens on one
background thread, so decoding never waits for the disk.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import os
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import mlx.core as mx
import numpy as np
import numpy.typing as npt
from mlx_lm.models.cache import (
    can_trim_prompt_cache,
    load_prompt_cache,
    save_prompt_cache,
    trim_prompt_cache,
)

from silica_engine import log
from silica_engine.disk_budget import DirLock, DiskGuard

BLOCK_TOKENS: Final = 32
# Entries waiting for the disk may hold at least this share of the KV budget in RAM.
SPILL_BACKLOG_KV_SHARE: Final = 0.25
# A disk entry must save at least this much time per reuse, reading it back included; shorter
# prefixes cost less to compute again than the disk space they would take.
DISK_MIN_SAVED_S: Final = 1.0
# Used until the first real measurements: prompt tokens per second of prefill and bytes per
# second of reading an entry back from disk (measured: about 250 MB/s for 0.5 GB entries).
DEFAULT_PREFILL_TOKENS_PER_S: Final = 500.0
DEFAULT_DISK_READ_BYTES_PER_S: Final = 256.0 * 1024**2
RATE_EMA_ALPHA: Final = 0.3
# An entry read from disk exists twice for a moment: as read, and as the batch's copy.
DISK_HIT_COPIES: Final = 2
# Size of the reads that bring an entry file into the operating system's memory ahead of its use.
READAHEAD_CHUNK_BYTES: Final = 8 << 20
# Entry files that may wait to be read ahead; a request that finds the queue full reads its own.
READAHEAD_QUEUE: Final = 16
# An entry unused for this long is worth half as much to the eviction order.
RECENCY_HALF_LIFE_S: Final = 3600.0
TOUCH_FLUSH_INTERVAL_S: Final = 30.0
WORKER_JOIN_MIN_S: Final = 1.0
SCHEMA_VERSION: Final = 1
_FILE_SUFFIX: Final = ".safetensors"
_TMP_SUFFIX: Final = ".tmp.safetensors"

Tokens = npt.NDArray[np.uint32]
KVState = list[Any]


def spill_backlog_bytes(cache_ram_bytes: int, kv_budget_bytes: int) -> int:
    """RAM that entries waiting to be written may hold: the cache's own RAM, or a share of the
    KV budget when an explicit small cache RAM would leave the queue unusable."""
    return max(cache_ram_bytes, int(kv_budget_bytes * SPILL_BACKLOG_KV_SHARE))


def model_fingerprint(model_dir: Path) -> str:
    """Identity of the weights: KV state from one model must never feed another."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(model_dir.resolve()).encode())
    digest.update((model_dir / "config.json").read_bytes())
    for weights in sorted(model_dir.glob("*.safetensors")):
        stat = weights.stat()
        digest.update(f"{weights.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def chain_hashes(tokens: Tokens) -> list[int]:
    """Hash of every full block, each keyed by the hash of the blocks before it."""
    hashes: list[int] = []
    key = b""
    raw = tokens.tobytes()
    block_bytes = BLOCK_TOKENS * tokens.itemsize
    for start in range(0, len(raw) - block_bytes + 1, block_bytes):
        key = hashlib.blake2b(raw[start : start + block_bytes], digest_size=8, key=key).digest()
        hashes.append(int.from_bytes(key, "little"))
    return hashes


def common_prefix(a: Tokens, b: Tokens) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if len(diff) else n


def _entry_id(tokens: Tokens) -> str:
    return hashlib.blake2b(tokens.tobytes(), digest_size=8).hexdigest()


def _state_nbytes(cache: KVState) -> int:
    return int(sum(c.nbytes for c in cache))


@dataclass(slots=True)
class _Entry:
    id: str
    tokens: Tokens
    chain: list[int]
    nbytes: int
    trimmable: bool
    last_used: float
    cache: KVState | None = None
    on_disk: bool = False
    file_bytes: int = 0
    spilling: bool = False
    spill_failed: bool = False
    # Kept in RAM beyond the cap until the write queue has room for it.
    deferred: bool = False
    supersedes: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Hit:
    cache: KVState
    reused_tokens: int
    from_disk: bool


@dataclass(slots=True)
class CacheCounters:
    queries: int = 0
    hits: int = 0
    cached_tokens: int = 0
    spills: int = 0
    disk_loads: int = 0
    dropped: int = 0
    deferred: int = 0
    disk_full: int = 0


@dataclass(frozen=True, slots=True)
class _SpillJob:
    entry_id: str
    tokens: Tokens
    cache: KVState
    nbytes: int
    trimmable: bool
    last_used: float


@dataclass(frozen=True, slots=True)
class _DeleteJob:
    entry_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _TouchJob:
    stamps: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class _StopJob:
    pass


@dataclass(frozen=True, slots=True)
class _SpillDone:
    entry_id: str
    file_bytes: int
    error: str | None


_Job = _SpillJob | _DeleteJob | _TouchJob | _StopJob


_INDEX_NAME: Final = "index.sqlite"
_INDEX_SIDE_SUFFIXES: Final = ("", "-wal", "-shm", "-journal")


class _IndexUnusable(Exception):
    """The index file cannot be used by this engine: another schema, or damaged."""


def _open_checked(directory: Path) -> sqlite3.Connection:
    db = sqlite3.connect(directory / _INDEX_NAME)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS entries ("
                    " id TEXT PRIMARY KEY,"
                    " n_tokens INTEGER NOT NULL,"
                    " nbytes INTEGER NOT NULL,"
                    " file_bytes INTEGER NOT NULL,"
                    " trimmable INTEGER NOT NULL,"
                    " last_used REAL NOT NULL,"
                    " tokens BLOB NOT NULL)"
                )
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise _IndexUnusable(
                f"prefix cache index has schema {version}, this engine supports {SCHEMA_VERSION}"
            )
        (verdict,) = db.execute("PRAGMA quick_check").fetchone()
        if verdict != "ok":
            raise _IndexUnusable(f"prefix cache index is damaged: {verdict}")
    except BaseException:
        db.close()
        raise
    return db


def _wipe(directory: Path) -> None:
    """Delete the index and every cached entry file: the cache is rebuilt from requests."""
    for suffix in _INDEX_SIDE_SUFFIXES:
        (directory / f"{_INDEX_NAME}{suffix}").unlink(missing_ok=True)
    for path in directory.glob(f"*{_FILE_SUFFIX}"):
        path.unlink(missing_ok=True)


def _open_index(directory: Path) -> sqlite3.Connection:
    """Open the index. A cache of another schema or a damaged one is wiped and recreated:
    it only holds what the next requests can recompute, and must never keep the engine down."""
    try:
        return _open_checked(directory)
    except (_IndexUnusable, sqlite3.DatabaseError) as exc:
        log.get("prefix_cache").warning(
            "disk_index_rebuilt", directory=str(directory), reason=f"{type(exc).__name__}: {exc}"
        )
        _wipe(directory)
        return _open_checked(directory)


class _ReadAhead(threading.Thread):
    """Reads entry files through, so that the operating system has them in memory by the time a
    request that needs one is started: the read then costs a copy instead of a trip to the disk.
    It touches no MLX state."""

    def __init__(self, wanted: set[str]) -> None:
        super().__init__(name="silica-prefix-readahead", daemon=True)
        self.jobs: queue.Queue[tuple[str, Path] | None] = queue.Queue(maxsize=READAHEAD_QUEUE)
        # Ids of the entries a waiting request still needs; the others are skipped.
        self._wanted = wanted

    def stop(self) -> None:
        """Drop what is queued and end the thread. The queue is emptied first, so that the
        stop marker always fits, however many files were waiting."""
        self._wanted.clear()
        with contextlib.suppress(queue.Empty):
            while True:
                self.jobs.get_nowait()
        self.jobs.put(None)

    def run(self) -> None:
        buffer = bytearray(READAHEAD_CHUNK_BYTES)
        while (job := self.jobs.get()) is not None:
            entry_id, path = job
            if entry_id not in self._wanted:
                continue
            try:
                with path.open("rb", buffering=0) as handle:
                    while handle.readinto(buffer):
                        pass
            except OSError as exc:
                log.get("prefix_cache.readahead").debug(
                    "readahead_failed", path=str(path), error=str(exc)
                )


class _DiskWorker(threading.Thread):
    """Owns the cache directory and its SQLite index."""

    def __init__(self, directory: Path, done: queue.SimpleQueue[_SpillDone]) -> None:
        super().__init__(name="silica-prefix-disk", daemon=True)
        self._dir = directory
        self._done = done
        self.jobs: queue.Queue[_Job] = queue.Queue()
        self._log = log.get("prefix_cache.disk")

    def path(self, entry_id: str) -> Path:
        return self._dir / f"{entry_id}{_FILE_SUFFIX}"

    def run(self) -> None:
        db = _open_index(self._dir)
        try:
            while True:
                job = self.jobs.get()
                if isinstance(job, _StopJob):
                    return
                try:
                    self._process(db, job)
                except Exception as exc:  # noqa: BLE001 - an unanswered spill would block preemption
                    self._log.error(
                        "disk_job_failed",
                        job=type(job).__name__,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    if isinstance(job, _SpillJob):
                        self._done.put(_SpillDone(job.entry_id, 0, str(exc)))
        finally:
            db.close()

    def _process(self, db: sqlite3.Connection, job: _SpillJob | _DeleteJob | _TouchJob) -> None:
        if isinstance(job, _SpillJob):
            self._spill(db, job)
        elif isinstance(job, _DeleteJob):
            with db:
                db.executemany("DELETE FROM entries WHERE id = ?", [(i,) for i in job.entry_ids])
            for entry_id in job.entry_ids:
                self.path(entry_id).unlink(missing_ok=True)
        else:
            with db:
                db.executemany(
                    "UPDATE entries SET last_used = ? WHERE id = ?",
                    [(stamp, entry_id) for entry_id, stamp in job.stamps],
                )

    def _spill(self, db: sqlite3.Connection, job: _SpillJob) -> None:
        final = self.path(job.entry_id)
        tmp = self._dir / f"{job.entry_id}{_TMP_SUFFIX}"
        save_prompt_cache(str(tmp), job.cache, {"entry_id": job.entry_id})
        os.replace(tmp, final)
        file_bytes = final.stat().st_size
        with db:
            db.execute(
                "INSERT OR REPLACE INTO entries"
                "(id, n_tokens, nbytes, file_bytes, trimmable, last_used, tokens)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    job.entry_id,
                    len(job.tokens),
                    job.nbytes,
                    file_bytes,
                    int(job.trimmable),
                    job.last_used,
                    job.tokens.tobytes(),
                ),
            )
        self._done.put(_SpillDone(job.entry_id, file_bytes, None))


class PrefixCache:
    def __init__(
        self,
        *,
        ram_cap_bytes: int,
        min_tokens: int,
        disk_dir: Path | None,
        disk_cap_bytes: int,
        spill_backlog_bytes: int | None = None,
        defer_bytes: int | None = None,
        disk_min_saved_s: float = DISK_MIN_SAVED_S,
        disk_guard: DiskGuard | None = None,
        disk_lock: DirLock | None = None,
    ) -> None:
        self._log = log.get("prefix_cache")
        self._ram_cap = ram_cap_bytes
        self._min_tokens = max(min_tokens, BLOCK_TOKENS)
        self._disk_cap = disk_cap_bytes
        self._disk_guard = disk_guard
        self._disk_lock = disk_lock
        # Default: what the RAM tier itself may hold.
        self._spill_backlog = ram_cap_bytes if spill_backlog_bytes is None else spill_backlog_bytes
        # Entries that wait in RAM for room in the write queue: bounded like the queue itself.
        self._defer_budget = self._spill_backlog if defer_bytes is None else defer_bytes
        self._deferred_bytes = 0
        self._disk_min_saved_s = disk_min_saved_s
        self._entries: dict[str, _Entry] = {}
        self._by_chain: dict[int, set[str]] = {}
        self._ram_bytes = 0
        self._spilling_bytes = 0
        self._pending_spills = 0
        self._disk_bytes = 0
        self._touched: dict[str, float] = {}
        self._last_touch_flush = time.monotonic()
        self._prefill_rate = DEFAULT_PREFILL_TOKENS_PER_S
        self._disk_read_rate = DEFAULT_DISK_READ_BYTES_PER_S
        self.counters = CacheCounters()
        self._done: queue.SimpleQueue[_SpillDone] = queue.SimpleQueue()
        self._worker: _DiskWorker | None = None
        self._read_ahead_ids: set[str] = set()
        self._readahead: _ReadAhead | None = None
        if disk_dir is not None and disk_cap_bytes > 0:
            disk_dir.mkdir(parents=True, exist_ok=True)
            self._load_index(disk_dir)
            self._worker = _DiskWorker(disk_dir, self._done)
            self._worker.start()
            self._readahead = _ReadAhead(self._read_ahead_ids)
            self._readahead.start()
            self._enforce_disk()

    # --- introspection -------------------------------------------------------------------------

    @property
    def ram_bytes(self) -> int:
        return self._ram_bytes

    @property
    def ram_entries(self) -> int:
        return sum(1 for e in self._entries.values() if e.cache is not None)

    @property
    def disk_bytes(self) -> int:
        return self._disk_bytes

    @property
    def disk_entries(self) -> int:
        return sum(1 for e in self._entries.values() if e.on_disk)

    @property
    def disk_enabled(self) -> bool:
        return self._worker is not None

    @property
    def spills_in_flight(self) -> int:
        return self._pending_spills

    @property
    def deferred_bytes(self) -> int:
        """RAM held beyond the cap by entries that wait for room in the write queue."""
        return self._deferred_bytes

    @property
    def spilling_bytes(self) -> int:
        """RAM held by entries that are being written out: it cannot be taken back until the
        write is done."""
        return self._spilling_bytes

    def set_prefill_rate(self, tokens_per_s: float) -> None:
        """The engine's current prefill speed: what recomputing a prefix would cost."""
        self._prefill_rate = max(tokens_per_s, 1.0)

    def saved_seconds(self, tokens: int, nbytes: int) -> float:
        """Time one reuse of an entry from disk saves: the prefill it skips minus the read."""
        return tokens / self._prefill_rate - nbytes / self._disk_read_rate

    def worth_disk(self, tokens: int, nbytes: int) -> bool:
        return self.saved_seconds(tokens, nbytes) >= self._disk_min_saved_s

    def can_take(self, tokens: int, nbytes: int) -> bool:
        """Whether a finished sequence of `tokens` tokens and `nbytes` of state is worth copying
        out of its batch: it is long enough, and an entry of that size would be kept, in RAM or
        on its way to disk, instead of being dropped as soon as it arrives."""
        if tokens < self._min_tokens:
            return False
        if nbytes <= self._ram_cap:
            return True
        return self.worth_disk(tokens, nbytes) and self._spill_has_room(nbytes)

    def _spill_has_room(self, nbytes: int) -> bool:
        """Whether an entry of `nbytes` may join the entries waiting to be written: they stay in
        RAM until written, so their total is bounded, not their number. One is always taken, or
        an entry bigger than the bound could never be kept."""
        if self._worker is None or self._disk_full():
            return False
        return self._spilling_bytes == 0 or self._spilling_bytes + nbytes <= self._spill_backlog

    def _disk_full(self) -> bool:
        """Whether the volume is short of its reserve, so nothing more may be written."""
        return self._disk_guard is not None and self._disk_guard.is_full()

    # --- startup -------------------------------------------------------------------------------

    def _load_index(self, directory: Path) -> None:
        for leftover in directory.glob(f"*{_TMP_SUFFIX}"):
            leftover.unlink(missing_ok=True)
        db = _open_index(directory)
        try:
            rows = db.execute(
                "SELECT id, nbytes, file_bytes, trimmable, last_used, tokens FROM entries"
            ).fetchall()
            missing: list[tuple[str]] = []
            known: set[str] = set()
            for entry_id, nbytes, file_bytes, trimmable, last_used, blob in rows:
                if not (directory / f"{entry_id}{_FILE_SUFFIX}").is_file():
                    missing.append((entry_id,))
                    continue
                tokens = np.frombuffer(blob, dtype=np.uint32).copy()
                entry = _Entry(
                    id=entry_id,
                    tokens=tokens,
                    chain=chain_hashes(tokens),
                    nbytes=nbytes,
                    trimmable=bool(trimmable),
                    last_used=last_used,
                    on_disk=True,
                    file_bytes=file_bytes,
                )
                self._add_to_index(entry)
                self._disk_bytes += file_bytes
                known.add(entry_id)
            if missing:
                with db:
                    db.executemany("DELETE FROM entries WHERE id = ?", missing)
        finally:
            db.close()
        for path in directory.glob(f"*{_FILE_SUFFIX}"):
            if path.name.removesuffix(_FILE_SUFFIX) not in known:
                path.unlink(missing_ok=True)
        self._log.info(
            "disk_index_loaded", entries=len(known), bytes=self._disk_bytes, stale=len(missing)
        )

    # --- index ---------------------------------------------------------------------------------

    def _add_to_index(self, entry: _Entry) -> None:
        self._entries[entry.id] = entry
        for value in entry.chain:
            self._by_chain.setdefault(value, set()).add(entry.id)

    def _remove_from_index(self, entry: _Entry) -> None:
        self._entries.pop(entry.id, None)
        self._read_ahead_ids.discard(entry.id)
        for value in entry.chain:
            bucket = self._by_chain.get(value)
            if bucket is not None:
                bucket.discard(entry.id)
                if not bucket:
                    del self._by_chain[value]

    def _touch(self, entry: _Entry) -> None:
        entry.last_used = time.time()
        if entry.on_disk:
            self._touched[entry.id] = entry.last_used

    def _submit(self, job: _Job) -> None:
        if self._worker is not None:
            self._worker.jobs.put(job)

    # --- lookup --------------------------------------------------------------------------------

    def _candidates(self, tokens: list[int]) -> Iterator[tuple[_Entry, int]]:
        """The entries that can serve `tokens`, deepest shared prefix first, with the number of
        tokens each would reuse."""
        query: Tokens = np.asarray(tokens, dtype=np.uint32)
        chain = chain_hashes(query)

        # Sharing k blocks implies sharing k-1, so the deepest shared block is found by bisection.
        low, high = 0, len(chain)
        while low < high:
            mid = (low + high + 1) // 2
            if chain[mid - 1] in self._by_chain:
                low = mid
            else:
                high = mid - 1

        for depth in range(low, 0, -1):
            choice = self._best_candidate(query, chain[depth - 1], depth * BLOCK_TOKENS)
            if choice is not None:
                yield choice

    def materialize_cost(self, tokens: list[int]) -> int:
        """Memory that serving `tokens` from the cache takes on top of what is held now: the
        copy the batch is built from, and for an entry on disk the state read back as well."""
        for entry, _ in self._candidates(tokens):
            return entry.nbytes * (1 if entry.cache is not None else DISK_HIT_COPIES)
        return 0

    def materialize_resident(self, tokens: list[int]) -> int:
        """The part of `materialize_cost` that stays once the hit is merged into a lane: the
        state of the sequence itself. The rest is the read-back copy, gone after the merge."""
        for entry, _ in self._candidates(tokens):
            return entry.nbytes
        return 0

    def read_ahead(self, tokens: list[int]) -> None:
        """Have the file of the entry that would serve `tokens` read into the operating system's
        memory in the background, when it is on disk only."""
        worker, readahead = self._worker, self._readahead
        if worker is None or readahead is None:
            return
        for entry, _ in self._candidates(tokens):
            if entry.cache is None and entry.id not in self._read_ahead_ids:
                self._read_ahead_ids.add(entry.id)
                try:
                    readahead.jobs.put_nowait((entry.id, worker.path(entry.id)))
                except queue.Full:
                    self._read_ahead_ids.discard(entry.id)
            return

    def cancel_read_ahead(self, tokens: list[int]) -> None:
        """The request for `tokens` is gone: its entry is no longer read ahead for it."""
        for entry, _ in self._candidates(tokens):
            self._read_ahead_ids.discard(entry.id)
            return

    def entry_ids(self, tokens: list[int]) -> set[str]:
        """The ids of the entries that could serve `tokens`."""
        return {entry.id for entry, _ in self._candidates(tokens)}

    def reclaimable_bytes(self) -> int:
        """RAM that `release_ram` could give back: held by entries that are on disk as well."""
        return sum(
            entry.nbytes
            for entry in self._entries.values()
            if entry.cache is not None and entry.on_disk and not entry.spilling
        )

    def release_ram(self, nbytes: int, keep: set[str]) -> int:
        """Give back RAM held by entries that are also on disk, least recently used first,
        until `nbytes` are freed or none is left to drop. Entries in `keep` stay. Returns how
        many bytes were freed."""
        freed = 0
        skipped = set(keep)
        while freed < nbytes:
            victim = self._lru(
                lambda e: (
                    e.cache is not None and e.on_disk and not e.spilling and e.id not in skipped
                )
            )
            if victim is None:
                break
            victim.cache = None
            self._ram_bytes -= victim.nbytes
            freed += victim.nbytes
        return freed

    def lookup(self, tokens: list[int]) -> Hit | None:
        """KV state covering the longest reusable prefix of `tokens`, at most len(tokens) - 1."""
        self.counters.queries += 1
        for entry, reuse in self._candidates(tokens):
            hit = self._materialize(entry, reuse)
            if hit is not None:
                self.counters.hits += 1
                self.counters.cached_tokens += reuse
                return hit
        return None

    def _best_candidate(
        self, query: Tokens, chain_value: int, shared: int
    ) -> tuple[_Entry, int] | None:
        best: tuple[_Entry, int] | None = None
        for entry_id in self._by_chain.get(chain_value, ()):
            entry = self._entries[entry_id]
            prefix = shared + common_prefix(query[shared:], entry.tokens[shared:])
            # At least one token must be left to feed the model.
            reuse = min(prefix, len(query) - 1)
            needs_trim = reuse < len(entry.tokens)
            if reuse < BLOCK_TOKENS or (needs_trim and not entry.trimmable):
                continue
            if (
                best is None
                or reuse > best[1]
                or (reuse == best[1] and entry.cache is not None and best[0].cache is None)
            ):
                best = (entry, reuse)
        return best

    def _materialize(self, entry: _Entry, reuse: int) -> Hit | None:
        from_disk = entry.cache is None
        if entry.cache is None:
            if self._worker is None:
                return None
            self._enforce_ram(incoming=entry.nbytes)
            started = time.monotonic()
            try:
                loaded = load_prompt_cache(str(self._worker.path(entry.id)))
                mx.eval([c.state for c in loaded])
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self._log.warning("disk_entry_unreadable", entry=entry.id, error=str(exc))
                self._forget(entry)
                return None
            read_s = time.monotonic() - started
            if read_s > 0:
                self._disk_read_rate += RATE_EMA_ALPHA * (
                    entry.file_bytes / read_s - self._disk_read_rate
                )
            entry.cache = loaded
            self._ram_bytes += entry.nbytes
            self.counters.disk_loads += 1
        self._read_ahead_ids.discard(entry.id)
        self._touch(entry)
        # Arrays are shared until written, so the copy costs no memory by itself.
        state = copy.deepcopy(entry.cache)
        excess = len(entry.tokens) - reuse
        if excess > 0:
            trim_prompt_cache(state, excess)
        if from_disk:
            self._enforce_ram()
        return Hit(cache=state, reused_tokens=reuse, from_disk=from_disk)

    # --- insert --------------------------------------------------------------------------------

    def insert(self, tokens: list[int], cache: KVState, *, persist_now: bool = False) -> None:
        """Take ownership of `cache`, the KV state after processing exactly `tokens`."""
        if len(tokens) < self._min_tokens or not cache:
            return
        array: Tokens = np.asarray(tokens, dtype=np.uint32)
        entry_id = _entry_id(array)
        entry = self._entries.get(entry_id)
        nbytes = _state_nbytes(cache)
        # Older entries make room before the new one is materialized, not after.
        self._enforce_ram(incoming=nbytes)
        if entry is None:
            # Detach from the batch the state was cut out of; otherwise the lazy slices keep
            # the whole batch alive.
            mx.eval([c.state for c in cache])
            entry = _Entry(
                id=entry_id,
                tokens=array,
                chain=chain_hashes(array),
                nbytes=nbytes,
                trimmable=can_trim_prompt_cache(cache),
                last_used=time.time(),
                cache=cache,
            )
            if entry.trimmable:
                entry.supersedes = self._absorb_prefixes(entry)
            self._add_to_index(entry)
            self._ram_bytes += entry.nbytes
        else:
            if entry.cache is None:
                mx.eval([c.state for c in cache])
                entry.cache = cache
                self._ram_bytes += entry.nbytes
            self._touch(entry)
        if persist_now:
            self._start_spill(entry)
        self._enforce_ram()

    def _absorb_prefixes(self, entry: _Entry) -> list[str]:
        """Entries that are a strict prefix of `entry` add nothing once it exists."""
        candidates: set[str] = set()
        for value in entry.chain:
            candidates |= self._by_chain.get(value, set())
        superseded: list[str] = []
        for candidate_id in candidates:
            other = self._entries[candidate_id]
            if len(other.tokens) >= len(entry.tokens) or other.spilling:
                continue
            if not np.array_equal(other.tokens, entry.tokens[: len(other.tokens)]):
                continue
            if other.cache is not None:
                self._undefer(other)
                other.cache = None
                self._ram_bytes -= other.nbytes
            if other.on_disk:
                # Kept on disk until the longer entry is safely written.
                superseded.append(other.id)
            else:
                self._remove_from_index(other)
        return superseded

    # --- eviction ------------------------------------------------------------------------------

    def set_ram_cap(self, cap_bytes: int) -> None:
        self._ram_cap = max(cap_bytes, 0)
        self._enforce_ram()

    def _enforce_ram(self, incoming: int = 0) -> None:
        """Evict until the RAM tier plus `incoming` bytes fits its cap. An entry larger than the
        cap never fits: it is not worth evicting everything else for it."""
        incoming = min(incoming, self._ram_cap)
        if self._ram_cap == 0:
            # Memory is short: nothing waits for the disk any longer.
            self._drop_deferred()
        while self._ram_bytes - self._spilling_bytes - self._deferred_bytes + incoming > (
            self._ram_cap
        ):
            victim = self._lru(lambda e: e.cache is not None and not e.spilling and not e.deferred)
            if victim is None:
                return
            if victim.on_disk:
                victim.cache = None
                self._ram_bytes -= victim.nbytes
            elif not (self._start_spill(victim) or self._defer(victim)):
                self._log.info(
                    "entry_dropped", entry=victim.id, tokens=len(victim.tokens), bytes=victim.nbytes
                )
                self._forget(victim)
                self.counters.dropped += 1

    def _defer(self, entry: _Entry) -> bool:
        """Keep `entry` in RAM until the write queue has room, instead of dropping it. Only when
        the disk would take it and the queue is merely busy; the deferred entries have a budget
        of their own and give way to memory pressure."""
        if (
            self._ram_cap == 0
            or entry.spill_failed
            or not self.worth_disk(len(entry.tokens), entry.nbytes)
            or self._worker is None
            or self._disk_full()
            or self._deferred_bytes + entry.nbytes > self._defer_budget
        ):
            return False
        entry.deferred = True
        self._deferred_bytes += entry.nbytes
        self.counters.deferred += 1
        self._log.info(
            "entry_deferred", entry=entry.id, tokens=len(entry.tokens), bytes=entry.nbytes
        )
        return True

    def _undefer(self, entry: _Entry) -> None:
        if entry.deferred:
            entry.deferred = False
            self._deferred_bytes -= entry.nbytes

    def _drop_deferred(self) -> None:
        for entry in [e for e in self._entries.values() if e.deferred]:
            self._undefer(entry)
            self._log.info(
                "entry_dropped",
                entry=entry.id,
                tokens=len(entry.tokens),
                bytes=entry.nbytes,
                reason="memory",
            )
            self._forget(entry)
            self.counters.dropped += 1

    def _promote_deferred(self) -> None:
        """Hand deferred entries to the write queue as it frees up, most recent first."""
        while self._deferred_bytes:
            waiting = [e for e in self._entries.values() if e.deferred]
            if not self._start_spill(max(waiting, key=lambda e: e.last_used)):
                return

    def _start_spill(self, entry: _Entry) -> bool:
        if (
            self._worker is None
            or entry.cache is None
            or entry.on_disk
            or entry.spilling
            or entry.spill_failed
            or not self.worth_disk(len(entry.tokens), entry.nbytes)
        ):
            return False
        if self._disk_full():
            self.counters.disk_full += 1
            return False
        if not self._spill_has_room(entry.nbytes):
            return False
        self._undefer(entry)
        entry.spilling = True
        self._pending_spills += 1
        self._spilling_bytes += entry.nbytes
        self._worker.jobs.put(
            _SpillJob(
                entry_id=entry.id,
                tokens=entry.tokens,
                cache=entry.cache,
                nbytes=entry.nbytes,
                trimmable=entry.trimmable,
                last_used=entry.last_used,
            )
        )
        return True

    def _enforce_disk(self) -> None:
        while self._disk_bytes > self._disk_cap:
            victim = self._least_valuable(lambda e: e.on_disk and not e.spilling)
            if victim is None:
                return
            self._drop_disk_copy(victim)
            self._submit(_DeleteJob((victim.id,)))

    def _drop_disk_copy(self, entry: _Entry) -> None:
        self._disk_bytes -= entry.file_bytes
        entry.on_disk = False
        entry.file_bytes = 0
        self._touched.pop(entry.id, None)
        if entry.cache is None:
            self._remove_from_index(entry)

    def _value(self, entry: _Entry, now: float) -> float:
        """What keeping an entry on disk is worth: seconds saved per byte of disk, fading with
        the time since it was last used."""
        size = max(entry.file_bytes, entry.nbytes, 1)
        age = max(now - entry.last_used, 0.0)
        saved = self.saved_seconds(len(entry.tokens), size)
        return float(saved / size * 0.5 ** (age / RECENCY_HALF_LIFE_S))

    def _least_valuable(self, predicate: Callable[[_Entry], bool]) -> _Entry | None:
        now = time.time()
        victim: _Entry | None = None
        lowest = 0.0
        for entry in self._entries.values():
            if not predicate(entry):
                continue
            value = self._value(entry, now)
            if (
                victim is None
                or value < lowest
                or (value == lowest and entry.last_used < victim.last_used)
            ):
                victim, lowest = entry, value
        return victim

    def _lru(self, predicate: Callable[[_Entry], bool]) -> _Entry | None:
        victim: _Entry | None = None
        for entry in self._entries.values():
            if predicate(entry) and (victim is None or entry.last_used < victim.last_used):
                victim = entry
        return victim

    def _forget(self, entry: _Entry) -> None:
        """Remove an entry from both tiers."""
        had_file = entry.on_disk
        self._undefer(entry)
        if entry.cache is not None:
            entry.cache = None
            self._ram_bytes -= entry.nbytes
        if entry.on_disk:
            self._disk_bytes -= entry.file_bytes
            entry.on_disk = False
            entry.file_bytes = 0
        self._touched.pop(entry.id, None)
        self._remove_from_index(entry)
        if had_file:
            self._submit(_DeleteJob((entry.id,)))

    # --- background results --------------------------------------------------------------------

    def poll(self) -> None:
        """Apply finished disk writes. Cheap; call once per engine iteration."""
        while True:
            try:
                done = self._done.get_nowait()
            except queue.Empty:
                break
            self._on_spill_done(done)
        if self._touched and time.monotonic() - self._last_touch_flush >= TOUCH_FLUSH_INTERVAL_S:
            self._flush_touches()

    def _flush_touches(self) -> None:
        self._submit(_TouchJob(tuple(self._touched.items())))
        self._touched.clear()
        self._last_touch_flush = time.monotonic()

    def _on_spill_done(self, done: _SpillDone) -> None:
        self._pending_spills -= 1
        entry = self._entries.get(done.entry_id)
        if entry is None or not entry.spilling:
            # Forgotten while the write was in flight: the file is an orphan.
            if done.error is None:
                self._submit(_DeleteJob((done.entry_id,)))
            return
        entry.spilling = False
        self._spilling_bytes -= entry.nbytes
        if done.error is not None:
            entry.spill_failed = True
            self._log.warning("spill_failed", entry=entry.id, error=done.error)
        else:
            entry.on_disk = True
            entry.file_bytes = done.file_bytes
            self._disk_bytes += done.file_bytes
            self.counters.spills += 1
            self._drop_superseded(entry)
            self._enforce_disk()
        self._promote_deferred()
        self._enforce_ram()

    def _drop_superseded(self, entry: _Entry) -> None:
        stale: list[str] = []
        for other_id in entry.supersedes:
            other = self._entries.get(other_id)
            if other is None or not other.on_disk or other.spilling:
                continue
            self._drop_disk_copy(other)
            stale.append(other_id)
        entry.supersedes = []
        if stale:
            self._submit(_DeleteJob(tuple(stale)))

    # --- persistence ---------------------------------------------------------------------------

    def persist_one(self) -> bool:
        """Write the most recently used unsaved entry to disk, keeping it in RAM."""
        candidate: _Entry | None = None
        for entry in self._entries.values():
            unsaved = (
                entry.cache is not None
                and not entry.on_disk
                and not entry.spilling
                and not entry.spill_failed
            )
            if unsaved and (candidate is None or entry.last_used > candidate.last_used):
                candidate = entry
        return candidate is not None and self._start_spill(candidate)

    def close(self, persist_seconds: float) -> None:
        """Save what fits into the time budget, then stop the disk thread."""
        worker = self._worker
        if worker is not None:
            deadline = time.monotonic() + persist_seconds
            while time.monotonic() < deadline:
                self.poll()
                if not self.persist_one() and self._pending_spills == 0:
                    break
                with contextlib.suppress(queue.Empty):
                    self._on_spill_done(
                        self._done.get(timeout=max(deadline - time.monotonic(), 0.0))
                    )
            if self._touched:
                self._flush_touches()
            worker.jobs.put(_StopJob())
            worker.join(timeout=max(deadline - time.monotonic(), WORKER_JOIN_MIN_S))
            self._worker = None
        if self._readahead is not None:
            self._readahead.stop()
            self._readahead.join(timeout=WORKER_JOIN_MIN_S)
            self._readahead = None
        if self._disk_lock is not None:
            self._disk_lock.release()
            self._disk_lock = None
        self._entries.clear()
        self._by_chain.clear()
        self._ram_bytes = 0
        self._deferred_bytes = 0

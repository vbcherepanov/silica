"""The n-gram embedding table of Qwen4, read from the checkpoint files instead of held in memory.

Qwen4 looks up sixteen hashed n-grams per token in a table of 160 million rows: 11.5 GB of a
32 GB 4-bit checkpoint, of which one token touches about a kilobyte. mlx-vlm keeps a quantised
table resident. Here the rows are read through a file mapping, so what stays in memory is the
kernel's page cache, which it takes back whenever something else needs the room.

`find` only reads JSON and file headers, so the probe can call it; `mapped_loading` is the part
that touches mlx-vlm.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import mmap
import os
import re
import struct
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from silica_engine import log

if TYPE_CHECKING:
    import mlx.core as mx

MODEL_TYPES: Final = frozenset({"qwen4_moe"})
MARKER: Final = ".ple.ple_embedding.ngram_embedding."
SHARDS: Final = MARKER + "shards."
# After the marker, a table split by hash head (the mlx-lm conversion) names its tensors
# `<head>.<part>`; mlx-vlm's `shards.<n>.<part>` is matched through `SHARDS`.
_PER_HEAD_TAIL: Final = re.compile(r"(\d+)\.(weight|scales|biases)")
LAYOUTS_SUPPORTED: Final = (
    "mlx-vlm (...ngram_embedding.shards.N.{weight,scales,biases}) and "
    "mlx-lm (...ngram_embedding.N.{weight,scales,biases})"
)
INDEX_FILE: Final = "model.safetensors.index.json"
HEADER_LEN_BYTES: Final = 8
WORD_BITS: Final = 32
AFFINE: Final = "affine"
PARTS: Final = {"weight": ("U32", "<u4"), "scales": ("BF16", "<u2"), "biases": ("BF16", "<u2")}
# A cold row is a random read of the SSD; the kernel serves those side by side, one per thread.
READ_THREADS: Final = 32
# A task reads about this many bytes of rows, so that wide rows are not cut finer than narrow ones.
TASK_BYTES: Final = 16 << 10
READAHEAD_THREADS: Final = 4
READAHEAD_BYTES: Final = 64 << 20
READAHEAD_TASK_BYTES: Final = 256 << 10
READ_CHUNK_BYTES: Final = 256 << 20
LOG_EVERY_CALLS: Final = 512
RESIDENT_PARTS: Final = ("scales", "biases")
DIVISOR_KEY: Final = "make_ngram_vocab_size_divisible_by"


class NgramTableError(ValueError):
    """The checkpoint has an n-gram table this engine cannot use."""


@dataclass(frozen=True, slots=True)
class Extent:
    """Where one tensor lies in its file."""

    file: Path
    offset: int
    shape: tuple[int, int]
    nbytes: int


@dataclass(frozen=True, slots=True)
class TableInfo:
    """A quantised table: its shards in row order, each with weight, scales and biases."""

    shards: tuple[dict[str, Extent], ...]
    bits: int
    group_size: int
    # Whether the tensors are one per hash head (sized by the head's prime), not equal shards.
    per_head: bool = False

    @property
    def nbytes(self) -> int:
        return sum(extent.nbytes for shard in self.shards for extent in shard.values())

    @property
    def resident_nbytes(self) -> int:
        """The part of the table a `MappedTable` can keep in memory: scales and biases."""
        return sum(shard[part].nbytes for shard in self.shards for part in RESIDENT_PARTS)

    @property
    def mapped_nbytes(self) -> int:
        """The part that is only ever read through the file mapping: the weights."""
        return self.nbytes - self.resident_nbytes


def is_table_tensor(name: str) -> bool:
    return MARKER in name


def _header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(HEADER_LEN_BYTES))
        return json.loads(handle.read(length)), HEADER_LEN_BYTES + length


def find(model_dir: Path, config: dict[str, Any]) -> TableInfo | None:
    """The table that can be read from the files, or None when mlx-vlm has to load it itself.

    Raises `NgramTableError` for a checkpoint whose layout mlx-vlm cannot load at all.
    """
    if str(config.get("model_type", "")) not in MODEL_TYPES:
        return None
    try:
        weight_map = json.loads((model_dir / INDEX_FILE).read_text())["weight_map"]
    except (OSError, ValueError, KeyError):
        return None
    ordered, per_head = _shard_prefixes([name for name in weight_map if is_table_tensor(name)])
    layout = _quantization(config, ordered)
    if not ordered or layout is None:
        return None
    bits, group_size = layout
    shards = _extents(model_dir, weight_map, ordered)
    if shards is None or not _consistent(shards, bits, group_size):
        return None
    return TableInfo(tuple(shards), bits, group_size, per_head)


def _shard_prefixes(names: Sequence[str]) -> tuple[list[str], bool]:
    """The shards in row order and whether they are per head; none when the table is not a plain
    quantised one. Raises `NgramTableError` for names that fit neither supported layout."""
    tails = [name.partition(MARKER)[2] for name in names]
    per_head = sum(1 for tail in tails if _PER_HEAD_TAIL.fullmatch(tail))
    if per_head and per_head != len(names):
        raise NgramTableError(
            f"the n-gram table mixes tensor names of two layouts; supported: {LAYOUTS_SUPPORTED}"
        )
    prefixes = {name.rpartition(".")[0] for name in names}
    if set(names) != {f"{prefix}.{part}" for prefix in prefixes for part in PARTS} or (
        not per_head and any(SHARDS not in prefix for prefix in prefixes)
    ):
        return [], False
    if not per_head:
        return sorted(prefixes, key=lambda prefix: int(prefix.rpartition(".")[2])), False
    if len({prefix.partition(MARKER)[0] for prefix in prefixes}) != 1:
        return [], False
    ordered = sorted(prefixes, key=lambda prefix: int(prefix.rpartition(".")[2]))
    if [int(prefix.rpartition(".")[2]) for prefix in ordered] != list(range(len(ordered))):
        raise NgramTableError(
            f"the heads of the n-gram table are not numbered from 0 without gaps; "
            f"supported: {LAYOUTS_SUPPORTED}"
        )
    return ordered, True


def _quantization(config: dict[str, Any], prefixes: Sequence[str]) -> tuple[int, int] | None:
    """Bits and group size when every shard shares one affine quantisation."""
    common = config.get("quantization") or config.get("quantization_config") or {}
    found = set()
    for prefix in prefixes:
        own = common.get(prefix)
        params = own if isinstance(own, dict) else common
        found.add((params.get("bits"), params.get("group_size"), params.get("mode", AFFINE)))
    if len(found) != 1:
        return None
    bits, group_size, mode = found.pop()
    if mode != AFFINE or not isinstance(bits, int) or not isinstance(group_size, int):
        return None
    return bits, group_size


def _extents(
    model_dir: Path, weight_map: dict[str, str], prefixes: Sequence[str]
) -> list[dict[str, Extent]] | None:
    headers: dict[str, tuple[dict[str, Any], int]] = {}
    shards: list[dict[str, Extent]] = []
    for prefix in prefixes:
        shard: dict[str, Extent] = {}
        for part, (dtype, _) in PARTS.items():
            name = f"{prefix}.{part}"
            file_name = weight_map[name]
            try:
                if file_name not in headers:
                    headers[file_name] = _header(model_dir / file_name)
                header, data_start = headers[file_name]
                entry = header[name]
            except (OSError, ValueError, KeyError, struct.error):
                return None
            if entry["dtype"] != dtype or len(entry["shape"]) != 2:
                return None
            start, end = entry["data_offsets"]
            rows, columns = entry["shape"]
            shard[part] = Extent(
                model_dir / file_name, data_start + start, (rows, columns), end - start
            )
        shards.append(shard)
    return shards


def _consistent(shards: Sequence[dict[str, Extent]], bits: int, group_size: int) -> bool:
    """Whether every shard has the same row width and one scale and bias per group."""
    width = shards[0]["weight"].shape[1] * WORD_BITS // bits
    return all(
        shard["weight"].shape[1] * WORD_BITS == width * bits
        and width % group_size == 0
        and all(
            shard[part].shape == (shard["weight"].shape[0], width // group_size)
            for part in ("scales", "biases")
        )
        for shard in shards
    )


@dataclass(frozen=True, slots=True)
class TableStats:
    """What a table has done since it was opened."""

    calls: int
    rows_requested: int
    rows_unique: int
    cache_hits: int
    readahead_rows: int
    lookup_seconds: float


@dataclass(frozen=True, slots=True)
class _Fetched:
    """Rows read ahead of the lookup that wants them: sorted ids and their weight rows."""

    rows: np.ndarray[Any, Any]
    weights: np.ndarray[Any, Any]

    @property
    def nbytes(self) -> int:
        return int(self.rows.nbytes + self.weights.nbytes)


class _Counters:
    """Totals behind `TableStats`, guarded by one lock because lookups come from many threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values = [0, 0, 0, 0, 0]
        self._seconds = 0.0

    def lookup(self, requested: int, unique: int, hits: int, seconds: float) -> int:
        """Count one lookup; returns how many lookups have been made."""
        with self._lock:
            self._values[0] += 1
            self._values[1] += requested
            self._values[2] += unique
            self._values[3] += hits
            self._seconds += seconds
            return self._values[0]

    def readahead(self, rows: int) -> None:
        with self._lock:
            self._values[4] += rows

    def snapshot(self) -> TableStats:
        with self._lock:
            calls, requested, unique, hits, ahead = self._values
            return TableStats(calls, requested, unique, hits, ahead, self._seconds)

    def save(self) -> tuple[list[int], float]:
        with self._lock:
            return list(self._values), self._seconds

    def restore(self, saved: tuple[list[int], float]) -> None:
        with self._lock:
            self._values, self._seconds = list(saved[0]), saved[1]


def _read_exact(file: Path, offset: int, target: np.ndarray[Any, Any]) -> None:
    """Fill `target` (contiguous) with the bytes at `offset` of `file`."""
    flat = target.reshape(-1).view(np.uint8)
    fd = os.open(file, os.O_RDONLY)
    try:
        done = 0
        while done < flat.size:
            step = min(READ_CHUNK_BYTES, flat.size - done)
            got = os.preadv(fd, [memoryview(flat[done : done + step])], offset + done)
            if got <= 0:
                raise NgramTableError(f"{file} ends inside the n-gram table")
            done += got
    finally:
        os.close(fd)


class MappedTable:
    """Looks rows up in the checkpoint files. Stands in for mlx-vlm's own table object.

    Weights are read through a file mapping. Scales and biases are small (a fifth of the table's
    bytes, a few bytes per row), so by default they are read once at open and kept in memory:
    a row then costs one page fault instead of three. `prefetch` fills a bounded cache with the
    weight rows of lookups that are still to come. Only a lookup that says its rows were read
    ahead searches that cache: a decode step's rows never are, and searching what the last prompt
    left behind cost it more than the read itself.
    """

    def __init__(
        self, info: TableInfo, *, resident_scales: bool = True, name: str = "ngram_table"
    ) -> None:
        import mlx.core as mx  # noqa: PLC0415 - the probe imports this module without MLX

        self._info = info
        self._log = log.get(name)
        self._maps: dict[Path, mmap.mmap] = {}
        self._shards = [
            {part: self._view(shard[part], PARTS[part][1]) for part in PARTS}
            for shard in info.shards
        ]
        sizes = [shard["weight"].shape[0] for shard in info.shards]
        self._starts = np.cumsum([0, *sizes])
        self.stored_rows = int(self._starts[-1])
        # What the model is told: the stored rows, plus the padding of a table split by head.
        self.row_count = self.stored_rows
        self.row_width = info.shards[0]["weight"].shape[1] * WORD_BITS // info.bits
        # What the rest of the model computes in; another dtype here would widen everything
        # after the lookup to float32.
        self.dtype: mx.Dtype = mx.bfloat16
        self._resident = self._load_resident(info) if resident_scales else {}
        self._mapped_parts = tuple(part for part in PARTS if part not in self._resident)
        self._row_bytes = {
            part: self._shards[0][part].shape[1] * self._shards[0][part].itemsize for part in PARTS
        }
        self._readers = ThreadPoolExecutor(READ_THREADS, thread_name_prefix="ngram-read")
        self._ahead = ThreadPoolExecutor(READAHEAD_THREADS, thread_name_prefix="ngram-ahead")
        self._cache_lock = threading.Lock()
        self._cache: deque[_Fetched] = deque()
        self._cache_bytes = 0
        self._counters = _Counters()
        self._closed = False
        # The ids of the last `__call__`, which a check of ids computed elsewhere compares with.
        self.last_ids: np.ndarray[Any, Any] | None = None

    @property
    def head_sizes(self) -> tuple[int, ...]:
        """The rows of each shard (of each hash head, for a table split by head)."""
        return tuple(int(size) for size in np.diff(self._starts))

    def pad_rows(self, divisor: int) -> None:
        """Report the stored rows rounded up to a multiple of `divisor` to the model.

        mlx-vlm sizes its own table to that multiple and compares it with the one it is given. A
        table split by head ends with the last head, so the padding is only declared: no id the
        model computes reaches it, and `lookup` still refuses it.
        """
        if divisor < 1:
            raise ValueError(f"row padding of {divisor}")
        self.row_count = -(-self.stored_rows // divisor) * divisor

    @property
    def resident_bytes(self) -> int:
        """Bytes held in memory by this table apart from the kernel's page cache."""
        return sum(array.nbytes for array in self._resident.values())

    def stats(self) -> TableStats:
        return self._counters.snapshot()

    @contextlib.contextmanager
    def uncounted(self) -> Iterator[None]:
        """Lookups made inside are not counted and leave `last_ids` as it was: a warm-up is not
        traffic."""
        saved, last = self._counters.save(), self.last_ids
        try:
            yield
        finally:
            self._counters.restore(saved)
            self.last_ids = last

    def _view(self, extent: Extent, dtype: str) -> np.ndarray[Any, Any]:
        mapped = self._maps.get(extent.file)
        if mapped is None:
            with extent.file.open("rb") as handle:
                mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            mapped.madvise(mmap.MADV_RANDOM)  # rows are hashed: reading ahead is wasted
            self._maps[extent.file] = mapped
        count = math.prod(extent.shape)
        flat = np.frombuffer(mapped, dtype=dtype, count=count, offset=extent.offset)
        return flat.reshape(extent.shape)

    def _load_resident(self, info: TableInfo) -> dict[str, np.ndarray[Any, Any]]:
        """Scales and biases of every shard, read front to back into one array each."""
        loaded: dict[str, np.ndarray[Any, Any]] = {}
        for part in RESIDENT_PARTS:
            width = info.shards[0][part].shape[1]
            array = np.empty((self.stored_rows, width), dtype=PARTS[part][1])
            for shard, begin, end in zip(
                info.shards, self._starts[:-1], self._starts[1:], strict=True
            ):
                extent = shard[part]
                _read_exact(extent.file, extent.offset, array[begin:end])
            array.flags.writeable = False
            loaded[part] = array
        return loaded

    def _tasks(
        self, rows: np.ndarray[Any, Any], parts: Sequence[str]
    ) -> list[tuple[int, int, int]]:
        """Runs of the sorted `rows` that lie in one shard, cut to about `TASK_BYTES` each."""
        per_row = max(1, sum(self._row_bytes[part] for part in parts))
        step = max(1, TASK_BYTES // per_row)
        owners = np.searchsorted(self._starts, rows, side="right") - 1
        edges = [0, *(np.flatnonzero(np.diff(owners)) + 1).tolist(), len(rows)]
        return [
            (begin, min(begin + step, last), int(owners[first]))
            for first, last in itertools.pairwise(edges)
            for begin in range(first, last, step)
        ]

    def _copy(
        self,
        rows: np.ndarray[Any, Any],
        out: dict[str, np.ndarray[Any, Any]],
        task: tuple[int, int, int],
    ) -> None:
        begin, end, shard = task
        local = rows[begin:end] - self._starts[shard]
        for part, target in out.items():
            target[begin:end] = self._shards[shard][part][local]

    def _read(
        self,
        rows: np.ndarray[Any, Any],
        out: dict[str, np.ndarray[Any, Any]],
        pool: ThreadPoolExecutor | None,
    ) -> None:
        """Copy the sorted `rows` into `out` from the mapping, on `pool` or in this thread."""
        tasks = self._tasks(rows, list(out))
        if pool is None or len(tasks) == 1:
            for task in tasks:
                self._copy(rows, out, task)
            return
        for done in [pool.submit(self._copy, rows, out, task) for task in tasks]:
            done.result()

    def _cached(
        self, rows: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """Fill `weights` from the read-ahead cache; the mask says which rows it had."""
        found = np.zeros(len(rows), dtype=bool)
        with self._cache_lock:
            entries = list(self._cache)
        for entry in entries:
            first = int(np.searchsorted(rows, entry.rows[0], side="left"))
            last = int(np.searchsorted(rows, entry.rows[-1], side="right"))
            if first == last:
                continue
            wanted = rows[first:last]
            at = np.minimum(np.searchsorted(entry.rows, wanted), len(entry.rows) - 1)
            hit = entry.rows[at] == wanted
            take = first + np.flatnonzero(hit)
            weights[take] = entry.weights[at[hit]]
            found[take] = True
        return found

    def _fetch(
        self, rows: np.ndarray[Any, Any], *, ahead: bool = False
    ) -> tuple[dict[str, np.ndarray[Any, Any]], int]:
        """Raw weight, scales and biases of the sorted unique `rows`, and how many came cached.

        The read-ahead cache is searched only for a lookup whose rows were read `ahead`."""
        raw = {part: self._resident[part][rows] for part in self._resident}
        weights = np.empty((len(rows), self._shards[0]["weight"].shape[1]), dtype="<u4")
        hits = 0
        missing = np.arange(len(rows))
        if ahead:
            found = self._cached(rows, weights)
            hits = int(found.sum())
            missing = np.flatnonzero(~found)
        if len(missing):
            wanted = rows if hits == 0 else rows[missing]
            into = weights if hits == 0 else np.empty((len(wanted), weights.shape[1]), "<u4")
            self._read(wanted, {"weight": into}, self._readers)
            if hits:
                weights[missing] = into
        raw["weight"] = weights
        loose = self._mapped_parts[1:]
        if loose:
            extra = {
                part: np.empty((len(rows), self._shards[0][part].shape[1]), PARTS[part][1])
                for part in loose
            }
            self._read(rows, extra, self._readers)
            raw.update(extra)
        return raw, hits

    def prefetch(self, row_ids: np.ndarray[Any, Any]) -> None:
        """Start reading the weight rows of a later lookup; the lookup itself never waits for it.

        Ids outside the table are ignored, and what does not fit in `READAHEAD_BYTES` is dropped.
        """
        if self._closed:
            return
        ids = np.unique(np.asarray(row_ids, dtype=np.int64).reshape(-1))
        ids = ids[(ids >= 0) & (ids < self.stored_rows)]
        budget = max(1, READAHEAD_BYTES // (self._row_bytes["weight"] + ids.itemsize))
        ids = ids[:budget]
        if not ids.size:
            return
        self._counters.readahead(int(ids.size))
        step = max(1, READAHEAD_TASK_BYTES // self._row_bytes["weight"])
        for begin in range(0, len(ids), step):
            self._ahead.submit(self._warm, ids[begin : begin + step])

    def _warm(self, rows: np.ndarray[Any, Any]) -> None:
        weights = np.empty((len(rows), self._shards[0]["weight"].shape[1]), dtype="<u4")
        self._read(rows, {"weight": weights}, None)
        entry = _Fetched(rows, weights)
        with self._cache_lock:
            self._cache.append(entry)
            self._cache_bytes += entry.nbytes
            while self._cache_bytes > READAHEAD_BYTES and len(self._cache) > 1:
                self._cache_bytes -= self._cache.popleft().nbytes

    def __call__(self, row_ids: mx.array) -> mx.array:
        """The rows of `row_ids`, an MLX array: this waits for the computation that made them."""
        ids = np.asarray(row_ids)
        self.last_ids = ids
        return self.lookup(ids)

    def lookup(self, ids: np.ndarray[Any, Any], *, ahead: bool = False) -> mx.array:
        """The dequantised rows of `ids`, in the shape of `ids` plus the row width.

        Takes ids already on the host, so nothing waits for the graph the caller is building.
        `ahead` says `prefetch` was given these rows, so the read-ahead cache is worth a search.
        """
        import mlx.core as mx  # noqa: PLC0415 - see __init__

        started = time.perf_counter()
        if not ids.size:
            return mx.zeros((*ids.shape, self.row_width), dtype=self.dtype)
        rows, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if rows[0] < 0 or rows[-1] >= self.stored_rows:
            raise IndexError("n-gram row outside the table")
        raw, hits = self._fetch(rows, ahead=ahead)
        values = mx.dequantize(
            mx.array(raw["weight"]),
            mx.array(raw["scales"]).view(mx.bfloat16).astype(self.dtype),
            mx.array(raw["biases"]).view(mx.bfloat16).astype(self.dtype),
            group_size=self._info.group_size,
            bits=self._info.bits,
        )
        out = values[mx.array(inverse)].reshape(*ids.shape, self.row_width)
        calls = self._counters.lookup(
            int(ids.size), int(rows.size), hits, time.perf_counter() - started
        )
        if calls % LOG_EVERY_CALLS == 0:
            self._report()
        return out

    def _report(self) -> None:
        stats = self.stats()
        self._log.info(
            "ngram_table_stats",
            calls=stats.calls,
            rows_requested=stats.rows_requested,
            rows_unique=stats.rows_unique,
            cache_hits=stats.cache_hits,
            readahead_rows=stats.readahead_rows,
            lookup_seconds=round(stats.lookup_seconds, 3),
        )

    def close(self) -> None:
        """Stop the readers and log the totals. The table cannot be used afterwards."""
        if self._closed:
            return
        self._closed = True
        self._ahead.shutdown(wait=True, cancel_futures=True)
        self._readers.shutdown(wait=True)
        self._report()


@dataclass(frozen=True, slots=True)
class HashParams:
    """What decides which rows of the table a token sequence reads, for one PLE layer.

    Taken from mlx-vlm's `Qwen4ExpNGramEmbedding`: the per-position multipliers, the head
    vocabularies and their offsets, the end-of-sequence id that resets an n-gram, and the sizes.
    """

    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    multipliers: tuple[int, ...]
    head_sizes: tuple[int, ...]
    head_offsets: tuple[int, ...]

    @property
    def context_len(self) -> int:
        return self.ngram_size - 1

    @property
    def heads(self) -> int:
        return self.context_len * self.heads_per_ngram


def hash_params(embedding: Any) -> HashParams:
    """The parameters of one `Qwen4ExpNGramEmbedding`."""
    return HashParams(
        ngram_size=int(embedding.ngram_size),
        heads_per_ngram=int(embedding.heads_per_ngram),
        eos_token_id=int(embedding.eos_token_id),
        multipliers=tuple(int(value) for value in embedding.layer_multipliers.tolist()),
        head_sizes=tuple(int(value) for value in embedding.ngram_heads_vocab_sizes.tolist()),
        head_offsets=tuple(int(value) for value in embedding.ngram_heads_offsets.tolist()),
    )


def initial_context(
    params: HashParams, carried: np.ndarray[Any, Any] | None
) -> np.ndarray[Any, Any]:
    """The tokens before a prompt: what the layer's cache carries, else end-of-sequence ids."""
    if carried is not None:
        return np.asarray(carried, dtype=np.int64).reshape(-1)
    return np.full(params.context_len, params.eos_token_id, dtype=np.int64)


def _shift_right_ignore_eos(
    tokens: np.ndarray[Any, Any], shift: int, eos: int
) -> np.ndarray[Any, Any]:
    if shift == 0:
        return tokens
    positions = np.arange(tokens.size, dtype=np.int64)
    latest_eos = np.maximum.accumulate(np.where(tokens == eos, positions, -1))
    previous_eos = np.concatenate([np.array([-1], dtype=np.int64), latest_eos[:-1]])
    source = positions - shift
    valid = (positions - (previous_eos + 1) >= shift) & (source >= 0)
    return np.where(valid, tokens[np.maximum(source, 0)], eos)


def row_ids(history: np.ndarray[Any, Any], params: HashParams, length: int) -> np.ndarray[Any, Any]:
    """The table rows read by the last `length` tokens of `history`: shape `(length, heads)`.

    `history` is the `context_len` tokens before them followed by them, which is what the PLE
    layer holds when it looks them up. This is mlx-vlm's formula in NumPy, so it can run ahead of
    the model; a test compares the two.
    """
    window = np.asarray(history, dtype=np.int64)
    if window.size != params.context_len + length:
        raise ValueError(f"history of {window.size} tokens for {length} lookups")
    shifted = [
        _shift_right_ignore_eos(window, shift, params.eos_token_id)
        for shift in range(params.ngram_size)
    ]
    multipliers = np.asarray(params.multipliers, dtype=np.int64)
    sizes = np.asarray(params.head_sizes, dtype=np.int64)
    offsets = np.asarray(params.head_offsets, dtype=np.int64)
    blocks = []
    for ngram in range(2, params.ngram_size + 1):
        first = (ngram - 2) * params.heads_per_ngram
        last = first + params.heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = np.bitwise_xor(mixed, shifted[position] * multipliers[position])
        blocks.append(mixed[:, None] % sizes[None, first:last] + offsets[None, first:last])
    return np.concatenate(blocks, axis=-1)[-length:]


def _default_divisor(text_config: dict[str, Any]) -> int:
    """mlx-vlm's own default of the row padding, for a config that does not name it."""
    from mlx_vlm.models.qwen4_moe.config import TextConfig  # noqa: PLC0415 - optional extra

    default = TextConfig.from_dict(dict(text_config)).make_ngram_vocab_size_divisible_by
    return int(default)


def verify_heads(table: MappedTable, language_model: Any) -> None:
    """Check that a table split by head has the rows the model hashes into.

    The model computes head `h`'s row as `hash % size[h] + offset[h]`; the table is the heads laid
    end to end, so every head must have exactly the size the model expects.
    """
    for name, module in language_model.named_modules():
        if not name.endswith("ple_embedding") or module.ngram_embedding is not table:
            continue
        expected = hash_params(module).head_sizes
        if expected != table.head_sizes:
            raise NgramTableError(
                f"the n-gram table has heads of {table.head_sizes} rows, the model's "
                f"configuration needs {expected}; the checkpoint belongs to another configuration"
            )


@contextlib.contextmanager
def mapped_loading(
    info: TableInfo | None, *, resident_scales: bool = True
) -> Iterator[MappedTable | None]:
    """Make mlx-vlm build the model around a `MappedTable`; without a table it changes nothing.

    mlx-vlm has a hook for an external table (`text_config.ple_storage`), but its reader takes
    only some quantisations and needs a rewritten copy of the model folder. The hook is used with
    this module's reader in place of that one, and the setting is added to the config in memory.
    """
    if info is None:
        yield None
        return
    from mlx_vlm import utils  # noqa: PLC0415 - optional extra
    from mlx_vlm.models.qwen4_exp import ple_storage  # noqa: PLC0415

    table = MappedTable(info, resident_scales=resident_scales)
    read_config = utils.load_config
    reader = ple_storage.QuantizedMMapNGramEmbedding

    def with_table(*args: Any, **kwargs: Any) -> dict[str, Any]:
        config: dict[str, Any] = read_config(*args, **kwargs)
        config["text_config"]["ple_storage"] = {"manifest": INDEX_FILE}
        if info.per_head:
            divisor = config["text_config"].get(DIVISOR_KEY)
            table.pad_rows(
                int(divisor) if divisor is not None else _default_divisor(config["text_config"])
            )
        return config

    utils.load_config = with_table
    ple_storage.QuantizedMMapNGramEmbedding = lambda *_, **__: table
    try:
        yield table
    finally:
        utils.load_config = read_config
        ple_storage.QuantizedMMapNGramEmbedding = reader

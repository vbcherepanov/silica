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
import struct
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx

MODEL_TYPES: Final = frozenset({"qwen4_moe"})
MARKER: Final = ".ple.ple_embedding.ngram_embedding."
SHARDS: Final = MARKER + "shards."
INDEX_FILE: Final = "model.safetensors.index.json"
HEADER_LEN_BYTES: Final = 8
WORD_BITS: Final = 32
AFFINE: Final = "affine"
PARTS: Final = {"weight": ("U32", "<u4"), "scales": ("BF16", "<u2"), "biases": ("BF16", "<u2")}
# A cold row is a random read of the SSD; the kernel serves those side by side, one per thread.
READ_THREADS: Final = 32
ROWS_PER_TASK: Final = 256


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

    @property
    def nbytes(self) -> int:
        return sum(extent.nbytes for shard in self.shards for extent in shard.values())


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
    ordered = _shard_prefixes([name for name in weight_map if is_table_tensor(name)])
    layout = _quantization(config, ordered)
    if not ordered or layout is None:
        return None
    bits, group_size = layout
    shards = _extents(model_dir, weight_map, ordered)
    if shards is None or not _consistent(shards, bits, group_size):
        return None
    return TableInfo(tuple(shards), bits, group_size)


def _shard_prefixes(names: Sequence[str]) -> list[str]:
    """The shards in row order; none when the table is not a plain quantised one."""
    if any(name.partition(MARKER)[2].split(".")[0].isdigit() for name in names):
        raise NgramTableError(
            "the n-gram table is split by hash head, which is the layout of the mlx-lm "
            "conversion; use a conversion made with mlx-vlm "
            "(for example lmstudio-community/Qwen4-35B-A3B-MLX-4bit)"
        )
    prefixes = {name.rpartition(".")[0] for name in names}
    if set(names) != {f"{prefix}.{part}" for prefix in prefixes for part in PARTS} or any(
        SHARDS not in prefix for prefix in prefixes
    ):
        return []
    return sorted(prefixes, key=lambda prefix: int(prefix.rpartition(".")[2]))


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


class MappedTable:
    """Looks rows up in the checkpoint files. Stands in for mlx-vlm's own table object."""

    def __init__(self, info: TableInfo) -> None:
        import mlx.core as mx  # noqa: PLC0415 - the probe imports this module without MLX

        self._info = info
        self._maps: dict[Path, mmap.mmap] = {}
        self._shards = [
            {part: self._view(shard[part], PARTS[part][1]) for part in PARTS}
            for shard in info.shards
        ]
        sizes = [shard["weight"].shape[0] for shard in info.shards]
        self._starts = np.cumsum([0, *sizes])
        self.row_count = int(self._starts[-1])
        self.row_width = info.shards[0]["weight"].shape[1] * WORD_BITS // info.bits
        # What the rest of the model computes in; another dtype here would widen everything
        # after the lookup to float32.
        self.dtype: mx.Dtype = mx.bfloat16
        self._readers = ThreadPoolExecutor(READ_THREADS, thread_name_prefix="ngram-read")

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

    def _read(self, rows: np.ndarray[Any, Any], out: dict[str, np.ndarray[Any, Any]]) -> None:
        """Copy the sorted `rows` into `out`, many small runs at a time."""
        owners = np.searchsorted(self._starts, rows, side="right") - 1

        def copy(begin: int, end: int, shard: int) -> None:
            local = rows[begin:end] - self._starts[shard]
            for part, target in out.items():
                target[begin:end] = self._shards[shard][part][local]

        tasks = []
        edges = [0, *(np.flatnonzero(np.diff(owners)) + 1).tolist(), len(rows)]
        for first, last in itertools.pairwise(edges):
            shard = int(owners[first])
            tasks += [
                (begin, min(begin + ROWS_PER_TASK, last), shard)
                for begin in range(first, last, ROWS_PER_TASK)
            ]
        if len(tasks) == 1:
            copy(*tasks[0])
            return
        for done in [self._readers.submit(copy, *task) for task in tasks]:
            done.result()

    def __call__(self, row_ids: mx.array) -> mx.array:
        import mlx.core as mx  # noqa: PLC0415 - see __init__

        ids = np.asarray(row_ids)
        if not ids.size:
            return mx.zeros((*ids.shape, self.row_width), dtype=self.dtype)
        rows, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if rows[0] < 0 or rows[-1] >= self.row_count:
            raise IndexError("n-gram row outside the table")
        raw = {
            part: np.empty((len(rows), self._shards[0][part].shape[1]), dtype=dtype)
            for part, (_, dtype) in PARTS.items()
        }
        self._read(rows, raw)
        values = mx.dequantize(
            mx.array(raw["weight"]),
            mx.array(raw["scales"]).view(mx.bfloat16).astype(self.dtype),
            mx.array(raw["biases"]).view(mx.bfloat16).astype(self.dtype),
            group_size=self._info.group_size,
            bits=self._info.bits,
        )
        return values[mx.array(inverse)].reshape(*ids.shape, self.row_width)


@contextlib.contextmanager
def mapped_loading(info: TableInfo | None) -> Iterator[MappedTable | None]:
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

    table = MappedTable(info)
    read_config = utils.load_config
    reader = ple_storage.QuantizedMMapNGramEmbedding

    def with_table(*args: Any, **kwargs: Any) -> dict[str, Any]:
        config: dict[str, Any] = read_config(*args, **kwargs)
        config["text_config"]["ple_storage"] = {"manifest": INDEX_FILE}
        return config

    utils.load_config = with_table
    ple_storage.QuantizedMMapNGramEmbedding = lambda *_, **__: table
    try:
        yield table
    finally:
        utils.load_config = read_config
        ple_storage.QuantizedMMapNGramEmbedding = reader

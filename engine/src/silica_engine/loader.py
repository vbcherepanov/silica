"""Safetensors reader that keeps weights out of the unified buffer cache.

``mx.load`` reads shards through the kernel file cache, so a 27 GB model briefly exists
twice in RAM: once as cached file pages and once as MLX arrays. The reader here opens each
shard with ``F_NOCACHE`` and copies tensor by tensor, so the file pages are never retained.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import fcntl
import json
import mmap
import os
import struct
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import mlx.core as mx
import numpy as np

from silica_engine import jail
from silica_engine.config import DEFAULT_MEMORY_FRACTION

HEADER_LEN_BYTES: Final = 8
MAX_HEADER_BYTES: Final = 100 * 1024 * 1024
READ_CHUNK_BYTES: Final = 32 * 1024 * 1024
# F_NOCACHE only bypasses the cache for page-aligned offsets and lengths; others are read cached.
IO_ALIGN_BYTES: Final = 16 * 1024
SAFETENSORS_SUFFIX: Final = ".safetensors"
AUTO: Final = "auto"
AUTO_CACHED_MAX_FRACTION: Final = 0.25
# Weights up to this share of the physical memory are kept cached whatever the limit says: the
# kernel gives clean file pages back before it swaps, and a restart then reads them at memory
# speed. Measured on a 64 GB machine with a 24 GB model loaded this way: free memory stayed above
# 50% and the swap in use did not grow.
AUTO_CACHED_MAX_PHYSICAL_FRACTION: Final = 0.4
METADATA_KEY: Final = "__metadata__"
PROT_READ: Final = 0x1
MAP_SHARED: Final = 0x1
MS_INVALIDATE: Final = 0x2

# safetensors dtype -> (numpy storage dtype, MLX dtype to reinterpret as, or None)
_DTYPES: Final[dict[str, tuple[Any, Any]]] = {
    "F32": (np.float32, None),
    "F16": (np.float16, None),
    "BF16": (np.uint16, mx.bfloat16),
    "F64": (np.float64, None),
    "I8": (np.int8, None),
    "I16": (np.int16, None),
    "I32": (np.int32, None),
    "I64": (np.int64, None),
    "U8": (np.uint8, None),
    "U16": (np.uint16, None),
    "U32": (np.uint32, None),
    "U64": (np.uint64, None),
    "BOOL": (np.bool_, None),
}


# Says by name which tensors are left out of a load.
Skip = Callable[[str], bool]


class SafetensorsError(ValueError):
    """The file is not a safetensors shard this reader can handle."""


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def parse_header(fd: int, file_size: int) -> tuple[list[TensorSpec], int]:
    """Return tensor specs sorted by file offset and the absolute offset of the data section."""
    prefix = os.pread(fd, HEADER_LEN_BYTES, 0)
    if len(prefix) != HEADER_LEN_BYTES:
        raise SafetensorsError("file is shorter than the safetensors prefix")
    (header_len,) = struct.unpack("<Q", prefix)
    if (
        header_len == 0
        or header_len > MAX_HEADER_BYTES
        or header_len + HEADER_LEN_BYTES > file_size
    ):
        raise SafetensorsError(f"invalid header length {header_len}")
    raw = os.pread(fd, header_len, HEADER_LEN_BYTES)
    if len(raw) != header_len:
        raise SafetensorsError("truncated header")
    try:
        header = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SafetensorsError(f"header is not valid JSON: {exc}") from exc
    data_start = HEADER_LEN_BYTES + header_len
    specs: list[TensorSpec] = []
    for name, entry in header.items():
        if name == METADATA_KEY:
            continue
        dtype = entry["dtype"]
        if dtype not in _DTYPES:
            raise SafetensorsError(f"unsupported dtype {dtype} for {name}")
        start, end = entry["data_offsets"]
        shape = tuple(int(dim) for dim in entry["shape"])
        item = np.dtype(_DTYPES[dtype][0]).itemsize
        if (
            end - start != item * int(np.prod(shape, dtype=np.int64))
            or data_start + end > file_size
        ):
            raise SafetensorsError(f"inconsistent extent for {name}")
        specs.append(TensorSpec(name, dtype, shape, start, end))
    specs.sort(key=lambda spec: spec.start)
    return specs, data_start


def _round_down(value: int) -> int:
    return value - value % IO_ALIGN_BYTES


def _round_up(value: int) -> int:
    return _round_down(value + IO_ALIGN_BYTES - 1)


def _read_aligned(fd: int, buffer: mmap.mmap, offset: int, length: int, file_size: int) -> int:
    """Read a byte range with page-aligned I/O; return the range start inside the buffer."""
    first = _round_down(offset)
    last = min(_round_up(offset + length), file_size)
    view = memoryview(buffer)
    try:
        filled = 0
        while first + filled < last:
            end = min(filled + READ_CHUNK_BYTES, last - first)
            count = os.preadv(fd, [view[filled:end]], first + filled)
            if count <= 0:
                raise SafetensorsError("unexpected end of file")
            filled += count
    finally:
        view.release()
    return offset - first


def _to_array(buffer: mmap.mmap, lead: int, spec: TensorSpec) -> mx.array:
    storage, view_as = _DTYPES[spec.dtype]
    count = int(np.prod(spec.shape, dtype=np.int64))
    host = np.frombuffer(buffer, dtype=storage, count=count, offset=lead).reshape(spec.shape)
    array = mx.array(host)
    if view_as is not None:
        array = array.view(view_as)
    mx.eval(array)
    return array


def load_safetensors(path: str | os.PathLike[str], skip: Skip | None = None) -> dict[str, mx.array]:
    """Load the tensors of one shard into evaluated MLX arrays without caching file pages.

    A reader thread fetches the next tensor while the current one is copied into MLX memory.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        file_size = os.fstat(fd).st_size
        specs, data_start = parse_header(fd, file_size)
        if skip is not None:
            specs = [spec for spec in specs if not skip(spec.name)]
        buffer_size = (
            _round_up(max((spec.end - spec.start for spec in specs), default=0))
            + 2 * IO_ALIGN_BYTES
        )
        buffers = [mmap.mmap(-1, buffer_size), mmap.mmap(-1, buffer_size)]
        tensors: dict[str, mx.array] = {}
        try:
            with ThreadPoolExecutor(max_workers=1) as reader:

                def fetch(index: int) -> Future[int]:
                    spec = specs[index]
                    return reader.submit(
                        _read_aligned,
                        fd,
                        buffers[index % 2],
                        data_start + spec.start,
                        spec.end - spec.start,
                        file_size,
                    )

                queue: deque[Future[int]] = deque([fetch(0)] if specs else [])
                for index, spec in enumerate(specs):
                    lead = queue.popleft().result()
                    if index + 1 < len(specs):
                        queue.append(fetch(index + 1))
                    tensors[spec.name] = _to_array(buffers[index % 2], lead, spec)
        finally:
            for buffer in buffers:
                buffer.close()
        return tensors
    finally:
        os.close(fd)


def _left_out(skip: Skip | None, defer: Skip | None) -> Skip | None:
    if skip is None or defer is None:
        return skip or defer
    return lambda name: skip(name) or defer(name)


@contextlib.contextmanager
def uncached_loading(skip: Skip | None = None, defer: Skip | None = None) -> Iterator[None]:
    """Route ``mx.load`` of ``.safetensors`` files through :func:`load_safetensors`.

    Anything the reader cannot handle (other formats, extra arguments, unsupported dtypes)
    goes to the original ``mx.load`` unchanged. Tensors `defer` names come back as the stock
    reader's lazy arrays: present for the model to take, read only if something evaluates them.
    """
    original = mx.load
    left_out = _left_out(skip, defer)

    def patched(file: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file).suffix == SAFETENSORS_SUFFIX
            and not args
            and not kwargs
        ):
            try:
                tensors = load_safetensors(file, left_out)
            except SafetensorsError:
                return original(str(file))
            if defer is not None:
                lazy = original(str(file))
                if isinstance(lazy, dict):
                    tensors.update({name: value for name, value in lazy.items() if defer(name)})
            return tensors
        return original(file, *args, **kwargs)

    mx.load = patched
    try:
        yield
    finally:
        mx.load = original


def evict_file_cache(path: str | os.PathLike[str]) -> bool:
    """Ask the kernel to drop the cached pages of a file; return whether the call succeeded."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
    ]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return True
        address = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if address in (None, ctypes.c_void_p(-1).value):
            return False
        try:
            return bool(libc.msync(address, size, MS_INVALIDATE) == 0)
        finally:
            libc.munmap(address, size)
    finally:
        os.close(fd)


@contextlib.contextmanager
def evicting_loading(skip: Skip | None = None, defer: Skip | None = None) -> Iterator[None]:
    """Load shards with the stock reader, then drop each shard's cached pages. Tensors `defer`
    names stay lazy."""
    original = mx.load

    def patched(file: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(file, *args, **kwargs)
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file).suffix == SAFETENSORS_SUFFIX
            and isinstance(result, dict)
        ):
            if skip is not None:
                result = {name: value for name, value in result.items() if not skip(name)}
            mx.eval([value for name, value in result.items() if defer is None or not defer(name)])
            evict_file_cache(file)
        return result

    mx.load = patched
    try:
        yield
    finally:
        mx.load = original


def resolve_strategy(
    strategy: str,
    model_dir: Path,
    memory_limit_bytes: int | None,
    physical_bytes: int | None = None,
) -> str:
    """`auto` leaves the weights in the page cache when they are small next to the memory limit
    or to the machine's memory: a reload then reads at memory speed (16 GB/s measured) instead of
    the SSD's 3.4 GB/s. Bigger models are read around the cache, which would otherwise hold a
    second copy of most of the memory limit."""
    if strategy != AUTO:
        return strategy
    weights = sum(path.stat().st_size for path in model_dir.glob(f"*{SAFETENSORS_SUFFIX}"))
    physical = physical_bytes or jail.physical_memory_bytes()
    limit = memory_limit_bytes or int(physical * DEFAULT_MEMORY_FRACTION)
    cached = (
        weights <= limit * AUTO_CACHED_MAX_FRACTION
        or weights <= physical * AUTO_CACHED_MAX_PHYSICAL_FRACTION
    )
    return "stock" if cached else "evict"


def loading(
    strategy: str, skip: Skip | None = None, defer: Skip | None = None
) -> contextlib.AbstractContextManager[None]:
    """Context manager for the named load strategy: ``evict``, ``nocache`` or ``stock``.

    `skip` names tensors the model will not take from the load, so they are never read; `defer`
    names tensors it takes without reading them (the caller loads the model lazily and replaces
    whatever holds them before anything is evaluated). The stock reader is lazy and needs no
    telling.
    """
    match strategy:
        case "evict":
            return evicting_loading(skip, defer)
        case "nocache":
            return uncached_loading(skip, defer)
        case "stock":
            return contextlib.nullcontext()
        case _:
            raise ValueError(f"unknown load strategy: {strategy}")

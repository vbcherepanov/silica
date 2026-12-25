"""Read the weight files into the page cache while the interpreter is still importing.

The engine spends about a second importing MLX and mlx-lm before the first shard is opened, and
the disk sits idle for all of it. A reader thread started before those imports walks the shards
in the order mlx-lm opens them and stops the moment the imports are done, so the real load finds
the first gigabytes already in memory. It only ever reads: what it caches is what the loader
would have cached itself (and the `evict` strategy drops afterwards).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Final

from silica_engine import jail, sizing
from silica_engine.config import EngineConfig
from silica_engine.modalities.kinds import Kind, detect_kind

SAFETENSORS_GLOB: Final = "*.safetensors"
# This strategy reads around the page cache, so cached pages would only be memory nobody uses.
SKIPPED_STRATEGY: Final = "nocache"
CHUNK_BYTES: Final = 8 * 1024 * 1024
# The imports take about a second, which is some 3 GB of an SSD: more than this is never useful
# before the loader starts, and pages read ahead of it are memory it has not asked for yet.
MAX_BYTES: Final = 4 * 1024**3


class Prefetch:
    """A background read of the model's shards; `stop` ends it and reports how much was read."""

    def __init__(self, shards: list[Path], max_bytes: int = MAX_BYTES) -> None:
        self._shards = shards
        self._max_bytes = max_bytes
        self._stopped = threading.Event()
        self._read = 0
        self._thread = threading.Thread(target=self._run, name="weight-prefetch", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stopped.set()
        self._thread.join()
        return self._read

    def _run(self) -> None:
        buffer = bytearray(CHUNK_BYTES)
        for shard in self._shards:
            try:
                fd = os.open(shard, os.O_RDONLY)
            except OSError:
                return
            try:
                if not self._read_file(fd, buffer):
                    return
            finally:
                os.close(fd)

    def _read_file(self, fd: int, buffer: bytearray) -> bool:
        """Read one file front to back; False once told to stop, at the budget or on an error."""
        offset = 0
        while not self._stopped.is_set() and self._read < self._max_bytes:
            try:
                count = os.preadv(fd, [buffer], offset)
            except OSError:
                return False
            if count == 0:
                return True
            offset += count
            self._read += count
        return False


def max_bytes_for(cfg: EngineConfig, shards: list[Path], physical_bytes: int | None = None) -> int:
    """How much may be read ahead of the loader: with automatic sizing no more than the weights
    and a share of physical memory, so a small machine is not filled with pages nobody asked
    for yet."""
    if not cfg.sizes_automatically:
        return MAX_BYTES
    try:
        weights = sum(shard.stat().st_size for shard in shards)
        physical = physical_bytes or jail.physical_memory_bytes()
    except (OSError, jail.JailError):
        return MAX_BYTES
    return sizing.prefetch_max(weights, physical)


def shards_of(model_dir: Path) -> list[Path]:
    """The weight files of a model folder, in the order mlx-lm opens them."""
    return sorted(model_dir.glob(SAFETENSORS_GLOB))


def start_for(cfg: EngineConfig) -> Prefetch | None:
    """Start reading the weights of a chat model that goes through the page cache, else None."""
    if (
        cfg.load_strategy == SKIPPED_STRATEGY
        or detect_kind(cfg.model, cfg.modality.kind) is not Kind.CHAT
    ):
        return None
    shards = shards_of(cfg.model)
    if not shards:
        return None
    prefetch = Prefetch(shards, max_bytes_for(cfg, shards))
    prefetch.start()
    return prefetch

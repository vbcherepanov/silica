"""Disk sizing of the prefix cache: a budget from the free space of its volume, a guard that
stops writes when the volume runs short, and the removal of cache directories left by older
fingerprints of the same model."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from silica_engine import log

# Part of the volume that is never given to the cache; the guard stops writes below it.
RESERVE_FRACTION: Final = 0.10
# Share of the room above the reserve that the automatic budget takes.
BUDGET_SHARE: Final = 0.5
# How long a free-space reading is trusted before a write re-reads it.
FREE_SPACE_TTL_S: Final = 5.0
MARKER_NAME: Final = ".silica-prefix-cache.json"
LOCK_NAME: Final = ".silica-prefix-cache.lock"
ENTRY_SUFFIX: Final = ".safetensors"


@dataclass(frozen=True, slots=True)
class DiskUsage:
    total: int
    free: int


DiskReader = Callable[[Path], DiskUsage]
Clock = Callable[[], float]


def existing_ancestor(path: Path) -> Path:
    """The path itself or its nearest parent that exists: a volume can be read through it."""
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def read_disk_usage(path: Path) -> DiskUsage:
    """Total and available bytes of the volume holding `path`. Raises OSError."""
    usage = shutil.disk_usage(existing_ancestor(path))
    return DiskUsage(total=usage.total, free=usage.free)


def reserve_bytes(total: int) -> int:
    return int(total * RESERVE_FRACTION)


def auto_budget(usage: DiskUsage, used_by_cache: int) -> int:
    """Disk budget of one cache: half of the room above the reserve, counting back what the
    cache already holds (it is part of what the budget may be)."""
    room = usage.free + used_by_cache - reserve_bytes(usage.total)
    return max(0, int(room * BUDGET_SHARE))


def directory_bytes(directory: Path) -> int:
    """Bytes of the files under `directory`; a file that vanishes while counting adds nothing."""
    total = 0
    if not directory.is_dir():
        return 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def resolve_budget(
    explicit: int | None,
    cache_dir: Path,
    used_by_cache: int,
    reader: DiskReader = read_disk_usage,
) -> int:
    """The disk budget in bytes: an explicit value as given, else the automatic one. When the
    free space cannot be read there is no automatic number, so the disk tier is off."""
    if explicit is not None:
        return explicit
    logger = log.get("disk_budget")
    try:
        usage = reader(cache_dir)
    except OSError as exc:
        logger.warning(
            "disk_budget_unknown", directory=str(cache_dir), error=f"{type(exc).__name__}: {exc}"
        )
        return 0
    budget = auto_budget(usage, used_by_cache)
    logger.info(
        "disk_budget_auto",
        budget_bytes=budget,
        free_bytes=usage.free,
        total_bytes=usage.total,
        used_by_cache_bytes=used_by_cache,
        reserve_bytes=reserve_bytes(usage.total),
    )
    return budget


class DiskGuard:
    """Tells whether the cache volume still has its reserve free. The reading is kept for
    `ttl_s`, so the filesystem is asked once per interval, not once per write. Safe to call
    from several threads."""

    def __init__(
        self,
        directory: Path,
        *,
        reader: DiskReader = read_disk_usage,
        clock: Clock = time.monotonic,
        ttl_s: float = FREE_SPACE_TTL_S,
    ) -> None:
        self._dir = directory
        self._reader = reader
        self._clock = clock
        self._ttl_s = ttl_s
        self._log = log.get("disk_guard")
        self._lock = threading.Lock()
        self._read_at: float | None = None
        self._full = False
        self._known = True

    @property
    def known(self) -> bool:
        """False while the last reading failed; the verdict before it is then kept."""
        return self._known

    def is_full(self) -> bool:
        """Whether free space is below the reserve."""
        with self._lock:
            now = self._clock()
            if self._read_at is None or now - self._read_at >= self._ttl_s:
                self._refresh(now)
            return self._full

    def _refresh(self, now: float) -> None:
        self._read_at = now
        try:
            usage = self._reader(self._dir)
        except OSError as exc:
            if self._known:
                self._log.warning(
                    "disk_free_space_unknown",
                    directory=str(self._dir),
                    error=f"{type(exc).__name__}: {exc}",
                )
            self._known = False
            return
        self._known = True
        reserve = reserve_bytes(usage.total)
        full = usage.free < reserve
        if full and not self._full:
            self._log.warning(
                "disk_guard_tripped",
                free_bytes=usage.free,
                reserve_bytes=reserve,
                directory=str(self._dir),
            )
        elif self._full and not full:
            self._log.warning(
                "disk_guard_cleared",
                free_bytes=usage.free,
                reserve_bytes=reserve,
                directory=str(self._dir),
            )
        self._full = full


class DirLock:
    """An exclusive advisory lock on a cache directory, held through an open file. The kernel
    releases it when the process ends, however it ends."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd

    @classmethod
    def try_acquire(cls, directory: Path) -> DirLock | None:
        """Take the lock without waiting; None when another holder has it."""
        fd = os.open(directory / LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except OSError:
            os.close(fd)
            raise
        return cls(fd)

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def acquire_own(directory: Path, model: Path) -> DirLock | None:
    """Create `directory`, lock it, then mark it: a remover only looks at marked directories, so
    a marked one is always locked by its engine. None when another engine holds the lock."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = DirLock.try_acquire(directory)
    if lock is not None:
        write_marker(directory, model)
    return lock


def write_marker(directory: Path, model: Path) -> None:
    """Mark `directory` as a silica prefix cache of `model`, so a later start may remove it."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MARKER_NAME).write_text(json.dumps({"model": str(model.resolve())}))


def _marked_model(directory: Path) -> str | None:
    try:
        data = json.loads((directory / MARKER_NAME).read_text())
    except (OSError, ValueError):
        return None
    model = data.get("model") if isinstance(data, dict) else None
    return model if isinstance(model, str) else None


def remove_stale_dirs(cache_dir: Path, current: str, model: Path) -> int:
    """Remove the marked cache directories of `model` other than `current` (left by an older
    fingerprint or variant) and return the bytes freed. Each is locked first and stays locked
    while it is deleted; one held by a running engine is skipped. Unmarked directories, those
    of other models and the warm cache are never touched."""
    logger = log.get("disk_budget")
    try:
        siblings = sorted(cache_dir.iterdir())
    except FileNotFoundError:
        return 0
    except OSError as exc:
        logger.warning("stale_scan_failed", directory=str(cache_dir), error=str(exc))
        return 0
    wanted = str(model.resolve())
    freed = 0
    for path in siblings:
        if path.name == current or path.is_symlink() or not path.is_dir():
            continue
        if _marked_model(path) != wanted:
            continue
        try:
            victim_lock = DirLock.try_acquire(path)
        except OSError as exc:
            logger.warning("stale_cache_lock_failed", directory=str(path), error=str(exc))
            continue
        if victim_lock is None:
            logger.info("stale_cache_in_use", directory=str(path))
            continue
        try:
            size = directory_bytes(path)
            shutil.rmtree(path)
        except OSError as exc:
            logger.warning("stale_cache_remove_failed", directory=str(path), error=str(exc))
            continue
        finally:
            victim_lock.release()
        freed += size
        logger.info("stale_cache_removed", directory=str(path), freed_bytes=size)
    return freed

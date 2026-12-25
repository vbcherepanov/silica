from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from silica_engine import disk_budget
from silica_engine.disk_budget import (
    MARKER_NAME,
    DirLock,
    DiskGuard,
    DiskUsage,
    acquire_own,
    auto_budget,
    directory_bytes,
    remove_stale_dirs,
    reserve_bytes,
    resolve_budget,
    write_marker,
)
from silica_engine.prefix_cache import spill_backlog_bytes

GB = 10**9
GIB = 1024**3
MIB = 1024**2
TB = 10**12


def _reader(total: int, free: int):  # type: ignore[no-untyped-def]
    return lambda _path: DiskUsage(total=total, free=free)


def _failing(_path: Path) -> DiskUsage:
    raise PermissionError("denied")


@pytest.mark.parametrize(
    ("total", "free", "used", "expected"),
    [
        (256 * GB, 10 * GB, 0, 0),  # nearly full: below the reserve
        (256 * GB, 128 * GB, 0, int((128 * GB - 25.6 * GB) / 2)),  # half free
        (TB, 800 * GB, 0, 350 * GB),
        (4 * TB, 3 * TB, 0, int((3 * TB - 0.4 * TB) / 2)),
        (256 * GB, 40 * GB, 20 * GB, int((60 * GB - 25.6 * GB) / 2)),  # own usage counted back
    ],
)
def test_auto_budget(total: int, free: int, used: int, expected: int) -> None:
    assert auto_budget(DiskUsage(total, free), used) == pytest.approx(expected, abs=1)


def test_reserve_is_a_tenth_of_the_volume() -> None:
    assert reserve_bytes(TB) == 100 * GB


def test_explicit_budget_is_untouched(tmp_path: Path) -> None:
    assert resolve_budget(123, tmp_path, 0, _failing) == 123
    assert resolve_budget(0, tmp_path, 0, _reader(TB, TB)) == 0
    assert resolve_budget(10 * TB, tmp_path, 0, _reader(TB, 0)) == 10 * TB


def test_unset_budget_is_computed(tmp_path: Path) -> None:
    assert resolve_budget(None, tmp_path, 0, _reader(TB, 800 * GB)) == 350 * GB


def test_unset_budget_with_unreadable_disk_disables(tmp_path: Path) -> None:
    assert resolve_budget(None, tmp_path, 0, _failing) == 0


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Disk:
    def __init__(self, total: int, free: int) -> None:
        self.total = total
        self.free = free
        self.reads = 0
        self.fail = False

    def __call__(self, _path: Path) -> DiskUsage:
        self.reads += 1
        if self.fail:
            raise OSError("io")
        return DiskUsage(self.total, self.free)


def test_guard_reads_once_per_interval_and_reports_changes(tmp_path: Path) -> None:
    disk, clock = Disk(TB, 500 * GB), Clock()
    guard = DiskGuard(tmp_path, reader=disk, clock=clock, ttl_s=5.0)
    assert guard.is_full() is False
    assert guard.is_full() is False
    assert disk.reads == 1
    disk.free = 50 * GB
    assert guard.is_full() is False  # still the cached reading
    clock.now = 6.0
    assert guard.is_full() is True
    assert disk.reads == 2
    disk.free = 500 * GB
    clock.now = 12.0
    assert guard.is_full() is False


def test_guard_keeps_its_verdict_when_the_disk_cannot_be_read(tmp_path: Path) -> None:
    disk, clock = Disk(TB, 50 * GB), Clock()
    guard = DiskGuard(tmp_path, reader=disk, clock=clock, ttl_s=1.0)
    assert guard.is_full() is True
    disk.fail = True
    clock.now = 2.0
    assert guard.is_full() is True
    assert guard.known is False
    disk.fail = False
    disk.free = 500 * GB
    clock.now = 4.0
    assert guard.is_full() is False
    assert guard.known is True


def test_guard_on_a_real_directory(tmp_path: Path) -> None:
    guard = DiskGuard(tmp_path / "not" / "yet")
    assert guard.is_full() is False
    assert guard.known is True


def test_directory_bytes(tmp_path: Path) -> None:
    (tmp_path / "a.safetensors").write_bytes(b"x" * 100)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"y" * 50)
    assert directory_bytes(tmp_path) == 150
    assert directory_bytes(tmp_path / "missing") == 0


def _cache_dir(root: Path, name: str, model: Path | None, size: int = 10) -> Path:
    path = root / name
    path.mkdir()
    (path / "e.safetensors").write_bytes(b"x" * size)
    if model is not None:
        write_marker(path, model)
    return path


def test_stale_directories_of_the_same_model_are_removed(tmp_path: Path) -> None:
    model, other = tmp_path / "m", tmp_path / "other"
    model.mkdir()
    other.mkdir()
    root = tmp_path / "cache"
    root.mkdir()
    current = _cache_dir(root, "new", model)
    old = _cache_dir(root, "old", model, size=40)
    unmarked = _cache_dir(root, "legacy", None)
    foreign = _cache_dir(root, "foreign", other)
    warm = root / ".warm"
    warm.mkdir()
    (root / "file.txt").write_text("x")
    freed = remove_stale_dirs(root, "new", model)
    assert freed >= 40
    assert not old.exists()
    assert all(path.exists() for path in (current, unmarked, foreign, warm))


def test_a_damaged_marker_protects_the_directory(tmp_path: Path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    root = tmp_path / "cache"
    root.mkdir()
    broken = _cache_dir(root, "broken", None)
    (broken / MARKER_NAME).write_text("not json")
    wrong = _cache_dir(root, "wrong", None)
    (wrong / MARKER_NAME).write_text(json.dumps([1]))
    remove_stale_dirs(root, "new", model)
    assert all(path.exists() for path in (broken, wrong))


def test_missing_cache_root_is_not_an_error(tmp_path: Path) -> None:
    assert remove_stale_dirs(tmp_path / "none", "x", tmp_path) == 0


@pytest.mark.parametrize(
    ("kv", "expected"),
    [
        (256 * MIB, 77 * MIB),  # cache RAM 30 % of KV, 25 % of KV is smaller
        (int(2.8 * GIB), int(2.8 * GIB * 0.3)),
        (8 * GIB, int(8 * GIB * 0.3)),
        (16 * GIB, int(16 * GIB * 0.3)),
    ],
)
def test_backlog_follows_the_kv_budget(kv: int, expected: int) -> None:
    ram = int(kv * 0.3)
    assert spill_backlog_bytes(ram, kv) == max(ram, kv // 4)
    assert spill_backlog_bytes(ram, kv) >= expected - MIB


def test_a_small_explicit_cache_ram_gets_a_workable_backlog() -> None:
    assert spill_backlog_bytes(MIB, 8 * GIB) == 2 * GIB


def test_module_constants_are_fractions() -> None:
    assert 0 < disk_budget.RESERVE_FRACTION < 1
    assert 0 < disk_budget.BUDGET_SHARE <= 1


def test_a_directory_locked_by_a_live_engine_survives(tmp_path: Path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    root = tmp_path / "cache"
    root.mkdir()
    busy = _cache_dir(root, "busy", model)
    idle = _cache_dir(root, "idle", model)
    holder = DirLock.try_acquire(busy)
    assert holder is not None
    try:
        remove_stale_dirs(root, "new", model)
        assert busy.exists()
        assert not idle.exists()
    finally:
        holder.release()
    remove_stale_dirs(root, "new", model)
    assert not busy.exists()


def test_a_lock_held_by_another_process_protects_the_directory(tmp_path: Path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    root = tmp_path / "cache"
    root.mkdir()
    busy = _cache_dir(root, "busy", model)
    code = (
        "import fcntl, os, sys\n"
        f"fd = os.open({str(busy / disk_budget.LOCK_NAME)!r}, os.O_RDWR | os.O_CREAT)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('ready', flush=True)\n"
        "sys.stdin.read()\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        remove_stale_dirs(root, "new", model)
        assert busy.exists()
    finally:
        child.communicate("", timeout=10)
    remove_stale_dirs(root, "new", model)
    assert not busy.exists()


def test_own_directory_is_locked_before_cleaning_and_never_removed(tmp_path: Path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    root = tmp_path / "cache"
    root.mkdir()
    own = root / "own"
    lock = acquire_own(own, model)
    assert lock is not None
    try:
        assert acquire_own(own, model) is None
        remove_stale_dirs(root, "own", model)
        assert own.exists()
        # A second engine of the same model sees the first one's directory as in use.
        remove_stale_dirs(root, "other", model)
        assert own.exists()
    finally:
        lock.release()

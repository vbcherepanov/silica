"""A kernel-enforced memory ceiling for one process, and readings of what the process uses.

macOS has no cgroups and ignores RLIMIT_AS/RLIMIT_RSS. What it does have is the jetsam
footprint limit: a number installed at spawn time that makes the kernel kill the process the
moment its footprint crosses it. The footprint counts every byte the process is charged for:
resident pages, pages the kernel compressed or wrote to swap, and GPU buffers. On the unified
memory of an M-series chip that makes it one ceiling for RAM, swap and Metal together.

The limit can only be set on a process that is being spawned, so the engine starts, works out
its limit and replaces itself with a copy of itself that carries the limit (`enter`). The same
call wraps any other command: `python -m silica_engine.jail --limit 4GiB -- <command>`.

This module must stay importable without MLX: it runs before anything is allocated.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Final, NoReturn

MIB: Final = 1024 * 1024
ENV_HARD_LIMIT: Final = "SILICA_HARD_LIMIT_BYTES"
# The jetsam limit stays with the process across exec but not with its children; the variable
# is copied to children, so it only counts for the process that installed it.
ENV_HARD_LIMIT_PID: Final = "SILICA_HARD_LIMIT_PID"

_POSIX_SPAWN_SETEXEC: Final = 0x0040
_JETSAM_MEMLIMIT_ACTIVE_FATAL: Final = 0x04
_JETSAM_MEMLIMIT_INACTIVE_FATAL: Final = 0x08
_JETSAM_PRIORITY_DEFAULT: Final = 180
_TASK_VM_INFO: Final = 22
# Words of task_vm_info past the lifetime footprint peak: the kernel returns the revisions that fit
# the buffer, and a buffer that ends at the peak is answered with a shorter one that leaves it 0.
_TASK_VM_INFO_TAIL_WORDS: Final = 40
_SIZE_UNITS: Final = {"": 1, "B": 1, "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}
_SIZE_PATTERN: Final = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$")
_EXIT_USAGE: Final = 2
_EXIT_CANNOT_RUN: Final = 126


class JailError(RuntimeError):
    """The memory ceiling could not be installed."""


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def physical_memory_bytes() -> int:
    value = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    rc = _libc().sysctlbyname(b"hw.memsize", ctypes.byref(value), ctypes.byref(size), None, 0)
    if rc != 0 or value.value == 0:
        raise JailError("cannot read hw.memsize")
    return int(value.value)


def installed_limit_bytes(environ: Mapping[str, str] | None = None) -> int:
    """The ceiling this process was started under, 0 when there is none."""
    source = os.environ if environ is None else environ
    raw = source.get(ENV_HARD_LIMIT, "")
    if not raw.isdigit() or source.get(ENV_HARD_LIMIT_PID) != str(os.getpid()):
        return 0
    return int(raw)


def policed_limit_bytes(wanted_bytes: int | None) -> int:
    """The footprint the engine holds itself to: what it asked for, as the kernel would have
    rounded it, but never above the ceiling in force (0 when there is no ceiling at all)."""
    installed = installed_limit_bytes()
    if not installed:
        return 0
    if wanted_bytes is None:
        return installed
    return min(installed, limit_megabytes(wanted_bytes) * MIB)


def limit_megabytes(limit_bytes: int) -> int:
    """The kernel takes whole mebibytes; round down so the ceiling is never above the request."""
    megabytes = limit_bytes // MIB
    if megabytes < 1:
        raise JailError(f"memory ceiling of {limit_bytes} bytes is below one mebibyte")
    return megabytes


def _c_strings(values: Sequence[str]) -> ctypes.Array[ctypes.c_char_p]:
    array_type = ctypes.c_char_p * (len(values) + 1)
    return array_type(*[os.fsencode(value) for value in values], None)


def exec_with_limit(limit_bytes: int, argv: Sequence[str], environ: Mapping[str, str]) -> NoReturn:
    """Replace this process with `argv`, running under a fatal footprint limit.

    The process id, open files and parent stay the same. Returns only by raising.
    """
    if not argv:
        raise JailError("no command to run")
    megabytes = limit_megabytes(limit_bytes)
    libc = _libc()
    attr = ctypes.c_void_p()
    if libc.posix_spawnattr_init(ctypes.byref(attr)) != 0:
        raise JailError("posix_spawnattr_init failed")
    try:
        rc = libc.posix_spawnattr_setflags(ctypes.byref(attr), ctypes.c_short(_POSIX_SPAWN_SETEXEC))
        if rc != 0:
            raise JailError(f"posix_spawnattr_setflags failed: {os.strerror(rc)}")
        try:
            set_limit = libc.posix_spawnattr_setjetsam_ext
        except AttributeError as exc:
            raise JailError("this system has no jetsam footprint limit") from exc
        rc = set_limit(
            ctypes.byref(attr),
            ctypes.c_short(_JETSAM_MEMLIMIT_ACTIVE_FATAL | _JETSAM_MEMLIMIT_INACTIVE_FATAL),
            ctypes.c_int(_JETSAM_PRIORITY_DEFAULT),
            ctypes.c_int(megabytes),
            ctypes.c_int(megabytes),
        )
        if rc != 0:
            raise JailError(f"posix_spawnattr_setjetsam_ext failed: {os.strerror(rc)}")
        env = dict(environ)
        env[ENV_HARD_LIMIT] = str(megabytes * MIB)
        env[ENV_HARD_LIMIT_PID] = str(os.getpid())
        pid = ctypes.c_int(0)
        rc = libc.posix_spawnp(
            ctypes.byref(pid),
            os.fsencode(argv[0]),
            None,
            ctypes.byref(attr),
            _c_strings(argv),
            _c_strings([f"{key}={value}" for key, value in env.items()]),
        )
        raise JailError(f"cannot start {argv[0]}: {os.strerror(rc)}")
    finally:
        libc.posix_spawnattr_destroy(ctypes.byref(attr))


def enter(limit_bytes: int) -> int:
    """Make sure this process runs under `limit_bytes`; returns the ceiling in force.

    The first call re-executes the interpreter with its original arguments and does not
    return. In the re-executed process the call returns at once.
    """
    wanted = limit_megabytes(limit_bytes) * MIB
    if installed_limit_bytes() == wanted:
        return wanted
    exec_with_limit(wanted, sys.orig_argv, os.environ)


class _TaskVMInfo(ctypes.Structure):
    """The leading part of mach's task_vm_info, up to the lifetime footprint peak, and the room
    the kernel may fill after it (it fills as many revisions as the buffer holds)."""

    _pack_ = 4
    _fields_ = (
        ("virtual_size", ctypes.c_uint64),
        ("region_count", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_peak", ctypes.c_uint64),
        ("device", ctypes.c_uint64),
        ("device_peak", ctypes.c_uint64),
        ("internal", ctypes.c_uint64),
        ("internal_peak", ctypes.c_uint64),
        ("external", ctypes.c_uint64),
        ("external_peak", ctypes.c_uint64),
        ("reusable", ctypes.c_uint64),
        ("reusable_peak", ctypes.c_uint64),
        ("purgeable_volatile_pmap", ctypes.c_uint64),
        ("purgeable_volatile_resident", ctypes.c_uint64),
        ("purgeable_volatile_virtual", ctypes.c_uint64),
        ("compressed", ctypes.c_uint64),
        ("compressed_peak", ctypes.c_uint64),
        ("compressed_lifetime", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("min_address", ctypes.c_uint64),
        ("max_address", ctypes.c_uint64),
        ("ledger_phys_footprint_peak", ctypes.c_int64),
        ("later_revisions", ctypes.c_uint32 * _TASK_VM_INFO_TAIL_WORDS),
    )


class ProcessMemory:
    """Reads the footprint the kernel charges this process for.

    The same structure has a per-process `compressed` counter. It is not used: for Metal
    buffers it keeps reporting gigabytes as compressed after the kernel has decompressed and
    wired them, so it cannot tell a healthy engine from a swapping one.
    """

    def __init__(self) -> None:
        self._libc = _libc()
        self._task = ctypes.c_uint.in_dll(self._libc, "mach_task_self_")
        self._count = ctypes.sizeof(_TaskVMInfo) // ctypes.sizeof(ctypes.c_uint32)

    def _info(self) -> _TaskVMInfo:
        info = _TaskVMInfo()
        count = ctypes.c_uint32(self._count)
        rc = self._libc.task_info(
            self._task, ctypes.c_int(_TASK_VM_INFO), ctypes.byref(info), ctypes.byref(count)
        )
        if rc != 0:
            raise JailError(f"task_info failed with kern_return {rc}")
        return info

    def footprint_bytes(self) -> int:
        return int(self._info().phys_footprint)

    def peak_footprint_bytes(self) -> int:
        """The highest footprint this process has had since it started, load included."""
        info = self._info()
        return max(int(info.ledger_phys_footprint_peak), int(info.phys_footprint))


class _SwapUsage(ctypes.Structure):
    """xsw_usage, what the vm.swapusage sysctl returns."""

    _fields_ = (
        ("total", ctypes.c_uint64),
        ("available", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
        ("page_size", ctypes.c_uint32),
        ("encrypted", ctypes.c_uint32),
    )


def system_swap_used_bytes() -> int:
    """Bytes the whole system currently keeps in its swap files."""
    usage = _SwapUsage()
    size = ctypes.c_size_t(ctypes.sizeof(usage))
    rc = _libc().sysctlbyname(b"vm.swapusage", ctypes.byref(usage), ctypes.byref(size), None, 0)
    if rc != 0:
        raise JailError("cannot read vm.swapusage")
    return int(usage.used)


class SwapGrowth:
    """How much the system's swap has grown since a starting point.

    macOS neither caps nor reliably reports swap per process, so the engine watches the one
    number that is exact, swap used by the whole system, from the moment before it loaded
    its model. Growth caused by other programs counts too: an engine that keeps gigabytes
    wired while the machine is swapping is part of the problem either way. `SwapPolicy` in
    `memory` decides when an idle engine stops being held to it.
    """

    def __init__(self, baseline_bytes: int | None = None) -> None:
        self._baseline = system_swap_used_bytes() if baseline_bytes is None else baseline_bytes

    def read(self) -> int:
        return max(0, system_swap_used_bytes() - self._baseline)


def parse_size(text: str) -> int:
    """Bytes from `512MiB`, `4GiB`, `1.5GiB` or a plain number of bytes."""
    match = _SIZE_PATTERN.match(text)
    unit = match.group(2).upper() if match else ""
    if match is None or unit not in _SIZE_UNITS:
        raise ValueError(f"not a size: {text!r} (use bytes, KiB, MiB, GiB or TiB)")
    return int(float(match.group(1)) * _SIZE_UNITS[unit])


def _size_argument(text: str) -> int:
    try:
        return parse_size(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m silica_engine.jail",
        description="Run a command under a hard, kernel-enforced memory ceiling.",
    )
    parser.add_argument("--limit", type=_size_argument, required=True, help="for example 4GiB")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- command and its arguments")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.print_usage(sys.stderr)
        return _EXIT_USAGE
    try:
        exec_with_limit(args.limit, command, os.environ)
    except JailError as exc:
        sys.stderr.write(f"silica jail: {exc}\n")
        return _EXIT_CANNOT_RUN


if __name__ == "__main__":
    sys.exit(main())

"""The llama-server child: start it under the jail, wait until it serves, watch its footprint."""

from __future__ import annotations

import contextlib
import ctypes
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Final

from silica_engine import log
from silica_engine.llamacpp.client import LlamaClient, ServerError

READY_POLL_S: Final = 0.25
LOG_TAIL_LINES: Final = 40
STOP_GRACE_S: Final = 15.0
RUSAGE_INFO_V2: Final = 2
RUSAGE_INFO_V4: Final = 4
PGREP: Final = "/usr/bin/pgrep"


class ServerFailed(RuntimeError):
    """llama-server did not start, or died."""


_RUSAGE_V2_FIELDS: Final = (
    "ri_user_time",
    "ri_system_time",
    "ri_pkg_idle_wkups",
    "ri_interrupt_wkups",
    "ri_pageins",
    "ri_wired_size",
    "ri_resident_size",
    "ri_phys_footprint",
    "ri_proc_start_abstime",
    "ri_proc_exit_abstime",
    "ri_child_user_time",
    "ri_child_system_time",
    "ri_child_pkg_idle_wkups",
    "ri_child_interrupt_wkups",
    "ri_child_pageins",
    "ri_child_elapsed_abstime",
    "ri_diskio_bytesread",
    "ri_diskio_byteswritten",
)


class _RusageV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in _RUSAGE_V2_FIELDS
    ]


# The fields rusage_info_v4 adds to v2 (<sys/resource.h>), in order.
_RUSAGE_V4_FIELDS: Final = (
    *_RUSAGE_V2_FIELDS,
    "ri_cpu_time_qos_default",
    "ri_cpu_time_qos_maintenance",
    "ri_cpu_time_qos_background",
    "ri_cpu_time_qos_utility",
    "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated",
    "ri_cpu_time_qos_user_interactive",
    "ri_billed_system_time",
    "ri_serviced_system_time",
    "ri_logical_writes",
    "ri_lifetime_max_phys_footprint",
    "ri_instructions",
    "ri_cycles",
    "ri_billed_energy",
    "ri_serviced_energy",
    "ri_interval_max_phys_footprint",
    "ri_runnable_time",
)


class _RusageV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in _RUSAGE_V4_FIELDS
    ]


def peak_footprint_of(pid: int) -> int:
    """The highest footprint the kernel has charged `pid` for since it started; 0 when the
    process is gone."""
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = _RusageV4()
    if libproc.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return 0
    return int(info.ri_lifetime_max_phys_footprint)


def footprint_of(pid: int) -> int:
    """Footprint the kernel charges `pid` for; 0 when the process is gone."""
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = _RusageV2()
    if libproc.proc_pid_rusage(pid, RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return 0
    return int(info.ri_phys_footprint)


class LlamaServer:
    """llama-server as a child process of the engine, reachable on a Unix socket."""

    def __init__(self, arguments: list[str], socket_path: Path, limit_bytes: int) -> None:
        self._arguments = arguments
        self._limit_bytes = limit_bytes
        self.socket_path = socket_path
        self.client = LlamaClient(socket_path)
        self._guard: subprocess.Popen[str] | None = None
        self._pid = 0
        self._tail: deque[str] = deque(maxlen=LOG_TAIL_LINES)
        self._log = log.get("llama_server")

    @property
    def pid(self) -> int:
        return self._pid

    def tail(self) -> str:
        return "\n".join(self._tail)

    def alive(self) -> bool:
        return self._guard is not None and self._guard.poll() is None

    def footprint_bytes(self) -> int:
        return footprint_of(self._pid) if self._pid else 0

    def peak_footprint_bytes(self) -> int:
        return peak_footprint_of(self._pid) if self._pid else 0

    def start(self, timeout_s: float) -> None:
        command = [
            sys.executable,
            "-m",
            "silica_engine.llamacpp.guard",
            "--parent",
            str(os.getpid()),
            "--limit",
            str(self._limit_bytes),
            "--",
            *self._arguments,
        ]
        self.socket_path.unlink(missing_ok=True)
        self._guard = subprocess.Popen(  # noqa: S603 - argv list, no shell
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._pump, name="llama-logs", daemon=True).start()
        self._wait_ready(timeout_s)

    def _pump(self) -> None:
        assert self._guard is not None
        stream = self._guard.stderr
        if stream is None:
            return
        for line in stream:
            text = line.rstrip()
            if text:
                self._tail.append(text)
                self._log.debug("output", line=text)

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.alive():
                code = self._guard.returncode if self._guard else None
                raise ServerFailed(f"llama-server exited with {code}:\n{self.tail()}")
            if self.socket_path.exists():
                try:
                    status = self.client.get("/health")
                except (OSError, ServerError, ValueError):
                    status = {}
                if status.get("status") == "ok":
                    self._pid = self._child_pid()
                    return
            time.sleep(READY_POLL_S)
        self.stop()
        raise ServerFailed(f"llama-server did not become ready in {timeout_s:.0f} s")

    def _child_pid(self) -> int:
        """The server is the guard's only child; `pgrep -P` finds it."""
        assert self._guard is not None
        done = subprocess.run(  # noqa: S603 - fixed argv, system tool
            [PGREP, "-P", str(self._guard.pid)],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        first = done.stdout.split()
        return int(first[0]) if first else 0

    def stop(self) -> None:
        guard = self._guard
        if guard is None or guard.poll() is not None:
            return
        guard.terminate()
        try:
            guard.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            guard.kill()
            guard.wait()
        with contextlib.suppress(OSError):
            self.socket_path.unlink()

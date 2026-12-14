"""A standby engine: warm without a model, then an ordinary engine after `load`."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import pytest
from harness import small_model_dir

from silica_engine import protocol
from silica_engine.config import ConfigError, config_from_load
from silica_engine.standby import LoadRefused, check_ceiling

MODEL = small_model_dir()
CONNECT_TIMEOUT_S = 120.0
EXIT_TIMEOUT_S = 30.0
GIB = 1024**3
MIB = 1024**2


class Standby:
    """A standby engine process and its connection."""

    def __init__(self, *extra: str) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="silica-standby-")
        self.socket_path = Path(self._tmp.name) / "engine.sock"
        self.stderr_path = Path(self._tmp.name) / "stderr.log"
        self.started = time.perf_counter()
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "silica_engine",
                "--standby",
                "--socket",
                str(self.socket_path),
                "--parent-pid",
                str(os.getpid()),
                *extra,
            ],
            stderr=self.stderr_path.open("wb"),
        )
        self.conn = self._connect()
        first = self.read()
        assert first["ev"] == "standby", first
        self.first = first
        self.warm_s = time.perf_counter() - self.started

    def _connect(self) -> socket.socket:
        deadline = time.monotonic() + CONNECT_TIMEOUT_S
        while time.monotonic() < deadline:
            assert self.process.poll() is None, self.stderr_path.read_text()
            if self.socket_path.exists():
                conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    conn.connect(str(self.socket_path))
                except OSError:
                    conn.close()
                else:
                    conn.settimeout(CONNECT_TIMEOUT_S)
                    return conn
            time.sleep(0.01)
        raise TimeoutError("the standby never listened")

    def send(self, frame: dict[str, Any]) -> None:
        body = msgspec.json.encode(frame)
        self.conn.sendall(len(body).to_bytes(4, "big") + body)

    def read(self) -> dict[str, Any]:
        frame = json.loads(protocol.read_frame(self.conn))
        assert isinstance(frame, dict)
        return frame

    def wait_exit(self) -> int:
        return self.process.wait(timeout=EXIT_TIMEOUT_S)

    def close(self) -> None:
        self.conn.close()
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=EXIT_TIMEOUT_S)
        self._tmp.cleanup()


@pytest.fixture
def standby() -> Iterator[Standby]:
    made = Standby()
    try:
        yield made
    finally:
        made.close()


def test_the_first_frame_announces_a_warm_engine(standby: Standby) -> None:
    assert standby.first["protocol"] == 1
    assert standby.first["imports_ms"] > 0
    assert standby.first["engine_version"]


def test_shutdown_ends_a_standby_cleanly(standby: Standby) -> None:
    standby.send({"op": "shutdown"})
    assert standby.read()["ev"] == "bye"
    assert standby.wait_exit() == 0


def test_closing_the_socket_ends_a_standby(standby: Standby) -> None:
    standby.conn.close()
    assert standby.wait_exit() == 0


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        ({"op": "generate", "id": "x"}, "load"),
        ({"op": "load"}, "model"),
        ({"op": "load", "model": str(MODEL), "no_such_option": 1}, "unknown key no_such_option"),
        ({"op": "load", "model": str(MODEL), "max_num_seqs": 0}, "max_num_seqs"),
        ({"op": "load", "model": str(MODEL), "socket": "x.sock"}, "socket"),
        ({"op": "load", "model": "/nonexistent/model"}, "model directory"),
    ],
)
def test_a_bad_load_is_refused_with_the_reason(
    standby: Standby, frame: dict[str, Any], message: str
) -> None:
    standby.send(frame)
    fatal = standby.read()
    assert fatal["ev"] == "fatal"
    assert message in fatal["message"]
    assert standby.wait_exit() != 0


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_load_turns_a_standby_into_a_normal_engine(standby: Standby) -> None:
    standby.send(
        {
            "op": "load",
            "model": str(MODEL),
            "max_num_seqs": 4,
            "chat_template_kwargs": {"enable_thinking": False},
            "fast_path_fused_moe": False,
            "memory_limit_bytes": 6 * GIB,
        }
    )
    ready = standby.read()
    assert ready["ev"] == "ready"
    assert ready["limits"]["max_num_seqs"] == 4
    assert ready["limits"]["memory_limit_bytes"] == 6 * GIB
    assert ready["model"]["path"] == str(MODEL.resolve())
    assert ready["load_ms"] > 0
    breakdown = ready["load_breakdown_ms"]
    assert {"config", "weights", "tokenizer", "probe", "scheduler"} <= breakdown.keys()
    assert ready["load_ms"] == pytest.approx(
        sum(ms for name, ms in breakdown.items() if name != "tokenizer"), abs=0.2
    )
    standby.send(
        {
            "op": "generate",
            "id": "g",
            "kind": "chat",
            "messages": [{"role": "user", "content": "Say hi."}],
            "max_tokens": 8,
            "sampling": {"temperature": 0.0},
        }
    )
    text = ""
    while True:
        frame = standby.read()
        if frame["ev"] == "step":
            for delta in frame["d"]:
                text += delta.get("t") or ""
                if delta.get("fin"):
                    assert text
                    standby.send({"op": "shutdown"})
                    while standby.read()["ev"] != "bye":
                        pass
                    assert standby.wait_exit() == 0
                    return


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_a_standby_serves_the_same_tokens_as_a_cold_engine(standby: Standby) -> None:
    from harness import EngineProcess  # noqa: PLC0415

    request = {
        "op": "generate",
        "id": "g",
        "kind": "completion",
        "prompt": "The capital of France is",
        "max_tokens": 12,
        "sampling": {"temperature": 0.0},
    }

    def run_on(conn_send: Any, conn_read: Any) -> str:
        conn_send(request)
        text = ""
        while True:
            frame = conn_read()
            if frame["ev"] == "step":
                for delta in frame["d"]:
                    text += delta.get("t") or ""
                    if delta.get("fin"):
                        return text

    standby.send({"op": "load", "model": str(MODEL), "compute_dtype": "native"})
    assert standby.read()["ev"] == "ready"
    warm = run_on(standby.send, standby.read)
    cold = EngineProcess(MODEL)
    try:
        cold.send(protocol.decode_op(msgspec.json.encode(request)))
        (out,) = cold.wait("g")
    finally:
        cold.close()
    assert warm == out.content


def test_a_standby_exits_when_its_parent_is_gone() -> None:
    tmp = tempfile.TemporaryDirectory(prefix="silica-standby-")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "silica_engine",
            "--standby",
            "--socket",
            str(Path(tmp.name) / "e.sock"),
            "--parent-pid",
            "999999",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        assert process.wait(timeout=EXIT_TIMEOUT_S) == 0
    finally:
        if process.poll() is None:
            process.kill()
        tmp.cleanup()


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_a_load_above_the_ceiling_is_refused_and_the_standby_stays() -> None:
    ceiling = 6 * GIB
    made = Standby("--hard-limit-bytes", str(ceiling))
    try:
        made.send({"op": "load", "model": str(MODEL), "hard_limit_bytes": ceiling + GIB})
        refused = made.read()
        assert refused["ev"] == "refused"
        assert "ceiling" in refused["reason"]
        made.send({"op": "shutdown"})
        assert made.read()["ev"] == "bye"
        assert made.wait_exit() == 0
    finally:
        made.close()


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_a_ceiling_far_above_the_model_limit_is_refused() -> None:
    made = Standby("--hard-limit-bytes", str(14 * GIB))
    try:
        made.send({"op": "load", "model": str(MODEL), "memory_limit_bytes": GIB})
        refused = made.read()
        assert refused["ev"] == "refused"
        assert "too far above" in refused["reason"]
    finally:
        made.close()


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_the_kernel_ceiling_is_reported_and_the_engine_polices_its_own_limit() -> None:
    ceiling = 6 * GIB + 123_456
    made = Standby("--hard-limit-bytes", str(ceiling))
    try:
        made.send({"op": "load", "model": str(MODEL), "hard_limit_bytes": 5 * GIB + 900_000_000})
        ready = made.read()
        assert ready["ev"] == "ready", ready
        limits = ready["limits"]
        rounded_ceiling = ceiling // MIB * MIB
        assert limits["kernel_ceiling_bytes"] == rounded_ceiling
        assert limits["hard_limit_bytes"] == (5 * GIB + 900_000_000) // MIB * MIB
        assert limits["hard_limit_bytes"] <= limits["kernel_ceiling_bytes"]
    finally:
        made.close()


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_a_rounded_ceiling_still_fits_the_request_that_made_it() -> None:
    cfg = config_from_load(
        {"model": str(MODEL), "hard_limit_bytes": 15_038_774_506, "memory_limit_bytes": 14 * GIB},
        socket=Path("s.sock"),
        parent_pid=None,
        log_level="info",
    )
    check_ceiling(cfg, 15_038_774_506 // MIB * MIB)


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_load_keys_are_the_option_names() -> None:
    cfg = config_from_load(
        {
            "model": str(MODEL),
            "max_num_seqs": 3,
            "fast_path": False,
            "draft_seeded": True,
            "chat_template_kwargs": {"a": 1},
            "cache_dir": "cache",
        },
        socket=Path("s.sock"),
        parent_pid=7,
        log_level="warning",
    )
    assert cfg.max_num_seqs == 3
    assert cfg.fast_path is False
    assert cfg.draft_seeded is True
    assert cfg.chat_template_kwargs == {"a": 1}
    assert cfg.parent_pid == 7
    assert cfg.log_level == "warning"


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_nested_values_are_refused() -> None:
    with pytest.raises(ConfigError, match="max_num_seqs"):
        config_from_load(
            {"model": str(MODEL), "max_num_seqs": [1]},
            socket=Path("s.sock"),
            parent_pid=None,
            log_level="info",
        )


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_the_ceiling_check() -> None:
    cfg = config_from_load(
        {"model": str(MODEL), "hard_limit_bytes": 8 * GIB, "memory_limit_bytes": 4 * GIB},
        socket=Path("s.sock"),
        parent_pid=None,
        log_level="info",
    )
    check_ceiling(cfg, 0)
    check_ceiling(cfg, 8 * GIB)
    with pytest.raises(LoadRefused, match="above the ceiling"):
        check_ceiling(cfg, 7 * GIB)
    with pytest.raises(LoadRefused, match="too far above"):
        check_ceiling(cfg, 12 * GIB)


def test_an_unknown_preimport_stack_is_a_usage_error() -> None:
    tmp = tempfile.TemporaryDirectory(prefix="silica-standby-")
    try:
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "silica_engine",
                "--standby",
                "--socket",
                str(Path(tmp.name) / "e.sock"),
                "--preimport",
                "nonsense",
            ],
            capture_output=True,
            timeout=EXIT_TIMEOUT_S,
            check=False,
        )
        assert process.returncode == 2
        assert b"nonsense" in process.stderr
    finally:
        tmp.cleanup()


def test_a_standby_preimports_the_stacks_it_is_told_to() -> None:
    made = Standby("--preimport", "speech")
    try:
        deadline = time.monotonic() + EXIT_TIMEOUT_S
        while time.monotonic() < deadline:
            logs = made.stderr_path.read_text()
            if "preimported" in logs:
                break
            time.sleep(0.1)
        assert "preimported" in logs
        made.send({"op": "shutdown"})
        assert made.read()["ev"] == "bye"
        assert made.wait_exit() == 0
    finally:
        made.close()


@pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}")
def test_the_gateways_ceiling_rule_matches() -> None:
    mib = 1024**2
    limit = 10 * GIB + 7
    floored = limit // mib * mib
    cfg = config_from_load(
        {"model": str(MODEL), "hard_limit_bytes": limit, "memory_limit_bytes": 8 * GIB},
        socket=Path("s.sock"),
        parent_pid=None,
        log_level="info",
    )
    top = floored + min(max(floored // 4, GIB), 2 * GIB)
    check_ceiling(cfg, floored)
    check_ceiling(cfg, top)
    with pytest.raises(LoadRefused):
        check_ceiling(cfg, top + mib)

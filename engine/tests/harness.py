"""Test harness: runs a real engine process and talks the wire protocol to it."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec

from silica_engine import protocol


# Where the tests find real models. Nothing machine-specific is assumed: the variables below say
# where they are. Unset, the paths resolve to a placeholder that does not exist, so the `is_dir()`
# checks fail and the tests skip with a reason that names the variable.
def models_root() -> Path:
    """The folder that holds model folders: SILICA_MODELS_ROOT."""
    return Path(os.environ.get("SILICA_MODELS_ROOT") or "<set SILICA_MODELS_ROOT>")


def small_model_dir() -> Path:
    """The small chat model: SILICA_TEST_MODEL, else Qwen3-0.6B-4bit inside the models root."""
    explicit = os.environ.get("SILICA_TEST_MODEL")
    if explicit:
        return Path(explicit)
    if os.environ.get("SILICA_MODELS_ROOT"):
        return models_root() / "Qwen3-0.6B-4bit"
    return Path("<set SILICA_TEST_MODEL or SILICA_MODELS_ROOT>")


def bench_data_dir() -> Path:
    """The folder with the benchmark audio and prompts: SILICA_BENCH_DATA."""
    return Path(os.environ.get("SILICA_BENCH_DATA") or "<set SILICA_BENCH_DATA>")


# The dtype engines started by the tests compute in. conftest sets it per module so that the e2e
# files run once under the checkpoint's own dtype and once under float16, the default on this Mac.
DEFAULT_COMPUTE_DTYPE = "native"
CONNECT_TIMEOUT_S = 120.0
EVENT_TIMEOUT_S = 120.0


@dataclass
class Outcome:
    """Everything one sequence produced."""

    content: str = ""
    reasoning: str = ""
    tokens: int = 0
    fin: str | None = None
    usage: protocol.Usage | None = None
    timing: protocol.Timing | None = None
    tool_calls: list[protocol.ToolCall] = field(default_factory=list)
    logprobs: list[protocol.TokenLogprob] = field(default_factory=list)
    error: protocol.RequestError | None = None
    accepted: protocol.Accepted | None = None
    first_delta_at: float | None = None
    finished_at: float | None = None


class EngineProcess:
    def __init__(self, model: Path, *extra: str, cache_dir: Path | None = None) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="silica-test-")
        self.socket_path = Path(self._tmp.name) / "engine.sock"
        args = [
            sys.executable,
            "-m",
            "silica_engine",
            "--model",
            str(model),
            "--socket",
            str(self.socket_path),
            "--parent-pid",
            str(os.getpid()),
            *extra,
        ]
        if "--compute-dtype" not in extra:
            args += ["--compute-dtype", DEFAULT_COMPUTE_DTYPE]
        if cache_dir is not None:
            args += ["--cache-dir", str(cache_dir)]
        self.stderr_path = Path(self._tmp.name) / "stderr.log"
        self._stderr = self.stderr_path.open("wb")
        self.process = subprocess.Popen(args, stderr=self._stderr)
        self.conn = self._connect()
        ready = self.read()
        assert isinstance(ready, protocol.Ready), ready
        self.ready = ready
        self.stats: list[protocol.Stats] = []
        self.outcomes: dict[str, Outcome] = {}
        self.results: dict[str, protocol.Result] = {}

    def _connect(self) -> socket.socket:
        deadline = time.monotonic() + CONNECT_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"engine exited early:\n{self.logs()}")
            if self.socket_path.exists():
                conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    conn.connect(str(self.socket_path))
                except OSError:
                    conn.close()
                else:
                    conn.settimeout(EVENT_TIMEOUT_S)
                    return conn
            time.sleep(0.05)
        raise TimeoutError(f"engine did not listen:\n{self.logs()}")

    def logs(self) -> str:
        self._stderr.flush()
        return self.stderr_path.read_text(errors="replace")

    def send(self, op: msgspec.Struct) -> None:
        self.conn.sendall(protocol.encode_frame(op))

    def send_raw(self, payload: bytes) -> None:
        self.conn.sendall(len(payload).to_bytes(4, "big") + payload)

    def read(self) -> protocol.Event:
        return protocol.decode_event(protocol.read_frame(self.conn))

    def events(self) -> Iterator[protocol.Event]:
        while True:
            yield self.read()

    def _absorb(self, event: protocol.Event) -> None:
        now = time.monotonic()
        if isinstance(event, protocol.Stats):
            self.stats.append(event)
        elif isinstance(event, protocol.Result):
            self.results[event.id] = event
        elif isinstance(event, protocol.Accepted):
            self.outcomes.setdefault(event.id, Outcome()).accepted = event
        elif isinstance(event, protocol.RequestError):
            outcome = self.outcomes.setdefault(event.id, Outcome())
            outcome.error = event
            outcome.finished_at = now
        elif isinstance(event, protocol.Step):
            for delta in event.d:
                outcome = self.outcomes.setdefault(delta.id, Outcome())
                if outcome.first_delta_at is None:
                    outcome.first_delta_at = now
                if delta.c == "reasoning":
                    outcome.reasoning += delta.t
                else:
                    outcome.content += delta.t
                outcome.tokens += delta.n
                if delta.lp:
                    outcome.logprobs += delta.lp
                if delta.fin is not None:
                    outcome.fin = delta.fin
                    outcome.usage = delta.usage
                    outcome.timing = delta.timing
                    outcome.tool_calls = delta.tool_calls or []
                    outcome.finished_at = now

    def pump(self) -> None:
        """Read and record one event."""
        self._absorb(self.read())

    def wait(self, *ids: str) -> list[Outcome]:
        """Read events until every given sequence has finished or was rejected."""
        while any(
            self.outcomes.get(i) is None or self.outcomes[i].finished_at is None for i in ids
        ):
            self._absorb(self.read())
        return [self.outcomes[i] for i in ids]

    def call(self, op: msgspec.Struct, request_id: str) -> protocol.Result | protocol.RequestError:
        """Send a tokenize/detokenize op and return its answer."""
        self.send(op)
        while True:
            if request_id in self.results:
                return self.results[request_id]
            outcome = self.outcomes.get(request_id)
            if outcome is not None and outcome.error is not None:
                return outcome.error
            self._absorb(self.read())

    def wait_stats(self, predicate: Any, timeout: float = 30.0) -> protocol.Stats:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            event = self.read()
            self._absorb(event)
            if isinstance(event, protocol.Stats) and predicate(event):
                return event
        raise TimeoutError("stats condition not reached")

    def chat(self, request_id: str, text: str, **fields: Any) -> None:
        fields.setdefault("chat_template_kwargs", {"enable_thinking": False})
        self.send(
            protocol.Generate(
                id=request_id,
                kind="chat",
                messages=[{"role": "user", "content": text}],
                **fields,
            )
        )

    def shutdown(self) -> int:
        try:
            self.send(protocol.Shutdown())
            for event in self.events():
                self._absorb(event)
                if isinstance(event, protocol.Bye):
                    break
        except (OSError, protocol.ConnectionClosed):
            pass
        code = self.process.wait(timeout=60)
        self.close()
        return code

    def close(self) -> None:
        self.conn.close()
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=30)
        self._stderr.close()
        self._tmp.cleanup()

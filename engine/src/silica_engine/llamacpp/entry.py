"""Process entry of a chat engine on GGUF weights: start llama-server, announce, serve."""

from __future__ import annotations

import contextlib
import signal
import socket
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from silica_engine import __version__, jail, log
from silica_engine.config import DEFAULT_MEMORY_FRACTION, PROCESS_OVERHEAD_BYTES, EngineConfig
from silica_engine.exitcodes import EXIT_FATAL, EXIT_OK
from silica_engine.llamacpp.binary import (
    INSTALL_HINT,
    find_llama_server,
    resident_weights_flags,
    server_version,
)
from silica_engine.llamacpp.gguf import (
    GGUF_SUFFIX,
    GgufError,
    GgufFolderError,
    GgufInfo,
    gguf_weights,
    read_info,
)
from silica_engine.llamacpp.process import LlamaServer, ServerFailed
from silica_engine.llamacpp.service import Counters, LlamaService
from silica_engine.modalities.capabilities import chat_capabilities
from silica_engine.modalities.errors import UnsupportedModality
from silica_engine.modalities.frames import MODALITY_OP_TYPES
from silica_engine.protocol import (
    Bye,
    ConnectionClosed,
    Fatal,
    Limits,
    ModelInfo,
    ProtocolError,
    Ready,
    RequestError,
    Shutdown,
    Stats,
    decode_op,
    peek_id,
    read_frame,
)
from silica_engine.server import Endpoint, Outbox, ParentWatch

OUTBOX_DRAIN_S: Final = 5.0
LOAD_TIMEOUT_S: Final = 900.0
DRAIN_S: Final = 5.0
MAX_SLOTS: Final = 16
MIB: Final = 1024 * 1024
MIN_KV_BUDGET: Final = 256 * MIB
MAX_KV_BUDGET: Final = 8 * 1024 * MIB
KV_BUDGET_MEMORY_SHARE: Final = 0.25
DEFAULT_SEQUENCE_TOKENS: Final = 8192
CONTEXT_STEP: Final = 256
MIN_CONTEXT: Final = 1024
LLAMA_OVERHEAD_BYTES: Final = 256 * MIB
SERVER_SOCKET: Final = "llama.sock"
KIND_EMBEDDING: Final = "embedding"
# Watcher ticks in a row that may fail (a failed task_info or sysctl) before the engine is failed.
WATCHER_MAX_CONSECUTIVE_FAILURES: Final = 5


class Served(Protocol):
    """What the watcher and the shutdown drain need from a service."""

    counters: Counters

    def running(self) -> int: ...


@dataclass(frozen=True, slots=True)
class Plan:
    slots: int
    kv_budget_bytes: int
    context_tokens: int
    max_model_len: int


def plan_context(info: GgufInfo, cfg: EngineConfig, memory_limit: int) -> Plan:
    """Slots, KV budget and context size, by the formulas of the wire contract."""
    slots = max(1, min(cfg.max_num_seqs, MAX_SLOTS))
    wanted_len = min(cfg.max_model_len or info.context_length, info.context_length)
    budget = cfg.kv_budget_bytes
    if budget is None:
        per_sequence = (
            min(wanted_len, DEFAULT_SEQUENCE_TOKENS) * info.kv_bytes_per_token
            + info.state_bytes_per_seq
        )
        ceiling = min(MAX_KV_BUDGET, int(memory_limit * KV_BUDGET_MEMORY_SHARE))
        budget = max(MIN_KV_BUDGET, min(slots * per_sequence, ceiling))
    tokens = (budget - slots * info.state_bytes_per_seq) // info.kv_bytes_per_token
    tokens = min(tokens, slots * wanted_len) // CONTEXT_STEP * CONTEXT_STEP
    if tokens < MIN_CONTEXT:
        raise GgufFolderError(
            f"a KV budget of {budget} bytes holds {max(tokens, 0)} tokens for {slots} sequences; "
            "raise --kv-budget-bytes or lower --max-num-seqs"
        )
    return Plan(slots, budget, tokens, min(wanted_len, tokens))


def server_arguments(
    binary: Path, weights: Path, socket_path: Path, plan: Plan, cfg: EngineConfig
) -> list[str]:
    arguments = [
        str(binary),
        "--model",
        str(weights),
        "--host",
        str(socket_path),
        "--ctx-size",
        str(plan.context_tokens),
        "--parallel",
        str(plan.slots),
        "--kv-unified",
        "--cont-batching",
        "--gpu-layers",
        "all",
        "--jinja",
        "--reasoning-format",
        "deepseek",
        "--no-webui",
        *resident_weights_flags(binary),
        "--no-context-shift",
        "--cache-ram",
        str((cfg.cache_ram_bytes or 0) // MIB),
        "--log-prefix",
        "--no-log-timestamps",
    ]
    return arguments


class ReadLoopStop:
    """Lets the parent watch end the read loop: sets the flag and wakes the blocked read."""

    def __init__(self, conn: socket.socket, flag: threading.Event) -> None:
        self._conn = conn
        self._flag = flag

    def stop(self) -> None:
        self._flag.set()
        with contextlib.suppress(OSError):
            self._conn.shutdown(socket.SHUT_RDWR)


class Watcher:
    """Stats once per interval; ends the engine when the server dies or swap runs away."""

    def __init__(
        self,
        *,
        service: Served,
        server: LlamaServer,
        outbox: Outbox,
        plan: Plan,
        cfg: EngineConfig,
        kv_bytes_per_token: int,
    ) -> None:
        self._service = service
        self._server = server
        self._outbox = outbox
        self._plan = plan
        self._cfg = cfg
        self._kv_bytes_per_token = kv_bytes_per_token
        self._process = jail.ProcessMemory()
        self.failure: str | None = None

    def stats(self) -> Stats:
        running, prompt, generated = self._service.counters.snapshot()
        plan = self._plan
        per_sequence = self._kv_bytes_per_token * plan.context_tokens // plan.slots
        return Stats(
            running=min(running, plan.slots),
            waiting=max(running - plan.slots, 0),
            lanes=1,
            kv_budget_bytes=plan.kv_budget_bytes,
            kv_used_bytes=per_sequence if running else 0,
            footprint_bytes=self._process.footprint_bytes() + self._server.footprint_bytes(),
            prompt_tokens_total=prompt,
            generation_tokens_total=generated,
        )

    def run(self, done: threading.Event, wake: ReadLoopStop) -> None:
        swap = jail.SwapGrowth()
        errors = 0
        while not done.wait(self._cfg.stats_interval_s):
            try:
                failure = self._tick(swap)
                errors = 0
            except Exception as exc:  # noqa: BLE001 - a failed reading must not end the watcher
                errors += 1
                log.get("llamacpp").exception("watcher_tick_failed", errors=errors, exc_info=exc)
                if errors < WATCHER_MAX_CONSECUTIVE_FAILURES:
                    continue
                failure = f"the watcher failed {errors} ticks in a row; last: {exc}"
            if failure is None:
                continue
            self.failure = failure
            wake.stop()
            return

    def _tick(self, swap: jail.SwapGrowth) -> str | None:
        """One check; the reason the engine must stop, or None after sending the stats."""
        limit = self._cfg.swap_limit_bytes
        if not self._server.alive():
            return f"llama-server exited:\n{self._server.tail()}"
        if limit and self._service.running() and swap.read() > limit:
            return "system swap grew beyond the configured limit"
        self._outbox.send(self.stats())
        return None


def serve(cfg: EngineConfig, conn: socket.socket, ctx: _Context) -> int:
    logger = log.get("llamacpp")
    outbox = Outbox(conn)
    service = LlamaService(
        client=ctx.server.client,
        emit=outbox.send,
        max_model_len=ctx.plan.max_model_len,
        max_waiting=cfg.max_waiting,
        slots=ctx.plan.slots,
        template_kwargs=cfg.chat_template_kwargs,
    )
    done = threading.Event()
    wake = ReadLoopStop(conn, done)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: wake.stop())
    outbox.start()
    outbox.send(ctx.ready())
    logger.info(
        "ready",
        model=str(cfg.model),
        slots=ctx.plan.slots,
        context_tokens=ctx.plan.context_tokens,
        kv_budget=ctx.plan.kv_budget_bytes,
    )
    if cfg.parent_pid is not None:
        ParentWatch(cfg.parent_pid, wake).start()  # type: ignore[arg-type]  # only .stop() is used
    watcher = Watcher(
        service=service,
        server=ctx.server,
        outbox=outbox,
        plan=ctx.plan,
        cfg=cfg,
        kv_bytes_per_token=ctx.info.kv_bytes_per_token,
    )
    threading.Thread(target=watcher.run, args=(done, wake), name="llama-stats", daemon=True).start()
    code = EXIT_OK
    try:
        _read_loop(conn, service, outbox)
    except ConnectionClosed:
        logger.info("gateway_disconnected")
    except (ProtocolError, OSError) as exc:
        if not done.is_set():
            logger.error("connection_failed", error=str(exc))
    finally:
        done.set()
        service.stop()
        drain(service)
    if watcher.failure:
        logger.error("fatal", error=watcher.failure)
        outbox.send(Fatal(message=watcher.failure))
        code = EXIT_FATAL
    else:
        outbox.send(Bye())
    outbox.close(OUTBOX_DRAIN_S)
    return code


def drain(service: Served) -> None:
    deadline = time.monotonic() + DRAIN_S
    while service.running() and time.monotonic() < deadline:
        time.sleep(0.02)


def _read_loop(conn: socket.socket, service: LlamaService, outbox: Outbox) -> None:
    while True:
        payload = read_frame(conn)
        try:
            op = decode_op(payload)
        except ProtocolError as exc:
            request_id = peek_id(payload)
            if request_id is None:
                raise
            outbox.send(
                RequestError(id=request_id, code="invalid_request", status=400, message=str(exc))
            )
            continue
        if isinstance(op, Shutdown):
            return
        if isinstance(op, MODALITY_OP_TYPES):
            rejected = UnsupportedModality(f"a chat model does not serve {type(op).__name__}")
            outbox.send(
                RequestError(
                    id=op.id,
                    code=rejected.code,
                    status=int(rejected.status),
                    message=rejected.message,
                )
            )
            continue
        service.dispatch(op)


@dataclass(frozen=True, slots=True)
class _Context:
    info: GgufInfo
    plan: Plan
    server: LlamaServer
    weights_bytes: int
    load_ms: float
    version: str
    memory_limit: int
    hard_limit: int
    swap_limit: int
    model_path: str

    def ready(self) -> Ready:
        return Ready(
            engine_version=__version__,
            mlx_version="",
            mlx_lm_version="",
            model=ModelInfo(
                path=self.model_path,
                max_model_len=self.plan.max_model_len,
                model_bytes=self.weights_bytes,
                kv_bytes_per_token=self.info.kv_bytes_per_token,
                state_bytes_per_seq=self.info.state_bytes_per_seq,
                vocab_size=self.info.vocab_size,
                has_chat_template=self.info.has_chat_template,
                has_thinking=self.info.has_thinking,
                has_tool_calling=self.info.has_tool_calling,
                capabilities=chat_capabilities(self.version),
            ),
            limits=Limits(
                memory_limit_bytes=self.memory_limit,
                kv_budget_bytes=self.plan.kv_budget_bytes,
                max_num_seqs=self.plan.slots,
                max_lanes=1,
                hard_limit_bytes=self.hard_limit,
                swap_limit_bytes=self.swap_limit,
            ),
            load_ms=self.load_ms,
            load_breakdown_ms={"llama_server": round(self.load_ms, 1)},
        )


def run(cfg: EngineConfig, endpoint: Endpoint | None = None) -> int:
    """Start llama-server on the model and serve the gateway; the caller set the ceiling.
    `endpoint` is the standby engine's connection to the gateway."""
    if cfg.modality.kind == KIND_EMBEDDING:
        from silica_engine.llamacpp.embed_entry import run as run_embedding  # noqa: PLC0415

        return run_embedding(cfg, endpoint)
    log.configure(cfg.log_level)
    logger = log.get("llamacpp")
    endpoint = endpoint or Endpoint(cfg.socket)
    binary = find_llama_server(cfg.modality.llama_server)
    if binary is None:
        logger.error("llama_server_missing", hint=INSTALL_HINT)
        endpoint.refuse(f"llama-server is not installed. {INSTALL_HINT}")
        return EXIT_FATAL
    memory_limit = cfg.memory_limit_bytes or int(
        jail.physical_memory_bytes() * DEFAULT_MEMORY_FRACTION
    )
    hard_limit = cfg.hard_limit_bytes or memory_limit + PROCESS_OVERHEAD_BYTES
    try:
        weights = gguf_weights(cfg.model)
        info = read_info(weights)
        plan = plan_context(info, cfg, memory_limit)
    except (GgufFolderError, GgufError, OSError) as exc:
        logger.error("model_load_failed", model=str(cfg.model), error=str(exc))
        endpoint.refuse(f"model load failed: {exc}")
        return EXIT_FATAL
    weights_bytes = sum(p.stat().st_size for p in cfg.model.glob(f"*{GGUF_SUFFIX}"))
    run_dir = Path(tempfile.mkdtemp(prefix="silica-llama-"))
    socket_path = run_dir / SERVER_SOCKET
    limit = max(hard_limit - LLAMA_OVERHEAD_BYTES, MIB)
    server = LlamaServer(
        server_arguments(binary, weights, socket_path, plan, cfg), socket_path, limit
    )
    started = time.perf_counter()
    try:
        server.start(LOAD_TIMEOUT_S)
    except ServerFailed as exc:
        logger.error("model_load_failed", model=str(cfg.model), error=str(exc))
        endpoint.refuse(f"model load failed: {exc}")
        server.stop()
        return EXIT_FATAL
    load_ms = (time.perf_counter() - started) * 1000.0
    logger.info("model_loaded", load_ms=round(load_ms, 1), pid=server.pid)
    ctx = _Context(
        info=info,
        plan=plan,
        server=server,
        weights_bytes=weights_bytes,
        load_ms=load_ms,
        version=server_version(binary),
        memory_limit=memory_limit,
        hard_limit=jail.installed_limit_bytes(),
        swap_limit=cfg.swap_limit_bytes,
        model_path=str(cfg.model),
    )
    try:
        conn = endpoint.accept(cfg.parent_pid)
        if conn is None:
            logger.warning("parent_gone_before_connect")
            return EXIT_OK
        with conn:
            return serve(cfg, conn, ctx)
    finally:
        endpoint.close()
        server.stop()
        with contextlib.suppress(OSError):
            socket_path.parent.rmdir()

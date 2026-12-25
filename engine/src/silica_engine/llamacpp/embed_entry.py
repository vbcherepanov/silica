"""Process entry of an embedding engine on GGUF weights: start llama-server --embedding, serve."""

from __future__ import annotations

import contextlib
import importlib.util
import signal
import socket
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec

from silica_engine import __version__, jail, log
from silica_engine.config import EngineConfig
from silica_engine.exitcodes import EXIT_FATAL, EXIT_OK
from silica_engine.llamacpp.binary import (
    INSTALL_HINT,
    find_llama_server,
    resident_weights_flags,
    server_version,
)
from silica_engine.llamacpp.embed_service import EmbeddingService
from silica_engine.llamacpp.embedding import (
    EMBEDDING_SLOTS,
    EmbeddingModel,
    capabilities_of,
    read_embedding_model,
)
from silica_engine.llamacpp.entry import (
    KIND_EMBEDDING,
    LOAD_TIMEOUT_S,
    OUTBOX_DRAIN_S,
    SERVER_SOCKET,
    ChildLimits,
    Measured,
    Plan,
    ReadLoopStop,
    Watcher,
    _wrapper_bytes,
    child_limits,
    drain,
    log_sizing_plan,
    log_sizing_summary,
    measured_baseline,
    memory_report,
)
from silica_engine.llamacpp.gguf import GgufError, GgufFolderError
from silica_engine.llamacpp.process import LlamaServer, ServerFailed
from silica_engine.modalities.capabilities import IMAGE_FORMATS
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

# llama-server refuses a prompt that fills its slot entirely, so a slot holds one token more than
# the longest input it must take.
SLOT_HEADROOM_TOKENS: Final = 1
PROPS_ROUTE: Final = "/props"
MARKER_KEY: Final = "media_marker"
PIL_MODULE: Final = "PIL"
VISION_EXTRA_HINT: Final = "install it with `uv sync --extra vision`"


def plan_embedding(model: EmbeddingModel, cfg: EngineConfig) -> Plan:
    """Slots and context: every slot holds one input of at most `max_input_tokens`."""
    per_slot = cfg.modality.max_input_tokens
    context = EMBEDDING_SLOTS * per_slot
    budget = (
        cfg.kv_budget_bytes
        if cfg.kv_budget_bytes is not None
        else context * model.info.kv_bytes_per_token
        + EMBEDDING_SLOTS * model.info.state_bytes_per_seq
    )
    return Plan(EMBEDDING_SLOTS, budget, context, per_slot)


def server_arguments(
    binary: Path, model: EmbeddingModel, socket_path: Path, plan: Plan
) -> list[str]:
    per_slot = plan.max_model_len
    arguments = [
        str(binary),
        "--model",
        str(model.weights),
        "--embedding",
        "--pooling",
        model.pooling,
        "--embd-normalize",
        "-1",
        "--host",
        str(socket_path),
        "--parallel",
        str(plan.slots),
        "--kv-unified-per-slot",
        str(per_slot + SLOT_HEADROOM_TOKENS),
        "--batch-size",
        str(per_slot),
        "--ubatch-size",
        str(per_slot),
        "--gpu-layers",
        "all",
        "--no-webui",
        *resident_weights_flags(binary),
        "--cache-ram",
        "0",
        "--log-prefix",
        "--no-log-timestamps",
    ]
    if model.projector is not None and model.family.image_tokens is not None:
        low, high = model.family.image_tokens
        arguments += [
            "--mmproj",
            str(model.projector.path),
            "--image-min-tokens",
            str(low),
            "--image-max-tokens",
            str(high),
        ]
    return arguments


class EmbeddingWatcher(Watcher):
    """The chat watcher, with the modality counters in every `stats`."""

    def __init__(
        self,
        *,
        service: EmbeddingService,
        server: LlamaServer,
        outbox: Outbox,
        plan: Plan,
        cfg: EngineConfig,
        kv_bytes_per_token: int,
        baseline_bytes: int = 0,
    ) -> None:
        super().__init__(
            service=service,
            server=server,
            outbox=outbox,
            plan=plan,
            cfg=cfg,
            kv_bytes_per_token=kv_bytes_per_token,
            baseline_bytes=baseline_bytes,
            child_peak=server.peak_footprint_bytes,
        )
        self._embedding = service

    def stats(self) -> Stats:
        return msgspec.structs.replace(super().stats(), modality=self._embedding.modality_fields())


@dataclass(frozen=True, slots=True)
class _Context:
    model: EmbeddingModel
    plan: Plan
    server: LlamaServer
    marker: str
    weights_bytes: int
    load_ms: float
    version: str
    limits: ChildLimits
    hard_limit: int
    swap_limit: int
    model_path: str
    measured: Measured

    def ready(self, cfg: EngineConfig) -> Ready:
        return Ready(
            engine_version=__version__,
            mlx_version="",
            mlx_lm_version="",
            model=ModelInfo(
                path=self.model_path,
                kind=KIND_EMBEDDING,
                max_model_len=self.plan.max_model_len,
                model_bytes=self.weights_bytes,
                kv_bytes_per_token=0,
                vocab_size=self.model.info.vocab_size,
                has_chat_template=False,
                has_thinking=False,
                has_tool_calling=False,
                capabilities=capabilities_of(self.model, cfg.modality, self.version, IMAGE_FORMATS),
            ),
            limits=Limits(
                memory_limit_bytes=self.limits.memory_limit,
                kv_budget_bytes=self.plan.kv_budget_bytes,
                max_num_seqs=self.plan.slots,
                max_lanes=1,
                hard_limit_bytes=self.hard_limit,
                swap_limit_bytes=self.swap_limit,
            ),
            load_ms=self.load_ms,
            load_breakdown_ms={"llama_server": round(self.load_ms, 1)},
            memory=memory_report(
                cfg, self.plan, self.measured, self.hard_limit, self.limits.child_limit
            ),
        )


def serve(cfg: EngineConfig, conn: socket.socket, ctx: _Context) -> int:
    logger = log.get("llamacpp")
    outbox = Outbox(conn)
    service = EmbeddingService(
        client=ctx.server.client,
        emit=outbox.send,
        model=ctx.model,
        marker=ctx.marker,
        options=cfg.modality,
        max_waiting=cfg.max_waiting,
    )
    done = threading.Event()
    wake = ReadLoopStop(conn, done)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: wake.stop())
    outbox.start()
    outbox.send(ctx.ready(cfg))
    log_sizing_plan(cfg, ctx.plan, ctx.measured, ctx.hard_limit, ctx.limits)
    logger.info(
        "ready",
        kind=KIND_EMBEDDING,
        model=str(cfg.model),
        slots=ctx.plan.slots,
        max_input_tokens=ctx.plan.max_model_len,
        images=ctx.model.projector is not None,
    )
    if cfg.parent_pid is not None:
        ParentWatch(cfg.parent_pid, wake).start()  # type: ignore[arg-type]  # only .stop() is used
    watcher = EmbeddingWatcher(
        service=service,
        server=ctx.server,
        outbox=outbox,
        plan=ctx.plan,
        cfg=cfg,
        kv_bytes_per_token=ctx.model.info.kv_bytes_per_token,
        baseline_bytes=ctx.measured.baseline_bytes,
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
    log_sizing_summary(cfg, ctx.plan, ctx.measured, ctx.hard_limit, watcher.peaks)
    outbox.close(OUTBOX_DRAIN_S)
    return code


def _read_loop(conn: socket.socket, service: EmbeddingService, outbox: Outbox) -> None:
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
        service.dispatch(op)


def _refuse_reason(model: EmbeddingModel, cfg: EngineConfig) -> str:
    """Why this model cannot be served with these options, or an empty string."""
    if model.projector is None:
        return ""
    if cfg.modality.media_dir is None:
        return "--media-dir is required for a model with a vision projector"
    if importlib.util.find_spec(PIL_MODULE) is None:
        return f"image inputs need Pillow (extra 'vision'); {VISION_EXTRA_HINT}"
    return ""


def run(cfg: EngineConfig, endpoint: Endpoint | None = None) -> int:
    """Start llama-server on the model and serve the gateway; the caller set the ceiling.
    `endpoint` is the standby engine's connection to the gateway."""
    log.configure(cfg.log_level)
    logger = log.get("llamacpp")
    endpoint = endpoint or Endpoint(cfg.socket)
    binary = find_llama_server(cfg.modality.llama_server)
    if binary is None:
        logger.error("llama_server_missing", hint=INSTALL_HINT)
        endpoint.refuse(f"llama-server is not installed. {INSTALL_HINT}")
        return EXIT_FATAL
    runtime_bytes = _wrapper_bytes()
    limits = child_limits(cfg, runtime_bytes)
    try:
        model = read_embedding_model(cfg.model)
        reason = _refuse_reason(model, cfg)
        if reason:
            raise GgufFolderError(reason)
        plan = plan_embedding(model, cfg)
    except (GgufFolderError, GgufError, OSError) as exc:
        logger.error("model_load_failed", model=str(cfg.model), error=str(exc))
        endpoint.refuse(f"model load failed: {exc}")
        return EXIT_FATAL
    weights_bytes = sum(p.stat().st_size for p in cfg.model.glob("*.gguf"))
    run_dir = Path(tempfile.mkdtemp(prefix="silica-llama-"))
    socket_path = run_dir / SERVER_SOCKET
    server = LlamaServer(
        server_arguments(binary, model, socket_path, plan), socket_path, limits.child_limit
    )
    started = time.perf_counter()
    try:
        server.start(LOAD_TIMEOUT_S)
        marker = _media_marker(server, model)
    except (ServerFailed, GgufError) as exc:
        logger.error("model_load_failed", model=str(cfg.model), error=str(exc))
        endpoint.refuse(f"model load failed: {exc}")
        server.stop()
        return EXIT_FATAL
    load_ms = (time.perf_counter() - started) * 1000.0
    logger.info("model_loaded", load_ms=round(load_ms, 1), pid=server.pid)
    ctx = _Context(
        model=model,
        plan=plan,
        server=server,
        marker=marker,
        weights_bytes=weights_bytes,
        load_ms=load_ms,
        version=server_version(binary),
        limits=limits,
        hard_limit=jail.installed_limit_bytes(),
        swap_limit=cfg.swap_limit_bytes,
        model_path=str(cfg.model),
        measured=Measured(runtime_bytes, measured_baseline(server)),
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


def _media_marker(server: LlamaServer, model: EmbeddingModel) -> str:
    """llama-server's placeholder for an image in a prompt; empty for a model without images."""
    if model.projector is None:
        return ""
    marker = server.client.get(PROPS_ROUTE).get(MARKER_KEY)
    if not isinstance(marker, str) or not marker:
        raise GgufError("llama-server did not report a media marker for the projector")
    return marker

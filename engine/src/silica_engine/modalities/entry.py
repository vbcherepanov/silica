"""Process entry of a non-chat engine: load, plan memory, announce, serve one connection."""

from __future__ import annotations

import importlib.metadata
import signal
import socket
import time
from typing import Final

import mlx.core as mx

from silica_engine import __version__, jail, log
from silica_engine.config import DEFAULT_CACHE_RAM_FRACTION, DEFAULT_MEMORY_FRACTION, EngineConfig
from silica_engine.exitcodes import EXIT_FATAL, EXIT_OK
from silica_engine.memory import (
    Ceilings,
    DeviceMemory,
    MemoryConfigError,
    MemoryGovernor,
    SystemPressure,
    apply_limits,
    plan_memory,
)
from silica_engine.modalities.base import ContinuousHandler, Handler
from silica_engine.modalities.kinds import Kind, UnsupportedModel
from silica_engine.modalities.loaders import LOAD_STAGES, MissingExtra, build_handler
from silica_engine.modalities.runtime import ModalityReader, ModalityRuntime, error_frame
from silica_engine.protocol import Bye, Fatal, Limits, ModelInfo, Ready, encode_frame, read_frame
from silica_engine.scheduler import FatalEngineError
from silica_engine.server import Endpoint, Outbox

OUTBOX_DRAIN_S: Final = 5.0
KV_BYTES_PER_TOKEN_UNUSED: Final = 1
MODALITY_CACHE_BYTES: Final = 256 * 1024 * 1024


def modality_ceilings(cfg: EngineConfig) -> Ceilings:
    """The limits the monitor polices: the requested footprint under the kernel's ceiling,
    as for a chat engine (not the kernel's ceiling alone)."""
    return Ceilings(
        hard_limit_bytes=jail.policed_limit_bytes(cfg.hard_limit_bytes),
        swap_limit_bytes=cfg.swap_limit_bytes,
    )


def serve(
    cfg: EngineConfig,
    conn: socket.socket,
    handler: Handler,
    load_ms: float,
    swap: jail.SwapGrowth,
) -> int:
    logger = log.get("modalities")
    description = handler.describe()
    device = DeviceMemory.detect()
    plan = plan_memory(
        device,
        model_bytes=description.model_bytes,
        requested_limit=cfg.memory_limit_bytes,
        default_fraction=DEFAULT_MEMORY_FRACTION,
        requested_kv_budget=cfg.kv_budget_bytes,
        requested_cache_ram=None,
        cache_ram_fraction=DEFAULT_CACHE_RAM_FRACTION,
    )
    if plan.clamped:
        logger.warning("memory_limit_clamped", limit=plan.memory_limit_bytes)
    apply_limits(plan, device)
    if isinstance(handler, ContinuousHandler):
        handler.bind_memory(plan.kv_budget_bytes)
    # One job at a time and the cache is cleared between jobs: a large cache only hoards freed
    # buffers (a long text-to-speech request peaked at several GiB above its working set).
    mx.set_cache_limit(MODALITY_CACHE_BYTES)
    kernel_ceiling = jail.installed_limit_bytes()
    ceilings = modality_ceilings(cfg)
    governor = MemoryGovernor(
        plan,
        SystemPressure(),
        KV_BYTES_PER_TOKEN_UNUSED,
        ceilings=ceilings,
        process=jail.ProcessMemory(),
        swap=swap,
    )
    outbox = Outbox(conn)
    runtime = ModalityRuntime(
        handler=handler,
        emit=outbox.send,
        max_waiting=cfg.max_waiting,
        stats_interval_s=cfg.stats_interval_s,
        governor=governor,
        parent_pid=cfg.parent_pid,
        priority_aging_s=cfg.priority_aging_s,
    )
    reader = ModalityReader(
        read=lambda: read_frame(conn),
        send_error=lambda request_id, rejected: outbox.send(error_frame(request_id, rejected)),
        runtime=runtime,
    )
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: runtime.stop())

    outbox.start()
    outbox.send(
        Ready(
            engine_version=__version__,
            mlx_version=importlib.metadata.version("mlx"),
            mlx_lm_version=importlib.metadata.version("mlx-lm"),
            model=ModelInfo(
                path=str(cfg.model),
                kind=handler.kind.value,
                max_model_len=description.max_model_len,
                model_bytes=description.model_bytes,
                kv_bytes_per_token=description.kv_bytes_per_token,
                vocab_size=description.vocab_size,
                has_chat_template=description.has_chat_template,
                has_thinking=description.has_thinking,
                has_tool_calling=description.has_tool_calling,
                capabilities=description.capabilities,
            ),
            limits=Limits(
                memory_limit_bytes=plan.memory_limit_bytes,
                kv_budget_bytes=plan.kv_budget_bytes,
                max_num_seqs=description.max_concurrency,
                max_lanes=1,
                hard_limit_bytes=ceilings.hard_limit_bytes,
                swap_limit_bytes=ceilings.swap_limit_bytes,
                kernel_ceiling_bytes=kernel_ceiling,
            ),
            load_ms=load_ms,
            load_breakdown_ms=dict(LOAD_STAGES),
        )
    )
    logger.info(
        "ready",
        kind=handler.kind.value,
        model=str(cfg.model),
        model_bytes=description.model_bytes,
        memory_limit=plan.memory_limit_bytes,
        hard_limit=ceilings.hard_limit_bytes,
        swap_limit=ceilings.swap_limit_bytes,
        kernel_ceiling=kernel_ceiling,
    )
    reader.start()
    code = run_runtime(runtime, outbox)
    outbox.close(OUTBOX_DRAIN_S)
    return code


def run_runtime(runtime: ModalityRuntime, outbox: Outbox) -> int:
    """Run the engine loop; whatever ends it, the gateway gets `bye` or a `fatal` frame."""
    logger = log.get("modalities")
    try:
        runtime.run()
    except FatalEngineError as exc:
        logger.error("fatal", error=str(exc))
        outbox.send(Fatal(message=str(exc)))
        return EXIT_FATAL
    except Exception as exc:
        logger.exception("engine_failed")
        outbox.send(Fatal(message=f"engine failure: {type(exc).__name__}: {exc}"))
        return EXIT_FATAL
    outbox.send(Bye())
    return EXIT_OK


def run(cfg: EngineConfig, kind: Kind, endpoint: Endpoint | None = None) -> int:
    """Load the model of `kind` and serve it; the caller has set the memory ceiling.
    `endpoint` is the standby engine's connection to the gateway."""
    logger = log.get("modalities")
    endpoint = endpoint or Endpoint(cfg.socket)
    swap = jail.SwapGrowth()
    started = time.perf_counter()
    try:
        handler = build_handler(cfg, kind)
    except (OSError, ValueError, KeyError, RuntimeError, UnsupportedModel, MissingExtra) as exc:
        logger.error(
            "model_load_failed", model=str(cfg.model), error=f"{type(exc).__name__}: {exc}"
        )
        endpoint.refuse(f"model load failed: {type(exc).__name__}: {exc}")
        return EXIT_FATAL
    load_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "model_loaded", kind=kind.value, load_ms=round(load_ms, 1), stages_ms=dict(LOAD_STAGES)
    )
    try:
        conn = endpoint.accept(cfg.parent_pid)
        if conn is None:
            logger.warning("parent_gone_before_connect")
            return EXIT_OK
        with conn:
            try:
                return serve(cfg, conn, handler, load_ms, swap)
            except MemoryConfigError as exc:
                logger.error("memory_plan_failed", error=str(exc))
                conn.sendall(encode_frame(Fatal(message=str(exc))))
                return EXIT_FATAL
    finally:
        endpoint.close()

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
    MemoryPlan,
    ProcessCosts,
    SystemPressure,
    apply_limits,
    plan_memory,
)
from silica_engine.modalities import auto_sizing
from silica_engine.modalities.base import BoundsPass, ContinuousHandler, Handler, ReportsMemory
from silica_engine.modalities.kinds import Kind, UnsupportedModel
from silica_engine.modalities.loaders import (
    LOAD_STAGES,
    MissingExtra,
    build_handler,
    decide_offload,
)
from silica_engine.modalities.runtime import ModalityReader, ModalityRuntime, error_frame
from silica_engine.offload.setup import HoldsOffload
from silica_engine.protocol import (
    Bye,
    Fatal,
    Limits,
    MemoryReport,
    ModelInfo,
    Ready,
    encode_frame,
    read_frame,
)
from silica_engine.scheduler import FatalEngineError
from silica_engine.server import Endpoint, Outbox
from silica_engine.sizing import Sizing

OUTBOX_DRAIN_S: Final = 5.0
KV_BYTES_PER_TOKEN_UNUSED: Final = 1
MODALITY_CACHE_BYTES: Final = auto_sizing.FIXED_CACHE_BYTES


def modality_ceilings(cfg: EngineConfig) -> Ceilings:
    """The limits the monitor polices: the requested footprint under the kernel's ceiling,
    as for a chat engine (not the kernel's ceiling alone)."""
    return Ceilings(
        hard_limit_bytes=jail.policed_limit_bytes(cfg.hard_limit_bytes),
        swap_limit_bytes=cfg.swap_limit_bytes,
    )


def holds_kv(handler: Handler) -> bool:
    """Whether the handler keeps a KV cache the plan's budget is meant for."""
    return isinstance(handler, ContinuousHandler) and handler.continuous


def activation_bytes_per_token(handler: Handler) -> int:
    """What the handler plans a prompt token's working memory with; 0 when it has no estimate."""
    if not isinstance(handler, ReportsMemory):
        return 0
    return handler.memory_in_use().activation_bytes_per_token


def measured_baseline_bytes(process: jail.ProcessMemory) -> int:
    """The footprint of the loaded, idle engine without its buffer cache; 0 when it cannot be
    read, which leaves the budget unfitted and the working memory unmeasured."""
    mx.clear_cache()
    try:
        return process.footprint_bytes()
    except jail.JailError as exc:
        log.get("modalities").warning(
            "sizing_fallback", reason=f"baseline footprint unreadable: {exc}"
        )
        return 0


def pass_headroom_bytes(ceilings: Ceilings, kernel_ceiling: int, baseline_bytes: int) -> int:
    """Memory left between the idle footprint and the lowest ceiling the process is held to,
    which a measuring pass must stay within; 0 when there is no ceiling or no footprint reading."""
    limits = [limit for limit in (ceilings.hard_limit_bytes, kernel_ceiling) if limit]
    if not limits or baseline_bytes <= 0:
        return 0
    return max(1, min(limits) - baseline_bytes)


def measured_pass_bytes(handler: Handler, plan: MemoryPlan, headroom_bytes: int = 0) -> int:
    """What the largest pass of a handler that runs passes of a token budget raises memory by, and
    the passes held to the memory the plan grants them; 0 for any other handler. The cache the
    measuring pass leaves is returned, so that the idle footprint read before it stays true."""
    if not isinstance(handler, BoundsPass):
        return 0
    pass_bytes = handler.measure_pass(headroom_bytes)
    mx.clear_cache()
    handler.bind_pass_memory(plan.kv_budget_bytes)
    return pass_bytes


def peak_footprint_bytes(process: jail.ProcessMemory) -> int:
    """The highest footprint of the process so far; 0 when it cannot be read."""
    try:
        return process.peak_footprint_bytes()
    except jail.JailError as exc:
        log.get("modalities").warning("sizing_fallback", reason=f"peak footprint unreadable: {exc}")
        return 0


def build_governor(
    cfg: EngineConfig,
    plan: MemoryPlan,
    handler: Handler,
    *,
    mode: Sizing,
    ceilings: Ceilings,
    process: jail.ProcessMemory,
    swap: jail.SwapGrowth,
    baseline_bytes: int,
    runtime_bytes: int,
    kv_layers: int = 0,
) -> MemoryGovernor:
    """The governor of a non-chat engine. Automatic sizing fits the KV budget of a handler
    that holds one under the hard limit, as the chat engine does; a handler without a KV cache
    has no budget to fit, and fixed sizing keeps the planned one."""
    costs = (
        ProcessCosts(
            baseline_bytes=baseline_bytes,
            kv_layers=kv_layers,
            runtime_bytes=runtime_bytes,
            working_floor_bytes=cfg.working_reserve_bytes or 0,
        )
        if mode is Sizing.AUTO and holds_kv(handler)
        else None
    )
    return MemoryGovernor(
        plan,
        SystemPressure(),
        KV_BYTES_PER_TOKEN_UNUSED,
        costs=costs,
        ceilings=ceilings,
        process=process,
        swap=swap,
        sizing=mode,
    )


def serve(
    cfg: EngineConfig,
    conn: socket.socket,
    handler: Handler,
    load_ms: float,
    swap: jail.SwapGrowth,
    *,
    runtime_bytes: int = 0,
) -> int:
    logger = log.get("modalities")
    mode = Sizing(cfg.sizing)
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
        sizing=mode,
    )
    if plan.clamped:
        logger.warning("memory_limit_clamped", limit=plan.memory_limit_bytes)
    apply_limits(plan, device)
    mx.set_cache_limit(auto_sizing.cache_bytes(plan.memory_limit_bytes, mode))
    kernel_ceiling = jail.installed_limit_bytes()
    ceilings = modality_ceilings(cfg)
    process = jail.ProcessMemory()
    baseline_bytes = measured_baseline_bytes(process) if mode is Sizing.AUTO else 0
    load_peak_bytes = peak_footprint_bytes(process) if mode is Sizing.AUTO else 0
    pass_bytes = (
        measured_pass_bytes(
            handler, plan, pass_headroom_bytes(ceilings, kernel_ceiling, baseline_bytes)
        )
        if mode is Sizing.AUTO
        else 0
    )
    governor = build_governor(
        cfg,
        plan,
        handler,
        mode=mode,
        ceilings=ceilings,
        process=process,
        swap=swap,
        baseline_bytes=baseline_bytes,
        runtime_bytes=runtime_bytes,
        kv_layers=description.kv_layers,
    )
    if isinstance(handler, ContinuousHandler):
        if mode is Sizing.AUTO:
            handler.bind_memory(governor.kv_budget_bytes, auto_sizing.working_bytes(plan))
        else:
            handler.bind_memory(plan.kv_budget_bytes)
    outbox = Outbox(conn)
    store = handler.offload.store if isinstance(handler, HoldsOffload) and handler.offload else None
    runtime = ModalityRuntime(
        handler=handler,
        offload=store,
        emit=outbox.send,
        max_waiting=cfg.max_waiting,
        stats_interval_s=cfg.stats_interval_s,
        governor=governor,
        parent_pid=cfg.parent_pid,
        priority_aging_s=cfg.priority_aging_s,
        baseline_bytes=baseline_bytes,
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
                kv_budget_bytes=governor.kv_budget_bytes,
                max_num_seqs=description.max_concurrency,
                max_lanes=1,
                hard_limit_bytes=ceilings.hard_limit_bytes,
                swap_limit_bytes=ceilings.swap_limit_bytes,
                kernel_ceiling_bytes=kernel_ceiling,
            ),
            load_ms=load_ms,
            load_breakdown_ms=dict(LOAD_STAGES),
            memory=MemoryReport(
                sizing=mode.value,
                runtime_bytes=runtime_bytes,
                baseline_bytes=baseline_bytes,
                kv_layers=description.kv_layers,
                activation_bytes_per_token=activation_bytes_per_token(handler),
                load_peak_bytes=load_peak_bytes,
                pass_bytes=pass_bytes,
                kv_requested_bytes=cfg.kv_budget_bytes or 0,
                kv_planned_bytes=plan.kv_budget_bytes,
                reserve_bytes=governor.reserve_bytes,
                pass_reserve_bytes=governor.pass_reserve_bytes,
                offload=handler.offload_report if isinstance(handler, HoldsOffload) else None,
            ),
        )
    )
    logger.info(
        "sizing_plan",
        sizing=mode.value,
        kind=handler.kind.value,
        hard=ceilings.hard_limit_bytes,
        memory_limit=plan.memory_limit_bytes,
        runtime=runtime_bytes,
        baseline=baseline_bytes,
        load_peak=load_peak_bytes,
        pass_bytes=pass_bytes,
        reserve=governor.reserve_bytes,
        kv_layers=description.kv_layers,
        working_floor=cfg.working_reserve_bytes or 0,
        kv_requested=cfg.kv_budget_bytes or 0,
        kv_planned=plan.kv_budget_bytes,
        kv_granted=governor.kv_budget_bytes,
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
    peaks = runtime.peaks
    logger.info(
        "sizing_summary",
        sizing=mode.value,
        kind=handler.kind.value,
        hard=ceilings.hard_limit_bytes,
        baseline=baseline_bytes,
        reserve=governor.reserve_bytes,
        kv_granted=governor.kv_budget_bytes,
        footprint_peak=peaks.footprint_bytes,
        working_peak=peaks.working_bytes,
        kv_peak=peaks.kv_bytes,
        activation_bytes_per_token=activation_bytes_per_token(handler),
    )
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


def run(
    cfg: EngineConfig,
    kind: Kind,
    endpoint: Endpoint | None = None,
    *,
    runtime_bytes: int = 0,
) -> int:
    """Load the model of `kind` and serve it; the caller has set the memory ceiling.
    `endpoint` is the standby engine's connection to the gateway; `runtime_bytes` the
    footprint the process had before this model was read."""
    logger = log.get("modalities")
    endpoint = endpoint or Endpoint(cfg.socket)
    swap = jail.SwapGrowth()
    started = time.perf_counter()
    try:
        decision = decide_offload(cfg, runtime_bytes) if kind is Kind.VISION else None
        if decision is not None:
            cfg = decision.apply(cfg)
        handler = build_handler(cfg, kind, decision)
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
                return serve(cfg, conn, handler, load_ms, swap, runtime_bytes=runtime_bytes)
            except MemoryConfigError as exc:
                logger.error("memory_plan_failed", error=str(exc))
                conn.sendall(encode_frame(Fatal(message=str(exc))))
                return EXIT_FATAL
    finally:
        endpoint.close()

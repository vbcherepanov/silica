"""Process entry: load the model, plan memory, serve one gateway connection."""

from __future__ import annotations

import importlib.metadata
import pickle
import signal
import socket
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.utils import load_config, load_tokenizer
from mlx_lm.utils import load_model as mlx_lm_load_model

from silica_engine import __version__, compute_dtype, fastpath, jail, loader, log, moe_routing
from silica_engine.config import (
    DEFAULT_CACHE_RAM_FRACTION,
    DEFAULT_MEMORY_FRACTION,
    EngineConfig,
)
from silica_engine.exitcodes import EXIT_FATAL, EXIT_OK
from silica_engine.guided.lazy import LazyGuides
from silica_engine.guided.lazy import available as guides_available
from silica_engine.memory import (
    KV_ALLOC_STEP_TOKENS,
    Ceilings,
    DeviceMemory,
    KvShape,
    MemoryConfigError,
    MemoryGovernor,
    MemoryPlan,
    ProcessCosts,
    SystemPressure,
    apply_limits,
    plan_memory,
    split_cache_bytes,
)
from silica_engine.modalities.capabilities import GPU, MLX
from silica_engine.modalities.kinds import Kind, detect_kind
from silica_engine.prefix_cache import DEFAULT_SPILL_BACKLOG_BYTES, PrefixCache, model_fingerprint
from silica_engine.prompt import PromptBuilder, resolve_max_model_len
from silica_engine.protocol import Bye, Fatal, Limits, ModelInfo, Ready, encode_frame
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.scheduler import FatalEngineError, Scheduler
from silica_engine.server import Endpoint, Outbox, ParentWatch, RequestReader
from silica_engine.warm_cache import FusedWeights, ProbeResult, WarmCache, pickle_pair

if TYPE_CHECKING:
    from silica_engine.guided.factory import GuideFactory
    from silica_engine.guided.lazy import Guides

OUTBOX_DRAIN_S: Final = 5.0
# Reported as the load strategy when the weights came from the saved rewritten file.
FUSED_STRATEGY: Final = "fused-cache"
WARMUP_PROMPT_TOKENS: Final = 16
WARMUP_DECODE_TOKENS: Final = 8


@dataclass(frozen=True, slots=True)
class LoadedModel:
    model: Any
    tokenizer: Any
    reader_tokenizer: DeferredTokenizer
    config: dict[str, Any]
    model_bytes: int
    load_ms: float
    fast_path: fastpath.Report | None = None
    load_strategy: str = ""
    stages: dict[str, float] = field(default_factory=dict)


Probe = ProbeResult


class DeferredTokenizer:
    """The reader thread's tokenizer, still being built when the engine announces itself. The
    first request that needs it waits for it; every attribute is the real tokenizer's."""

    def __init__(self, building: Future[TokenizerWrapper]) -> None:
        self._building = building

    def __getattr__(self, name: str) -> Any:
        return getattr(self._building.result(), name)

    def __len__(self) -> int:
        return len(self._building.result())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._building.result()(*args, **kwargs)


def _since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 1)


def load_tokenizers(
    model_dir: Path, eos_token_ids: Any, warm: WarmCache, stages: dict[str, float]
) -> tuple[TokenizerWrapper, DeferredTokenizer]:
    """The engine's tokenizer and the reader thread's own copy (Hugging Face tokenizers are not
    safe to share between threads). The engine's is restored from the warm cache or built; the
    reader's is made in the background, since nothing needs it before the first request."""
    started = time.perf_counter()
    blob = warm.read_tokenizers()
    background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reader-tokenizer")
    try:
        if blob is not None:
            try:
                # The blob is this engine's own file under the gateway's private cache directory.
                restored = pickle.loads(blob)  # noqa: S301
                stages["tokenizer"] = _since(started)
                return restored, DeferredTokenizer(background.submit(pickle.loads, blob))
            except (pickle.UnpicklingError, AttributeError, EOFError, ImportError, TypeError):
                log.get("app").warning("tokenizer_cache_unusable")
        built = load_tokenizer(model_dir, eos_token_ids=eos_token_ids)
        stages["tokenizer"] = _since(started)
        warm.write_tokenizers(pickle_pair(built))
        return built, DeferredTokenizer(
            background.submit(load_tokenizer, model_dir, eos_token_ids=eos_token_ids)
        )
    finally:
        background.shutdown(wait=False)


def _trained_top_k(model: Any) -> int:
    return int(moe_routing.moe_blocks(model)[0].top_k)


def _accelerate(model: Any, cfg: EngineConfig, warm: WarmCache) -> fastpath.Report:
    """Rewrite the model for faster decoding; the self-checks run only the first time the
    same weights are loaded here, because a pass is a property of weights, software and chip."""
    settings = _fast_settings(cfg)
    verified = warm.fastpath_verified(settings)
    report = fastpath.accelerate(
        model, generic=cfg.fast_path_generic, fused_moe=cfg.fast_path_fused_moe, verified=verified
    )
    if not verified and report.self_checked:
        warm.write_fastpath_verified(settings)
    if report.self_checked and not cfg.fast_path_generic:
        parameters = dict(tree_flatten(model.parameters()))
        saved_started = time.perf_counter()
        if warm.write_fused_weights(settings, parameters, report.applied, cfg.fused_cache_bytes):
            log.get("app").info(
                "fused_weights_saved", tensors=len(parameters), ms=_since(saved_started)
            )
    return report


def cache_variant(cfg: EngineConfig) -> str:
    """The suffix that keeps caches written under another compute dtype or routing apart."""
    return (
        compute_dtype.cache_tag(cfg.compute_dtype)
        + moe_routing.cache_tag(cfg.model, cfg.moe_active_experts, cfg.moe_rescale)
        + _fast_path_tag(cfg)
    )


def _fast_path_tag(cfg: EngineConfig) -> str:
    """The rewrites of the model change its kernels, and with them the numbers the KV state
    holds, within the tolerance of their self-checks: stock and rewritten states stay apart.
    The default set of rewrites has no tag."""
    if not cfg.fast_path:
        return "-stock"
    return ("-generic" if cfg.fast_path_generic else "") + (
        "-fusedmoe" if cfg.fast_path_fused_moe else ""
    )


def _fast_settings(cfg: EngineConfig) -> str:
    return f"generic={cfg.fast_path_generic},fused_moe={cfg.fast_path_fused_moe}"


def _restore_rewritten(
    cfg: EngineConfig, warm: WarmCache, saved: FusedWeights
) -> tuple[Any, dict[str, Any], fastpath.Report, int | None] | None:
    """Build the model without reading the checkpoint and fill in the rewritten weights a
    previous start saved; None when anything about them does not fit this model."""
    logger = log.get("app")
    try:
        model, model_config = mlx_lm_load_model(cfg.model, True)
        compute_dtype.apply(model, cfg.compute_dtype, "text")
        trained_experts = moe_routing.apply_active_experts(model, cfg.moe_active_experts)
        report = fastpath.accelerate(
            model,
            generic=False,
            fused_moe=cfg.fast_path_fused_moe,
            verified=True,
            materialize=False,
        )
        if dict(report.applied) != saved.applied or report.kept_stock:
            raise ValueError(f"the rewrite differs from the saved one: {report.fields()}")
        weights = mx.load(str(saved.path))
        if not isinstance(weights, dict):
            raise ValueError("the saved rewritten weights are not a tensor file")
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logger.warning("fused_weights_unusable", error=f"{type(exc).__name__}: {exc}")
        warm.forget_fused_weights()
        return None
    logger.info("fused_weights_loaded", bytes=saved.path.stat().st_size)
    return model, model_config, report, trained_experts


def load_model(cfg: EngineConfig, warm: WarmCache | None = None) -> LoadedModel:
    started = time.perf_counter()
    stages: dict[str, float] = {}
    warm = warm or WarmCache(None, cfg.model)
    eos = load_config(cfg.model).get("eos_token_id")
    strategy = loader.resolve_strategy(cfg.load_strategy, cfg.model, cfg.memory_limit_bytes)
    stages["config"] = _since(started)
    saved = (
        warm.fused_weights(_fast_settings(cfg))
        if cfg.fast_path and not cfg.fast_path_generic and cfg.fused_cache_bytes > 0
        else None
    )
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenizers") as pool:
        tokenizers = pool.submit(load_tokenizers, cfg.model, eos, warm, stages)
        weights_started = time.perf_counter()
        restored = _restore_rewritten(cfg, warm, saved) if saved is not None else None
        if restored is not None:
            model, model_config, report, trained_experts = restored
            strategy = FUSED_STRATEGY
        else:
            with loader.loading(strategy):
                model, model_config = mlx_lm_load_model(cfg.model, False)
            compute_dtype.apply(model, cfg.compute_dtype, "text")
            trained_experts = moe_routing.apply_active_experts(model, cfg.moe_active_experts)
            report = None
        stages["weights"] = _since(weights_started)
        waited = time.perf_counter()
        tokenizer, reader_tokenizer = tokenizers.result()
        stages["tokenizer_wait"] = _since(waited)
    fast_started = time.perf_counter()
    if restored is None and cfg.fast_path:
        report = _accelerate(model, cfg, warm)
    stages["fastpath"] = _since(fast_started)
    if cfg.moe_rescale != moe_routing.RESCALE_NONE:
        moe_routing.apply_rescale(model, cfg.moe_rescale, trained_experts or _trained_top_k(model))
    model_bytes = sum(
        value.nbytes for _, value in tree_flatten(model.parameters()) if isinstance(value, mx.array)
    )
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        reader_tokenizer=reader_tokenizer,
        config=model_config,
        model_bytes=int(model_bytes),
        load_ms=(time.perf_counter() - started) * 1000.0,
        fast_path=report,
        load_strategy=strategy,
        stages=stages,
    )


def probe_model(loaded: LoadedModel) -> Probe:
    """Measure KV bytes per token and prefill speed; also compiles the Metal kernels."""
    token = min(loaded.tokenizer.eos_token_ids, default=0)
    inputs = mx.array([[token] * KV_ALLOC_STEP_TOKENS])

    def run() -> tuple[list[Any], float, int]:
        cache = make_prompt_cache(loaded.model)
        started = time.perf_counter()
        logits = loaded.model(inputs, cache=cache)
        mx.eval([c.state for c in cache])
        return cache, time.perf_counter() - started, int(logits.shape[-1])

    run()
    mx.clear_cache()
    mx.reset_peak_memory()
    before = int(mx.get_active_memory())
    cache, elapsed, logits_width = run()
    peak = int(mx.get_peak_memory())
    bytes_per_token, state_bytes = split_cache_bytes(cache, KV_ALLOC_STEP_TOKENS)
    layers = len(cache)
    cache_bytes = int(sum(entry.nbytes for entry in cache))
    del cache
    _warm_decode(loaded, token)
    mx.clear_cache()
    working = max(peak - before - cache_bytes, 0)
    return Probe(
        kv_bytes_per_token=max(int(bytes_per_token), 1),
        state_bytes_per_seq=int(state_bytes),
        prefill_tokens_per_s=KV_ALLOC_STEP_TOKENS / max(elapsed, 1e-6),
        logits_width=logits_width,
        kv_layers=layers,
        activation_bytes_per_token=-(-working // KV_ALLOC_STEP_TOKENS),
    )


def _warm_decode(loaded: LoadedModel, token: int) -> None:
    """Run a few batched decode steps so the first request does not pay for kernel setup."""
    generator = BatchGenerator(loaded.model, max_tokens=WARMUP_DECODE_TOKENS)
    try:
        generator.insert([[token] * WARMUP_PROMPT_TOKENS])
        for _ in range(WARMUP_DECODE_TOKENS + WARMUP_PROMPT_TOKENS):
            prompt_responses, generation_responses = generator.next()
            if not prompt_responses and not generation_responses:
                break
    finally:
        generator.close()


def build_guides(cfg: EngineConfig, loaded: LoadedModel, logits_width: int) -> GuideFactory | None:
    """Structured output needs llguidance and the model's tokenizer.json; without either the
    engine serves everything else and answers a constrained request with an error."""
    logger = log.get("app")
    try:
        from silica_engine.guided.factory import GuideFactory  # noqa: PLC0415 - optional
    except ImportError as exc:
        logger.warning("structured_output_unavailable", error=str(exc))
        return None
    started = time.perf_counter()
    guides = GuideFactory.create(cfg.model, loaded.tokenizer, logits_width)
    if guides is None:
        logger.warning("structured_output_unavailable", error="no usable tokenizer.json")
        return None
    logger.info(
        "structured_output",
        tool_calls=guides.supports_tool_calls,
        load_ms=round((time.perf_counter() - started) * 1000.0, 1),
    )
    return guides


def mlx_chat_capabilities(guides: Guides | None) -> dict[str, Any]:
    """What an MLX chat model announces in `ready.model.capabilities`."""
    capabilities: dict[str, Any] = {
        "operations": ["generate", "tokenize", "detokenize"],
        "backend": MLX,
        "device": GPU,
    }
    if guides is not None:
        capabilities["structured_output"] = guides.capabilities
    return capabilities


def build_cache(cfg: EngineConfig, plan: MemoryPlan) -> PrefixCache:
    disk_dir = None
    if cfg.disk_cache_enabled and cfg.cache_dir is not None:
        disk_dir = cfg.cache_dir / (model_fingerprint(cfg.model) + cache_variant(cfg))
    return PrefixCache(
        ram_cap_bytes=plan.cache_ram_bytes,
        min_tokens=cfg.cache_min_tokens,
        disk_min_saved_s=cfg.cache_disk_min_saved_s,
        disk_dir=disk_dir,
        disk_cap_bytes=cfg.cache_disk_bytes,
        spill_backlog_bytes=max(plan.cache_ram_bytes, DEFAULT_SPILL_BACKLOG_BYTES),
    )


def measured_probe(loaded: LoadedModel, warm: WarmCache) -> Probe:
    """The probe of this model: from the warm cache, or measured now (and cached). Nothing is
    warmed up after a cached one: a request compiles the kernels it needs, which costs it about
    0.1 s, whereas a warm-up in front of the first request cost 0.15 s (0.6B) to 0.7 s (8B)."""
    cached = warm.read_probe()
    if cached is not None:
        return cached
    probe = probe_model(loaded)
    warm.write_probe(probe)
    return probe


class Stages:
    """Wall time of each startup stage since the previous mark, logged with `ready`."""

    def __init__(self) -> None:
        self._last = time.perf_counter()
        self.ms: dict[str, float] = {}

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.ms[name] = round((now - self._last) * 1000.0, 1)
        self._last = now


def breakdown_total(breakdown: dict[str, float]) -> float:
    """Wall time of the load: the stages that ran one after another. The tokenizer is built in
    parallel with the weights, so only the time the engine waited for it counts."""
    return round(sum(ms for name, ms in breakdown.items() if name != "tokenizer"), 1)


def serve(
    cfg: EngineConfig,
    conn: socket.socket,
    loaded: LoadedModel,
    max_model_len: int,
    swap: jail.SwapGrowth,
    *,
    warm: WarmCache,
) -> int:
    logger = log.get("app")
    stages = Stages()
    device = DeviceMemory.detect()
    stages.mark("device")
    probe = measured_probe(loaded, warm)
    guides = (
        LazyGuides(lambda: build_guides(cfg, loaded, probe.logits_width))
        if guides_available(cfg.model)
        else None
    )
    stages.mark("probe")
    plan = plan_memory(
        device,
        model_bytes=loaded.model_bytes,
        requested_limit=cfg.memory_limit_bytes,
        default_fraction=DEFAULT_MEMORY_FRACTION,
        requested_kv_budget=cfg.kv_budget_bytes,
        requested_cache_ram=cfg.cache_ram_bytes,
        cache_ram_fraction=DEFAULT_CACHE_RAM_FRACTION,
        default_kv_shape=KvShape(
            kv_bytes_per_token=probe.kv_bytes_per_token,
            state_bytes_per_seq=probe.state_bytes_per_seq,
            max_num_seqs=cfg.max_num_seqs,
            max_model_len=max_model_len,
        ),
    )
    if plan.clamped:
        logger.warning(
            "memory_limit_clamped",
            limit=plan.memory_limit_bytes,
            reason="above the GPU working set macOS recommends",
        )
    apply_limits(plan, device)
    stages.mark("memory_plan")
    kernel_ceiling = jail.installed_limit_bytes()
    ceilings = Ceilings(
        hard_limit_bytes=jail.policed_limit_bytes(cfg.hard_limit_bytes),
        swap_limit_bytes=cfg.swap_limit_bytes,
    )
    process = jail.ProcessMemory()
    mx.clear_cache()
    baseline_bytes = process.footprint_bytes()
    governor = MemoryGovernor(
        plan,
        SystemPressure(),
        probe.kv_bytes_per_token,
        state_bytes_per_seq=probe.state_bytes_per_seq,
        costs=ProcessCosts(
            baseline_bytes=baseline_bytes,
            kv_layers=probe.kv_layers,
            activation_bytes_per_token=probe.activation_bytes_per_token,
        ),
        ceilings=ceilings,
        process=process,
        swap=swap,
    )
    cache = build_cache(cfg, plan)
    stages.mark("governor_cache")
    samplers = SamplerFactory(SamplingDefaults.from_model(cfg.model), len(loaded.tokenizer))
    stages.mark("samplers")
    outbox = Outbox(conn)
    scheduler = Scheduler(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        config=cfg,
        governor=governor,
        cache=cache,
        samplers=samplers,
        guides=guides,
        emit=outbox.send,
        prefill_tokens_per_s=probe.prefill_tokens_per_s,
    )
    stages.mark("scheduler")
    reader = RequestReader(
        conn=conn,
        outbox=outbox,
        scheduler=scheduler,
        prompts=PromptBuilder(loaded.reader_tokenizer, max_model_len, cfg.chat_template_kwargs),
        samplers=samplers,
        guides=guides,
        max_waiting=cfg.max_waiting,
        max_tokens_alone=governor.max_tokens_alone(),
    )
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: scheduler.stop())
    stages.mark("reader")

    breakdown = {**loaded.stages, **stages.ms}
    outbox.start()
    outbox.send(
        Ready(
            engine_version=__version__,
            mlx_version=importlib.metadata.version("mlx"),
            mlx_lm_version=importlib.metadata.version("mlx-lm"),
            model=ModelInfo(
                path=str(cfg.model),
                max_model_len=max_model_len,
                model_bytes=loaded.model_bytes,
                kv_bytes_per_token=probe.kv_bytes_per_token,
                state_bytes_per_seq=probe.state_bytes_per_seq,
                vocab_size=len(loaded.tokenizer),
                has_chat_template=bool(loaded.tokenizer.has_chat_template),
                has_thinking=bool(loaded.tokenizer.has_thinking),
                has_tool_calling=bool(loaded.tokenizer.has_tool_calling),
                capabilities=mlx_chat_capabilities(guides),
            ),
            limits=Limits(
                memory_limit_bytes=plan.memory_limit_bytes,
                kv_budget_bytes=governor.kv_budget_bytes,
                max_num_seqs=cfg.max_num_seqs,
                max_lanes=cfg.max_lanes,
                hard_limit_bytes=ceilings.hard_limit_bytes,
                swap_limit_bytes=ceilings.swap_limit_bytes,
                kernel_ceiling_bytes=kernel_ceiling,
            ),
            load_ms=breakdown_total(breakdown),
            load_breakdown_ms=breakdown,
        )
    )
    logger.info(
        "ready",
        model=str(cfg.model),
        model_bytes=loaded.model_bytes,
        memory_limit=plan.memory_limit_bytes,
        hard_limit=ceilings.hard_limit_bytes,
        kernel_ceiling=kernel_ceiling,
        swap_limit=ceilings.swap_limit_bytes,
        kv_budget=governor.kv_budget_bytes,
        kv_budget_planned=plan.kv_budget_bytes,
        footprint_baseline=baseline_bytes,
        kv_layers=probe.kv_layers,
        activation_bytes_per_token=probe.activation_bytes_per_token,
        kv_bytes_per_token=probe.kv_bytes_per_token,
        state_bytes_per_seq=probe.state_bytes_per_seq,
        prefill_tokens_per_s=round(probe.prefill_tokens_per_s),
        max_model_len=max_model_len,
        stages_ms=stages.ms,
    )
    reader.start()
    if cfg.parent_pid is not None:
        ParentWatch(cfg.parent_pid, scheduler).start()

    code = run_scheduler(scheduler, outbox, close_cache=lambda: cache.close(cfg.shutdown_persist_s))
    if code == EXIT_OK:
        outbox.send(Bye())
    outbox.close(OUTBOX_DRAIN_S)
    return code


def run_scheduler(scheduler: Scheduler, outbox: Outbox, *, close_cache: Callable[[], None]) -> int:
    """Run the engine loop; whatever ends it, the gateway gets a `fatal` frame, not a traceback."""
    logger = log.get("app")
    code = EXIT_OK
    try:
        scheduler.run()
    except FatalEngineError as exc:
        logger.error("fatal", error=str(exc))
        outbox.send(Fatal(message=str(exc)))
        code = EXIT_FATAL
    except Exception as exc:
        logger.exception("engine_failed")
        outbox.send(Fatal(message=f"engine failure: {type(exc).__name__}: {exc}"))
        code = EXIT_FATAL
    finally:
        close_cache()
    return code


def run(cfg: EngineConfig, endpoint: Endpoint | None = None) -> int:
    """Load the model and serve. The caller has already put the process under its ceiling;
    `endpoint` is the standby engine's connection to the gateway."""
    log.configure(cfg.log_level)
    logger = log.get("app")
    endpoint = endpoint or Endpoint(cfg.socket)
    kind = detect_kind(cfg.model, cfg.modality.kind)
    if kind is not Kind.CHAT:
        from silica_engine.modalities import entry  # noqa: PLC0415 - only non-chat kinds need it

        return entry.run(cfg, kind, endpoint)
    swap = jail.SwapGrowth()
    try:
        warm = WarmCache(cfg.cache_dir, cfg.model, variant=cache_variant(cfg))
        loaded = load_model(cfg, warm)
        max_model_len = resolve_max_model_len(
            loaded.config, getattr(loaded.tokenizer, "model_max_length", None), cfg.max_model_len
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logger.error(
            "model_load_failed", model=str(cfg.model), error=f"{type(exc).__name__}: {exc}"
        )
        endpoint.refuse(f"model load failed: {type(exc).__name__}: {exc}")
        return EXIT_FATAL

    logger.info(
        "model_loaded",
        load_strategy=loaded.load_strategy,
        load_ms=round(loaded.load_ms, 1),
        stages_ms=loaded.stages,
    )
    if loaded.fast_path is not None:
        logger.info("fast_path", **loaded.fast_path.fields())

    try:
        conn = endpoint.accept(cfg.parent_pid)
        if conn is None:
            logger.warning("parent_gone_before_connect")
            return EXIT_OK
        with conn:
            try:
                return serve(cfg, conn, loaded, max_model_len, swap, warm=warm)
            except MemoryConfigError as exc:
                logger.error("memory_plan_failed", error=str(exc))
                conn.sendall(encode_frame(Fatal(message=str(exc))))
                return EXIT_FATAL
    finally:
        endpoint.close()

"""Load the model of each kind into its handler. Optional libraries are imported here, lazily."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Final

import mlx.core as mx
from mlx.utils import tree_flatten

from silica_engine import compute_dtype, loader, log
from silica_engine.config import DRAFT_OFF, EngineConfig
from silica_engine.memory import (
    MIB,
    KvShape,
    derive_kv_budget,
    kv_layer_count,
    scratch_bytes,
)
from silica_engine.modalities import (
    head_prefill,
    mtp,
    mtp_head,
    ngram_host,
    ngram_table,
    qwen4_decode,
    qwen4_layout,
    resident_scales,
)
from silica_engine.modalities.asr import AsrBackend
from silica_engine.modalities.asr_families import AsrFamily, asr_family, whisper_cpp_weights
from silica_engine.modalities.base import Handler
from silica_engine.modalities.capabilities import (
    tokens_per_image,
    vision_batched,
    vision_concurrency,
)
from silica_engine.modalities.kinds import Kind, UnsupportedModel, readme_languages
from silica_engine.modalities.lm_pool import HALF_TWIN_MAX_BYTES
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import (
    DEFAULT_VISION_CHECKPOINT_TOKENS,
    DEFAULT_VISION_PREFILL_TOKENS,
)
from silica_engine.modalities.probe import kv_bytes_per_token, prefill_activation_bytes_per_token
from silica_engine.modalities.qwen4_prefill import PrefillSettings
from silica_engine.offload import setup as offload_setup
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.sizing import Sizing

FALLBACK_MAX_MODEL_LEN: Final = 32768
WEIGHT_SUFFIXES: Final = (".safetensors", ".gguf", ".bin")
MAX_CPU_THREADS: Final = 8


# Where the load went, in ms per stage (imports, weights, backend); one model per process, so
# one module-level record, cleared by build_handler and reported in `ready`.
LOAD_STAGES: dict[str, float] = {}


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        LOAD_STAGES[name] = round(
            LOAD_STAGES.get(name, 0.0) + (time.perf_counter() - started) * 1000.0, 1
        )


class MissingExtra(ImportError):
    """An optional dependency group is not installed."""


def _extra_hint(extra: str, exc: ImportError) -> MissingExtra:
    return MissingExtra(
        f"{exc}; this model kind needs the optional dependencies: "
        f"pip install 'silica-engine[{extra}]'"
    )


def parameter_bytes(model: Any) -> int:
    return int(
        sum(v.nbytes for _, v in tree_flatten(model.parameters()) if isinstance(v, mx.array))
    )


def _read_config(model_dir: Path) -> dict[str, Any]:
    raw = json.loads((model_dir / "config.json").read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{model_dir}/config.json is not a JSON object")
    return raw


def decide_offload(cfg: EngineConfig, runtime_bytes: int) -> offload_setup.Decision:
    """Whether a vision model keeps its routed experts on disk. What the n-gram table maps from
    its file and the head the engine leaves out are not part of the weights it holds."""
    config = _read_config(cfg.model)
    table = _ngram_table(cfg)
    model_type = str(config.get("model_type", ""))
    return offload_setup.decide(
        cfg,
        config,
        runtime_bytes=runtime_bytes,
        rows_wanted=vision_concurrency(cfg.modality, model_type),
        held_elsewhere_bytes=(table.mapped_nbytes if table is not None else 0)
        + mtp_head.unused_head_bytes(cfg.model, model_type),
    )


def build_handler(
    cfg: EngineConfig, kind: Kind, offload: offload_setup.Decision | None = None
) -> Handler:
    """Load the weights and wrap them. Runs under the engine's memory ceiling."""
    LOAD_STAGES.clear()
    table = _ngram_table(cfg) if kind is Kind.VISION else None
    paged = offload is not None and offload.enabled and offload.layout is not None
    with loader.loading(
        loader.resolve_strategy(cfg.load_strategy, cfg.model, cfg.memory_limit_bytes),
        ngram_table.is_table_tensor if table is not None else None,
        offload.layout.is_expert_tensor
        if paged and offload is not None and offload.layout is not None
        else None,
    ):
        match kind:
            case Kind.EMBEDDING:
                handler = _embedding(cfg)
            case Kind.RERANK:
                handler = _rerank(cfg)
            case Kind.VISION:
                handler = _vision(cfg, table, offload)
            case Kind.ASR:
                handler = _asr(cfg)
            case Kind.TTS:
                handler = _tts(cfg)
            case Kind.SEPARATION:
                handler = _separation(cfg)
            case Kind.IMAGE:
                handler = _image(cfg)
            case Kind.CHAT:
                raise ValueError("chat models are served by the scheduler, not a modality handler")
    return handler


def _lm(cfg: EngineConfig) -> tuple[Any, Any, dict[str, Any]]:
    with stage("imports"):
        import mlx_lm  # noqa: PLC0415 - heavy import, only when a model is loaded
    with stage("weights"):
        model, tokenizer, config = mlx_lm.load(str(cfg.model), return_config=True)
    return model, tokenizer, config


# What the engine keeps free beyond the weights and its working space, so that an extra copy of
# some weights cannot push the plan over its limit.
SPARE_MARGIN_BYTES: Final = 64 * MIB


def _spare_bytes(cfg: EngineConfig, model_bytes: int) -> int:
    """Memory an extra copy of the weights may take without eating the engine's working space."""
    limit = cfg.memory_limit_bytes
    if limit is None:
        return HALF_TWIN_MAX_BYTES
    room = limit - model_bytes - scratch_bytes(limit) - SPARE_MARGIN_BYTES
    return max(0, min(HALF_TWIN_MAX_BYTES, room))


def _omni_embedding(cfg: EngineConfig) -> Handler:
    from tokenizers import Tokenizer  # noqa: PLC0415 - heavy import, only when a model is loaded

    from silica_engine.modalities.omni.handler import OmniEmbeddingHandler  # noqa: PLC0415
    from silica_engine.modalities.omni.model import OmniModel  # noqa: PLC0415

    weights = weights_bytes(cfg.model)
    with stage("weights"):
        model = OmniModel(cfg.model, spare_bytes=_spare_bytes(cfg, weights))
    media_dir = cfg.modality.media_dir
    return OmniEmbeddingHandler(
        model=model,
        tokenizer=Tokenizer.from_file(str(cfg.model / "tokenizer.json")),
        media=MediaDir(media_dir) if media_dir is not None else None,
        options=cfg.modality,
        model_bytes=weights,
    )


def _embedding(cfg: EngineConfig) -> Handler:
    from silica_engine.modalities.embedding import EmbeddingHandler  # noqa: PLC0415
    from silica_engine.modalities.omni.config import is_omni_config  # noqa: PLC0415

    if is_omni_config(_read_config(cfg.model)):
        return _omni_embedding(cfg)
    model, tokenizer, config = _lm(cfg)
    handler = EmbeddingHandler(
        model=model,
        tokenizer=tokenizer,
        eos_id=_pooling_token(config, tokenizer),
        hidden_size=int(config["hidden_size"]),
        model_bytes=parameter_bytes(model),
        spare_bytes=_spare_bytes(cfg, parameter_bytes(model)),
        options=cfg.modality,
        vocab_size=len(tokenizer),
    )
    return handler


def _pooling_token(config: dict[str, Any], tokenizer: Any) -> int:
    """The token whose hidden state is the embedding.

    It is the end-of-text token the tokenizer appends, which the model config names as
    `eos_token_id`; the tokenizer's own `eos_token` can be a different one (<|im_end|>).
    """
    raw = config.get("eos_token_id", tokenizer.eos_token_id)
    token = raw[0] if isinstance(raw, list) and raw else raw
    if not isinstance(token, int):
        raise ValueError("the model config names no end-of-text token to pool on")
    return token


def _rerank(cfg: EngineConfig) -> Handler:
    from silica_engine.modalities.rerank import RerankHandler  # noqa: PLC0415

    model, tokenizer, _ = _lm(cfg)
    handler = RerankHandler(
        model=model,
        tokenizer=tokenizer,
        model_bytes=parameter_bytes(model),
        spare_bytes=_spare_bytes(cfg, parameter_bytes(model)),
        options=cfg.modality,
        vocab_size=len(tokenizer),
    )
    return handler


def _ngram_table(cfg: EngineConfig) -> ngram_table.TableInfo | None:
    try:
        return ngram_table.find(cfg.model, _read_config(cfg.model))
    except ngram_table.NgramTableError as exc:
        raise UnsupportedModel(f"{cfg.model.name}: {exc}", Kind.VISION) from exc


def _verify_heads(cfg: EngineConfig, table: ngram_table.MappedTable, model: Any) -> None:
    try:
        ngram_table.verify_heads(table, model.language_model)
    except ngram_table.NgramTableError as exc:
        table.close()
        raise UnsupportedModel(f"{cfg.model.name}: {exc}", Kind.VISION) from exc


def _mtp_head(cfg: EngineConfig, model: Any, model_type: str) -> Any:
    """The model's MTP head in the model's dtype, or None: the model works without it."""
    source = mtp_head.find_head(cfg.model, model_type) if cfg.draft != DRAFT_OFF else None
    if source is None:
        return None
    try:
        with stage("mtp_head"):
            head = mtp.load_head(source, model)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        log.get("vision").warning(
            "mtp_head_skipped",
            folder=str(source.path),
            layout="embedded" if source.embedded else "split",
            reason=str(exc),
        )
        return None
    dtype = compute_dtype.native_dtype(model)
    if dtype is not None:
        head.set_dtype(dtype)
    return head


def _prefill_activation(text_config: dict[str, Any]) -> int:
    """Working memory per prompt token, or 0 when the configuration does not say."""
    try:
        return prefill_activation_bytes_per_token(text_config)
    except (KeyError, TypeError, ValueError):
        return 0


def _prefill_settings(cfg: EngineConfig) -> PrefillSettings:
    options = cfg.modality
    return PrefillSettings(
        plain=options.vision_prefill_plain,
        readahead=options.ngram_readahead,
        step_tokens=(
            DEFAULT_VISION_PREFILL_TOKENS
            if options.vision_prefill_tokens is None
            else options.vision_prefill_tokens
        ),
        step_explicit=options.vision_prefill_tokens is not None,
        checkpoint_tokens=(
            DEFAULT_VISION_CHECKPOINT_TOKENS
            if options.vision_checkpoint_tokens is None
            else options.vision_checkpoint_tokens
        ),
    )


def _accelerate_vision(model: Any) -> None:
    """Rewrite the modules of a model the fast path knows (Qwen4 of mlx-vlm), self-checked."""
    from silica_engine import fastpath  # noqa: PLC0415

    with stage("fastpath"):
        report = fastpath.accelerate(model)
    if report.accelerator is not None:
        log.get("vision").info("fast_path", **report.fields())


def _stop_tokens(tokenizer: Any) -> list[int]:
    """The token ids that end an answer, as the tokenizer's stopping criteria know them."""
    criteria = getattr(tokenizer, "stopping_criteria", None)
    found = getattr(criteria, "eos_token_ids", None) or ()
    return [int(token) for token in found]


def _decode_patches(cfg: EngineConfig, model: Any, *, guessing: bool) -> int | None:
    """Apply the decode options to the loaded model; the context length where its attention
    starts to select blocks (None: it never does). Only a model with a head checks guesses."""
    start = qwen4_decode.sparse_start_tokens(model)
    if start is None:
        return None
    qwen4_decode.enable_index_buffer(cfg.modality.qsa_prealloc_index)
    qwen4_decode.enable_wide_verify(model, guessing and cfg.modality.mtp_wide_verify)
    head_prefill.set_tail_capture(guessing and cfg.modality.mtp_head_prefill)
    return start


def _decode_forward(cfg: EngineConfig, model: Any, tokenizer: Any) -> None:
    """Apply the options of the decode forward pass (merged weights, eval stride) to a Qwen4
    model; the merged weights are the prompt fast path's, so they need it."""
    from silica_engine.fastpath.qwen4 import decode as qwen4_forward  # noqa: PLC0415

    qwen4_forward.configure(
        model,
        fused=cfg.fast_path and cfg.modality.fast_path_decode,
        hyper=cfg.fast_path and cfg.modality.fast_path_hyper,
        eval_stride=cfg.modality.decode_eval_stride,
        check_prompts=qwen4_forward.check_prompts(tokenizer),
    )


def held_model_bytes(model: Any, head: Any, mapped: ngram_table.MappedTable | None) -> int:
    """What the loaded model holds: its arrays, the head's, and the n-gram table's resident
    scales (numpy arrays, so `parameter_bytes` does not see them) that the plan must count."""
    return (
        parameter_bytes(model)
        + (parameter_bytes(head) if head is not None else 0)
        + (mapped.resident_bytes if mapped is not None else 0)
    )


def _resident_scales(
    cfg: EngineConfig,
    config: dict[str, Any],
    table: ngram_table.TableInfo | None,
    kv_bytes: int,
    max_model_len: int,
    *,
    on_disk_bytes: int = 0,
) -> bool:
    """Resolve `ngram_resident_scales` against the memory limit and the KV budget the plan
    will pick, and log the outcome. `on_disk_bytes` is what an expert store leaves in the
    weight files beyond its cache."""
    setting = cfg.modality.ngram_resident_scales
    if table is None:
        return setting != resident_scales.FALSE
    limit = cfg.memory_limit_bytes
    mode = Sizing(cfg.sizing)
    kv_budget = 0
    scratch = 0
    if limit is not None:
        kv_budget = (
            cfg.kv_budget_bytes
            if cfg.kv_budget_bytes is not None
            else derive_kv_budget(
                # The recurrent state per sequence is measured by the probe after the load; the
                # working space below covers it.
                KvShape(kv_bytes, 0, cfg.max_num_seqs, max_model_len),
                limit,
                mode,
            )
        )
        scratch = scratch_bytes(limit, mode)
    held = (
        weights_bytes(cfg.model)
        - table.mapped_nbytes
        - mtp_head.unused_head_bytes(cfg.model, str(config.get("model_type", "")))
        - on_disk_bytes
    )
    decision = resident_scales.resolve_resident_scales(
        setting,
        scales_bytes=table.resident_nbytes,
        weights_bytes=held,
        kv_budget_bytes=kv_budget,
        scratch_bytes=scratch,
        limit_bytes=limit,
    )
    resident_scales.log_decision(decision, setting)
    return decision.resident


def _experts_on_disk(offload: offload_setup.Decision) -> int:
    """Expert bytes a paged model does not hold: all of them but the cache."""
    if offload.layout is None:
        return 0
    return max(offload.layout.experts_bytes - offload.plan.cache_bytes, 0)


def _kv_layers(model: Any) -> int:
    """Layers of the language model's prompt cache that hold keys and values, counted on the
    empty cache mlx-vlm builds for it; 0 for a model it can build none for."""
    from mlx_vlm.models.cache import make_prompt_cache  # noqa: PLC0415

    language_model = getattr(model, "language_model", model)
    if not hasattr(language_model, "make_cache") and not hasattr(language_model, "layers"):
        return 0
    return kv_layer_count(make_prompt_cache(language_model))


def _vision(
    cfg: EngineConfig,
    table: ngram_table.TableInfo | None,
    offload: offload_setup.Decision | None = None,
) -> Handler:
    from silica_engine.modalities.vision import VisionHandler, build_text_side  # noqa: PLC0415
    from silica_engine.modalities.vision_backend import MlxVlmBackend  # noqa: PLC0415

    try:
        with stage("imports"):
            from mlx_vlm import load as load_vlm  # noqa: PLC0415
            from mlx_vlm import stream_generate  # noqa: PLC0415
    except ImportError as exc:
        raise _extra_hint("vision", exc) from exc
    config = _read_config(cfg.model)
    text_config = config.get("text_config", config)
    try:
        kv_bytes = kv_bytes_per_token(text_config)
    except (KeyError, ValueError):
        kv_bytes = 0
    max_model_len = cfg.max_model_len or int(
        text_config.get("max_position_embeddings", FALLBACK_MAX_MODEL_LEN)
    )
    paged = offload is not None and offload.enabled
    resident_scales = _resident_scales(
        cfg,
        config,
        table,
        kv_bytes,
        max_model_len,
        on_disk_bytes=_experts_on_disk(offload) if paged and offload is not None else 0,
    )
    with (
        stage("weights"),
        ngram_table.mapped_loading(table, resident_scales=resident_scales) as mapped,
        qwen4_layout.loading(qwen4_layout.detect_checkpoint(cfg.model, config)),
    ):
        model, processor = load_vlm(str(cfg.model), lazy=paged)
    installed = None
    offload_report = offload.report() if offload is not None else None
    if paged and offload is not None:
        with stage("offload"):
            installed = offload_setup.install(
                model, offload, vision=True, usage=offload_setup.usage_path(cfg)
            )
            mx.eval(model.parameters())
    if mapped is not None and table is not None and table.per_head:
        _verify_heads(cfg, mapped, model)
    compute_dtype.apply(model, cfg.modality.vision_dtype, "vision")
    if mapped is not None:
        mapped.dtype = compute_dtype.native_dtype(model) or mapped.dtype
    tokenizer: Any = getattr(processor, "tokenizer", processor)
    model_type = str(config.get("model_type", ""))
    batched = vision_batched(cfg.modality, model_type)
    if batched and cfg.fast_path:
        _accelerate_vision(model)
    head = _mtp_head(cfg, model, model_type) if batched else None
    long_context = _decode_patches(cfg, model, guessing=head is not None) if batched else None
    if long_context is not None:
        _decode_forward(cfg, model, tokenizer)
    held = held_model_bytes(model, head, mapped)
    concurrency = vision_concurrency(cfg.modality, model_type)
    if installed is not None and offload is not None:
        # The tables of the expert store are not parameters; the plan must count them. No more
        # rows run at once than the cache was sized for.
        offload_report = installed.store.report(held)
        held += installed.store.nbytes
        concurrency = min(concurrency, offload.rows_per_step)
    decoder = (
        _mtp_decoder(cfg, model, head, long_context, _stop_tokens(tokenizer))
        if batched and head is not None
        else None
    )
    return VisionHandler(
        model=model,
        processor=processor,
        text=build_text_side(
            cfg.model, processor, int(text_config.get("vocab_size", len(tokenizer)))
        ),
        stream_generate=stream_generate,
        batch=MlxVlmBackend(
            model,
            processor,
            image_cache_bytes=cfg.modality.vision_image_cache_bytes,
            prefill_rows=cfg.modality.vision_prefill_rows,
            prefill=_prefill_settings(cfg),
            sizing=Sizing(cfg.sizing),
            activation_bytes_per_token=_prefill_activation(text_config),
            calibrated_activation_bytes_per_token=cfg.activation_bytes_per_token or 0,
            mtp=decoder,
        )
        if batched
        else None,
        warm_up=decoder.warm_up if decoder is not None and cfg.modality.mtp_warmup else None,
        concurrency=concurrency,
        kv_bytes_per_token=kv_bytes,
        kv_layers=_kv_layers(model),
        samplers=SamplerFactory(SamplingDefaults.from_model(cfg.model), len(tokenizer)),
        media=MediaDir(_media_dir(cfg)),
        options=cfg.modality,
        model_bytes=held,
        max_model_len=max_model_len,
        offload=installed,
        offload_report=offload_report,
        tokens_per_image=tokens_per_image(config.get("vision_config", {}), cfg.modality),
        default_template_kwargs=cfg.chat_template_kwargs,
        thinking_budget=cfg.thinking_budget,
    )


def _mtp_decoder(
    cfg: EngineConfig,
    model: Any,
    head: Any,
    long_context: int | None,
    stop_tokens: Iterable[int],
) -> mtp.MtpDecoder:
    """The decoder that guesses with `head`, with the speed options of the engine's settings."""
    options = cfg.modality
    if options.ngram_host_ids:
        host_ids = ngram_host.install(model.language_model)
    else:
        ngram_host.remove(model.language_model)
        host_ids = None
    return mtp.MtpDecoder(
        model,
        head,
        sampling=options.mtp_sampling,
        long_context_tokens=long_context,
        prefill_head=options.mtp_head_prefill,
        cost_recovery=options.mtp_cost_recovery,
        depth_cost=options.mtp_depth_cost,
        draft_vocab=options.mtp_draft_vocab,
        stop_tokens=stop_tokens,
        host_ids=host_ids,
    )


def _asr(cfg: EngineConfig) -> Handler:
    from silica_engine.modalities.asr import AsrHandler  # noqa: PLC0415
    from silica_engine.modalities.live_backends import live_backend_for  # noqa: PLC0415
    from silica_engine.modalities.live_features import live_info  # noqa: PLC0415

    config = _read_config(cfg.model) if (cfg.model / "config.json").is_file() else {}
    family = asr_family(cfg.model, config)
    if family is None:
        raise UnsupportedModel(
            f"{cfg.model} is not a speech model the engine can run (Parakeet, Nemotron, "
            "Whisper in MLX, ggml or CTranslate2 format)"
        )
    backend = _asr_backend(cfg, family, config)
    handler = AsrHandler(
        backend=backend,
        media=MediaDir(_media_dir(cfg)),
        options=cfg.modality,
        model_bytes=weights_bytes(cfg.model),
        live=live_backend_for(backend, live_info(family, config)),
    )
    return handler


def weights_bytes(model_dir: Path) -> int:
    return sum(
        p.stat().st_size
        for p in model_dir.rglob("*")
        if p.suffix in WEIGHT_SUFFIXES and p.is_file()
    )


def _asr_backend(cfg: EngineConfig, family: AsrFamily, config: dict[str, Any]) -> AsrBackend:
    from silica_engine.modalities import asr_backends  # noqa: PLC0415

    match family:
        case AsrFamily.PARAKEET:
            model = _load_stt(cfg)
            return asr_backends.ParakeetBackend(model, readme_languages(cfg.model))
        case AsrFamily.NEMOTRON:
            model = _load_stt(cfg)
            keys = asr_backends.nemotron_prompt_keys(config)
            return asr_backends.NemotronBackend(
                model, keys, str(config.get("default_language", "auto"))
            )
        case AsrFamily.WHISPER_MLX:
            return asr_backends.MlxWhisperBackend(_load_stt(cfg))
        case AsrFamily.WHISPER_CPP:
            return _whisper_cpp(cfg)
        case AsrFamily.CTRANSLATE2:
            return _faster_whisper(cfg)


def _load_stt(cfg: EngineConfig) -> Any:
    try:
        with stage("imports"):
            from mlx_audio.stt.utils import load as load_stt  # noqa: PLC0415
    except ImportError as exc:
        raise _extra_hint("audio", exc) from exc
    with stage("weights"):
        return load_stt(str(cfg.model))


def _threads() -> int:
    return max(1, min(MAX_CPU_THREADS, os.cpu_count() or 1))


def _whisper_cpp(cfg: EngineConfig) -> AsrBackend:
    from silica_engine.modalities import asr_backends  # noqa: PLC0415

    try:
        with stage("imports"):
            import _pywhispercpp as native  # noqa: PLC0415
            from pywhispercpp.model import Model  # noqa: PLC0415
    except ImportError as exc:
        raise _extra_hint("whispercpp", exc) from exc
    weights = whisper_cpp_weights(cfg.model)
    if weights is None:
        raise UnsupportedModel(f"{cfg.model} holds no ggml-*.bin model file")
    with stage("weights"):
        model = Model(
            str(weights),
            n_threads=_threads(),
            redirect_whispercpp_logs_to=None,
            context_params={"use_gpu": True},
            print_progress=False,
            print_realtime=False,
            print_timestamps=False,
            no_context=True,
        )

    def language_of(handle: Any) -> str:
        return str(native.whisper_lang_str(native.whisper_full_lang_id(handle._ctx)))

    return asr_backends.WhisperCppBackend(model, language_of)


def _faster_whisper(cfg: EngineConfig) -> AsrBackend:
    from silica_engine.modalities import asr_backends  # noqa: PLC0415

    try:
        with stage("imports"):
            from faster_whisper import WhisperModel  # noqa: PLC0415
    except ImportError as exc:
        raise _extra_hint("ctranslate2", exc) from exc
    with stage("weights"):
        model = WhisperModel(
            str(cfg.model),
            device="cpu",
            compute_type=asr_backends.CT2_COMPUTE_TYPE,
            cpu_threads=_threads(),
        )
    return asr_backends.FasterWhisperBackend(model)


def _prebuild_kokoro_g2p() -> None:
    from silica_engine.modalities.tts_backends import prebuild_g2p  # noqa: PLC0415

    with stage("g2p_background"):
        try:
            prebuild_g2p("a")
        except ImportError:
            return


def _tts(cfg: EngineConfig) -> Handler:
    from silica_engine.modalities.tts import TtsBackend, TtsHandler  # noqa: PLC0415
    from silica_engine.modalities.tts_backends import (  # noqa: PLC0415
        ChatterboxBackend,
        KokoroBackend,
        KugelAudioBackend,
        Qwen3TtsBackend,
    )

    try:
        with stage("imports"):
            from mlx_audio.tts.utils import load_model as load_tts  # noqa: PLC0415
    except ImportError as exc:
        raise _extra_hint("audio", exc) from exc
    config = _read_config(cfg.model)
    if {"istftnet", "plbert"} <= config.keys():
        # Kokoro's text front end does not need the weights: build it while they are read.
        threading.Thread(target=_prebuild_kokoro_g2p, name="kokoro-g2p", daemon=True).start()
    try:
        with stage("weights"):
            model = load_tts(cfg.model)
    except ImportError as exc:
        raise _extra_hint("audio", exc) from exc
    backend: TtsBackend
    model_type = config.get("model_type")
    if {"istftnet", "plbert"} <= config.keys():
        backend = KokoroBackend(model, cfg.model / "voices")
    elif model_type == "qwen3_tts":
        backend = Qwen3TtsBackend(model, str(config.get("tts_model_type", "")))
    elif model_type == "chatterbox":
        backend = ChatterboxBackend(model)
    elif model_type == "kugelaudio":
        backend = KugelAudioBackend(model)
    else:
        raise UnsupportedModel(
            f"{cfg.model} is not a Kokoro, Qwen3-TTS, Chatterbox or KugelAudio model; no other "
            "text-to-speech model has been validated"
        )
    handler = TtsHandler(
        backend=backend,
        media=MediaDir(_media_dir(cfg)),
        options=cfg.modality,
        model_bytes=parameter_bytes(model),
    )
    return handler


def _separation(cfg: EngineConfig) -> Handler:
    from silica_engine.modalities.separation import SeparationHandler  # noqa: PLC0415
    from silica_engine.modalities.sepformer_backend import SepformerBackend  # noqa: PLC0415

    with stage("weights"):
        backend = SepformerBackend.load(cfg.model, cfg.modality.separation_window_bytes)
    return SeparationHandler(
        backend=backend,
        media=MediaDir(_media_dir(cfg)),
        options=cfg.modality,
        model_bytes=weights_bytes(cfg.model),
    )


def _image(cfg: EngineConfig) -> Handler:
    from silica_engine.modalities.image import ImageHandler  # noqa: PLC0415
    from silica_engine.modalities.image_backends import (  # noqa: PLC0415
        MfluxBackend,
        flux_variant,
        is_flux_folder,
    )

    if not is_flux_folder(cfg.model):
        raise UnsupportedModel(
            f"{cfg.model} is not a FLUX folder in the mflux layout (transformer, text_encoder, "
            "text_encoder_2, vae, tokenizer, tokenizer_2); no other image model is wired in"
        )
    os.environ.setdefault("TQDM_DISABLE", "1")
    try:
        with stage("imports"):
            from mflux.models.common.config.model_config import ModelConfig  # noqa: PLC0415
            from mflux.models.flux.variants.txt2img.flux import Flux1  # noqa: PLC0415
    except ImportError as exc:
        raise _extra_hint("image", exc) from exc
    variant = flux_variant(cfg.model)
    config = ModelConfig.schnell() if variant == "schnell" else ModelConfig.dev()
    with stage("weights"):
        model = Flux1(model_path=str(cfg.model), model_config=config)
    handler = ImageHandler(
        backend=MfluxBackend(model, variant),
        media=MediaDir(_media_dir(cfg)),
        options=cfg.modality,
        model_bytes=weights_bytes(cfg.model),
    )
    return handler


def _media_dir(cfg: EngineConfig) -> Path:
    if cfg.modality.media_dir is None:
        raise ValueError(f"--media-dir is required for kind {cfg.modality.kind}")
    return cfg.modality.media_dir

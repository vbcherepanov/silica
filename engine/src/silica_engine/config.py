"""Engine configuration: command line -> validated, immutable settings."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from silica_engine import compute_dtype as dtypes
from silica_engine import moe_routing
from silica_engine.modalities import options as modality_options
from silica_engine.modalities.kinds import MEDIA_KINDS, Kind, UnsupportedModel, detect_kind

DEFAULT_MAX_NUM_SEQS = 32
DEFAULT_MAX_LANES = 2
DEFAULT_PREFILL_BATCH_SIZE = 16
DEFAULT_MAX_DECODE_STALL_MS = 200.0
DEFAULT_MAX_PREFILL_CHUNK_MS = 1000.0
DEFAULT_DECODE_RESERVE_TOKENS = 256
DEFAULT_LANE_WASTE_FRACTION = 0.25
DEFAULT_PREFILL_SHARE = 0.5
DEFAULT_ADMISSION_GATHER_MS = 3.0
DEFAULT_CACHE_RAM_FRACTION = 0.30
DEFAULT_CACHE_DISK_BYTES = 48 * 1024**3
DEFAULT_CACHE_MIN_TOKENS = 64
# Least time one reuse of a disk entry must save, reading it back included (seconds).
DEFAULT_CACHE_DISK_MIN_SAVED_S = 1.0
DEFAULT_MAX_WAITING = 1024
# A waiting request moves up one priority level per this many seconds (no starvation).
DEFAULT_PRIORITY_AGING_S = 30.0
DEFAULT_MEMORY_FRACTION = 0.50
DEFAULT_SWAP_LIMIT_BYTES = 1024**3
# Off by default: the copy is model-sized (24 GB for the 35B) and saves under a second of a start.
DEFAULT_FUSED_CACHE_BYTES = 0
PROCESS_OVERHEAD_BYTES = 1024**3
DEFAULT_STATS_INTERVAL_S = 1.0
DEFAULT_SHUTDOWN_PERSIST_S = 15.0
LOAD_STRATEGY_AUTO = "auto"
LOAD_STRATEGIES = (LOAD_STRATEGY_AUTO, "evict", "nocache", "stock")
DEFAULT_LOAD_STRATEGY = LOAD_STRATEGY_AUTO
DRAFT_OFF = "off"
DRAFT_LOOKUP = "lookup"
DRAFT_MODES = (DRAFT_OFF, DRAFT_LOOKUP)
DEFAULT_DRAFT = DRAFT_LOOKUP
# Kinds a folder of GGUF weights can serve, through a llama-server child.
LLAMA_CPP_KINDS = ("chat", "embedding")


_STANDBY_OWNED = frozenset({"socket", "parent_pid", "log_level", "standby", "op"})


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class EngineConfig:
    model: Path
    socket: Path
    parent_pid: int | None = None
    memory_limit_bytes: int | None = None
    hard_limit_bytes: int | None = None
    swap_limit_bytes: int = DEFAULT_SWAP_LIMIT_BYTES
    kv_budget_bytes: int | None = None
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS
    max_model_len: int | None = None
    max_lanes: int = DEFAULT_MAX_LANES
    prefill_batch_size: int = DEFAULT_PREFILL_BATCH_SIZE
    max_decode_stall_ms: float = DEFAULT_MAX_DECODE_STALL_MS
    max_prefill_chunk_ms: float = DEFAULT_MAX_PREFILL_CHUNK_MS
    decode_reserve_tokens: int = DEFAULT_DECODE_RESERVE_TOKENS
    lane_waste_fraction: float = DEFAULT_LANE_WASTE_FRACTION
    prefill_share: float = DEFAULT_PREFILL_SHARE
    admission_gather_ms: float = DEFAULT_ADMISSION_GATHER_MS
    cache_dir: Path | None = None
    cache_disk_bytes: int = DEFAULT_CACHE_DISK_BYTES
    fused_cache_bytes: int = DEFAULT_FUSED_CACHE_BYTES
    cache_ram_bytes: int | None = None
    cache_min_tokens: int = DEFAULT_CACHE_MIN_TOKENS
    cache_disk_min_saved_s: float = DEFAULT_CACHE_DISK_MIN_SAVED_S
    max_waiting: int = DEFAULT_MAX_WAITING
    priority_aging_s: float = DEFAULT_PRIORITY_AGING_S
    stats_interval_s: float = DEFAULT_STATS_INTERVAL_S
    shutdown_persist_s: float = DEFAULT_SHUTDOWN_PERSIST_S
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    compute_dtype: str = dtypes.AUTO
    moe_active_experts: int | None = None
    moe_rescale: str = moe_routing.RESCALE_NONE
    fast_path: bool = True
    fast_path_generic: bool = False
    fast_path_fused_moe: bool = False
    load_strategy: str = DEFAULT_LOAD_STRATEGY
    draft: str = DEFAULT_DRAFT
    draft_seeded: bool = False
    log_level: str = "info"
    modality: modality_options.ModalityOptions = field(
        default_factory=modality_options.ModalityOptions
    )

    def __post_init__(self) -> None:
        positive = {
            "max_num_seqs": self.max_num_seqs,
            "max_lanes": self.max_lanes,
            "prefill_batch_size": self.prefill_batch_size,
            "max_decode_stall_ms": self.max_decode_stall_ms,
            "max_prefill_chunk_ms": self.max_prefill_chunk_ms,
            "decode_reserve_tokens": self.decode_reserve_tokens,
            "cache_min_tokens": self.cache_min_tokens,
            "max_waiting": self.max_waiting,
            "stats_interval_s": self.stats_interval_s,
            "priority_aging_s": self.priority_aging_s,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ConfigError(f"{name} must be > 0, got {value}")
        optional_positive = {
            "memory_limit_bytes": self.memory_limit_bytes,
            "hard_limit_bytes": self.hard_limit_bytes,
            "kv_budget_bytes": self.kv_budget_bytes,
            "max_model_len": self.max_model_len,
            "cache_ram_bytes": self.cache_ram_bytes,
        }
        for name, optional in optional_positive.items():
            if optional is not None and optional <= 0:
                raise ConfigError(f"{name} must be > 0, got {optional}")
        if not 0.0 <= self.lane_waste_fraction <= 1.0:
            raise ConfigError("lane_waste_fraction must be within [0, 1]")
        if not 0 < self.prefill_share <= 1:
            raise ConfigError("prefill_share must be within (0, 1]")
        non_negative = {
            "cache_disk_bytes": self.cache_disk_bytes,
            "fused_cache_bytes": self.fused_cache_bytes,
            "swap_limit_bytes": self.swap_limit_bytes,
            "admission_gather_ms": self.admission_gather_ms,
        }
        for name, amount in non_negative.items():
            if amount < 0:
                raise ConfigError(f"{name} must be >= 0")
        self._check_choices()
        if (
            self.hard_limit_bytes is not None
            and self.memory_limit_bytes is not None
            and self.hard_limit_bytes < self.memory_limit_bytes
        ):
            raise ConfigError("hard_limit_bytes must not be below memory_limit_bytes")
        if not self.model.is_dir():
            raise ConfigError(f"model directory not found: {self.model}")
        # whisper.cpp (ggml) and GGUF speech folders carry their metadata inside the weights file.
        if (
            self.modality.kind != "asr"
            and not (self.model / "config.json").is_file()
            and not any(self.model.glob("*.gguf"))
        ):
            raise ConfigError(f"{self.model} has no config.json")
        self._check_moe()

    def _check_moe(self) -> None:
        if self.modality.kind not in {"chat", "auto"}:
            if self.moe_active_experts is not None or self.moe_rescale != moe_routing.RESCALE_NONE:
                raise ConfigError("moe_active_experts and moe_rescale apply to chat models only")
            return
        try:
            moe_routing.validate(self.model, self.moe_active_experts, self.moe_rescale)
        except moe_routing.MoeRoutingError as exc:
            raise ConfigError(str(exc)) from exc

    def _check_choices(self) -> None:
        choices = {
            "draft": (self.draft, DRAFT_MODES),
            "compute_dtype": (self.compute_dtype, dtypes.MODES),
            "moe_rescale": (self.moe_rescale, moe_routing.RESCALE_MODES),
        }
        for name, (value, allowed) in choices.items():
            if value not in allowed:
                raise ConfigError(f"{name} must be one of {allowed}, got {value!r}")

    @property
    def runs_on_llama_cpp(self) -> bool:
        """GGUF chat and embedding folders (no config.json) are served by a llama-server child."""
        return self.modality.kind in LLAMA_CPP_KINDS and not (self.model / "config.json").is_file()

    @property
    def disk_cache_enabled(self) -> bool:
        return self.cache_dir is not None and self.cache_disk_bytes > 0

    def with_memory_ceilings(self, physical_bytes: int) -> EngineConfig:
        """Fill in whichever of the two memory limits was not given.

        The MLX limit covers weights, KV and scratch; the hard limit covers the whole process,
        which also holds the interpreter and the tokenizers. With neither given the engine
        takes a fixed share of physical memory instead of whatever happens to be free.
        """
        memory = self.memory_limit_bytes
        hard = self.hard_limit_bytes
        if memory is None and hard is not None:
            memory = hard - PROCESS_OVERHEAD_BYTES
            if memory <= 0:
                raise ConfigError(
                    f"hard_limit_bytes must be above {PROCESS_OVERHEAD_BYTES} "
                    "(what the process needs besides the model)"
                )
        if memory is None:
            memory = int(physical_bytes * DEFAULT_MEMORY_FRACTION)
        if hard is None:
            hard = memory + PROCESS_OVERHEAD_BYTES
        return dataclasses.replace(self, memory_limit_bytes=memory, hard_limit_bytes=hard)


class _RaisingParser(argparse.ArgumentParser):
    """A parser for frames, not for a terminal: a bad option is an error, never an exit."""

    def error(self, message: str) -> NoReturn:
        raise ConfigError(message)


def build_parser(
    parser_class: type[argparse.ArgumentParser] = argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    parser = parser_class(
        prog="silica_engine", description="Silica inference engine: one model, one socket."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--memory-limit-bytes", type=int)
    parser.add_argument("--hard-limit-bytes", type=int)
    parser.add_argument("--swap-limit-bytes", type=int, default=DEFAULT_SWAP_LIMIT_BYTES)
    parser.add_argument("--kv-budget-bytes", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-lanes", type=int, default=DEFAULT_MAX_LANES)
    parser.add_argument("--prefill-batch-size", type=int, default=DEFAULT_PREFILL_BATCH_SIZE)
    parser.add_argument("--max-decode-stall-ms", type=float, default=DEFAULT_MAX_DECODE_STALL_MS)
    parser.add_argument("--max-prefill-chunk-ms", type=float, default=DEFAULT_MAX_PREFILL_CHUNK_MS)
    parser.add_argument("--decode-reserve-tokens", type=int, default=DEFAULT_DECODE_RESERVE_TOKENS)
    parser.add_argument("--lane-waste-fraction", type=float, default=DEFAULT_LANE_WASTE_FRACTION)
    parser.add_argument("--prefill-share", type=float, default=DEFAULT_PREFILL_SHARE)
    parser.add_argument(
        "--admission-gather-ms",
        type=float,
        default=DEFAULT_ADMISSION_GATHER_MS,
        help="an idle engine waits this long for more requests before it starts the first "
        "prompt, so a burst is prefilled as one batch; 0 starts at once",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--cache-disk-bytes", type=int, default=DEFAULT_CACHE_DISK_BYTES)
    parser.add_argument(
        "--fused-cache-bytes",
        type=int,
        default=DEFAULT_FUSED_CACHE_BYTES,
        help="disk budget for the rewritten weights of fast-path models kept under --cache-dir, "
        "so a restart reads them instead of rewriting the checkpoint's (0 disables)",
    )
    parser.add_argument("--cache-ram-bytes", type=int)
    parser.add_argument("--cache-min-tokens", type=int, default=DEFAULT_CACHE_MIN_TOKENS)
    parser.add_argument(
        "--cache-disk-min-saved-s", type=float, default=DEFAULT_CACHE_DISK_MIN_SAVED_S
    )
    parser.add_argument("--max-waiting", type=int, default=DEFAULT_MAX_WAITING)
    parser.add_argument("--priority-aging-s", type=float, default=DEFAULT_PRIORITY_AGING_S)
    parser.add_argument("--chat-template-kwargs", type=str, default="{}")
    parser.add_argument(
        "--compute-dtype",
        choices=dtypes.MODES,
        default=dtypes.AUTO,
        help="dtype of the activations: auto measures a matmul of each at load and picks float16 "
        "where it wins (about a quarter faster prefill on chips without native bfloat16: M1, M2); "
        "native keeps the checkpoint's (bfloat16 mostly); float16 forces half precision",
    )
    parser.add_argument(
        "--moe-active-experts",
        type=int,
        help="experimental, mixture-of-experts models only: experts each token is routed to "
        "(default: the number the model was trained with)",
    )
    parser.add_argument(
        "--moe-rescale",
        choices=moe_routing.RESCALE_MODES,
        default=moe_routing.RESCALE_NONE,
        help="experimental: token-alpha rescales the renormalised weights of the active experts "
        "by the probability mass of the chosen experts over that of the trained top-k "
        "(needs the fast path)",
    )
    parser.add_argument("--fast-path", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fast-path-generic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--fast-path-fused-moe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fused expert kernels for few-token steps; within 2% of the stock matmuls",
    )
    parser.add_argument("--load-strategy", choices=LOAD_STRATEGIES, default=DEFAULT_LOAD_STRATEGY)
    parser.add_argument(
        "--draft",
        choices=DRAFT_MODES,
        default=DEFAULT_DRAFT,
        help="draft-and-verify decoding of a lone sequence (default: lookup; off turns it off). "
        "Numerically equivalent to plain "
        "decoding: token-identical in float32, not guaranteed token-identical in bf16",
    )
    parser.add_argument(
        "--draft-seeded",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="also draft requests with a seed and temperature above 0 (their stream then "
        "differs from the same seed without drafts)",
    )
    parser.add_argument(
        "--log-level", choices=["debug", "info", "warning", "error"], default="info"
    )
    modality_options.add_arguments(parser)
    return parser


def parse_args(argv: list[str] | None = None) -> EngineConfig:
    return _config_from(build_parser().parse_args(argv))


def config_from_load(
    values: Mapping[str, Any], *, socket: Path, parent_pid: int | None, log_level: str
) -> EngineConfig:
    """The settings of a `load` frame: the long option names without `--`, `-` written `_`.

    Booleans are real booleans (`fast_path: false` is `--no-fast-path`), `chat_template_kwargs`
    is an object. An unknown key or a bad value is a ConfigError naming it.
    """
    parser = build_parser(_RaisingParser)
    argv = ["--socket", str(socket), "--log-level", log_level]
    if parent_pid is not None:
        argv += ["--parent-pid", str(parent_pid)]
    for key, value in values.items():
        if key in _STANDBY_OWNED:
            raise ConfigError(f"{key} is set by the standby command line, not by load")
        flag = "--" + key.replace("_", "-")
        if flag not in parser._option_string_actions:
            raise ConfigError(f"unknown key {key}")
        if value is None:
            continue
        if isinstance(value, bool):
            argv.append(flag if value else "--no-" + flag[2:])
        elif key == "chat_template_kwargs":
            argv += [flag, json.dumps(value)]
        elif isinstance(value, str | int | float):
            argv += [flag, str(value)]
        else:
            raise ConfigError(f"{key}: unsupported value type {type(value).__name__}")
    return _config_from(parser.parse_args(argv))


def _config_from(args: argparse.Namespace) -> EngineConfig:
    try:
        template_kwargs = json.loads(args.chat_template_kwargs)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"--chat-template-kwargs is not valid JSON: {exc}") from exc
    if not isinstance(template_kwargs, dict):
        raise ConfigError("--chat-template-kwargs must be a JSON object")
    model = args.model.expanduser().resolve()
    try:
        options = modality_options.from_args(args)
        kind = detect_kind(model, options.kind)
        if kind in MEDIA_KINDS:
            if options.media_dir is None:
                raise ConfigError(f"--media-dir is required for kind {kind.value}")
            options = dataclasses.replace(
                options,
                kind=kind.value,
                media_dir=modality_options.check_media_dir(options.media_dir),
            )
        elif kind is Kind.EMBEDDING and options.media_dir is not None:
            # Image inputs of an embedding model arrive as files; text-only engines ignore it.
            options = dataclasses.replace(
                options,
                kind=kind.value,
                media_dir=modality_options.check_media_dir(options.media_dir),
            )
        else:
            options = dataclasses.replace(options, kind=kind.value)
    except (modality_options.OptionsError, UnsupportedModel) as exc:
        raise ConfigError(str(exc)) from exc
    return EngineConfig(
        model=model,
        socket=args.socket.expanduser(),
        parent_pid=args.parent_pid,
        memory_limit_bytes=args.memory_limit_bytes,
        hard_limit_bytes=args.hard_limit_bytes,
        swap_limit_bytes=args.swap_limit_bytes,
        kv_budget_bytes=args.kv_budget_bytes,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        max_lanes=args.max_lanes,
        prefill_batch_size=args.prefill_batch_size,
        max_decode_stall_ms=args.max_decode_stall_ms,
        max_prefill_chunk_ms=args.max_prefill_chunk_ms,
        decode_reserve_tokens=args.decode_reserve_tokens,
        lane_waste_fraction=args.lane_waste_fraction,
        prefill_share=args.prefill_share,
        admission_gather_ms=args.admission_gather_ms,
        cache_dir=args.cache_dir.expanduser() if args.cache_dir else None,
        cache_disk_bytes=args.cache_disk_bytes,
        fused_cache_bytes=args.fused_cache_bytes,
        cache_ram_bytes=args.cache_ram_bytes,
        cache_min_tokens=args.cache_min_tokens,
        cache_disk_min_saved_s=args.cache_disk_min_saved_s,
        max_waiting=args.max_waiting,
        priority_aging_s=args.priority_aging_s,
        chat_template_kwargs=template_kwargs,
        compute_dtype=args.compute_dtype,
        moe_active_experts=args.moe_active_experts,
        moe_rescale=args.moe_rescale,
        fast_path=args.fast_path,
        fast_path_generic=args.fast_path_generic,
        fast_path_fused_moe=args.fast_path_fused_moe,
        load_strategy=args.load_strategy,
        draft=args.draft,
        draft_seeded=args.draft_seeded,
        log_level=args.log_level,
        modality=options,
    )

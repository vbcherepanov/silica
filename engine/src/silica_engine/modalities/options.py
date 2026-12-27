"""Settings of the non-chat kinds, and the command-line flags that set them."""

from __future__ import annotations

import argparse
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from silica_engine import compute_dtype
from silica_engine.modalities.decode_options import (
    DEFAULT_FAST_PATH_DECODE,
    DEFAULT_FAST_PATH_HYPER,
    MIN_EVAL_STRIDE,
)
from silica_engine.modalities.kinds import AUTO, KIND_CHOICES
from silica_engine.modalities.mtp_options import (
    DEFAULT_COST_RECOVERY,
    DEFAULT_DEPTH_COST,
    DEFAULT_DRAFT_VOCAB,
    DEFAULT_HEAD_PREFILL,
    DEFAULT_HOST_IDS,
    DEFAULT_PREALLOC_INDEX,
    DEFAULT_SAMPLING,
    DEFAULT_SEEDED,
    DEFAULT_WARMUP,
    DEFAULT_WIDE_VERIFY,
    DEPTH_COST_MODES,
    DRAFT_VOCAB_MODES,
    SAMPLING_MODES,
)
from silica_engine.modalities.resident_scales import FALSE, TRUE

MIB: Final = 1024 * 1024
DEFAULT_MAX_BATCH: Final = 128
DEFAULT_MAX_INPUT_TOKENS: Final = 8192
DEFAULT_MERGE_WAIT_MS: Final = 0.0
DEFAULT_MAX_IMAGES: Final = 8
DEFAULT_MAX_IMAGE_PIXELS: Final = 7680 * 4320  # 8K UHD
DEFAULT_MAX_IMAGE_BYTES: Final = 20 * MIB
DEFAULT_VISION_MAX_PIXELS: Final = 1024 * 1024
DEFAULT_VISION_PREFIX_CACHE_SHARE: Final = 0.25
DEFAULT_VISION_IMAGE_CACHE_BYTES: Final = 128 * MIB
DEFAULT_VISION_PREFILL_ROWS: Final = 2
# mlx-vlm's own chunk of a prompt and spacing of prefix-cache checkpoints (tokens).
DEFAULT_VISION_PREFILL_TOKENS: Final = 2048
DEFAULT_VISION_CHECKPOINT_TOKENS: Final = 2048
MIN_VISION_PREFILL_TOKENS: Final = 64
MAX_VISION_PREFILL_TOKENS: Final = 32768
# The prefix cache stores in blocks of this many tokens; 0 keeps only the checkpoint at the end.
MIN_VISION_CHECKPOINT_TOKENS: Final = 8
MAX_VISION_CHECKPOINT_TOKENS: Final = 1 << 20
MAX_VISION_PREFIX_CACHE_SHARE: Final = 0.9
DEFAULT_VISION_DTYPE: Final = compute_dtype.AUTO
DEFAULT_MAX_AUDIO_SECONDS: Final = 3600.0
DEFAULT_MAX_AUDIO_BYTES: Final = 100 * MIB
DEFAULT_MAX_VIDEO_BYTES: Final = 512 * MIB
DEFAULT_MAX_TTS_CHARS: Final = 4096
DEFAULT_SEPARATION_WINDOW_BYTES: Final = 1024 * MIB
DEFAULT_MIN_REFERENCE_SECONDS: Final = 1.0
DEFAULT_MAX_REFERENCE_SECONDS: Final = 30.0
DEFAULT_MAX_GEN_IMAGES: Final = 4
DEFAULT_MIN_IMAGE_SIDE: Final = 256
DEFAULT_MAX_IMAGE_SIDE: Final = 2048
DEFAULT_MAX_GEN_PIXELS: Final = 1024 * 1024
DEFAULT_IMAGE_SIDE: Final = 512


# Spellings of the options that take true, false, or (some) auto.
TRISTATE_CHOICES: Final = (AUTO, TRUE, FALSE)
_TRUE_SPELLINGS: Final = frozenset({"true", "1", "yes", "on"})
_FALSE_SPELLINGS: Final = frozenset({"false", "0", "no", "off"})


def _tristate(text: str) -> str:
    """`auto`, or a boolean in any of its usual spellings, as one of TRISTATE_CHOICES."""
    word = text.strip().lower()
    if word == AUTO:
        return AUTO
    if word in _TRUE_SPELLINGS:
        return TRUE
    if word in _FALSE_SPELLINGS:
        return FALSE
    raise argparse.ArgumentTypeError(f"expected auto, true or false, got {text!r}")


def _auto_or_tokens(text: str) -> int | None:
    """`auto` (None: the engine derives it) or a whole number of tokens."""
    word = text.strip().lower()
    if word == AUTO:
        return None
    try:
        return int(word)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected auto or a number, got {text!r}") from None


def _boolean(text: str) -> bool:
    value = _tristate(text)
    if value == AUTO:
        raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")
    return value == TRUE


def _add_switch(
    group: argparse._ArgumentGroup,
    name: str,
    *,
    kind: Callable[[str], Any],
    default: Any,
    on: Any,
    off: Any,
    help: str,
) -> None:
    """`--name`, `--name=VALUE` (true/false, and auto where `kind` allows it), `--no-name`."""
    dest = name.replace("-", "_")
    group.add_argument(
        f"--{name}", dest=dest, nargs="?", const=on, type=kind, default=default, help=help
    )
    group.add_argument(
        f"--no-{name}", dest=dest, action="store_const", const=off, help=argparse.SUPPRESS
    )


class OptionsError(ValueError):
    """An option is out of range or the media directory is unusable."""


@dataclass(frozen=True, slots=True)
class ModalityOptions:
    kind: str = AUTO
    media_dir: Path | None = None
    max_batch: int = DEFAULT_MAX_BATCH
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS
    merge_wait_ms: float = DEFAULT_MERGE_WAIT_MS
    max_images: int = DEFAULT_MAX_IMAGES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    vision_max_pixels: int = DEFAULT_VISION_MAX_PIXELS
    vision_max_concurrency: int | None = None
    vision_prefix_cache_share: float = DEFAULT_VISION_PREFIX_CACHE_SHARE
    vision_image_cache_bytes: int = DEFAULT_VISION_IMAGE_CACHE_BYTES
    vision_prefill_rows: int = DEFAULT_VISION_PREFILL_ROWS
    vision_prefill_plain: bool = True
    # None: not set. The engine then derives the step from its memory, with the default as
    # the upper step; a number is used as given.
    vision_prefill_tokens: int | None = None
    vision_checkpoint_tokens: int | None = None
    ngram_readahead: bool = True
    ngram_resident_scales: str = AUTO
    vision_dtype: str = DEFAULT_VISION_DTYPE
    max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES
    max_tts_chars: int = DEFAULT_MAX_TTS_CHARS
    separation_window_bytes: int = DEFAULT_SEPARATION_WINDOW_BYTES
    min_reference_seconds: float = DEFAULT_MIN_REFERENCE_SECONDS
    max_reference_seconds: float = DEFAULT_MAX_REFERENCE_SECONDS
    max_gen_images: int = DEFAULT_MAX_GEN_IMAGES
    min_image_side: int = DEFAULT_MIN_IMAGE_SIDE
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE
    max_gen_pixels: int = DEFAULT_MAX_GEN_PIXELS
    default_image_side: int = DEFAULT_IMAGE_SIDE
    llama_server: Path | None = None
    mtp_sampling: str = DEFAULT_SAMPLING
    mtp_wide_verify: bool = DEFAULT_WIDE_VERIFY
    qsa_prealloc_index: bool = DEFAULT_PREALLOC_INDEX
    mtp_head_prefill: bool = DEFAULT_HEAD_PREFILL
    mtp_cost_recovery: bool = DEFAULT_COST_RECOVERY
    mtp_draft_vocab: str = DEFAULT_DRAFT_VOCAB
    mtp_seeded: bool = DEFAULT_SEEDED
    mtp_depth_cost: str = DEFAULT_DEPTH_COST
    mtp_warmup: bool = DEFAULT_WARMUP
    ngram_host_ids: bool = DEFAULT_HOST_IDS
    fast_path_decode: bool = DEFAULT_FAST_PATH_DECODE
    fast_path_hyper: bool = DEFAULT_FAST_PATH_HYPER
    # None: auto, which is a stride of one layer (mlx-vlm's own) until a measurement picks one.
    decode_eval_stride: int | None = None
    # None: the engine derives the live-transcription limits (see live_features).
    live_max_sessions: int | None = None
    live_max_pending_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in KIND_CHOICES:
            raise OptionsError(f"kind must be one of {KIND_CHOICES}, got {self.kind!r}")
        positive = {
            "max_batch": self.max_batch,
            "max_input_tokens": self.max_input_tokens,
            "max_images": self.max_images,
            "max_image_pixels": self.max_image_pixels,
            "max_image_bytes": self.max_image_bytes,
            "vision_max_pixels": self.vision_max_pixels,
            "vision_prefill_rows": self.vision_prefill_rows,
            "max_audio_seconds": self.max_audio_seconds,
            "max_audio_bytes": self.max_audio_bytes,
            "max_video_bytes": self.max_video_bytes,
            "max_tts_chars": self.max_tts_chars,
            "separation_window_bytes": self.separation_window_bytes,
            "min_reference_seconds": self.min_reference_seconds,
            "max_reference_seconds": self.max_reference_seconds,
            "max_gen_images": self.max_gen_images,
            "min_image_side": self.min_image_side,
            "max_image_side": self.max_image_side,
            "max_gen_pixels": self.max_gen_pixels,
            "default_image_side": self.default_image_side,
        }
        if self.merge_wait_ms < 0:
            raise OptionsError(f"merge_wait_ms must be >= 0, got {self.merge_wait_ms}")
        if self.vision_max_concurrency is not None and self.vision_max_concurrency < 1:
            raise OptionsError(
                f"vision_max_concurrency must be >= 1, got {self.vision_max_concurrency}"
            )
        if not 0.0 <= self.vision_prefix_cache_share <= MAX_VISION_PREFIX_CACHE_SHARE:
            raise OptionsError(
                f"vision_prefix_cache_share must be in [0, {MAX_VISION_PREFIX_CACHE_SHARE}], "
                f"got {self.vision_prefix_cache_share}"
            )
        choices = {
            "mtp_sampling": (self.mtp_sampling, SAMPLING_MODES),
            "ngram_resident_scales": (self.ngram_resident_scales, TRISTATE_CHOICES),
            "mtp_draft_vocab": (self.mtp_draft_vocab, DRAFT_VOCAB_MODES),
            "mtp_depth_cost": (self.mtp_depth_cost, DEPTH_COST_MODES),
            "vision_dtype": (self.vision_dtype, compute_dtype.MODES),
        }
        for name, (chosen, allowed) in choices.items():
            if chosen not in allowed:
                raise OptionsError(f"{name} must be one of {allowed}, got {chosen!r}")
        if self.vision_image_cache_bytes < 0:
            raise OptionsError(
                f"vision_image_cache_bytes must be >= 0, got {self.vision_image_cache_bytes}"
            )
        step = self.vision_prefill_tokens
        if step is not None and not MIN_VISION_PREFILL_TOKENS <= step <= MAX_VISION_PREFILL_TOKENS:
            raise OptionsError(
                f"vision_prefill_tokens must be auto or in [{MIN_VISION_PREFILL_TOKENS}, "
                f"{MAX_VISION_PREFILL_TOKENS}], got {step}"
            )
        checkpoint = self.vision_checkpoint_tokens
        if checkpoint not in (None, 0) and not MIN_VISION_CHECKPOINT_TOKENS <= checkpoint <= (
            MAX_VISION_CHECKPOINT_TOKENS
        ):
            raise OptionsError(
                f"vision_checkpoint_tokens must be auto, 0 or in [{MIN_VISION_CHECKPOINT_TOKENS}, "
                f"{MAX_VISION_CHECKPOINT_TOKENS}], got {checkpoint}"
            )
        stride = self.decode_eval_stride
        if stride is not None and stride < MIN_EVAL_STRIDE:
            raise OptionsError(
                f"decode_eval_stride must be auto or >= {MIN_EVAL_STRIDE}, got {stride}"
            )
        self._check_live()
        for name, value in positive.items():
            if value <= 0:
                raise OptionsError(f"{name} must be > 0, got {value}")

    def _check_live(self) -> None:
        if self.live_max_sessions is not None and self.live_max_sessions < 1:
            raise OptionsError(f"live_max_sessions must be >= 1, got {self.live_max_sessions}")
        if self.live_max_pending_seconds is not None and self.live_max_pending_seconds <= 0:
            raise OptionsError(
                f"live_max_pending_seconds must be > 0, got {self.live_max_pending_seconds}"
            )


def check_media_dir(path: Path) -> Path:
    """The real path of the media directory, once it is known to be private to this user."""
    try:
        info = path.stat()
    except OSError as exc:
        raise OptionsError(f"media directory {path} is not usable: {exc}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise OptionsError(f"media directory {path} is not a directory")
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise OptionsError(f"media directory {path} must be owned by this user with mode 0700")
    return path.resolve()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("modalities")
    group.add_argument("--kind", choices=KIND_CHOICES, default=AUTO)
    group.add_argument("--media-dir", type=Path)
    group.add_argument("--max-batch", type=int, default=DEFAULT_MAX_BATCH)
    group.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    group.add_argument(
        "--merge-wait-ms",
        type=float,
        default=DEFAULT_MERGE_WAIT_MS,
        help="embedding, rerank: how long a request may wait for others to join its forward pass "
        "(0 merges only what is already queued)",
    )
    group.add_argument("--max-images", type=int, default=DEFAULT_MAX_IMAGES)
    group.add_argument("--max-image-pixels", type=int, default=DEFAULT_MAX_IMAGE_PIXELS)
    group.add_argument("--max-image-bytes", type=int, default=DEFAULT_MAX_IMAGE_BYTES)
    group.add_argument("--vision-max-pixels", type=int, default=DEFAULT_VISION_MAX_PIXELS)
    group.add_argument(
        "--vision-max-concurrency",
        type=int,
        help="vision: requests decoded together (default: 4 for models verified for batching, "
        "1 for the rest)",
    )
    group.add_argument(
        "--vision-prefix-cache-share",
        type=float,
        default=DEFAULT_VISION_PREFIX_CACHE_SHARE,
        help="vision: share of the cache budget kept for finished prompts, so a repeated image or "
        "conversation prefix skips its prefill (0 turns it off)",
    )
    group.add_argument(
        "--vision-image-cache-bytes",
        type=int,
        default=DEFAULT_VISION_IMAGE_CACHE_BYTES,
        help="vision: memory for encoded images, reused when the same image comes again (0 = off)",
    )
    group.add_argument(
        "--vision-prefill-rows",
        type=int,
        default=DEFAULT_VISION_PREFILL_ROWS,
        help="vision: prompts prefilled together; fewer lets the first ones answer sooner",
    )
    group.add_argument(
        "--vision-prefill-plain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="vision, Qwen4: multiply the small gate projections of a long prompt chunk as a "
        "whole instead of row by row (checked against mlx-vlm's multiplication at load)",
    )
    group.add_argument(
        "--vision-prefill-tokens",
        type=_auto_or_tokens,
        default=None,
        metavar="auto|TOKENS",
        help="vision: tokens of a prompt read per step when one request is prefilled "
        f"({MIN_VISION_PREFILL_TOKENS}-{MAX_VISION_PREFILL_TOKENS}); a step is capped at 256 "
        f"while another request decodes. auto (the default) is {DEFAULT_VISION_PREFILL_TOKENS}, "
        "lowered to what the working memory holds (--sizing auto); a number is used as given",
    )
    group.add_argument(
        "--vision-checkpoint-tokens",
        type=_auto_or_tokens,
        default=None,
        metavar="auto|TOKENS",
        help="vision: spacing of the prefix-cache checkpoints inside a prompt (0 = only the "
        f"end). auto (the default) is {DEFAULT_VISION_CHECKPOINT_TOKENS}: the memory the "
        "checkpoints take is bounded by the cache budget, not by their spacing",
    )
    group.add_argument(
        "--ngram-readahead",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="vision, Qwen4: read the n-gram rows of the next prompt chunk from the checkpoint "
        "files while the GPU runs the current one",
    )
    _add_switch(
        group,
        "ngram-resident-scales",
        kind=_tristate,
        default=AUTO,
        on=TRUE,
        off=FALSE,
        help="vision, Qwen4: keep the n-gram table's scales and biases in memory (2.56 GB on the "
        "35B model; true), read them from the files with the weights (false), or keep them when "
        "the weights with them, the KV budget and the working memory fit under the memory limit "
        "(auto, default)",
    )
    group.add_argument(
        "--vision-dtype",
        choices=compute_dtype.MODES,
        default=DEFAULT_VISION_DTYPE,
        help="vision: float16 runs the model in half precision, about a quarter faster to the "
        "first token on chips without native bfloat16 (M1, M2); native keeps the checkpoint's "
        "dtype; auto measures a matmul of each at load and picks float16 where it wins",
    )
    group.add_argument(
        "--mtp-sampling",
        choices=SAMPLING_MODES,
        default=DEFAULT_SAMPLING,
        help="vision, MTP head, temperature above 0: speculative draws each guess from the head's "
        "distribution and checks it against the model's, so the answer keeps the model's "
        "distribution; match guesses the best token and keeps it only when the model draws it",
    )
    group.add_argument(
        "--mtp-wide-verify",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_WIDE_VERIFY,
        help="vision, Qwen4 with an MTP head: check a guessed block at long context in one pass "
        "of the indexed attention kernel instead of pairs of positions; compared with the pairs "
        "on the loaded weights at start, and left off with a warning when they differ",
    )
    group.add_argument(
        "--qsa-prealloc-index",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PREALLOC_INDEX,
        help="vision, Qwen4: keep the indexer keys of each attention layer in a buffer that is "
        "written in place and grows by a quarter, not copied whole at every step; outputs are "
        "identical (checked against mlx-vlm's own update at start)",
    )
    group.add_argument(
        "--mtp-head-prefill",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_HEAD_PREFILL,
        help="vision, MTP head: let the head read the last few hundred tokens of the prompt "
        "(their hidden states come from the prompt's own forward pass) before it first guesses; "
        "only the guesses change, never the answer",
    )
    group.add_argument(
        "--mtp-cost-recovery",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_COST_RECOVERY,
        help="vision, MTP head: let the measured price of deeper guesses drift back to its prior "
        "while passes of one guess say nothing about it, so one slow pass cannot keep the draft "
        "depth at 1 until restart; only the guesses change, never the answer",
    )
    _add_switch(
        group,
        "mtp-seeded",
        kind=_boolean,
        default=DEFAULT_SEEDED,
        on=True,
        off=False,
        help="vision, MTP head: let a request with a seed use the head too (its guesses are "
        "checked with the request's own random keys, so the same seed gives the same answer); "
        "off decodes seeded requests without it",
    )
    group.add_argument(
        "--mtp-depth-cost",
        choices=DEPTH_COST_MODES,
        default=DEFAULT_DEPTH_COST,
        help="vision, MTP head: how the draft policy prices a pass. per_width (default) measures "
        "each number of guesses on its own, ignores samples taken while the machine did other "
        "work and keeps the price of a plain step fresh from the passes; legacy keeps one price "
        "for the first guess and one for each further guess; only the guesses change",
    )
    group.add_argument(
        "--mtp-warmup",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_WARMUP,
        help="vision, MTP head: when the engine is ready, run a verify pass of every width and "
        "the head once on a dummy prompt, so the first pass of a width does not compile its "
        "kernel (82 ms seen against 27 ms); nothing of it is kept but the compiled kernels",
    )
    group.add_argument(
        "--ngram-host-ids",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_HOST_IDS,
        help="vision, Qwen4 with an MTP head: compute the n-gram table rows of a decode step on "
        "the host from the token history instead of reading them back from the GPU inside the "
        "first PLE layer of every step; compared with the model's own ids on the first calls "
        "after load (every call with SILICA_NGRAM_HOST_IDS_CHECK=1), and switched off with a "
        "warning at the first difference",
    )
    group.add_argument(
        "--mtp-draft-vocab",
        choices=DRAFT_VOCAB_MODES,
        default=DEFAULT_DRAFT_VOCAB,
        help="vision, MTP head, requests at temperature 0: full multiplies the whole output "
        "matrix for every guess; short only its first 65536 token ids, the ids of the last 2048 "
        "tokens of context and the stop tokens (the model still checks over the whole "
        "vocabulary: only the guesses can get worse); loses acceptance, gains time per guess",
    )
    group.add_argument(
        "--fast-path-decode",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FAST_PATH_DECODE,
        help="vision, Qwen4 (needs --fast-path): run the single-token step and the MTP verify "
        "pass on the merged weights the prompt fast path built, with its fused MoE glue; "
        "compared with mlx-vlm's own forward on the loaded weights at start, and left off with "
        "a warning when the logits are further apart than the fast path's tolerance",
    )
    group.add_argument(
        "--fast-path-hyper",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FAST_PATH_HYPER,
        help="vision, Qwen4 (needs --fast-path): run the hyper-connections of the decode step and "
        "the MTP verify pass as two Metal kernels; each connection is compared with mlx-vlm's "
        "ops on real inputs at start, and all stay stock with a warning when one is off",
    )
    group.add_argument(
        "--decode-eval-stride",
        type=_auto_or_tokens,
        default=None,
        metavar="auto|LAYERS",
        help="vision, Qwen4: hand the GPU the queued work of a decode or verify pass every this "
        "many layers (mlx-vlm does it after every layer). auto, the default, is 1, mlx-vlm's "
        "own, until a measurement on the real model picks a better one; the answers do not "
        "depend on it",
    )
    group.add_argument("--max-audio-seconds", type=float, default=DEFAULT_MAX_AUDIO_SECONDS)
    group.add_argument(
        "--live-max-sessions",
        type=int,
        help="asr: live transcription sessions open at once (default: derived from the model, "
        "8 for a streaming model and 4 for the others)",
    )
    group.add_argument(
        "--live-max-pending-seconds",
        type=float,
        help="asr: audio a live session may hold that the engine has not processed yet; more is "
        "a live_backlog_exceeded error (default: 60, twice the 30 s a client may replay)",
    )
    group.add_argument("--max-audio-bytes", type=int, default=DEFAULT_MAX_AUDIO_BYTES)
    group.add_argument("--max-video-bytes", type=int, default=DEFAULT_MAX_VIDEO_BYTES)
    group.add_argument("--max-tts-chars", type=int, default=DEFAULT_MAX_TTS_CHARS)
    group.add_argument(
        "--separation-window-bytes",
        type=int,
        default=DEFAULT_SEPARATION_WINDOW_BYTES,
        help="separation: working memory of one pass of the model; audio longer than the window "
        "that fits is separated in overlapping windows (about 14 s of audio per GiB)",
    )
    group.add_argument("--min-reference-seconds", type=float, default=DEFAULT_MIN_REFERENCE_SECONDS)
    group.add_argument("--max-reference-seconds", type=float, default=DEFAULT_MAX_REFERENCE_SECONDS)
    group.add_argument("--max-gen-images", type=int, default=DEFAULT_MAX_GEN_IMAGES)
    group.add_argument("--max-gen-pixels", type=int, default=DEFAULT_MAX_GEN_PIXELS)
    group.add_argument(
        "--llama-server",
        type=Path,
        help="llama-server executable serving GGUF chat models (default: PATH, then Homebrew)",
    )


def from_args(args: argparse.Namespace) -> ModalityOptions:
    return ModalityOptions(
        kind=args.kind,
        media_dir=args.media_dir.expanduser() if args.media_dir else None,
        max_batch=args.max_batch,
        max_input_tokens=args.max_input_tokens,
        merge_wait_ms=args.merge_wait_ms,
        max_images=args.max_images,
        max_image_pixels=args.max_image_pixels,
        max_image_bytes=args.max_image_bytes,
        vision_max_pixels=args.vision_max_pixels,
        vision_max_concurrency=args.vision_max_concurrency,
        vision_prefix_cache_share=args.vision_prefix_cache_share,
        vision_image_cache_bytes=args.vision_image_cache_bytes,
        vision_prefill_rows=args.vision_prefill_rows,
        vision_prefill_plain=args.vision_prefill_plain,
        vision_prefill_tokens=args.vision_prefill_tokens,
        vision_checkpoint_tokens=args.vision_checkpoint_tokens,
        ngram_readahead=args.ngram_readahead,
        ngram_resident_scales=args.ngram_resident_scales,
        vision_dtype=args.vision_dtype,
        max_audio_seconds=args.max_audio_seconds,
        max_audio_bytes=args.max_audio_bytes,
        max_video_bytes=args.max_video_bytes,
        max_tts_chars=args.max_tts_chars,
        separation_window_bytes=args.separation_window_bytes,
        min_reference_seconds=args.min_reference_seconds,
        max_reference_seconds=args.max_reference_seconds,
        max_gen_images=args.max_gen_images,
        max_gen_pixels=args.max_gen_pixels,
        llama_server=args.llama_server.expanduser() if args.llama_server else None,
        mtp_sampling=args.mtp_sampling,
        mtp_wide_verify=args.mtp_wide_verify,
        qsa_prealloc_index=args.qsa_prealloc_index,
        mtp_head_prefill=args.mtp_head_prefill,
        mtp_cost_recovery=args.mtp_cost_recovery,
        mtp_draft_vocab=args.mtp_draft_vocab,
        mtp_seeded=args.mtp_seeded,
        mtp_depth_cost=args.mtp_depth_cost,
        mtp_warmup=args.mtp_warmup,
        ngram_host_ids=args.ngram_host_ids,
        fast_path_decode=args.fast_path_decode,
        fast_path_hyper=args.fast_path_hyper,
        decode_eval_stride=args.decode_eval_stride,
        live_max_sessions=args.live_max_sessions,
        live_max_pending_seconds=args.live_max_pending_seconds,
    )

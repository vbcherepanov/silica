"""Settings of the non-chat kinds, and the command-line flags that set them."""

from __future__ import annotations

import argparse
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from silica_engine import compute_dtype
from silica_engine.modalities.kinds import AUTO, KIND_CHOICES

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
MAX_VISION_PREFIX_CACHE_SHARE: Final = 0.9
DEFAULT_VISION_DTYPE: Final = compute_dtype.AUTO
DEFAULT_MAX_AUDIO_SECONDS: Final = 3600.0
DEFAULT_MAX_AUDIO_BYTES: Final = 100 * MIB
DEFAULT_MAX_VIDEO_BYTES: Final = 512 * MIB
DEFAULT_MAX_TTS_CHARS: Final = 4096
DEFAULT_MIN_REFERENCE_SECONDS: Final = 1.0
DEFAULT_MAX_REFERENCE_SECONDS: Final = 30.0
DEFAULT_MAX_GEN_IMAGES: Final = 4
DEFAULT_MIN_IMAGE_SIDE: Final = 256
DEFAULT_MAX_IMAGE_SIDE: Final = 2048
DEFAULT_MAX_GEN_PIXELS: Final = 1024 * 1024
DEFAULT_IMAGE_SIDE: Final = 512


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
    vision_dtype: str = DEFAULT_VISION_DTYPE
    max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES
    max_tts_chars: int = DEFAULT_MAX_TTS_CHARS
    min_reference_seconds: float = DEFAULT_MIN_REFERENCE_SECONDS
    max_reference_seconds: float = DEFAULT_MAX_REFERENCE_SECONDS
    max_gen_images: int = DEFAULT_MAX_GEN_IMAGES
    min_image_side: int = DEFAULT_MIN_IMAGE_SIDE
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE
    max_gen_pixels: int = DEFAULT_MAX_GEN_PIXELS
    default_image_side: int = DEFAULT_IMAGE_SIDE
    llama_server: Path | None = None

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
        if self.vision_dtype not in compute_dtype.MODES:
            raise OptionsError(
                f"vision_dtype must be one of {compute_dtype.MODES}, got {self.vision_dtype!r}"
            )
        if self.vision_image_cache_bytes < 0:
            raise OptionsError(
                f"vision_image_cache_bytes must be >= 0, got {self.vision_image_cache_bytes}"
            )
        for name, value in positive.items():
            if value <= 0:
                raise OptionsError(f"{name} must be > 0, got {value}")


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
        "--vision-dtype",
        choices=compute_dtype.MODES,
        default=DEFAULT_VISION_DTYPE,
        help="vision: float16 runs the model in half precision, about a quarter faster to the "
        "first token on chips without native bfloat16 (M1, M2); native keeps the checkpoint's "
        "dtype; auto measures a matmul of each at load and picks float16 where it wins",
    )
    group.add_argument("--max-audio-seconds", type=float, default=DEFAULT_MAX_AUDIO_SECONDS)
    group.add_argument("--max-audio-bytes", type=int, default=DEFAULT_MAX_AUDIO_BYTES)
    group.add_argument("--max-video-bytes", type=int, default=DEFAULT_MAX_VIDEO_BYTES)
    group.add_argument("--max-tts-chars", type=int, default=DEFAULT_MAX_TTS_CHARS)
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
        vision_dtype=args.vision_dtype,
        max_audio_seconds=args.max_audio_seconds,
        max_audio_bytes=args.max_audio_bytes,
        max_video_bytes=args.max_video_bytes,
        max_tts_chars=args.max_tts_chars,
        min_reference_seconds=args.min_reference_seconds,
        max_reference_seconds=args.max_reference_seconds,
        max_gen_images=args.max_gen_images,
        max_gen_pixels=args.max_gen_pixels,
        llama_server=args.llama_server.expanduser() if args.llama_server else None,
    )

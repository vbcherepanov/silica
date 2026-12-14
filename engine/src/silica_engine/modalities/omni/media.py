"""Decoding and preprocessing of the media a WeMM-Embedding-Omni input can carry.

Images and video frames are resized the way the checkpoint's reference processor does, scaled to
[-1, 1] and cut into patches in the vision tower's merged-block order. Audio is decoded to mono
16 kHz. PyAV and Pillow are optional: `available_media` says which of them are installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from silica_engine.modalities.errors import InvalidMedia
from silica_engine.modalities.omni.config import (
    WHISPER_SAMPLE_RATE,
    OmniConfig,
    VisionTowerConfig,
)

if TYPE_CHECKING:
    from PIL import Image

PIXEL_CHANNELS: Final = 3
PIXEL_MEAN: Final = 0.5
PIXEL_STD: Final = 0.5
PIXEL_SCALE: Final = 255.0
MAX_ASPECT_RATIO: Final = 200
# Pixel budgets of the reference processor, in units of one merged token (32 x 32 pixels).
IMAGE_MIN_TOKENS: Final = 64
IMAGE_MAX_TOKENS: Final = 8192
VIDEO_FRAME_MIN_TOKENS: Final = 4
VIDEO_FRAME_MAX_TOKENS: Final = 256
# Sampling rate of video frames, per second of video, before the frame cap.
VIDEO_SAMPLE_FPS: Final = 1.0
CHANNEL_MONO: Final = "mono"
AUDIO_FORMAT: Final = "fltp"


@dataclass(frozen=True, slots=True)
class PatchBlock:
    """Flattened patches of one image or video and its (time, height, width) patch grid."""

    patches: np.ndarray
    grid: tuple[int, int, int]

    def tokens(self, merge: int) -> int:
        t, h, w = self.grid
        return t * h * w // (merge * merge)


@dataclass(frozen=True, slots=True)
class VideoClip:
    block: PatchBlock
    # Second of the video each temporal group of two frames sits at (mean of its two frames).
    group_seconds: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MediaSupport:
    images: bool
    audio: bool
    video: bool


def available_media() -> MediaSupport:
    """Which media this process can decode, from the optional libraries that are importable."""
    return MediaSupport(images=_has("PIL"), audio=_has("av"), video=_has("av") and _has("PIL"))


def _has(module: str) -> bool:
    import importlib.util  # noqa: PLC0415 - only needed here

    return importlib.util.find_spec(module) is not None


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Nearest multiple of `factor` on each side, then scaled into [min_pixels, max_pixels]."""
    if max(height, width) / max(1, min(height, width)) > MAX_ASPECT_RATIO:
        raise InvalidMedia(
            f"image aspect ratio {max(height, width) / min(height, width):.0f}:1 exceeds "
            f"{MAX_ASPECT_RATIO}:1"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _patchify(frames: np.ndarray, vision: VisionTowerConfig) -> np.ndarray:
    """(frames, h, w, 3) float values in [-1, 1] to (grid_t * grid_h * grid_w, 3 * tp * p * p)."""
    count, height, width, _ = frames.shape
    tp, patch, merge = vision.temporal_patch_size, vision.patch_size, vision.merge_size
    if count % tp:
        frames = np.concatenate([frames, np.repeat(frames[-1:], tp - count % tp, axis=0)])
        count = frames.shape[0]
    grid_t, grid_h, grid_w = count // tp, height // patch, width // patch
    shaped = frames.transpose(0, 3, 1, 2).reshape(
        grid_t, tp, PIXEL_CHANNELS, grid_h // merge, merge, patch, grid_w // merge, merge, patch
    )
    ordered = shaped.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(
        ordered.reshape(grid_t * grid_h * grid_w, PIXEL_CHANNELS * tp * patch * patch)
    )


def _normalise(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image, dtype=np.float32)
    return ((pixels / PIXEL_SCALE - PIXEL_MEAN) / PIXEL_STD).astype(np.float16)


def _bicubic() -> Any:
    from PIL import Image  # noqa: PLC0415 - optional extra

    return Image.Resampling.BICUBIC


def image_block(image: Image.Image, config: OmniConfig, max_tokens: int) -> PatchBlock:
    """Patches of one RGB image resized to the processor's pixel budget (at most `max_tokens`)."""
    vision = config.vision
    factor = vision.patch_size * vision.merge_size
    unit = factor * factor
    height, width = smart_resize(
        image.height,
        image.width,
        factor,
        IMAGE_MIN_TOKENS * unit,
        min(IMAGE_MAX_TOKENS, max_tokens) * unit,
    )
    resized = image.resize((width, height), _bicubic())
    patches = _patchify(_normalise(resized)[None], vision)
    return PatchBlock(patches, (1, height // vision.patch_size, width // vision.patch_size))


def frames_block(frames: list[Image.Image], config: OmniConfig) -> PatchBlock:
    """Patches of video frames, each resized to the frame budget; an odd count repeats the last."""
    vision = config.vision
    factor = vision.patch_size * vision.merge_size
    unit = factor * factor
    arrays = []
    for frame in frames:
        height, width = smart_resize(
            frame.height,
            frame.width,
            factor,
            VIDEO_FRAME_MIN_TOKENS * unit,
            VIDEO_FRAME_MAX_TOKENS * unit,
        )
        arrays.append(_normalise(frame.resize((width, height), _bicubic())))
    if len({a.shape for a in arrays}) != 1:
        # Frames of one video share a size; a decoder that changes it mid-stream is malformed.
        raise InvalidMedia("video frames differ in size")
    stacked = np.stack(arrays)
    patches = _patchify(stacked, vision)
    padded = stacked.shape[0] + (-stacked.shape[0]) % vision.temporal_patch_size
    return PatchBlock(
        patches,
        (
            padded // vision.temporal_patch_size,
            stacked.shape[1] // vision.patch_size,
            stacked.shape[2] // vision.patch_size,
        ),
    )


def open_image(path: Path) -> Image.Image:
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - optional extra

    try:
        with Image.open(path) as handle:
            handle.load()
            return handle.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidMedia(f"image cannot be decoded: {exc}") from exc


# --- audio -----------------------------------------------------------------------------------


def decode_audio(path: Path, max_seconds: float) -> np.ndarray:
    """Mono 16 kHz float32 samples of the first audio stream; channels are averaged first."""
    import av  # noqa: PLC0415 - optional extra

    pieces: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise InvalidMedia("the file has no audio stream")
            stream = container.streams.audio[0]
            rate = int(stream.codec_context.sample_rate)
            planar = av.AudioResampler(format=AUDIO_FORMAT, layout=stream.layout.name, rate=rate)
            limit = math.ceil(max_seconds * rate) + 1
            total = 0
            for frame in container.decode(stream):
                for out in planar.resample(frame):
                    pieces.append(out.to_ndarray().mean(axis=0))
                    total += pieces[-1].shape[0]
                if total > limit:
                    break
            for out in planar.resample(None):
                pieces.append(out.to_ndarray().mean(axis=0))
    except av.error.FFmpegError as exc:
        raise InvalidMedia(f"audio cannot be decoded: {exc}") from exc
    if not pieces:
        raise InvalidMedia("the audio holds no samples")
    samples = np.concatenate(pieces).astype(np.float32)
    if rate != WHISPER_SAMPLE_RATE:
        samples = _resample(samples, rate)
    if not samples.size or not np.isfinite(samples).all():
        raise InvalidMedia("audio must contain finite, non-empty samples")
    return samples


def _resample(samples: np.ndarray, rate: int) -> np.ndarray:
    import av  # noqa: PLC0415 - optional extra

    resampler = av.AudioResampler(
        format=AUDIO_FORMAT, layout=CHANNEL_MONO, rate=WHISPER_SAMPLE_RATE
    )
    frame = av.AudioFrame.from_ndarray(samples[None, :], format=AUDIO_FORMAT, layout=CHANNEL_MONO)
    frame.sample_rate = rate
    out = [*resampler.resample(frame), *resampler.resample(None)]
    return np.concatenate([o.to_ndarray()[0] for o in out]).astype(np.float32)


def audio_seconds(samples: np.ndarray) -> float:
    return samples.shape[0] / WHISPER_SAMPLE_RATE


# --- video -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SampledVideo:
    frames: list[Image.Image]
    timestamps: list[float]


def sample_video(path: Path, max_frames: int) -> SampledVideo:
    """Frames at one per second (evenly spread over `max_frames` for a longer video) with their
    source timestamps; the sampling is the reference processor's."""
    import av  # noqa: PLC0415 - optional extra
    from PIL import Image  # noqa: PLC0415 - optional extra

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise InvalidMedia("the file has no video stream")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            total = int(stream.frames or 0)
            rate = float(stream.average_rate or 0)
        pictures: dict[int, Image.Image] = {}
        indices: list[int] = []
        for _ in range(2):
            count, rate = _frame_count(path, total, rate)
            indices = _frame_indices(count, rate, max_frames)
            wanted = set(indices)
            pictures.clear()
            decoded = 0
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                for index, frame in enumerate(container.decode(stream)):
                    decoded += 1
                    if index in wanted:
                        pictures[index] = Image.fromarray(frame.to_ndarray(format="rgb24"))
            if decoded == count:
                break
            total = decoded
        else:
            raise InvalidMedia("the video frame count is unstable")
    except av.error.FFmpegError as exc:
        raise InvalidMedia(f"video cannot be decoded: {exc}") from exc
    return SampledVideo([pictures[i] for i in indices], [i / rate for i in indices])


def _frame_count(path: Path, declared: int, rate: float) -> tuple[int, float]:
    """Frames in the video and its frame rate; both are measured when the header lacks them."""
    import av  # noqa: PLC0415 - optional extra

    if declared and math.isfinite(rate) and rate > 0:
        return declared, rate
    first = last = None
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is not None:
                last = float(frame.pts * frame.time_base)
                if count == 0:
                    first = last
            count += 1
    if not count:
        raise InvalidMedia("the video has no decodable frames")
    if not (math.isfinite(rate) and rate > 0):
        if count < 2 or first is None or last is None or last <= first:
            raise InvalidMedia("the video frame rate cannot be determined")
        rate = (count - 1) / (last - first)
    return count, rate


def _frame_indices(count: int, rate: float, max_frames: int) -> list[int]:
    step = max(1, round(rate / VIDEO_SAMPLE_FPS))
    indices = list(range(0, count, step))
    if len(indices) > max_frames:
        indices = [round(i / max(1, max_frames - 1) * (count - 1)) for i in range(max_frames)]
    return indices


def group_timestamps(timestamps: list[float], temporal_patch: int) -> tuple[float, ...]:
    """Second of each temporal group: the mean of the first and last frame time of the group."""
    padded = [*timestamps, *([timestamps[-1]] * (-len(timestamps) % temporal_patch))]
    return tuple(
        (padded[i] + padded[i + temporal_patch - 1]) / 2.0
        for i in range(0, len(padded), temporal_patch)
    )


def video_clip(path: Path, config: OmniConfig) -> VideoClip:
    sampled = sample_video(path, config.max_frames)
    block = frames_block(sampled.frames, config)
    return VideoClip(block, group_timestamps(sampled.timestamps, config.vision.temporal_patch_size))

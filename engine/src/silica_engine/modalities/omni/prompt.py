"""Turns one embedding input into the token sequence the checkpoint was trained on.

The layout is the reference processor's: a ChatML user turn that holds the media placeholders
(expanded to one token per feature the towers produce) and the text, followed by the
`<embedding>` token whose hidden state is the vector. Positions are the 3-axis rope positions:
text and audio tokens advance together on all three axes, image and video tokens carry a grid.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from silica_engine.modalities.errors import InvalidRequest
from silica_engine.modalities.omni.audio import mel_chunks
from silica_engine.modalities.omni.config import WHISPER_SAMPLE_RATE, OmniConfig
from silica_engine.modalities.omni.media import PatchBlock, VideoClip

USER_OPEN: Final = "<|im_start|>user\n"
SYSTEM_OPEN: Final = "<|im_start|>system\n"
TURN_CLOSE: Final = "<|im_end|>\n"
IMAGE_PAD: Final = "<|image_pad|>"
VIDEO_PAD: Final = "<|video_pad|>"
AUDIO_PAD: Final = "<|audio_pad|>"
VISION_START: Final = "<|vision_start|>"
VISION_END: Final = "<|vision_end|>"
AUDIO_START: Final = "<|audio_start|>"
AUDIO_END: Final = "<|audio_end|>"
EMBEDDING: Final = "<embedding>"
TIMESTAMP: Final = "<{:.1f} seconds>"
TEXT_JOIN: Final = "\n"
EPSILON: Final = 1e-9
# Audio is stamped every 5 seconds when it is the only media of an input.
AUDIO_STAMP_FPS: Final = 0.2
# Text and timestamps an input made of audio only may hold, besides the audio tokens.
AUDIO_TEXT_TOKEN_LIMIT: Final = 1024


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    block: PatchBlock


@dataclass(frozen=True, slots=True)
class VideoPart:
    clip: VideoClip


@dataclass(frozen=True, slots=True)
class AudioPart:
    samples: np.ndarray


Part = TextPart | ImagePart | VideoPart | AudioPart


@dataclass(frozen=True, slots=True)
class OmniInput:
    parts: Sequence[Part]
    system: str | None = None


@dataclass(slots=True)
class OmniSequence:
    """One tokenised input and the media its placeholders stand for."""

    ids: np.ndarray  # (length,) int32
    positions: np.ndarray  # (3, length) int32
    images: list[PatchBlock] = field(default_factory=list)
    videos: list[PatchBlock] = field(default_factory=list)
    mel: np.ndarray | None = None  # (windows, mel_bins, 3000) float32

    def __len__(self) -> int:
        return int(self.ids.shape[0])


def audio_groups(samples: np.ndarray, windows: int, config: OmniConfig) -> list[tuple[float, int]]:
    """(start second, token count) of every group the audio tokens of one input are split in.

    A group covers `1 / AUDIO_STAMP_FPS` seconds of the real signal; the tokens of the zero
    padding that fills the last 30 second window go to the last group.
    """
    per_window = config.audio.second_per_window
    length = windows * (config.audio.max_source_positions // config.audio.window_frames)
    actual = samples.shape[0] / WHISPER_SAMPLE_RATE
    padded = length * per_window
    effective = max(1, min(length, math.ceil(actual / per_window - EPSILON)))
    duration = min(padded, max(0.0, actual))
    if duration <= 0:
        duration = min(padded, effective * per_window)
    count = max(1, math.ceil(duration * AUDIO_STAMP_FPS - EPSILON))
    per_group = 1.0 / (AUDIO_STAMP_FPS * per_window)
    groups: list[tuple[float, int]] = []
    offset = 0
    for index in range(count):
        end = min(effective, math.ceil((index + 1) * per_group - EPSILON))
        if end > offset:
            groups.append((offset * per_window, end - offset))
            offset = end
    if length > effective and groups:
        start, tokens = groups[-1]
        groups[-1] = (start, tokens + length - effective)
    return groups


class PromptBuilder:
    """Builds `OmniSequence`s with the checkpoint's tokenizer."""

    def __init__(self, tokenizer: Any, config: OmniConfig) -> None:
        self._tokenizer = tokenizer
        self._config = config
        self._merge = config.vision.merge_size

    def build(self, item: OmniInput) -> OmniSequence:
        media = [p for p in item.parts if not isinstance(p, TextPart)]
        audio_only = bool(media) and all(isinstance(p, AudioPart) for p in media)
        pieces: list[str] = []
        images: list[PatchBlock] = []
        videos: list[PatchBlock] = []
        audio: list[np.ndarray] = []
        grids: list[tuple[int, int, int]] = []
        expected: dict[str, int] = {}

        def count(token: str, number: int = 1) -> None:
            expected[token] = expected.get(token, 0) + number

        for part in item.parts:
            if isinstance(part, TextPart):
                pieces.append(part.text.strip() if media else part.text)
            elif isinstance(part, ImagePart):
                tokens = part.block.tokens(self._merge)
                pieces.append(f"{VISION_START}{IMAGE_PAD * tokens}{VISION_END}")
                images.append(part.block)
                grids.append(part.block.grid)
                count(VISION_START)
                count(VISION_END)
                count(IMAGE_PAD, tokens)
            elif isinstance(part, VideoPart):
                pieces.append(self._video_text(part.clip, count))
                videos.append(part.clip.block)
                _, h, w = part.clip.block.grid
                grids.extend([(1, h, w)] * part.clip.block.grid[0])
            else:
                chunks = mel_chunks(part.samples, self._config.audio.mel_bins)
                audio.append(chunks)
                pieces.append(self._audio_text(part.samples, chunks.shape[0], audio_only, count))
        body = (TEXT_JOIN if not media else "").join(pieces).strip()
        system = (
            f"{SYSTEM_OPEN}{item.system.strip()}<|im_end|>\n" if item.system is not None else ""
        )
        ids = self._encode(f"{system}{USER_OPEN}{body}{TURN_CLOSE}{EMBEDDING}")
        count(EMBEDDING)
        self._check(ids, expected)
        if audio_only:
            self._check_audio_text(ids)
        return OmniSequence(
            ids=ids,
            positions=self._positions(ids, grids),
            images=images,
            videos=videos,
            mel=np.concatenate(audio) if audio else None,
        )

    def _encode(self, text: str) -> np.ndarray:
        return np.asarray(
            self._tokenizer.encode(text, add_special_tokens=False).ids, dtype=np.int32
        )

    def _video_text(self, clip: VideoClip, count: Any) -> str:
        t, h, w = clip.block.grid
        tokens = h * w // (self._merge * self._merge)
        groups = "".join(
            f"{TIMESTAMP.format(second)}{VISION_START}{VIDEO_PAD * tokens}{VISION_END}"
            for second in clip.group_seconds
        )
        count(VISION_START, t + 1)
        count(VISION_END, t + 1)
        count(VIDEO_PAD, t * tokens)
        return f"{VISION_START}{groups}{VISION_END}"

    def _audio_text(self, samples: np.ndarray, windows: int, stamped: bool, count: Any) -> str:
        groups = audio_groups(samples, windows, self._config)
        text = "".join(
            f"{TIMESTAMP.format(start) if stamped else ''}{AUDIO_PAD * tokens}"
            for start, tokens in groups
        )
        count(AUDIO_START)
        count(AUDIO_END)
        count(AUDIO_PAD, sum(tokens for _, tokens in groups))
        return f"{AUDIO_START}{text}{AUDIO_END}"

    def _check(self, ids: np.ndarray, expected: dict[str, int]) -> None:
        """The text must not smuggle in tokens that would shift the media placeholders."""
        reserved = {
            self._token_id(t): t
            for t in (
                IMAGE_PAD,
                VIDEO_PAD,
                AUDIO_PAD,
                VISION_START,
                VISION_END,
                AUDIO_START,
                AUDIO_END,
                EMBEDDING,
            )
        }
        found = np.bincount(ids, minlength=max(reserved) + 1)
        for token_id, token in reserved.items():
            if int(found[token_id]) != expected.get(token, 0):
                raise InvalidRequest(f"the input text holds the reserved token {token}")

    def _check_audio_text(self, ids: np.ndarray) -> None:
        audio_id = self._config.audio_token_id
        text_tokens = int((ids != audio_id).sum())
        if text_tokens > AUDIO_TEXT_TOKEN_LIMIT:
            raise InvalidRequest(
                f"text and timestamps of an audio input take {text_tokens} tokens; "
                f"the limit is {AUDIO_TEXT_TOKEN_LIMIT}"
            )

    def _token_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise InvalidRequest(f"the tokenizer has no {token} token")
        return int(token_id)

    def _positions(self, ids: np.ndarray, grids: Sequence[tuple[int, int, int]]) -> np.ndarray:
        """Rope positions: text and audio advance on all axes, image and video tokens carry
        (time, row, column) of their grid, offset by the text before them."""
        length = ids.shape[0]
        positions = np.zeros((3, length), dtype=np.int32)
        visual = np.isin(ids, (self._config.image_token_id, self._config.video_token_id))
        starts = np.flatnonzero(visual & ~np.concatenate([[False], visual[:-1]]))
        if len(starts) != len(grids):
            raise InvalidRequest("media placeholders do not match the media of the input")
        cursor = 0
        next_position = 0
        for start, (t, h, w) in zip(starts, grids, strict=True):
            rows, cols = h // self._merge, w // self._merge
            run = t * rows * cols
            span = int(start) - cursor
            positions[:, cursor:start] = next_position + np.arange(span)
            base = next_position + span
            time_axis = np.repeat(np.arange(t), rows * cols)
            row_axis = np.tile(np.repeat(np.arange(rows), cols), t)
            col_axis = np.tile(np.arange(cols), t * rows)
            positions[:, start : start + run] = base + np.stack([time_axis, row_axis, col_axis])
            next_position = base + max(t, rows, cols)
            cursor = int(start) + run
        positions[:, cursor:] = next_position + np.arange(length - cursor)
        return positions

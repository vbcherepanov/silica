"""Did two voices really speak at the same time? A verdict from the separated streams alone.

SepFormer-style models separate what overlaps and leave what does not: on speech where the
speakers take turns, both outputs carry both voices. So the outputs of a mixture that held
simultaneous speakers are nearly uncorrelated, and the outputs of one that did not are not. The
measured quantity is the normalised correlation of the two streams over 0.5 s frames, taken as
the median over the neighbouring frames in which both streams are active; a stretch of
`MIN_RUN_SECONDS` or more below `MAX_CORRELATION` counts as overlap.

Calibration (36 clips of the sep-bench set: 24 fully overlapped mixtures, 4 partly overlapped,
4 sequential controls, 4 single voices; `test_real_gate_separates_overlap_from_turns` re-checks
ten of them):
the longest run below the threshold was 3.75 s or more on every fully overlapped clip, 3.25 to
3.5 s on partly overlapped ones, at most 2.0 s on sequential ones and at most 1.0 s on single
voices. The set is small and synthetic or read speech, so a brief overlap (a backchannel of under
`MIN_RUN_SECONDS`) is not detected, and the raw statistics are returned beside the verdict.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

FRAME_SECONDS: Final = 0.5
HOP_SECONDS: Final = 0.25
# A stream is active in a frame when its RMS is within this many dB of the louder stream's RMS
# over the whole file; quieter frames carry leakage, not speech.
ACTIVE_DB: Final = -30.0
# Frames either side of a frame whose correlations are medianed with its own (1 s each way).
SMOOTH_FRAMES: Final = 4
MIN_SMOOTH_FRAMES: Final = 2
MAX_CORRELATION: Final = 0.15
MIN_RUN_SECONDS: Final = 2.5
EPSILON: Final = 1e-12

Samples = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class OverlapAnalysis:
    """`detected` is None when the audio is too short or silent to say anything."""

    detected: bool | None
    segments: tuple[tuple[float, float], ...]
    overlap_seconds: float
    both_active_seconds: float
    median_correlation: float | None
    active_seconds: tuple[float, ...]


def _block_sums(values: NDArray[np.float64], block: int) -> NDArray[np.float64]:
    usable = values.size - values.size % block
    return values[:usable].reshape(-1, block).sum(axis=1)


def _frame_sums(values: NDArray[np.float64], block: int) -> NDArray[np.float64]:
    blocks = _block_sums(values, block)
    return blocks[:-1] + blocks[1:]


def _smoothed(values: NDArray[np.float64], active: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Median of `values` over the active frames within SMOOTH_FRAMES of each frame; NaN where
    fewer than MIN_SMOOTH_FRAMES are active."""
    out = np.full(values.size, np.nan)
    for i in range(values.size):
        lo, hi = max(0, i - SMOOTH_FRAMES), i + SMOOTH_FRAMES + 1
        near = values[lo:hi][active[lo:hi]]
        if near.size >= MIN_SMOOTH_FRAMES:
            out[i] = np.median(near)
    return out


def _seconds(flags: NDArray[np.bool_]) -> float:
    """Time covered by the frames that are set: a stretch of k frames spans k + 1 hops."""
    return (int(flags.sum()) + len(_runs(flags))) * HOP_SECONDS


def _runs(flags: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """(first, last) frame of each stretch of True."""
    padded = np.concatenate([[False], flags, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def analyse_overlap(estimates: Samples, sample_rate: int) -> OverlapAnalysis:
    """Statistics and verdict for [speakers, samples] estimates (any common level)."""
    block = int(HOP_SECONDS * sample_rate)
    speakers = estimates.shape[0]
    wide = estimates.astype(np.float64)
    energy = np.stack([_frame_sums(row * row, block) for row in wide])  # [spk, frames]
    frame_len = 2 * block
    overall = np.sqrt((wide * wide).mean(axis=1))
    reference = float(overall.max())
    if energy.shape[1] == 0 or reference <= 0.0:
        return OverlapAnalysis(None, (), 0.0, 0.0, None, (0.0,) * speakers)
    floor = reference * 10.0 ** (ACTIVE_DB / 20.0)
    active = np.sqrt(energy / frame_len) > floor  # [spk, frames]
    flags = np.zeros(energy.shape[1], dtype=bool)
    both_any = np.zeros(energy.shape[1], dtype=bool)
    correlations: list[float] = []
    for first, second in itertools.combinations(range(speakers), 2):
        both = active[first] & active[second]
        cross = _frame_sums(wide[first] * wide[second], block)
        corr = np.abs(cross) / (np.sqrt(energy[first] * energy[second]) + EPSILON)
        flags |= both & (_smoothed(corr, both) < MAX_CORRELATION)
        both_any |= both
        correlations.extend(corr[both].tolist())
    segments = tuple(
        (first * HOP_SECONDS, last * HOP_SECONDS + FRAME_SECONDS)
        for first, last in _runs(flags)
        if (last - first) * HOP_SECONDS + FRAME_SECONDS >= MIN_RUN_SECONDS
    )
    return OverlapAnalysis(
        detected=bool(segments),
        segments=segments,
        overlap_seconds=round(sum(end - start for start, end in segments), 3),
        both_active_seconds=round(_seconds(both_any), 3),
        median_correlation=float(np.median(correlations)) if correlations else None,
        active_seconds=tuple(round(_seconds(row), 3) for row in active),
    )

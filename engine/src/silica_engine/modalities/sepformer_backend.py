"""Run a SepFormer over audio of any length: windows, speaker alignment, cross-fades.

One forward pass takes at most `SepformerConfig.window_samples(budget)` samples (memory and the
positional table decide). Longer audio is cut into equally spaced windows that overlap by about
`OVERLAP_SECONDS`. The model labels its outputs arbitrarily, so before a window is blended in, its
outputs are permuted to the order that correlates best with the previous window over their shared
samples; the overlap is then cross-faded and the weights are normalised, so any two windows that
overlap blend smoothly whatever the spacing.
"""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.capabilities import GPU, MLX
from silica_engine.modalities.separation import sepformer_features
from silica_engine.modalities.sepformer import Sepformer, load_sepformer

# Two seconds is about five words: enough shared speech for the correlation that picks the
# speaker order to be decisive, short enough that few windows are recomputed.
OVERLAP_SECONDS: Final = 2.0
# The overlap never takes more than this share of a window, so the windows keep advancing.
MAX_OVERLAP_SHARE: Final = 0.25
WARM_UP_SECONDS: Final = 1.0
WARM_UP_SEED: Final = 0x5E9
WARM_UP_LEVEL: Final = 0.05
NORM_EPSILON: Final = 1e-12

Samples = NDArray[np.float32]
Checkpoint = Callable[[], None]


def plan_windows(total: int, size: int, overlap: int) -> tuple[int, ...]:
    """Start of each window of `size` samples covering `total`, evenly spaced, each pair of
    neighbours sharing at least `overlap` samples. One window when the audio fits in it."""
    if total <= size:
        return (0,)
    step = size - overlap
    count = math.ceil((total - overlap) / step)
    last = total - size
    return tuple(round(i * last / (count - 1)) for i in range(count))


def best_order(reference: Samples, current: Samples) -> tuple[int, ...]:
    """The permutation of `current`'s speakers (rows) that correlates best with `reference`.

    Both are [speakers, samples] over the same time span. Ties keep the model's own order."""
    speakers = reference.shape[0]
    best = tuple(range(speakers))
    best_score = -math.inf
    for order in itertools.permutations(range(speakers)):
        score = 0.0
        for row, source in enumerate(order):
            a, b = reference[row], current[source]
            score += float(a @ b) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + NORM_EPSILON)
        if score > best_score + NORM_EPSILON:
            best, best_score = order, score
    return best


def _ramp(length: int) -> Samples:
    """Rising weights strictly inside (0, 1): a raised cosine over `length` samples."""
    phase = (np.arange(length, dtype=np.float32) + 0.5) / length
    return (np.sin(0.5 * np.pi * phase) ** 2).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Windowing:
    size: int
    overlap: int


class SepformerBackend:
    def __init__(self, model: Sepformer, window_bytes: int) -> None:
        cfg = model.config
        self._model = model
        self._rate = cfg.sample_rate
        size = cfg.window_samples(window_bytes)
        overlap = min(int(OVERLAP_SECONDS * cfg.sample_rate), int(size * MAX_OVERLAP_SHARE))
        self.windowing = Windowing(size, overlap)
        self.features = sepformer_features(cfg, window_bytes, MLX, GPU)

    @classmethod
    def load(cls, model_dir: Path, window_bytes: int) -> SepformerBackend:
        return cls(load_sepformer(model_dir), window_bytes)

    def warm_up(self) -> None:
        samples = min(int(WARM_UP_SECONDS * self._rate), self.windowing.size)
        noise = np.random.default_rng(WARM_UP_SEED).normal(0.0, WARM_UP_LEVEL, samples)
        self._forward(noise.astype(np.float32))

    def separate(self, audio: Samples, checkpoint: Checkpoint) -> Samples:
        """[speakers, samples] estimates at the model's own level (its scale is arbitrary)."""
        with self._bounded_cache():
            return self._separate(audio, checkpoint)

    @contextlib.contextmanager
    def _bounded_cache(self) -> Iterator[None]:
        """Hold MLX's buffer cache to what a pass reuses; never raise the engine's own limit."""
        cfg = self._model.config
        wanted = cfg.pass_cache_bytes(self.windowing.size)
        previous = mx.set_cache_limit(wanted)
        mx.set_cache_limit(min(previous, wanted))
        try:
            yield
        finally:
            mx.set_cache_limit(previous)

    def _separate(self, audio: Samples, checkpoint: Checkpoint) -> Samples:
        w = self.windowing
        starts = plan_windows(audio.size, w.size, w.overlap)
        if len(starts) == 1:
            checkpoint()
            return self._forward(audio)
        speakers = self._model.config.num_speakers
        total = np.zeros((speakers, audio.size), dtype=np.float32)
        weight = np.zeros(audio.size, dtype=np.float32)
        previous: Samples | None = None
        for index, start in enumerate(starts):
            checkpoint()
            estimate = self._forward(audio[start : start + w.size])
            fade = np.ones(w.size, dtype=np.float32)
            if previous is not None:
                shared = starts[index - 1] + w.size - start
                order = best_order(previous[:, w.size - shared :], estimate[:, :shared])
                estimate = estimate[list(order)]
                fade[:shared] *= _ramp(shared)
            if index + 1 < len(starts):
                shared = start + w.size - starts[index + 1]
                fade[w.size - shared :] *= _ramp(shared)[::-1]
            total[:, start : start + w.size] += estimate * fade
            weight[start : start + w.size] += fade
            previous = estimate
        return total / weight

    def _forward(self, piece: Samples) -> Samples:
        kernel = self._model.config.kernel_size
        padded = piece if piece.size >= kernel else np.pad(piece, (0, kernel - piece.size))
        out = self._model(mx.array(padded)[None])
        mx.eval(out)
        return np.array(out[0].astype(mx.float32))[:, : piece.size]

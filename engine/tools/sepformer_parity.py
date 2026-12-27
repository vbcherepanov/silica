"""Offline tool: compare the MLX SepFormer with the PyTorch reference, and time it.

    uv run python tools/sepformer_parity.py MODEL_DIR REFERENCE_DIR

REFERENCE_DIR holds the .npz files `tools/sepformer_reference.py` wrote. For each, one forward
pass of the MLX network over the whole clip is compared with SpeechBrain's `separate_batch`
output: max absolute difference and SI-SDR of the MLX estimate against the PyTorch one (per
speaker). The pass is timed after a warm-up run, with the peak memory it added.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.sepformer import load_sepformer

EPSILON = 1e-20


def si_sdr(estimate: NDArray[np.float32], target: NDArray[np.float32]) -> float:
    """Scale-invariant signal-to-distortion ratio of `estimate` against `target`, in dB."""
    estimate = estimate - estimate.mean()
    target = target - target.mean()
    projection = (estimate @ target) / (target @ target + EPSILON) * target
    noise = estimate - projection
    return float(10 * np.log10((projection @ projection) / (noise @ noise + EPSILON) + EPSILON))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args(argv)
    model = load_sepformer(args.model)
    sys.stdout.write("clip seconds max_abs_diff si_sdr_spk0 si_sdr_spk1 s_per_s peak_mb\n")
    for path in sorted(args.reference.glob("*.npz")):
        data = np.load(path)
        mixture, reference = data["mixture"], data["estimates"]
        wave = mx.array(mixture)[None]
        mx.eval(model(wave))
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        started = time.perf_counter()
        estimate = model(wave)
        mx.eval(estimate)
        elapsed = time.perf_counter() - started
        peak = (mx.get_peak_memory() - base) / 1e6
        got = np.array(estimate[0].astype(mx.float32))
        seconds = mixture.size / int(data["sample_rate"])
        sdr = [si_sdr(got[i], reference[i]) for i in range(reference.shape[0])]
        sys.stdout.write(
            f"{path.stem} {seconds:.2f} {np.abs(got - reference).max():.2e} "
            f"{sdr[0]:.1f} {sdr[1]:.1f} {elapsed / seconds:.3f} {peak:.0f}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

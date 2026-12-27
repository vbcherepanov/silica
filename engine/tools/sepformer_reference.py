"""Offline tool: run the original SpeechBrain SepFormer (PyTorch, CPU, float32) on WAV files.

Needs the SpeechBrain environment (not the engine's). It writes one .npz per input with the
mixture and the two estimates exactly as `separate_batch` returns them, for
`tools/sepformer_parity.py` to compare against.

    python sepformer_reference.py CKPT_DIR OUT_DIR clip1.wav [clip2.wav ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile
import torch
from speechbrain.inference.separation import SepformerSeparation


def main(argv: list[str]) -> int:
    ckpt, out, *clips = argv
    model = SepformerSeparation.from_hparams(source=ckpt, savedir=ckpt, run_opts={"device": "cpu"})
    Path(out).mkdir(parents=True, exist_ok=True)
    for clip in clips:
        samples, rate = soundfile.read(clip, dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        with torch.no_grad():
            estimate = model.separate_batch(torch.from_numpy(samples)[None])[0]  # [T, spk]
        np.savez(
            Path(out) / (Path(clip).stem + ".npz"),
            mixture=samples,
            estimates=estimate.numpy().T,
            sample_rate=rate,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

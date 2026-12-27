"""Configuration and memory arithmetic of the SepFormer kind; imports neither MLX nor NumPy.

The probe reads this to say what a model needs before anything is loaded, and the runtime reads
the same numbers to size its windows, so the two cannot drift apart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

MODEL_TYPE: Final = "sepformer"
WEIGHTS_FILE: Final = "model.safetensors"
# MLX's fused attention kernel does not take the 32-wide heads of this model, so the scores of a
# call are materialised: B * heads * L * L values. Calls whose scores would exceed this budget
# run on slices of the batch, each evaluated before the next starts.
SCORE_BUDGET_BYTES: Final = 128 * 1024 * 1024
# Working memory of a pass, in tensors of one encoder frame (`channels` wide) per overlapped
# frame: the chunks overlap by half, so every frame is held twice, with the feed-forward hidden
# layer (`ffn_dim` wide) and this many `channels`-wide tensors alive at the peak. Measured on
# whamr16k in float32 (peak of MLX's active memory over windows of 10, 16 and 19 s): 64 MB per
# second of audio, which these two numbers reproduce.
OVERLAP_COPIES: Final = 2
LIVE_WIDTHS: Final = 12
# MLX keeps the buffers a pass frees for the next one; without it each pass pays for allocating
# them again (twice the time, measured), so the cache is held to one pass's worth.
CACHE_COPIES: Final = 1
FLOAT_BYTES: Final = {"float32": 4, "float16": 2, "bfloat16": 2}
DEFAULT_DTYPE: Final = "float32"


class SepformerConfigError(ValueError):
    """config.json does not describe a SepFormer this module can build."""


@dataclass(frozen=True, slots=True)
class SepformerConfig:
    sample_rate: int
    num_speakers: int
    kernel_size: int
    channels: int
    chunk_size: int
    num_blocks: int
    num_layers: int
    num_heads: int
    ffn_dim: int
    max_positions: int
    layer_norm_eps: float
    group_norm_eps: float
    dtype: str = DEFAULT_DTYPE
    license: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        positive = {
            "sample_rate": self.sample_rate,
            "num_speakers": self.num_speakers,
            "kernel_size": self.kernel_size,
            "channels": self.channels,
            "chunk_size": self.chunk_size,
            "num_blocks": self.num_blocks,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "max_positions": self.max_positions,
        }
        for name, value in positive.items():
            if value <= 0:
                raise SepformerConfigError(f"{name} must be positive, got {value}")
        if self.kernel_size % 2:
            raise SepformerConfigError("kernel_size must be even (the stride is half of it)")
        if self.chunk_size % 2:
            raise SepformerConfigError("chunk_size must be even (chunks overlap by half)")
        if self.dtype not in FLOAT_BYTES:
            raise SepformerConfigError(f"dtype must be one of {sorted(FLOAT_BYTES)}")
        if self.channels % self.num_heads or self.channels % 2:
            raise SepformerConfigError("channels must be even and divisible by num_heads")

    @property
    def stride(self) -> int:
        return self.kernel_size // 2

    @property
    def hop(self) -> int:
        """Encoder frames between the starts of two neighbouring chunks."""
        return self.chunk_size // 2

    @property
    def max_frames(self) -> int:
        """Encoder frames one pass holds. The inter transformer sees one position per chunk, and
        L frames make 2 * (floor((L + hop) / chunk) + 1) chunks (the grid always has room for at
        least one padding frame), which must not pass the positional table."""
        return (self.max_positions // 2) * self.chunk_size - self.hop - 1

    @property
    def max_samples(self) -> int:
        """Longest input one forward pass accepts (the positional table ends there)."""
        return (self.max_frames - 1) * self.stride + self.kernel_size

    @property
    def itemsize(self) -> int:
        return FLOAT_BYTES[self.dtype]

    def working_bytes(self, samples: int) -> int:
        """Memory a pass over `samples` of audio holds on top of the weights."""
        frames = samples / self.stride
        live = self.ffn_dim + LIVE_WIDTHS * self.channels
        return int(frames * OVERLAP_COPIES * live * self.itemsize) + SCORE_BUDGET_BYTES

    def footprint_bytes(self, samples: int) -> int:
        """What a pass over `samples` costs the process: its working memory and the buffer cache
        kept beside it (`pass_cache_bytes`)."""
        return self.working_bytes(samples) + self.pass_cache_bytes(samples)

    def pass_cache_bytes(self, samples: int) -> int:
        return CACHE_COPIES * self.working_bytes(samples)

    def window_samples(self, budget_bytes: int) -> int:
        """The longest pass whose working memory fits `budget_bytes`, and the positional table."""
        per_sample = OVERLAP_COPIES * (self.ffn_dim + LIVE_WIDTHS * self.channels) * self.itemsize
        fitting = int((budget_bytes - SCORE_BUDGET_BYTES) * self.stride // per_sample)
        window = min(fitting, self.max_samples)
        window -= window % self.stride
        if window < self.min_samples:
            raise SepformerConfigError(
                f"a working budget of {budget_bytes} bytes holds less than one chunk of audio"
            )
        return window

    @property
    def min_samples(self) -> int:
        """Shortest pass: one chunk of encoder frames."""
        return (self.chunk_size - 1) * self.stride + self.kernel_size

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SepformerConfig:
        if raw.get("model_type") != MODEL_TYPE:
            raise SepformerConfigError(f"model_type is {raw.get('model_type')!r}, not sepformer")
        try:
            return cls(
                sample_rate=int(raw["sample_rate"]),
                num_speakers=int(raw["num_speakers"]),
                kernel_size=int(raw["encoder_kernel_size"]),
                channels=int(raw["channels"]),
                chunk_size=int(raw["chunk_size"]),
                num_blocks=int(raw["num_blocks"]),
                num_layers=int(raw["num_transformer_layers"]),
                num_heads=int(raw["num_heads"]),
                ffn_dim=int(raw["ffn_dim"]),
                max_positions=int(raw["max_positions"]),
                layer_norm_eps=float(raw["layer_norm_eps"]),
                group_norm_eps=float(raw["group_norm_eps"]),
                dtype=str(raw.get("torch_dtype", DEFAULT_DTYPE)),
                license=str(raw.get("license", "")),
                source=str(raw.get("source", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SepformerConfigError(f"config.json is incomplete or malformed: {exc!r}") from exc

    @classmethod
    def from_folder(cls, model_dir: Path) -> SepformerConfig:
        try:
            raw = json.loads((model_dir / "config.json").read_text())
        except (OSError, ValueError) as exc:
            raise SepformerConfigError(f"cannot read {model_dir}/config.json: {exc}") from exc
        if not isinstance(raw, dict):
            raise SepformerConfigError(f"{model_dir}/config.json is not a JSON object")
        return cls.from_dict(raw)

"""The dtype a model computes in: its checkpoint's own, or float16 when this chip runs it faster.

Checkpoints are mostly bfloat16. Chips without native bfloat16 (M1, M2) run a bfloat16 matmul
about a third slower than the same float16 one, which is what a long prefill spends its time on.
`auto` measures that on the chip at load, a few milliseconds, instead of looking up its name.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any, Final

from silica_engine import log

if TYPE_CHECKING:
    import mlx.core as mx

AUTO: Final = "auto"
FLOAT16: Final = "float16"
NATIVE: Final = "native"
MODES: Final = (AUTO, FLOAT16, NATIVE)

# The matmul a 4-bit model runs most of its prefill in: one MLP projection of a 256-token chunk,
# quantised weights and scales in the dtype under test.
PROBE_QUANT_BITS: Final = 4
PROBE_QUANT_GROUP: Final = 64
PROBE_ROWS: Final = 256
PROBE_INNER: Final = 2560
PROBE_COLUMNS: Final = 9728
PROBE_WARMUP: Final = 2
PROBE_REPEATS: Final = 7
# float16 must beat the native dtype by this much to be chosen: noise stays below it.
MIN_GAIN: Final = 0.10
CACHE_TAG_FLOAT16: Final = "-fp16"


def _best_ms(run: Callable[[], Any]) -> float:
    import mlx.core as mx  # noqa: PLC0415 - see _matmul_ms

    for _ in range(PROBE_WARMUP):
        mx.eval(run())
    times: list[float] = []
    for _ in range(PROBE_REPEATS):
        started = time.perf_counter()
        mx.eval(run())
        times.append(time.perf_counter() - started)
    return min(times) * 1000.0


def _matmul_ms(dtype: mx.Dtype) -> float:
    import mlx.core as mx  # noqa: PLC0415 - the config module imports this one; MLX stays out of probes

    x = mx.random.normal((PROBE_ROWS, PROBE_INNER)).astype(dtype)
    weight = mx.random.normal((PROBE_COLUMNS, PROBE_INNER))
    packed, scales, biases = mx.quantize(
        weight, group_size=PROBE_QUANT_GROUP, bits=PROBE_QUANT_BITS
    )
    scales, biases = scales.astype(dtype), biases.astype(dtype)
    mx.eval(x, packed, scales, biases)
    return _best_ms(
        lambda: mx.quantized_matmul(
            x,
            packed,
            scales,
            biases,
            transpose=True,
            group_size=PROBE_QUANT_GROUP,
            bits=PROBE_QUANT_BITS,
        )
    )


@cache
def float16_wins() -> bool:
    """Whether a float16 matmul beats a bfloat16 one by MIN_GAIN on this chip (measured once)."""
    import mlx.core as mx  # noqa: PLC0415 - see _matmul_ms

    bfloat16_ms = _matmul_ms(mx.bfloat16)
    float16_ms = _matmul_ms(mx.float16)
    wins = float16_ms < bfloat16_ms * (1.0 - MIN_GAIN)
    log.get("compute_dtype").info(
        "matmul_probe",
        bfloat16_ms=round(bfloat16_ms, 3),
        float16_ms=round(float16_ms, 3),
        float16_wins=wins,
    )
    return wins


def resolve(mode: str) -> str:
    """`float16` or `native`, whatever `mode` (one of MODES) asks for."""
    if mode == AUTO:
        return FLOAT16 if float16_wins() else NATIVE
    return mode


def cache_tag(mode: str) -> str:
    """A suffix for the names of caches written by a model, so one computed in another dtype
    never reads them: its keys and values differ in the last bits."""
    return CACHE_TAG_FLOAT16 if resolve(mode) == FLOAT16 else ""


def native_dtype(model: Any) -> mx.Dtype | None:
    """The floating dtype most of the model's parameters have (the quantised weights excluded)."""
    import mlx.core as mx  # noqa: PLC0415 - see _matmul_ms
    from mlx.utils import tree_flatten  # noqa: PLC0415

    sizes: dict[mx.Dtype, int] = {}
    for _, value in tree_flatten(model.parameters()):
        if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
            sizes[value.dtype] = sizes.get(value.dtype, 0) + value.nbytes
    return max(sizes, key=lambda dtype: sizes[dtype], default=None)


def apply(model: Any, mode: str, kind: str) -> str:
    """Convert the model's floating parameters to float16 if `mode` asks and it pays; returns
    what the model computes in afterwards (`float16` or `native`). Logged once per call."""
    import mlx.core as mx  # noqa: PLC0415 - see _matmul_ms

    chosen = resolve(mode)
    before = native_dtype(model)
    if chosen == FLOAT16 and before is not None and before != mx.float16:
        model.set_dtype(mx.float16)
        applied = FLOAT16
    else:
        applied = NATIVE
    log.get("compute_dtype").info(
        "compute_dtype",
        kind=kind,
        requested=mode,
        applied=applied,
        checkpoint_dtype=str(before).rsplit(".", maxsplit=1)[-1],
    )
    return applied

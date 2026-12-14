"""Applying a token bit mask to a batch of logits on the GPU."""

from __future__ import annotations

from typing import Any, Final

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

BITS_PER_WORD: Final = 32
THREADGROUP_WIDTH: Final = 256

_SOURCE: Final = """
    uint row = thread_position_in_grid.y;
    uint col = thread_position_in_grid.x;
    uint vocab = logits_shape[1];
    uint words = bits_shape[1];
    uint word = col >> 5;
    bool allowed = word < words && ((bits[row * words + word] >> (col & 31u)) & 1u) != 0u;
    out[row * vocab + col] = allowed ? logits[row * vocab + col] : static_cast<T>(-INFINITY);
"""

_kernel: Any = None


def words_for(vocab_size: int) -> int:
    """Number of 32-bit words in a mask over `vocab_size` tokens."""
    return (vocab_size + BITS_PER_WORD - 1) // BITS_PER_WORD


def allowed_everything(rows: int, vocab_size: int) -> NDArray[np.int32]:
    """A mask that lets every token through, one row per sequence in the batch."""
    return np.full((rows, words_for(vocab_size)), -1, dtype=np.int32)


def apply_bitmask(logits: mx.array, bits: NDArray[np.int32]) -> mx.array:
    """`logits` of shape (rows, vocab) with every token whose mask bit is 0 set to -inf.

    A row of all ones is returned unchanged, bit for bit, so sequences that are not constrained
    share the call with the ones that are.
    """
    global _kernel  # noqa: PLW0603 - the compiled kernel is built once, on first use
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="silica_apply_token_bitmask",
            input_names=["logits", "bits"],
            output_names=["out"],
            source=_SOURCE,
        )
    rows, vocab = logits.shape
    if bits.shape != (rows, words_for(vocab)):
        raise ValueError(f"mask shape {bits.shape} does not fit logits {logits.shape}")
    (masked,) = _kernel(
        inputs=[logits, mx.array(bits.view(np.uint32))],
        template=[("T", logits.dtype)],
        grid=(vocab, rows, 1),
        threadgroup=(THREADGROUP_WIDTH, 1, 1),
        output_shapes=[logits.shape],
        output_dtypes=[logits.dtype],
    )
    return masked  # type: ignore[no-any-return]

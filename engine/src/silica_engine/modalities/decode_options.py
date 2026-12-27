"""Values of the engine options that tune the forward pass of a decode step. No MLX here."""

from __future__ import annotations

from typing import Final

# Run the single-token step and the MTP verify pass on the merged weights the prompt fast path
# built (router and shared gate, gate and up, the GatedDeltaNet projections), with the fused MoE
# glue. Needs the fast path; checked against the stock forward at load.
DEFAULT_FAST_PATH_DECODE: Final = True
# Run the hyper-connections of a decode or verify pass as two Metal kernels instead of eight small
# ops. Independent of the switch above; checked connection by connection against the stock ops at
# load (see `fastpath.qwen4.decode.enable_fused_hyper`).
DEFAULT_FAST_PATH_HYPER: Final = True
# `auto` is a stride of one layer, which is mlx-vlm's own behaviour, until a measurement on the
# real model picks a better one.
AUTO_EVAL_STRIDE: Final = 1
MIN_EVAL_STRIDE: Final = 1

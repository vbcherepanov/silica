"""Tiny random models of ordinary architectures, optionally quantized."""

from __future__ import annotations

import importlib
from typing import Any, Final

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

HIDDEN: Final = 128
VOCAB: Final = 256
LAYERS: Final = 3
GROUP_SIZE: Final = 64

_COMMON: Final[dict[str, Any]] = {
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "rms_norm_eps": 1e-5,
    "vocab_size": VOCAB,
    "max_position_embeddings": 512,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
}

ARCHITECTURES: Final[dict[str, dict[str, Any]]] = {
    "llama": {},
    "qwen2": {},
    "qwen3": {},
    "gemma2": {"query_pre_attn_scalar": 32, "attn_logit_softcapping": 50.0},
    "gemma3_text": {"query_pre_attn_scalar": 32, "sliding_window": 16, "sliding_window_pattern": 2},
    "phi3": {},
    "mixtral": {"num_local_experts": 8, "num_experts_per_tok": 2},
    "qwen3_moe": {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
    },
}


def build_model(
    name: str,
    *,
    bits: int | None = 4,
    seed: int = 0,
    dtype: mx.Dtype = mx.bfloat16,
    layers: int = LAYERS,
) -> Any:
    module = importlib.import_module(f"mlx_lm.models.{name}")
    config = {"model_type": name, **_COMMON, **ARCHITECTURES[name], "num_hidden_layers": layers}
    args = module.ModelArgs.from_dict(config)
    mx.random.seed(seed)
    model = module.Model(args)
    model.set_dtype(dtype)
    if bits is not None:
        nn.quantize(model, group_size=GROUP_SIZE, bits=bits)
    mx.eval(model.parameters())
    model.eval()
    return model


def pair(name: str, **kwargs: Any) -> tuple[Any, Any]:
    """Two models with identical weights: the first stays stock, the second gets accelerated."""
    stock = build_model(name, **kwargs)
    other = build_model(name, seed=1, **kwargs)
    other.load_weights(list(tree_flatten(stock.parameters())))
    mx.eval(other.parameters())
    return stock, other


def parameter_bytes(model: Any) -> int:
    return sum(
        value.nbytes for _, value in tree_flatten(model.parameters()) if isinstance(value, mx.array)
    )

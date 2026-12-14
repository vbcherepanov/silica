"""Tiny random qwen3_5 / qwen3_5_moe models, quantized the way the real checkpoints are."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map_with_path
from mlx_lm.models import qwen3_5
from mlx_lm.utils import quantize_model

HIDDEN = 128
VOCAB = 256
LAYERS = 4
HEAD_DIM = 64
LINEAR_HEAD_DIM = 128
NUM_EXPERTS = 16
TOP_K = 4
EXPERT_DIM = 64
BITS = 5
GROUP_SIZE = 64


def text_config(
    model_type: str,
    layers: int,
    hidden: int = HIDDEN,
    expert_dim: int = EXPERT_DIM,
    experts: int = NUM_EXPERTS,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "model_type": model_type,
        "hidden_size": hidden,
        "intermediate_size": 192,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": LINEAR_HEAD_DIM,
        "linear_value_head_dim": LINEAR_HEAD_DIM,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
    }
    if model_type == "qwen3_5_moe":
        config.update(
            num_experts=experts,
            num_experts_per_tok=TOP_K,
            moe_intermediate_size=expert_dim,
            shared_expert_intermediate_size=expert_dim,
        )
    return config


def build_model(
    model_type: str = "qwen3_5_moe",
    *,
    seed: int = 0,
    layers: int = LAYERS,
    quantize: bool = True,
    dtype: mx.Dtype = mx.float32,
    hidden: int = HIDDEN,
    expert_dim: int = EXPERT_DIM,
    experts: int = NUM_EXPERTS,
) -> Any:
    mx.random.seed(seed)
    args = qwen3_5.ModelArgs.from_dict(
        {
            "model_type": model_type,
            "text_config": text_config(model_type, layers, hidden, expert_dim, experts),
        }
    )
    model = qwen3_5.Model(args)

    def jitter(path: str, value: mx.array) -> mx.array:
        if value.ndim == 1 and mx.issubdtype(value.dtype, mx.floating):
            return value + 0.3 * mx.random.normal(value.shape)
        return value

    model.update(tree_map_with_path(jitter, model.parameters()))
    if quantize:
        quantize_model(model, {}, GROUP_SIZE, BITS)
    if dtype != mx.float32:
        model.set_dtype(dtype)
    mx.eval(model.parameters())
    model.eval()
    return model


def clone_weights(source: Any, target: Any) -> None:
    target.load_weights(list(tree_flatten(source.parameters())))
    mx.eval(target.parameters())


def parameter_bytes(model: Any) -> int:
    return sum(
        value.nbytes for _, value in tree_flatten(model.parameters()) if isinstance(value, mx.array)
    )


def new_pair(model_type: str, **kwargs: Any) -> tuple[Any, Any]:
    """Two models with identical weights: the first stays stock, the second gets accelerated."""
    stock = build_model(model_type, **kwargs)
    other = build_model(model_type, seed=1, **kwargs)
    clone_weights(stock, other)
    return stock, other

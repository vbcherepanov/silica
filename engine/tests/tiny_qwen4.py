"""A tiny random Qwen4 built in memory through mlx-vlm, optionally quantized like a checkpoint."""

from __future__ import annotations

import json
from typing import Any

import mlx.core as mx
from mlx import nn

GROUP_SIZE = 64
GATE_BITS = 8
EXPERTS = 32
TEXT: dict[str, Any] = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "num_experts": EXPERTS,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "vocab_size": 256,
    "full_attention_interval": 4,
    "hc_count": 2,
    "hc_lowrank": 64,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [2],
    "ple_embed_dim": 512,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 4,
    "ngram_vocab_size_base": 100,
    "make_ngram_vocab_size_divisible_by": 64,
    "split_ngram_parts": 4,
    "eos_token_id": 0,
    "output_gate_type": "sigmoid",
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
    },
}
VISION: dict[str, Any] = {
    "model_type": "qwen4_moe_vision",
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 64,
    "out_hidden_size": 64,
    "num_heads": 2,
    "patch_size": 16,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [],
}
TABLE_PATH = ".ple.ple_embedding.ngram_embedding."


def config(**text: Any) -> dict[str, Any]:
    return {
        "model_type": "qwen4_moe",
        "text_config": {**TEXT, **text},
        "vision_config": VISION,
        "tie_word_embeddings": False,
        "eos_token_id": 0,
    }


def _predicate(path: str, module: Any) -> bool | dict[str, Any]:
    if TABLE_PATH in f".{path}." or not hasattr(module, "to_quantized"):
        return False
    if path.endswith(("mlp.gate", "shared_expert_gate")):
        return {"group_size": GROUP_SIZE, "bits": GATE_BITS, "mode": "affine"}
    return True


def build(*, quantized: bool, dtype: mx.Dtype = mx.float32, **text: Any) -> Any:
    """The model, seeded; `quantized` makes it 4-bit with 8-bit routers, as the checkpoints are."""
    from mlx_vlm.models import qwen4_moe  # noqa: PLC0415

    mx.random.seed(0)
    model = qwen4_moe.Model(qwen4_moe.ModelConfig.from_dict(json.loads(json.dumps(config(**text)))))
    model.set_dtype(dtype)
    if quantized:
        nn.quantize(model, group_size=GROUP_SIZE, bits=4, class_predicate=_predicate)
    mx.eval(model.parameters())
    return model

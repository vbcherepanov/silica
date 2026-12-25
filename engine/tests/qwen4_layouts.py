"""A tiny Qwen4 checkpoint written in the layout of mlx-vlm and in the layout of mlx-lm.

The mlx-lm layout here is SYNTHETIC. No mlx-lm conversion of a real Qwen4 checkpoint was at hand,
so it is made by the inverse of what mlx-vlm 0.8.5's `_from_mlx_lm_layout` and
`_bind_per_head_ngram_tables` do, as read from that source:

* the `language_model.` prefix of the text tensors is dropped, `vision_tower.` goes under `model.`;
* the n-gram table is cut into one tensor per hash head, sized by the head's prime, and the rows of
  the padding after the last head are dropped;
* `block_inject_weight` is joined below `input_mix_weight_down` (rows: down first, then inject);
* the norms of `FOLDED_NORMS` are stored as `1 + w`;
* the hash constants of the n-gram layers are not stored.

If the real files differ from that reading, these tests still pass; see the report that came with
them for what could not be confirmed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import tiny_qwen4
from mlx import nn
from mlx.utils import tree_flatten

from silica_engine.modalities import ngram_table, qwen4_layout

# Written out here and not taken from the adapter, so that a wrong constant there is caught.
NORM_FOLD = 1.0
FOLDED_NORM_SUFFIXES = (
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
)
GROUP_SIZE = 64
BITS = 4
WIDE_BITS = 8
NORM_STEP = 64
NORM_RANGE = 0.5
PLE_LAYER = 1
FILES = 2
CONSTANT_SUFFIXES = tuple(f".{name}" for name in qwen4_layout.NGRAM_CONSTANTS)
WIDE_SUFFIXES = (
    "mlp.gate",
    "mlp.shared_expert_gate",
    qwen4_layout.JOINED_DOWN,
    qwen4_layout.JOINED_INJECT,
)
TABLE_MODULE = f"model.layers.{PLE_LAYER}.ple.ple_embedding"


@dataclass(frozen=True, slots=True)
class Pair:
    """The same weights in both layouts."""

    vlm: Path
    lm: Path
    tensors: dict[str, mx.array]
    config: dict[str, Any]
    head_sizes: tuple[int, ...]
    heads: dict[str, mx.array]

    @property
    def rows(self) -> int:
        return sum(self.head_sizes)


def _wide(path: str) -> bool:
    return path.endswith(WIDE_SUFFIXES)


def _predicate(everything: bool) -> Any:
    def predicate(path: str, module: Any) -> bool | dict[str, Any]:
        if not hasattr(module, "to_quantized"):
            return False
        table = ngram_table.MARKER in f".{path}."
        if not everything and not table:
            return False
        if everything and _wide(path):
            return {"group_size": GROUP_SIZE, "bits": WIDE_BITS, "mode": "affine"}
        return True

    return predicate


def _dyadic_norm(key: str, value: mx.array) -> mx.array:
    """Norm weights of multiples of 1/64, so that `1 + w` is exact in bfloat16."""
    noise = mx.random.uniform(-NORM_RANGE, NORM_RANGE, value.shape, key=mx.random.key(len(key)))
    return (mx.round(noise * NORM_STEP) / NORM_STEP).astype(value.dtype)


def _quantization(everything: bool, tensors: dict[str, mx.array], *, lm: bool) -> dict[str, Any]:
    """The config's `quantization`: one setting and, with everything quantised, per-path ones."""
    common: dict[str, Any] = {"group_size": GROUP_SIZE, "bits": BITS, "mode": "affine"}
    if not everything:
        return common
    wide = {"group_size": GROUP_SIZE, "bits": WIDE_BITS, "mode": "affine"}
    paths = {key.rpartition(".")[0] for key in tensors if key.endswith(".scales")}
    for path in sorted(paths):
        if not _wide(path):
            continue
        # The config of an mlx-lm conversion names the joined tensor under one path only.
        if lm and path.endswith(qwen4_layout.JOINED_INJECT):
            continue
        common[path.removeprefix(qwen4_layout.LANGUAGE_PREFIX) if lm else path] = wide
    return common


def _stored(key: str, value: mx.array, tensors: dict[str, mx.array]) -> mx.array:
    """What mlx-lm stores for the tensor `key`: joined with its sibling, or with the norm folded."""
    inject = key.replace(qwen4_layout.JOINED_DOWN, qwen4_layout.JOINED_INJECT)
    if f".{qwen4_layout.JOINED_DOWN}." in key and inject in tensors:
        return mx.concatenate([value, tensors[inject]], axis=0)
    if key.endswith(FOLDED_NORM_SUFFIXES):
        return value + NORM_FOLD
    return value


def to_mlx_lm(tensors: dict[str, mx.array], head_sizes: tuple[int, ...]) -> dict[str, mx.array]:
    """The tensors of an mlx-vlm checkpoint as mlx-lm lays them out (see the module docstring)."""
    out: dict[str, mx.array] = {}
    heads_prefix = f"{qwen4_layout.LANGUAGE_PREFIX}{TABLE_MODULE}.ngram_embedding.shards."
    for key, value in tensors.items():
        if key.endswith(CONSTANT_SUFFIXES) or key.startswith(heads_prefix):
            continue
        if key.startswith("vision_tower."):
            out[f"model.{key}"] = value
            continue
        if f".{qwen4_layout.JOINED_INJECT}." in key:
            continue
        out[key.removeprefix(qwen4_layout.LANGUAGE_PREFIX)] = _stored(key, value, tensors)
    shard_count = sum(
        1 for key in tensors if key.startswith(heads_prefix) and key.endswith(".weight")
    )
    for part in qwen4_layout.QUANTIZED_PARTS:
        pieces = [tensors.get(f"{heads_prefix}{i}.{part}") for i in range(shard_count)]
        if any(piece is None for piece in pieces):
            continue
        joined = mx.concatenate([piece for piece in pieces if piece is not None], axis=0)
        start = 0
        for head, size in enumerate(head_sizes):
            out[f"{TABLE_MODULE}.ngram_embedding.{head}.{part}"] = joined[start : start + size]
            start += size
    return out


def _save(folder: Path, tensors: dict[str, mx.array], config: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, mx.array]] = {}
    weight_map: dict[str, str] = {}
    for index, (key, value) in enumerate(sorted(tensors.items())):
        file = f"model-{index % FILES}.safetensors"
        files.setdefault(file, {})[key] = value
        weight_map[key] = file
    for file, part in files.items():
        mx.save_safetensors(str(folder / file), part)
    (folder / ngram_table.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))
    (folder / "config.json").write_text(json.dumps(config))


def make_pair(root: Path, *, everything: bool, dtype: mx.Dtype = mx.bfloat16) -> Pair:
    """Build the tiny model, quantise all of it or only the n-gram table, write both layouts."""
    model = tiny_qwen4.build(quantized=False, dtype=dtype)
    nn.quantize(model, group_size=GROUP_SIZE, bits=BITS, class_predicate=_predicate(everything))
    mx.eval(model.parameters())
    tensors = dict(tree_flatten(model.parameters()))
    for key, value in tensors.items():
        if key.endswith(FOLDED_NORM_SUFFIXES):
            tensors[key] = _dyadic_norm(key, value)
    embedding = model.language_model.model.layers[PLE_LAYER].ple.ple_embedding
    head_sizes = tuple(int(size) for size in embedding.ngram_heads_vocab_sizes.tolist())
    base = tiny_qwen4.config()
    vlm_config = {**base, "quantization": _quantization(everything, tensors, lm=False)}
    lm_tensors = to_mlx_lm(tensors, head_sizes)
    lm_config = {**base, "quantization": _quantization(everything, tensors, lm=True)}
    own = {"group_size": GROUP_SIZE, "bits": BITS, "mode": "affine"}
    for head in range(len(head_sizes)):
        lm_config["quantization"][f"{TABLE_MODULE}.ngram_embedding.{head}"] = own
    heads = {key: value for key, value in lm_tensors.items() if ngram_table.is_table_tensor(key)}
    _save(root / "vlm", tensors, vlm_config)
    _save(root / "lm", lm_tensors, lm_config)
    return Pair(root / "vlm", root / "lm", tensors, vlm_config, head_sizes, heads)

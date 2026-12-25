"""Qwen4 checkpoints converted with mlx-lm, loaded by mlx-vlm 0.8.4.

mlx-lm and mlx-vlm store the same Qwen4 weights differently. mlx-vlm 0.8.5 reads both layouts in
`Model.sanitize`; 0.8.4, which Silica pins, reads only its own. This module does what 0.8.5 does
(`_from_mlx_lm_layout`, `_bind_per_head_ngram_tables`, `quantization_path_aliases`) around 0.8.4's
`sanitize`, so that the pin does not decide which conversions load:

* names: no `language_model.` prefix, the n-gram table split by hash head (`ngram_embedding.N`),
  vision tensors under `model.vision_tower.`;
* norms stored as `1 + w`, where mlx-vlm keeps `w` and adds the 1 itself, in float32;
* `input_mix_weight_down` and `block_inject_weight` stored as one tensor, joined by rows;
* the hash constants of the n-gram layers, which mlx-lm validates and does not store;
* the quantisation parameters, which the config names by the mlx-lm module paths.

`detect` and `checkpoint_names` read file names and headers only, so the probe may call them;
`loading` is the part that touches mlx-vlm. Tensors are converted one at a time, and the few that
are computed (norms, the halves of a joined tensor) are evaluated at once, so that the source
tensor is released before the next is read and the peak stays one tensor above a plain load.
"""

from __future__ import annotations

import contextlib
import json
import re
import struct
from collections.abc import Callable, Iterable, Iterator
from enum import StrEnum
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    import mlx.core as mx

MODEL_TYPES: Final = frozenset({"qwen4_moe", "qwen4_exp"})
INDEX_FILE: Final = "model.safetensors.index.json"
SAFETENSORS_SUFFIX: Final = ".safetensors"
IGNORED_FILES: Final = frozenset({"consolidated.safetensors"})
_LENGTH_BYTES: Final = 8
MAX_HEADER_BYTES: Final = 256 * 1024 * 1024
METADATA_KEY: Final = "__metadata__"

LAYERS_PREFIX: Final = "model.layers."
LANGUAGE_PREFIXES: Final = ("language_model.", "model.language_model.")
# Names that only the layout of mlx-vlm (or the original) has.
FOREIGN_MARKERS: Final = (".block_inject_weight.", ".mlp.experts.", ".ngram_embedding.shard_")
LM_VISION_PREFIX: Final = "model.vision_tower."
VISION_PREFIXES: Final = ("vision_tower.", "model.visual.")
LANGUAGE_ROOT: Final = "language_model"
LANGUAGE_PREFIX: Final = LANGUAGE_ROOT + "."
TOP_LEVEL_PREFIXES: Final = ("model.", "lm_head.")
HEAD_NAME: Final = re.compile(r"\.ngram_embedding\.(\d+)(?=\.)")
HEAD_NAME_REPLACEMENT: Final = r".ngram_embedding.shards.\1"
# Norms stored as `1 + w`; `linear_attn.norm.weight` is not folded.
FOLDED_NORMS: Final = (
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
)
NORM_OFFSET: Final = 1.0
JOINED_DOWN: Final = "input_mix_weight_down"
JOINED_INJECT: Final = "block_inject_weight"
QUANTIZED_PARTS: Final = ("weight", "scales", "biases")
NGRAM_CONSTANTS: Final = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
PLE_EMBEDDING: Final = "ple_embedding"
HEAD_SHARDS: Final = ".ngram_embedding.shards."
HEAD_CONFIG_KEY: Final = ".ngram_embedding."
LM_HEAD: Final = "lm_head"
LAYOUTS_SUPPORTED: Final = "mlx-vlm and mlx-lm"


class Layout(StrEnum):
    """Which converter made the checkpoint."""

    MLX_VLM = "mlx-vlm"
    MLX_LM = "mlx-lm"


def is_mlx_lm_layout(names: Iterable[str]) -> bool:
    """Whether tensor names are those of mlx-lm's Qwen4 conversion.

    The names have the text model at the top (`model.layers.`), nothing under `language_model.`,
    and none of the markers of the other layouts.
    """
    seen = list(names)
    return (
        any(name.startswith(LAYERS_PREFIX) for name in seen)
        and not any(name.startswith(LANGUAGE_PREFIXES) for name in seen)
        and not any(marker in name for name in seen for marker in FOREIGN_MARKERS)
    )


def detect(names: Iterable[str]) -> Layout:
    """The layout of a checkpoint with these tensor names; everything else is mlx-vlm's to read."""
    return Layout.MLX_LM if is_mlx_lm_layout(names) else Layout.MLX_VLM


def _header(file: Path) -> dict[str, Any]:
    with file.open("rb") as handle:
        raw = handle.read(_LENGTH_BYTES)
        if len(raw) != _LENGTH_BYTES:
            raise ValueError(f"{file.name} is too short for a safetensors file")
        (length,) = struct.unpack("<Q", raw)
        if length > MAX_HEADER_BYTES:
            raise ValueError(f"{file.name} has an implausible header of {length} bytes")
        table = json.loads(handle.read(length))
    if not isinstance(table, dict):
        raise ValueError(f"{file.name} has no tensor table")
    return table


def checkpoint_names(model_dir: Path) -> list[str]:
    """The tensor names of a checkpoint, from its index or else from the file headers."""
    try:
        weight_map = json.loads((model_dir / INDEX_FILE).read_text())["weight_map"]
    except (OSError, ValueError, KeyError, TypeError):
        weight_map = None
    if isinstance(weight_map, dict):
        return [str(name) for name in weight_map]
    names: list[str] = []
    for file in sorted(model_dir.glob(f"*{SAFETENSORS_SUFFIX}")):
        if file.name not in IGNORED_FILES and file.is_file():
            names.extend(name for name in _header(file) if name != METADATA_KEY)
    return names


def detect_checkpoint(model_dir: Path, config: dict[str, Any]) -> Layout:
    """The layout of the checkpoint in `model_dir`; mlx-vlm's for a model type that has no other.

    A folder whose tensor names cannot be read is left to mlx-vlm too, which then reports why.
    """
    if str(config.get("model_type", "")) not in MODEL_TYPES:
        return Layout.MLX_VLM
    try:
        return detect(checkpoint_names(model_dir))
    except (OSError, ValueError, struct.error):
        return Layout.MLX_VLM


def _split_joined(out: dict[str, mx.array], module: Any, path: str) -> None:
    """Cut the tensor that holds `input_mix_weight_down` and `block_inject_weight` in two."""
    import mlx.core as mx  # noqa: PLC0415 - the probe imports this module without MLX

    down = f"{path}.{JOINED_DOWN}"
    if f"{down}.weight" not in out:
        return
    rows = int(module[JOINED_DOWN].weight.shape[0])
    extra = int(module[JOINED_INJECT].weight.shape[0])
    for part in QUANTIZED_PARTS:
        merged = out.get(f"{down}.{part}")
        if merged is not None and merged.shape[0] != rows + extra:
            raise ValueError(
                f"{down}.{part} has {merged.shape[0]} rows, expected {rows + extra} for the "
                f"joined {JOINED_INJECT}"
            )
    for part in QUANTIZED_PARTS:
        joined = out.pop(f"{down}.{part}", None)
        if joined is None:
            continue
        down_part, inject_part = joined[:rows], joined[rows:]
        mx.eval(down_part, inject_part)
        out[f"{down}.{part}"] = down_part
        out[f"{path}.{JOINED_INJECT}.{part}"] = inject_part


def _convert_tensor(key: str, value: mx.array, *, has_vision: bool) -> tuple[str, mx.array] | None:
    """The name and value of one tensor in mlx-vlm's layout; None for a tensor the model lacks."""
    import mlx.core as mx  # noqa: PLC0415 - the probe imports this module without MLX

    if key.startswith(LM_VISION_PREFIX):
        return ("vision_tower." + key[len(LM_VISION_PREFIX) :], value) if has_vision else None
    if key.startswith(VISION_PREFIXES):
        return (key, value) if has_vision else None
    if key.endswith(FOLDED_NORMS):
        value = value.astype(mx.float32) - NORM_OFFSET
        mx.eval(value)
    new_key = HEAD_NAME.sub(HEAD_NAME_REPLACEMENT, key)
    if new_key.startswith(TOP_LEVEL_PREFIXES):
        new_key = LANGUAGE_PREFIX + new_key
    return new_key, value


def convert(model: Any, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """The weights of an mlx-lm conversion under the names and values mlx-vlm's model takes.

    Consumes `weights`: each tensor leaves it as it is converted.
    """
    has_vision = hasattr(model, "vision_tower")
    out: dict[str, mx.array] = {}
    for key in list(weights):
        converted = _convert_tensor(key, weights.pop(key), has_vision=has_vision)
        if converted is not None:
            out[converted[0]] = converted[1]
    text_config = getattr(model.config, "text_config", model.config)
    if text_config.tie_word_embeddings:
        # The quantised copy of the tied head carries scales and biases besides its weight.
        for part in ("scales", "biases"):
            out.pop(f"{LANGUAGE_PREFIX}{LM_HEAD}.{part}", None)
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return out
    for name, module in language_model.named_modules():
        path = f"{LANGUAGE_PREFIX}{name}" if name else LANGUAGE_ROOT
        if JOINED_INJECT in module and JOINED_DOWN in module:
            _split_joined(out, module, path)
        if name.endswith(PLE_EMBEDDING):
            # mlx-lm validates these constants of the config and does not store them.
            for constant in NGRAM_CONSTANTS:
                out.setdefault(f"{path}.{constant}", getattr(module, constant))
    return out


def bind_per_head_tables(model: Any, weights: dict[str, mx.array], *, required: bool) -> bool:
    """Size the shards of the model's own n-gram table like the heads of the checkpoint.

    mlx-vlm builds equal shards; a table split by head has one tensor per head, sized by the
    head's prime. Returns whether the model now has per-head shards. With `required`, a table that
    does not fit the configured head sizes is an error, else it is left alone.
    """
    from mlx import nn  # noqa: PLC0415 - the probe imports this module without MLX

    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return False
    bound = False
    for name, module in language_model.named_modules():
        table = module.get("ngram_embedding") if name.endswith(PLE_EMBEDDING) else None
        if table is None or not hasattr(table, "shard_offsets"):
            continue
        prefix = f"{LANGUAGE_PREFIX}{name}{HEAD_SHARDS}"
        sizes = [int(size) for size in module.ngram_heads_vocab_sizes.tolist()]
        count = sum(key.startswith(prefix) and key.endswith(".weight") for key in weights)
        if count == 0:
            continue
        heads = [weights.get(f"{prefix}{head}.weight") for head in range(len(sizes))]
        if count != len(sizes) or any(
            tensor is None or tensor.shape[0] != size
            for tensor, size in zip(heads, sizes, strict=True)
        ):
            if required:
                raise ValueError(
                    f"{LANGUAGE_PREFIX}{name} n-gram tables do not match the configured head "
                    f"sizes ({sizes})"
                )
            continue
        bound = True
        if table.shard_sizes == tuple(sizes):
            continue
        table.shard_sizes = tuple(sizes)
        table.shards = [nn.Embedding(size, table.dims) for size in sizes]
        table.shard_offsets = tuple(accumulate(sizes, initial=0))
    return bound


def packed_like_mix_down(weights: dict[str, mx.array]) -> frozenset[str]:
    """The `block_inject_weight` paths packed like their `input_mix_weight_down`.

    The config of an mlx-lm conversion names only the joined tensor, so these take its entry.
    """
    found: set[str] = set()
    for key in weights:
        if not key.endswith(f".{JOINED_INJECT}.scales"):
            continue
        inject = key[: -len(".scales")]
        down = inject[: -len(JOINED_INJECT)] + JOINED_DOWN
        if (
            all(
                f"{down}.{part}" in weights
                and weights[f"{inject}.{part}"].shape[-1] == weights[f"{down}.{part}"].shape[-1]
                for part in ("weight", "scales")
            )
            and (f"{inject}.biases" in weights) == (f"{down}.biases" in weights)
            and weights[f"{inject}.scales"].dtype == weights[f"{down}.scales"].dtype
        ):
            found.add(inject)
    return frozenset(found)


def quantization_path_aliases(self: Any, path: str) -> tuple[str, ...]:
    """The config keys that may name the module at `path` (mlx-vlm's hook for a model's own)."""
    aliases: list[str] = []
    short = path.removeprefix(LANGUAGE_PREFIX)
    if path in getattr(self, "_mlx_lm_block_inject_paths", ()):
        down = short[: -len(JOINED_INJECT)] + JOINED_DOWN
        aliases.append(down)
        if path.startswith(LANGUAGE_PREFIX):
            aliases.append(f"{LANGUAGE_PREFIX}{down}")
    if getattr(self, "_per_head_ngram_tables", False):
        head, sep, index = short.rpartition(HEAD_SHARDS)
        if sep and index.isdigit():
            aliases.append(f"{head}{HEAD_CONFIG_KEY}{index}")
            if path.startswith(LANGUAGE_PREFIX):
                aliases.append(f"{LANGUAGE_PREFIX}{head}{HEAD_CONFIG_KEY}{index}")
    if path.startswith("vision_tower."):
        aliases.append(f"model.{path}")
    return tuple(dict.fromkeys(aliases))


Sanitize = Callable[[Any, dict[str, "mx.array"]], dict[str, "mx.array"]]


def _converting(original: Sanitize) -> Sanitize:
    """mlx-vlm's `sanitize`, preceded by the conversion when the weights are mlx-lm's."""

    def sanitize(self: Any, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        if not is_mlx_lm_layout(weights):
            return original(self, weights)
        converted = convert(self, weights)
        self._per_head_ngram_tables = bind_per_head_tables(self, converted, required=True)
        self._mlx_lm_block_inject_paths = packed_like_mix_down(converted)
        return original(self, converted)

    return sanitize


@contextlib.contextmanager
def loading(layout: Layout) -> Iterator[None]:
    """Make mlx-vlm's Qwen4 model take `layout`; for its own layout this changes nothing."""
    if layout is not Layout.MLX_LM:
        yield
        return
    from mlx_vlm.models.qwen4_exp import qwen4_exp  # noqa: PLC0415 - optional extra

    model_class = qwen4_exp.Model
    sanitize = model_class.__dict__["sanitize"]
    own_aliases = "quantization_path_aliases" in model_class.__dict__
    aliases = model_class.__dict__.get("quantization_path_aliases")
    model_class.sanitize = _converting(sanitize)
    model_class.quantization_path_aliases = quantization_path_aliases
    try:
        yield
    finally:
        model_class.sanitize = sanitize
        if own_aliases:
            model_class.quantization_path_aliases = aliases
        else:
            del model_class.quantization_path_aliases

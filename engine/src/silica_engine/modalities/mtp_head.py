"""Where a model's MTP head is: next to its weights, or inside them.

No MLX here: the probe asks these questions of a folder it never loads.

A head is found in one of two layouts. `<model>/mtp/` holds one already split (a folder with
its own config.json and weights, as mlx-vlm's `split_qwen4_exp_mtp` writes it). Otherwise the
checkpoint itself may carry the tensors, named `mtp.*` (with the prefixes mlx-vlm knows), and
the head is built from them in memory. The first layout wins when both exist.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

HEAD_FOLDER: Final = "mtp"
CONFIG_FILE: Final = "config.json"
INDEX_FILE: Final = "model.safetensors.index.json"
HEAD_MODEL_TYPES: Final = frozenset({"qwen4_exp_mtp"})
TARGET_MODEL_TYPES: Final = frozenset({"qwen4_moe", "qwen4_exp"})
# The prefixes of head tensors in a full checkpoint (mlx-vlm's MTP_PREFIXES).
TENSOR_PREFIXES: Final = ("language_model.mtp.", "model.mtp.", "mtp.")
SAFETENSORS_SUFFIX: Final = ".safetensors"
# Not part of the model: mlx-vlm leaves this file out when it looks for weights.
IGNORED_FILES: Final = frozenset({"consolidated.safetensors"})
_LENGTH_BYTES: Final = 8
MAX_HEADER_BYTES: Final = 256 * 1024 * 1024
_METADATA_KEY: Final = "__metadata__"


@dataclass(frozen=True, slots=True)
class HeadSource:
    """Where to build the head from: a split head's folder, or the checkpoint's own folder."""

    path: Path
    embedded: bool


def _split_head(model_dir: Path) -> Path | None:
    folder = model_dir / HEAD_FOLDER
    try:
        config = json.loads((folder / CONFIG_FILE).read_text())
    except (OSError, ValueError):
        return None
    known = isinstance(config, dict) and config.get("model_type") in HEAD_MODEL_TYPES
    return folder if known else None


def _header(file: Path) -> dict[str, Any]:
    """The tensor table at the start of a safetensors file."""
    with file.open("rb") as handle:
        raw = handle.read(_LENGTH_BYTES)
        if len(raw) != _LENGTH_BYTES:
            raise ValueError(f"{file.name} is too short for a safetensors file")
        (length,) = struct.unpack("<Q", raw)
        if length > MAX_HEADER_BYTES:
            raise ValueError(f"{file.name} has an implausible header of {length} bytes")
        body = handle.read(length)
    table = json.loads(body)
    if not isinstance(table, dict):
        raise ValueError(f"{file.name} has no tensor table")
    return table


def _is_head_tensor(name: str) -> bool:
    return name.startswith(TENSOR_PREFIXES)


def _top_level_files(model_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in model_dir.glob(f"*{SAFETENSORS_SUFFIX}")
        if path.name not in IGNORED_FILES and path.is_file()
    )


def _indexed_files(model_dir: Path) -> dict[str, list[str]] | None:
    """File name -> head tensors it holds, from the shard index; None without a usable index."""
    try:
        weight_map = json.loads((model_dir / INDEX_FILE).read_text()).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(weight_map, dict):
        return None
    files: dict[str, list[str]] = {}
    for name, file in weight_map.items():
        if _is_head_tensor(str(name)):
            files.setdefault(str(file), []).append(str(name))
    return files


def _embedded_tensors(model_dir: Path) -> dict[Path, list[str]]:
    """The head tensors of the checkpoint, by the file that holds them."""
    indexed = _indexed_files(model_dir)
    if indexed is not None:
        return {model_dir / file: names for file, names in indexed.items()}
    found: dict[Path, list[str]] = {}
    for file in _top_level_files(model_dir):
        names = [name for name in _header(file) if _is_head_tensor(name)]
        if names:
            found[file] = names
    return found


def has_embedded_head(model_dir: Path) -> bool:
    """Whether the checkpoint's own tensors include an MTP head."""
    try:
        return bool(_embedded_tensors(model_dir))
    except (OSError, ValueError):
        return False


def embedded_head_bytes(model_dir: Path) -> int:
    """The bytes the head tensors take inside the checkpoint's files."""
    total = 0
    for file, names in _embedded_tensors(model_dir).items():
        table = _header(file)
        for name in names:
            start, end = table[name]["data_offsets"]
            total += int(end) - int(start)
    return total


def find_head(model_dir: Path, model_type: str) -> HeadSource | None:
    """The model's MTP head: a split one next to its weights, else the one inside them."""
    if model_type not in TARGET_MODEL_TYPES:
        return None
    folder = _split_head(model_dir)
    if folder is not None:
        return HeadSource(folder, embedded=False)
    if has_embedded_head(model_dir):
        return HeadSource(model_dir, embedded=True)
    return None


def unused_head_bytes(model_dir: Path, model_type: str) -> int:
    """Bytes of head tensors in the checkpoint that no one will load because a split head in
    `mtp/` takes their place. Counting the file sizes of a folder with both layouts would
    count the head twice."""
    if model_type not in TARGET_MODEL_TYPES or _split_head(model_dir) is None:
        return 0
    try:
        return embedded_head_bytes(model_dir)
    except (OSError, ValueError, KeyError, TypeError):
        # A table that cannot be read leaves the larger figure: too much memory is reserved.
        return 0

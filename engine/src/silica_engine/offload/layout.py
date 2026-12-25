"""Where every routed expert of a MoE checkpoint lies on disk.

A stacked checkpoint stores each projection of a layer as one tensor with the expert on the
leading axis, so one expert is one contiguous byte range of each tensor. This module finds those
ranges from the safetensors headers alone; it must stay importable without MLX, because the
configuration and the probe use it before a memory ceiling is installed.
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any, Final

HEADER_LEN_BYTES: Final = 8
SAFETENSORS_SUFFIX: Final = ".safetensors"
METADATA_KEY: Final = "__metadata__"
PROJECTIONS: Final = ("gate_proj", "up_proj", "down_proj")
PARTS: Final = ("weight", "scales", "biases")
# A dense per-expert bias is not a contiguous part of the quantized layout this store pages.
UNSUPPORTED_PART: Final = "bias"
EXPERT_TENSOR: Final = re.compile(
    r"^(?P<prefix>.+\.layers)\.(?P<layer>\d+)\.mlp\.switch_mlp\."
    r"(?P<projection>gate_proj|up_proj|down_proj)\.(?P<part>weight|scales|biases|bias)$"
)
EXPERTS_KEY: Final = "num_experts"
TOP_K_KEY: Final = "num_experts_per_tok"
TEXT_CONFIG_KEY: Final = "text_config"
ITEM_BYTES: Final[dict[str, int]] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U64": 8,
    "U32": 4,
    "U16": 2,
    "U8": 1,
    "BOOL": 1,
}


class LayoutError(ValueError):
    """A shard header cannot be read."""


@dataclass(frozen=True, slots=True)
class Extent:
    """One projection part of one layer: `experts` rows of `row_bytes` starting at `offset`."""

    file: Path
    offset: int
    row_bytes: int
    dtype: str
    row_shape: tuple[int, ...]
    projection: str
    part: str

    def row_offset(self, expert: int) -> int:
        return self.offset + expert * self.row_bytes


@dataclass(frozen=True, slots=True)
class ExpertLayout:
    """Every routed expert of the model: `extents[layer]` in `PROJECTIONS` x parts order."""

    prefix: str
    layers: int
    experts: int
    experts_per_token: int
    parts: tuple[str, ...]
    extents: tuple[tuple[Extent, ...], ...]
    expert_bytes: int
    experts_bytes: int
    resident_bytes: int

    @property
    def layer_bytes(self) -> int:
        return self.expert_bytes * self.experts

    @property
    def token_bytes(self) -> int:
        """Expert bytes one token reads across the model."""
        return self.expert_bytes * self.experts_per_token * self.layers

    def is_expert_tensor(self, name: str) -> bool:
        match = EXPERT_TENSOR.match(name)
        return match is not None and match["prefix"] == self.prefix

    def extent(self, layer: int, projection: str, part: str) -> Extent:
        index = PROJECTIONS.index(projection) * len(self.parts) + self.parts.index(part)
        return self.extents[layer][index]


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """The tensor entries of a shard and the absolute offset of its data section."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(HEADER_LEN_BYTES)
        if len(prefix) != HEADER_LEN_BYTES:
            raise LayoutError(f"{path.name}: shorter than a safetensors prefix")
        (length,) = struct.unpack("<Q", prefix)
        if length == 0 or HEADER_LEN_BYTES + length > size:
            raise LayoutError(f"{path.name}: invalid header length {length}")
        raw = handle.read(length)
    try:
        header = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LayoutError(f"{path.name}: header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise LayoutError(f"{path.name}: header is not an object")
    header.pop(METADATA_KEY, None)
    return header, HEADER_LEN_BYTES + length


def _moe_config(config: Mapping[str, Any]) -> tuple[int, int] | None:
    for source in (config.get(TEXT_CONFIG_KEY), config):
        if isinstance(source, Mapping) and EXPERTS_KEY in source and TOP_K_KEY in source:
            experts, top_k = int(source[EXPERTS_KEY]), int(source[TOP_K_KEY])
            if 0 < top_k <= experts:
                return experts, top_k
    return None


def find(model_dir: Path, config: Mapping[str, Any]) -> ExpertLayout | None:
    """The expert layout of a stacked MoE checkpoint, or None when the model has no routed
    experts stored this way (not a MoE, experts in separate tensors, dense biases, two stacks of
    layers with the most layers each, or layers that differ in shape). When a checkpoint holds
    several stacks, the layout describes the one with the most layers; the others stay resident."""
    moe = _moe_config(config)
    if moe is None:
        return None
    experts, top_k = moe
    found: dict[str, dict[int, dict[tuple[str, str], Extent]]] = {}
    total = 0
    try:
        for path in sorted(model_dir.glob(f"*{SAFETENSORS_SUFFIX}")):
            header, data_start = read_header(path)
            for name, entry in header.items():
                start, end = (int(edge) for edge in entry["data_offsets"])
                total += end - start
                match = EXPERT_TENSOR.match(name)
                if match is None:
                    continue
                extent = _extent(
                    path, data_start + start, end - start, entry=entry, match=match, experts=experts
                )
                if extent is None:
                    return None
                layers = found.setdefault(match["prefix"], {})
                layers.setdefault(int(match["layer"]), {})[extent.projection, extent.part] = extent
    except (OSError, LayoutError, KeyError, TypeError, ValueError):
        return None
    if not found:
        return None
    longest = max(len(layers) for layers in found.values())
    mains = [(prefix, layers) for prefix, layers in found.items() if len(layers) == longest]
    if len(mains) != 1:
        return None
    ((prefix, layers),) = mains
    return _assemble(prefix, layers, experts, top_k, total)


def _extent(
    path: Path,
    offset: int,
    nbytes: int,
    *,
    entry: Mapping[str, Any],
    match: re.Match[str],
    experts: int,
) -> Extent | None:
    shape = tuple(int(dim) for dim in entry["shape"])
    dtype = str(entry["dtype"])
    item = ITEM_BYTES.get(dtype)
    if match["part"] == UNSUPPORTED_PART or item is None or len(shape) < 2 or shape[0] != experts:
        return None
    row_bytes = item * prod(shape[1:])
    if row_bytes * experts != nbytes:
        return None
    return Extent(path, offset, row_bytes, dtype, shape[1:], match["projection"], match["part"])


def _assemble(
    prefix: str,
    layers: dict[int, dict[tuple[str, str], Extent]],
    experts: int,
    top_k: int,
    total: int,
) -> ExpertLayout | None:
    if sorted(layers) != list(range(len(layers))):
        return None
    parts = tuple(part for part in PARTS if (PROJECTIONS[0], part) in layers[0])
    if PARTS[0] not in parts:
        return None
    wanted = [(projection, part) for projection in PROJECTIONS for part in parts]
    rows: list[tuple[Extent, ...]] = []
    for index in range(len(layers)):
        layer = layers[index]
        if set(layer) != set(wanted):
            return None
        row = tuple(layer[key] for key in wanted)
        if rows and any(
            (one.row_bytes, one.dtype, one.row_shape) != (ref.row_bytes, ref.dtype, ref.row_shape)
            for one, ref in zip(row, rows[0], strict=True)
        ):
            return None
        rows.append(row)
    expert_bytes = sum(extent.row_bytes for extent in rows[0])
    experts_bytes = expert_bytes * experts * len(rows)
    return ExpertLayout(
        prefix=prefix,
        layers=len(rows),
        experts=experts,
        experts_per_token=top_k,
        parts=parts,
        extents=tuple(rows),
        expert_bytes=expert_bytes,
        experts_bytes=experts_bytes,
        resident_bytes=total - experts_bytes,
    )

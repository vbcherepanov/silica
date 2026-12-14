"""Reads the metadata of a GGUF file: enough to plan memory and answer the probe, no weights."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Final

GGUF_MAGIC: Final = b"GGUF"
KEY_LIMIT: Final = 4096
GGUF_SUFFIX: Final = ".gguf"
PROJECTOR_PREFIX: Final = "mmproj"
FIRST_SHARD: Final = "-00001-of-"
F16_BYTES: Final = 2
F32_BYTES: Final = 4
DEFAULT_CONTEXT: Final = 4096
TYPE_STRING: Final = 8
TYPE_ARRAY: Final = 9
SCALARS: Final = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
SCALAR_SIZE: Final = {code: struct.calcsize(fmt) for code, fmt in SCALARS.items()}
# Keys read in full; every other value is skipped, and long arrays only counted.
ARRAY_KEEP_LIMIT: Final = 64


class GgufError(ValueError):
    """The file is not a readable GGUF."""


@dataclass(frozen=True, slots=True)
class GgufInfo:
    architecture: str
    name: str
    context_length: int
    block_count: int
    vocab_size: int
    chat_template: str
    kv_bytes_per_token: int
    state_bytes_per_seq: int
    sampling: dict[str, float]

    @property
    def has_chat_template(self) -> bool:
        return bool(self.chat_template)

    @property
    def has_thinking(self) -> bool:
        return "<think>" in self.chat_template or "enable_thinking" in self.chat_template

    @property
    def has_tool_calling(self) -> bool:
        return "tools" in self.chat_template


def _read(handle: BinaryIO, fmt: str) -> tuple[Any, ...]:
    size = struct.calcsize(fmt)
    raw = handle.read(size)
    if len(raw) != size:
        raise GgufError("file ends inside the metadata")
    return struct.unpack(fmt, raw)


def _string(handle: BinaryIO) -> str:
    (length,) = _read(handle, "<Q")
    raw = handle.read(length)
    if len(raw) != length:
        raise GgufError("file ends inside a string")
    return raw.decode("utf-8", "replace")


def _skip_string(handle: BinaryIO) -> None:
    (length,) = _read(handle, "<Q")
    handle.seek(length, 1)


def _value(handle: BinaryIO, kind: int) -> Any:
    if kind in SCALARS:
        return _read(handle, SCALARS[kind])[0]
    if kind == TYPE_STRING:
        return _string(handle)
    if kind == TYPE_ARRAY:
        (element,) = _read(handle, "<I")
        (count,) = _read(handle, "<Q")
        if element in SCALAR_SIZE:
            if count > ARRAY_KEEP_LIMIT:
                handle.seek(count * SCALAR_SIZE[element], 1)
                return _Counted(count)
            return [_read(handle, SCALARS[element])[0] for _ in range(count)]
        if element == TYPE_STRING:
            if count > ARRAY_KEEP_LIMIT:
                for _ in range(count):
                    _skip_string(handle)
                return _Counted(count)
            return [_string(handle) for _ in range(count)]
        raise GgufError(f"unsupported array element type {element}")
    raise GgufError(f"unsupported value type {kind}")


@dataclass(frozen=True, slots=True)
class _Counted:
    """A long array whose elements were skipped; only its length is kept."""

    count: int


def read_metadata(path: Path) -> dict[str, Any]:
    """Every key-value pair of the header; long arrays are reduced to their length."""
    try:
        with path.open("rb") as handle:
            if handle.read(len(GGUF_MAGIC)) != GGUF_MAGIC:
                raise GgufError("not a GGUF file")
            _version, _tensors, keys = _read(handle, "<IQQ")
            if keys > KEY_LIMIT:
                raise GgufError(f"implausible key count {keys}")
            found: dict[str, Any] = {}
            for _ in range(keys):
                key = _string(handle)
                (kind,) = _read(handle, "<I")
                found[key] = _value(handle, kind)
            return found
    except (OSError, struct.error) as exc:
        raise GgufError(f"cannot read {path.name}: {exc}") from exc


def _number(meta: dict[str, Any], key: str, default: int = 0) -> int:
    value = meta.get(key, default)
    if isinstance(value, list):
        return max((int(v) for v in value), default=default)
    return int(value) if isinstance(value, int | float) else default


def _layers_with_kv(meta: dict[str, Any], prefix: str, blocks: int) -> int:
    """Hybrid models keep attention (and so KV) in one layer out of `full_attention_interval`."""
    interval = _number(meta, f"{prefix}.full_attention_interval")
    return -(-blocks // interval) if interval > 0 else blocks


def _kv_heads(meta: dict[str, Any], prefix: str, blocks: int) -> list[int]:
    raw = meta.get(f"{prefix}.attention.head_count_kv")
    heads = _number(meta, f"{prefix}.attention.head_count", 1)
    if isinstance(raw, list):
        return [int(v) for v in raw]
    return [int(raw) if isinstance(raw, int) else heads] * blocks


def _state_bytes(meta: dict[str, Any], prefix: str, blocks: int, kv_layers: int) -> int:
    """Recurrent state of the non-attention layers: the delta-rule matrix plus the conv window."""
    inner = _number(meta, f"{prefix}.ssm.inner_size")
    if inner == 0:
        return 0
    state = _number(meta, f"{prefix}.ssm.state_size")
    groups = _number(meta, f"{prefix}.ssm.group_count")
    kernel = _number(meta, f"{prefix}.ssm.conv_kernel")
    per_layer = (inner * state + max(kernel - 1, 0) * (inner + 2 * groups * state)) * F32_BYTES
    return (blocks - kv_layers) * per_layer


def info_from_metadata(meta: dict[str, Any]) -> GgufInfo:
    architecture = str(meta.get("general.architecture", ""))
    if not architecture:
        raise GgufError("no general.architecture")
    prefix = architecture
    blocks = _number(meta, f"{prefix}.block_count")
    if blocks <= 0:
        raise GgufError(f"{prefix}.block_count is missing")
    heads = _number(meta, f"{prefix}.attention.head_count", 1)
    embedding = _number(meta, f"{prefix}.embedding_length")
    key_length = _number(meta, f"{prefix}.attention.key_length", embedding // max(heads, 1))
    value_length = _number(meta, f"{prefix}.attention.value_length", key_length)
    kv_layers = _layers_with_kv(meta, prefix, blocks)
    kv_heads = _kv_heads(meta, prefix, blocks)
    per_token = sum(kv_heads[:kv_layers]) * (key_length + value_length) * F16_BYTES
    tokens = meta.get("tokenizer.ggml.tokens")
    vocab = tokens.count if isinstance(tokens, _Counted) else len(tokens or [])
    sampling = {
        key.removeprefix("general.sampling."): float(value)
        for key, value in meta.items()
        if key.startswith("general.sampling.") and isinstance(value, int | float)
    }
    return GgufInfo(
        architecture=architecture,
        name=str(meta.get("general.name", "")),
        context_length=_number(meta, f"{prefix}.context_length", DEFAULT_CONTEXT),
        block_count=blocks,
        vocab_size=vocab,
        chat_template=str(meta.get("tokenizer.chat_template", "")),
        kv_bytes_per_token=max(per_token, 1),
        state_bytes_per_seq=_state_bytes(meta, prefix, blocks, kv_layers),
        sampling=sampling,
    )


def read_info(path: Path) -> GgufInfo:
    return info_from_metadata(read_metadata(path))


class GgufFolderError(ValueError):
    """The folder does not hold one loadable GGUF model."""


def gguf_weights(folder: Path) -> Path:
    """The file llama-server loads: the only model file, or the first shard of a split one."""
    files = sorted(
        p
        for p in folder.glob(f"*{GGUF_SUFFIX}")
        if p.is_file() and not p.name.startswith(PROJECTOR_PREFIX)
    )
    if not files:
        raise GgufFolderError(f"{folder.name} holds no {GGUF_SUFFIX} model file")
    firsts = [p for p in files if FIRST_SHARD in p.name]
    if firsts:
        return firsts[0]
    if len(files) > 1:
        raise GgufFolderError(f"{folder.name} holds {len(files)} GGUF files; keep one")
    return files[0]


# `<architecture>.pooling_type` of the header, as llama.cpp numbers it (0 none, 4 rank).
POOLING_TYPES: Final = {1: "mean", 2: "cls", 3: "last"}
POOLING_KEY: Final = "pooling_type"


def pooling_of(meta: dict[str, Any]) -> str | None:
    """llama.cpp's name of the model's pooling, or None for a model that does not pool."""
    architecture = str(meta.get("general.architecture", ""))
    raw = meta.get(f"{architecture}.{POOLING_KEY}")
    return POOLING_TYPES.get(raw) if isinstance(raw, int) else None


def is_embedding_folder(folder: Path) -> bool:
    """A GGUF-only folder whose weights pool their hidden states, i.e. an embedding model."""
    if (folder / "config.json").is_file():
        return False
    try:
        return pooling_of(read_metadata(gguf_weights(folder))) is not None
    except (GgufError, GgufFolderError, OSError):
        return False

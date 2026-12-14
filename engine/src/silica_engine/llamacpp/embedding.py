"""Embedding models in GGUF: which families exist, how an input becomes a prompt, and how the
hidden state llama-server returns becomes a vector.

Everything that depends on the model family lives in `FAMILIES`; the rest of the engine reads it
and never names a family. The module imports no MLX and no optional library.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from silica_engine.llamacpp.gguf import (
    GGUF_SUFFIX,
    PROJECTOR_PREFIX,
    GgufError,
    GgufFolderError,
    GgufInfo,
    gguf_weights,
    info_from_metadata,
    pooling_of,
    read_metadata,
)
from silica_engine.modalities.capabilities import (
    DEFAULT_MERGE_SIZE,
    DEFAULT_PATCH_SIZE,
    GPU,
    IMAGE_FORMATS,
    LLAMA_CPP,
    MIN_DIMENSIONS,
    embedding_capabilities,
)
from silica_engine.modalities.frames import EmbedItem, ImagePart, TextPart
from silica_engine.modalities.options import ModalityOptions

EMBEDDING_LENGTH_KEY: Final = "embedding_length"
# Concurrent llama-server slots; one request is at most `max_input_tokens` long.
EMBEDDING_SLOTS: Final = 4
CHATML_USER: Final = "<|im_start|>user\n"
# The reference tokenizer drops the newline before a media token, so a turn with images has none.
CHATML_USER_MEDIA: Final = "<|im_start|>user"
CHATML_SYSTEM: Final = "<|im_start|>system\n"
CHATML_END: Final = "<|im_end|>"
TEXT_JOIN: Final = "\n"
BF16_LOW_BITS: Final = 16
BF16_ROUNDING_BIAS: Final = 0x7FFF
BF16_KEEP_MASK: Final = 0xFFFF0000
NORM_EPSILON: Final = 1e-12


class PoolingPolicy(StrEnum):
    """How the pooled state becomes a vector; the names are the reference implementation's."""

    # Round the state to bfloat16, normalise, cut to the Matryoshka prefix, normalise again.
    BF16_FULL_THEN_FP32_MRL = "bf16_full_then_fp32_mrl"
    # Cut the float32 state to the prefix and normalise.
    FP32_PREFIX = "fp32_prefix"


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    # Allowed `dimensions`; empty means any value from MIN_DIMENSIONS to the native size.
    matryoshka: tuple[int, ...]
    policy: PoolingPolicy
    # Prompts are one ChatML user turn (otherwise the text is sent as it is).
    chat_turn: bool
    # (min, max) tokens one image may take; None means the family takes no image input.
    image_tokens: tuple[int, int] | None


WEMM_OMNI: Final = Family(
    name="wemm-embedding-omni",
    matryoshka=(64, 128, 256, 512, 1024),
    policy=PoolingPolicy.BF16_FULL_THEN_FP32_MRL,
    chat_turn=True,
    image_tokens=(64, 8192),
)
POOLED_TEXT: Final = Family(
    name="pooled-text",
    matryoshka=(),
    policy=PoolingPolicy.FP32_PREFIX,
    chat_turn=False,
    image_tokens=None,
)
WEMM_BASENAME: Final = "wemm-embedding-omni"
WEMM_TOKEN_KEY: Final = "wemm.embedding_token_id"  # noqa: S105 (a GGUF metadata key)
FAMILIES: Final = (WEMM_OMNI,)


def family_of(meta: dict[str, Any]) -> Family:
    """The family a header belongs to; a pooled model of no known family is plain text."""
    if WEMM_TOKEN_KEY in meta or str(meta.get("general.basename", "")).lower().startswith(
        WEMM_BASENAME
    ):
        return WEMM_OMNI
    return POOLED_TEXT


@dataclass(frozen=True, slots=True)
class Projector:
    path: Path
    patch_size: int
    merge_size: int


@dataclass(frozen=True, slots=True)
class EmbeddingModel:
    weights: Path
    info: GgufInfo
    hidden_size: int
    pooling: str
    family: Family
    # Set only when the family takes images and the folder holds a projector.
    projector: Projector | None

    @property
    def matryoshka(self) -> tuple[int, ...]:
        return tuple(d for d in self.family.matryoshka if d <= self.hidden_size)

    @property
    def min_dimensions(self) -> int:
        return min(self.matryoshka) if self.matryoshka else MIN_DIMENSIONS

    def allows(self, dimensions: int) -> bool:
        if self.matryoshka:
            return dimensions in self.matryoshka
        return MIN_DIMENSIONS <= dimensions <= self.hidden_size

    @property
    def image_pixels(self) -> int:
        """Pixels one image can take at the family's largest token budget."""
        if self.projector is None or self.family.image_tokens is None:
            return 0
        side = self.projector.patch_size * self.projector.merge_size
        return self.family.image_tokens[1] * side * side


def _projector(folder: Path) -> Projector | None:
    files = sorted(p for p in folder.glob(f"{PROJECTOR_PREFIX}*{GGUF_SUFFIX}") if p.is_file())
    if not files:
        return None
    if len(files) > 1:
        raise GgufFolderError(f"{folder.name} holds {len(files)} projector files; keep one")
    meta = read_metadata(files[0])
    patch = meta.get("clip.vision.patch_size", DEFAULT_PATCH_SIZE)
    merge = meta.get("clip.vision.spatial_merge_size", DEFAULT_MERGE_SIZE)
    if not isinstance(patch, int) or not isinstance(merge, int) or patch < 1 or merge < 1:
        raise GgufError(f"{files[0].name} has no usable vision patch geometry")
    return Projector(files[0], patch, merge)


def read_embedding_model(folder: Path) -> EmbeddingModel:
    """Describe the embedding model of a GGUF folder; raises when it is not one."""
    weights = gguf_weights(folder)
    meta = read_metadata(weights)
    pooling = pooling_of(meta)
    if pooling is None:
        raise GgufFolderError(f"{folder.name} holds GGUF weights that do not pool embeddings")
    architecture = str(meta.get("general.architecture", ""))
    hidden = meta.get(f"{architecture}.{EMBEDDING_LENGTH_KEY}")
    if not isinstance(hidden, int) or hidden < 1:
        raise GgufError(f"{architecture}.{EMBEDDING_LENGTH_KEY} is missing")
    family = family_of(meta)
    projector = _projector(folder) if family.image_tokens is not None else None
    return EmbeddingModel(
        weights=weights,
        info=info_from_metadata(meta),
        hidden_size=hidden,
        pooling=pooling,
        family=family,
        projector=projector,
    )


def capabilities_of(
    model: EmbeddingModel,
    options: ModalityOptions,
    backend_version: str,
    image_formats: tuple[str, ...] = IMAGE_FORMATS,
) -> dict[str, Any]:
    """The `capabilities` of `ready` and of the probe for a GGUF embedding model."""
    capabilities = embedding_capabilities(model.hidden_size, options)
    capabilities.update(
        max_concurrency=EMBEDDING_SLOTS,
        backend=LLAMA_CPP,
        device=GPU,
        backend_version=backend_version,
    )
    embedding = capabilities["embedding"]
    embedding["min_dimensions"] = model.min_dimensions
    embedding["instruction"] = False
    if model.matryoshka:
        embedding["matryoshka_dimensions"] = list(model.matryoshka)
    embedding["inputs"] = ["text", "image"] if model.projector else ["text"]
    if model.projector:
        embedding["image"] = {
            "max_images": options.max_images,
            "max_image_pixels": options.max_image_pixels,
            "max_image_bytes": options.max_image_bytes,
            "formats": list(image_formats),
            "processor_max_pixels": model.image_pixels,
        }
    return capabilities


# --- prompt ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rendered:
    """What llama-server is asked: the prompt text and how many images go with it."""

    prompt: str
    images: int
    # The text a text-only item is made of, so that `truncate` can cut it; None for items with
    # images, which are never cut.
    body: str | None
    prefix: str
    suffix: str


def render(item: EmbedItem, family: Family, marker: str) -> Rendered:
    """One item as a prompt. `marker` is llama-server's placeholder for an image.

    With images, the text parts are trimmed and follow the images directly, as the reference
    processor builds the user turn; without images the text parts are joined by a newline and the
    whole is trimmed.
    """
    images = sum(isinstance(p, ImagePart) for p in item.parts)
    if images:
        body = "".join(
            marker if isinstance(p, ImagePart) else p.text.strip()
            for p in item.parts
            if isinstance(p, ImagePart | TextPart)
        )
    else:
        body = TEXT_JOIN.join(p.text for p in item.parts if isinstance(p, TextPart)).strip()
    prefix = ""
    suffix = ""
    if family.chat_turn:
        if item.system is not None:
            prefix = f"{CHATML_SYSTEM}{item.system.strip()}{CHATML_END}\n"
        prefix += CHATML_USER_MEDIA if images else CHATML_USER
        suffix = CHATML_END
    return Rendered(
        prompt=f"{prefix}{body}{suffix}",
        images=images,
        body=None if images else body,
        prefix=prefix,
        suffix=suffix,
    )


# --- pooling ---------------------------------------------------------------------------------


def round_to_bf16(values: NDArray[np.float32]) -> NDArray[np.float32]:
    """Round float32 to the nearest bfloat16 (ties to even) and widen it again."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + BF16_ROUNDING_BIAS + ((bits >> BF16_LOW_BITS) & 1)).astype(
        np.uint32
    ) & np.uint32(BF16_KEEP_MASK)
    return rounded.view(np.float32)


def _unit(vector: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = max(float(np.linalg.norm(vector)), NORM_EPSILON)
    return (vector / norm).astype(np.float32)


def pool(
    hidden: NDArray[np.float32], dimensions: int | None, policy: PoolingPolicy
) -> NDArray[np.float32]:
    """The unit-length vector of a pooled hidden state, cut to `dimensions` when given."""
    state = np.asarray(hidden, dtype=np.float32)
    if policy is PoolingPolicy.BF16_FULL_THEN_FP32_MRL:
        state = _unit(round_to_bf16(state))
    if dimensions is not None:
        state = state[:dimensions]
    return _unit(state)

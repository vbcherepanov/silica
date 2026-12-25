"""mlx-vlm's batched generation, behind the small interface the vision handler uses.

Everything that imports mlx-vlm lives here, so the handler is tested with a fake backend and
the engine keeps starting without the vision extra.
"""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import importlib.metadata
import re
import weakref
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Final, Protocol, cast

import mlx.core as mx
import numpy as np

from silica_engine import log
from silica_engine.draft.stats import DraftStats, RowStats
from silica_engine.modalities import auto_sizing
from silica_engine.modalities.kinds import UnsupportedModel
from silica_engine.modalities.mlx_peak import PassPeak
from silica_engine.modalities.mtp import MtpDecoder
from silica_engine.modalities.options import MIN_VISION_PREFILL_TOKENS
from silica_engine.modalities.qwen4_prefill import (
    DEFAULT_SETTINGS,
    PrefillSettings,
    install_prefill,
)
from silica_engine.sizing import Sizing
from silica_engine.thinking import Budget

Sampler = Callable[[mx.array], mx.array]
Processor = Callable[[mx.array, mx.array], mx.array]


@dataclass(frozen=True, slots=True)
class Embedded:
    """A prompt ready for the batch: token ids and the tensors that go with them."""

    ids: list[int]
    kwargs: dict[str, Any]


class Detokenizer(Protocol):
    @property
    def last_segment(self) -> str: ...

    def add_token(self, token: int) -> None: ...

    def finalize(self) -> None: ...


class Response(Protocol):
    @property
    def uid(self) -> int: ...

    @property
    def token(self) -> int: ...

    @property
    def finish_reason(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class KvHeld:
    """The KV cache of the rows a runner decodes: its size as allocated, and whose rows."""

    nbytes: int = 0
    uids: frozenset[int] = frozenset()


class Runner(Protocol):
    """One batch of requests that share a sampler."""

    def insert(
        self,
        ids: list[int],
        *,
        max_tokens: int,
        kwargs: dict[str, Any],
        processors: list[Any],
        budget: Budget | None = None,
    ) -> int:
        """Queue a request. `budget` closes its reasoning block when it runs too long."""
        ...

    def remove(self, uid: int) -> bool: ...

    def decode_step(self) -> list[Response]: ...

    def take_stats(self, uid: int) -> RowStats:
        """The decoding counters of a request, which are not kept after this."""
        ...

    def prefill_step(self) -> dict[int, int]:
        """Advance the prefill; the answer maps the rows whose prefill just ended to the number
        of prompt tokens they took from the prefix cache."""
        ...

    def kv_held(self) -> KvHeld | None:
        """The cache of the rows that finished their prefill, as last seen by the engine
        thread; None when the runner cannot tell (the caller then estimates it)."""
        ...

    @property
    def has_work(self) -> bool: ...

    def close(self) -> None: ...


class BatchBackend(Protocol):
    def embed(self, prompt: str, images: list[Any]) -> Embedded: ...

    def embed_ids(self, ids: list[int]) -> Embedded: ...

    def runner(
        self, sampler: Sampler, *, greedy: bool, capacity: int, draft: bool = True
    ) -> Runner:
        """`draft` allows decoding with the model's MTP head, when it has one."""
        ...

    @property
    def draft_stats(self) -> DraftStats | None:
        """What drafting has done since the model was loaded; None without a head."""
        ...

    def detokenizer(self) -> Detokenizer: ...

    def configure_prefix_cache(self, budget_bytes: int, kv_bytes_per_token: int) -> None:
        """Memory for keeping the cache of finished prompts, so a request that starts the same
        way (same images, same leading text) skips most of its prefill. `0` turns it off."""
        ...

    def bind_working(self, working_bytes: int) -> None:
        """Memory the plan leaves besides the weights and the KV: bounds a prefill step."""
        ...

    @property
    def activation_bytes_per_token(self) -> int:
        """Working memory one prompt token costs, as the backend plans with it now: the most
        its passes measured, else what earlier runs measured, else the model's shape."""
        ...

    def prefix_resident_bytes(self) -> int:
        """Memory the cache of finished prompts holds now."""
        ...

    def wired(self) -> AbstractContextManager[Any]:
        """Keeps the weights resident while any request is active."""
        ...


DEEPSTACK: Final = "deepstack_visual_embeds"
VISUAL_MASK: Final = "visual_pos_masks"
MergeFunction = Callable[
    [list[dict[str, Any] | None], list[list[int]]], tuple[mx.array, dict[str, Any]]
]


def with_deepstack(merge: MergeFunction) -> MergeFunction:
    """mlx-vlm's merge of the rows of one prefill batch, corrected for deepstack models.

    Qwen3-VL adds image features to some early layers: a list of arrays (one per layer, one row
    per image token) and a mask of the image positions. mlx-vlm keeps the first row's list for the
    whole batch and a mask for the rows that have one, so a row with another image gets the
    wrong features and a text-only row among image rows is corrupted. The model indexes the
    hidden states of the whole batch with the mask, which lists rows in order, so the right input
    is a mask for every row and each layer's arrays of the rows that have images, in row order.
    """

    def merged(
        rows: list[dict[str, Any] | None], ids: list[list[int]]
    ) -> tuple[mx.array, dict[str, Any]]:
        with_features = [row for row in rows if row and row.get(DEEPSTACK) is not None]
        if not with_features:
            return merge(rows, ids)
        mask_type = with_features[0][VISUAL_MASK].dtype
        fixed: list[dict[str, Any] | None] = []
        for source, tokens in zip(rows, ids, strict=True):
            copy = dict(source or {})
            if copy.get(DEEPSTACK) is None:
                copy[VISUAL_MASK] = mx.zeros((1, len(tokens)), dtype=mask_type)
            fixed.append(copy)
        embeds, kwargs = merge(fixed, ids)
        layers = len(with_features[0][DEEPSTACK])
        kwargs[DEEPSTACK] = [
            mx.concatenate([row[DEEPSTACK][layer] for row in with_features], axis=0)
            for layer in range(layers)
        ]
        return embeds, kwargs

    return merged


MLX_VLM_DISTRIBUTION: Final = "mlx-vlm"
# The mlx-vlm releases whose private internals were checked against the patches below:
# MLX_VLM_MIN <= version < MLX_VLM_MAX_EXCLUSIVE. Keep in step with the `vision` extra.
MLX_VLM_MIN: Final = (0, 8, 4)
MLX_VLM_MAX_EXCLUSIVE: Final = (0, 9)
# Every mlx-vlm attribute that is read, wrapped or replaced here, as "module:Object.attribute".
PATCHED_ATTRIBUTES: Final = (
    "mlx_vlm.generate.ar:_merge_prefill_prompt_kwargs",
    "mlx_vlm.generate.ar:GenerationBatch._step",
    "mlx_vlm.generate.ar:GenerationBatch.filter",
    "mlx_vlm.generate.ar:GenerationBatch._eval_pending_state",
    "mlx_vlm.generate.ar:PromptProcessingBatch.generate",
    "mlx_vlm.generate.ar:BatchGenerator._build_mixed_prompt_batch",
    "mlx_vlm.generate.ar:BatchGenerator._apc_pick_for",
    "mlx_vlm.generate.ar:BatchGenerator._apc_prefix_has_media_tokens",
    "mlx_vlm.apc:_free_ram_bytes",
    "mlx_vlm.models.qwen4_exp.language:Qwen4ExpBatchInvariantForward._qsa_attention",
    "mlx_vlm.models.qwen4_exp.language:Qwen4ExpBatchInvariantForward._linear",
    "mlx_vlm.models.qwen4_exp.language:Qwen4ExpBatchInvariantForward._linears",
    "mlx_vlm.models.qwen4_exp.language:_row_invariant_quantized_projection",
    "mlx_vlm.models.qwen4_exp.language:Qwen4ExpNGramEmbedding.__call__",
    "mlx_vlm.generate.ar:PromptProcessingBatch.prompt_step",
)


class IncompatibleMlxVlm(UnsupportedModel):
    """The installed mlx-vlm is outside the range this engine's patches were written for."""


def _release(version: str) -> tuple[int, ...]:
    """The leading numeric components of a version string ("0.8.4.post1" -> (0, 8, 4))."""
    parts: list[int] = []
    for piece in version.split("."):
        match = re.match(r"\d+", piece)
        if match is None or match.group() != piece:
            if match is not None:
                parts.append(int(match.group()))
            break
        parts.append(int(piece))
    return tuple(parts)


def _resolve(path: str) -> object:
    module_name, _, dotted = path.partition(":")
    target: object = importlib.import_module(module_name)
    for name in dotted.split("."):
        target = getattr(target, name)
    return target


def missing_patched_attributes() -> list[str]:
    """The entries of PATCHED_ATTRIBUTES the installed mlx-vlm does not have."""
    missing: list[str] = []
    for path in PATCHED_ATTRIBUTES:
        try:
            _resolve(path)
        except (ImportError, AttributeError):
            missing.append(path)
    return missing


def require_supported_mlx_vlm() -> None:
    """Refuse an mlx-vlm this engine's patches do not fit, with the reason."""
    try:
        installed = importlib.metadata.version(MLX_VLM_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as exc:
        raise IncompatibleMlxVlm("mlx-vlm is not installed") from exc
    release = _release(installed)
    if not MLX_VLM_MIN <= release < MLX_VLM_MAX_EXCLUSIVE:
        low = ".".join(map(str, MLX_VLM_MIN))
        high = ".".join(map(str, MLX_VLM_MAX_EXCLUSIVE))
        raise IncompatibleMlxVlm(
            f"mlx-vlm {installed} is not supported; this engine needs >={low},<{high}"
        )
    missing = missing_patched_attributes()
    if missing:
        raise IncompatibleMlxVlm(
            f"mlx-vlm {installed} lacks internals this engine patches: {', '.join(missing)}"
        )


def install_deepstack_merge() -> None:
    """Replace mlx-vlm's merge by the corrected one, once."""
    require_supported_mlx_vlm()
    from mlx_vlm.generate import ar  # noqa: PLC0415

    if not getattr(ar._merge_prefill_prompt_kwargs, "deepstack_fixed", False):
        fixed = with_deepstack(ar._merge_prefill_prompt_kwargs)
        fixed.deepstack_fixed = True  # type: ignore[attr-defined]
        ar._merge_prefill_prompt_kwargs = fixed


PADDED_DECODE_MASK: Final = "left_padded_decode"


def _selection_applies(attention: Any, mask: Any, cache: Any, length: int) -> bool:
    """Whether a padded decode step has rows past the sparse budget."""
    if cache is None or not isinstance(mask, str) or mask != PADDED_DECODE_MASK:
        return False
    indexer = attention.indexer
    blocks = (cache.index_offset + length) // indexer.compress_ratio
    return bool(blocks > indexer.block_topk)


def install_padded_sparse_decode() -> None:
    """Keep Qwen4's sparse attention on when rows of different length decode together.

    For such a batch mlx-vlm passes a marker instead of a mask. Its Qwen4 attention computes
    which tokens a row may see and then drops the answer, because it only combines it with a
    real mask: a row longer than the sparse budget attends to everything. With a mask that
    allows all tokens the selection is applied, and it leaves the padding out itself. Rows
    within the budget attend to everything anyway and keep the marker.
    """
    require_supported_mlx_vlm()
    from mlx_vlm.models.qwen4_exp import language  # noqa: PLC0415

    forward = language.Qwen4ExpBatchInvariantForward
    if getattr(forward, "padded_sparse_installed", False):
        return
    original = forward._qsa_attention

    def sparse(self: Any, attention: Any, hidden: mx.array, cache: Any, *rest: Any) -> Any:
        position_ids, mask = rest
        if _selection_applies(attention, mask, cache, hidden.shape[1]):
            mask = mx.ones((1, 1, 1, 1), dtype=mx.bool_)
        return original(self, attention, hidden, cache, position_ids, mask)

    forward._qsa_attention = sparse
    forward.padded_sparse_installed = True


def install_plain_projections() -> None:
    """Multiply several positions or rows of Qwen4 with MLX's own kernels.

    mlx-vlm uses kernels of its own there, which repeat the rounding of a single-token step. They
    cost a third of the pass (27 ms against 20 ms for two positions of the 35B on an M2 Max), and
    the rest of the pass rounds differently anyway: on the 4-bit model in float16 the logits
    differ from single steps by as much with them as without.
    """
    require_supported_mlx_vlm()
    from mlx_vlm.models.qwen4_exp import language  # noqa: PLC0415

    forward = language.Qwen4ExpBatchInvariantForward
    if getattr(forward, "plain_projections_installed", False):
        return
    single, singles = forward._linear, forward._linears

    def linear(self: Any, layer: Any, x: mx.array) -> Any:
        return single(self, layer, x) if x.shape[0] == x.shape[1] == 1 else layer(x)

    def linears(self: Any, layers: Any, x: mx.array) -> Any:
        if x.shape[0] == x.shape[1] == 1:
            return singles(self, layers, x)
        return tuple(layer(x) for layer in layers)

    forward._linear = linear
    forward._linears = linears
    forward.plain_projections_installed = True


PREFIX_BLOCK_TOKENS: Final = 8
MIN_PREFIX_BLOCKS: Final = 32
# Prompt passes that are not measured: the first one of an engine sets up kernels and buffers.
WARMUP_PASSES: Final = 1
# A pass shorter than this says little about the cost of a token (the chat probe reads as many).
ACTIVATION_SAMPLE_MIN_TOKENS: Final = 256
# A model with recurrent layers cannot rebuild a prompt from blocks: its cache is kept whole, one
# snapshot per prompt and one per reply. The memory budget bounds their size; this bounds their
# number (mlx-vlm keeps two, which one conversation already fills).
PREFIX_SNAPSHOTS: Final = auto_sizing.FIXED_PREFIX_SNAPSHOTS
WHOLE_SNAPSHOTS: Final = "exact"
MEDIA_KEYS: Final = ("audio", "video", "second_per_grid_ts")


IMAGE_DIGEST: Final = contextvars.ContextVar[bytes | None]("silica_image_digest", default=None)
DIGEST_BYTES: Final = 16
HASH_SIGNED_BYTES: Final = 8


def image_digest(images: list[Any]) -> bytes:
    """A content digest of decoded images (mode, size and pixels, in order).

    It costs a few milliseconds for a megapixel picture, a tenth of hashing the tensor the
    processor makes from it, and one digest serves both the feature cache and the prefix cache.
    """
    digest = hashlib.sha256()
    for image in images:
        digest.update(repr((image.mode, image.size)).encode())
        digest.update(image.tobytes())
    return digest.digest()[:DIGEST_BYTES]


class ImageFeatureCache:
    """Vision-tower outputs by image content, least recently used out first, bounded in bytes.

    The same picture comes back with every turn of a conversation; encoding it again is the
    largest single cost of such a turn.
    """

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._entries: OrderedDict[str, tuple[Any, int]] = OrderedDict()

    @staticmethod
    def key(pixels: mx.array, grid: Any, digest: bytes | None = None) -> str:
        """The key of a picture: the digest of its source when the caller has one (`embed`
        does), else a hash of the processed tensor."""
        hashed = hashlib.blake2b(digest_size=DIGEST_BYTES)
        if digest is not None:
            hashed.update(digest)
            hashed.update(str(pixels.shape).encode())
        else:
            hashed.update(str((pixels.shape, str(pixels.dtype))).encode())
            hashed.update(memoryview(np.ascontiguousarray(np.asarray(pixels.astype(mx.float32)))))
        hashed.update(np.asarray(grid).tobytes())
        return hashed.hexdigest()

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: str, value: Any, size: int) -> None:
        if size > self._max_bytes or key in self._entries:
            return
        self._entries[key] = (value, size)
        self._bytes += size
        while self._bytes > self._max_bytes:
            _, (_, evicted) = self._entries.popitem(last=False)
            self._bytes -= evicted

    def __len__(self) -> int:
        return len(self._entries)


def _nbytes(value: Any) -> int:
    if isinstance(value, mx.array):
        return int(value.nbytes)
    if isinstance(value, list | tuple):
        return sum(_nbytes(item) for item in value)
    return 0


def cache_vision_tower(tower: Any, cache: ImageFeatureCache) -> None:
    """Make `tower(pixels, grid)` answer from `cache` for a picture it has already encoded."""
    original = type(tower)
    if getattr(original, "image_cache_installed", False):
        return

    def cached(self: Any, pixels: mx.array, grid: Any, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs:
            return original.__call__(self, pixels, grid, *args, **kwargs)
        key = ImageFeatureCache.key(pixels, grid, IMAGE_DIGEST.get())
        hit = cache.get(key)
        if hit is not None:
            return hit
        result = original.__call__(self, pixels, grid)
        # Started, not awaited: the prompt's prefill queues behind it, so the GPU never waits
        # for the host between the two.
        mx.async_eval(result)  # type: ignore[no-untyped-call]
        cache.put(key, result, _nbytes(result))
        return result

    tower.__class__ = type(
        original.__name__, (original,), {"__call__": cached, "image_cache_installed": True}
    )


@dataclass(slots=True)
class _Record:
    """A row the prefix cache is keyed to: what it was asked and what it has said so far."""

    manager: Any
    ids: list[int]
    extra_hash: int
    generated: list[int]
    whole: bool = False


_RECORDS: dict[int, _Record] = {}
_UID_SPAN: Final = 1 << 32


def _keep_reply(batch: Any, index: int, record: _Record) -> None:
    """Store the cache of a row that leaves the decode batch, reply included.

    The next turn of a conversation starts with this prompt and this answer, so it then only has
    its new message left to prefill. Blocks that are already stored are not stored twice.
    """
    from mlx_vlm import apc  # noqa: PLC0415

    tokens = record.ids + record.generated
    try:
        if record.whole:
            _keep_snapshot(batch, index, record, tokens)
            return
        apc.commit_prefix_blocks(
            record.manager,
            batch.prompt_cache,
            tokens,
            batch_idx=index,
            extra_hash=record.extra_hash,
        )
    except Exception as exc:  # noqa: BLE001 - a cache that cannot be filled must not stop a decode
        log.get("vision").warning("reply_cache_skipped", error=str(exc))


def _keep_snapshot(batch: Any, index: int, record: _Record, tokens: list[int]) -> None:
    from mlx_vlm import apc  # noqa: PLC0415

    row = apc.snapshot_prompt_cache_row(batch.prompt_cache, index, clone=False)
    if row is None:
        return
    # A recurrent state cannot be cut back, so it is only worth keeping under the exact tokens
    # it has seen.
    seen = {int(layer.offset) for layer in row if hasattr(layer, "keys")}
    if seen == {len(tokens)}:
        record.manager.store_exact_cache(tokens, row, extra_hash=record.extra_hash)


@dataclass(slots=True)
class _Deferred:
    """A prompt whose cache is not stored yet: its first token has not gone out."""

    manager: Any
    ids: list[int]
    extra_hash: int
    skip: int
    blocks: list[Any]


_DEFERRED: dict[int, _Deferred] = {}


def _drop_deferred(uid: int) -> None:
    """Forget a deferred prompt and give back the prefix blocks it held. A row that leaves the
    batch has its prompt and reply stored by `_keep_reply`, so nothing is lost."""
    entry = _DEFERRED.pop(uid, None)
    if entry is not None:
        entry.manager.release(entry.blocks)


def install_deferred_harvest() -> None:
    """Move the storing of a prompt's cache from before its first token to after it.

    mlx-vlm stores the blocks of a prompt at the end of its prefill, before the first token is
    returned: 30 ms for a small picture, 150 ms for a megapixel one, on the path every cold
    request waits on. The runner stores them on its next turn instead, once the first token has
    been sent and no other prompt waits for its prefill.
    """
    require_supported_mlx_vlm()
    from mlx_vlm.generate import ar  # noqa: PLC0415

    batch_class = ar.PromptProcessingBatch
    if getattr(batch_class, "deferred_harvest_installed", False):
        return
    generate = batch_class.generate

    def deferred(self: Any, *args: Any, **kwargs: Any) -> Any:
        coordinator = getattr(self, "_apc_coordinator", None)
        manager = self._apc_manager
        if (
            manager is None
            or coordinator is None
            or coordinator.is_checkpoint
            or not self._apc_meta
            or not self._apc_harvest_enabled
        ):
            return generate(self, *args, **kwargs)
        held = [
            (int(uid), meta)
            for uid, meta in zip(self.uids, self._apc_meta, strict=False)
            if meta is not None
        ]
        self._apc_harvest_enabled = False
        try:
            batch = generate(self, *args, **kwargs)
        except BaseException:
            for _, meta in held:
                manager.release(meta.get("apc_blocks", []))
            raise
        finally:
            self._apc_harvest_enabled = True
        for uid, meta in held:
            _DEFERRED[uid] = _Deferred(
                manager,
                list(meta["full_input_ids"]),
                int(meta.get("extra_hash", 0)),
                int(meta.get("prefix_len", 0)),
                list(meta.get("apc_blocks", [])),
            )
        return batch

    batch_class.generate = deferred
    batch_class.deferred_harvest_installed = True


def install_reply_harvest() -> None:
    """Make rows that leave the decode batch store their prompt and reply in the prefix cache."""
    require_supported_mlx_vlm()
    from mlx_vlm.generate import ar  # noqa: PLC0415

    batch_class = ar.GenerationBatch
    if getattr(batch_class, "reply_harvest_installed", False):
        return
    step = batch_class._step
    drop = batch_class.filter

    def stepped(self: Any) -> Any:
        result = step(self)
        for uid, token in zip(self.uids, result[0], strict=False):
            record = _RECORDS.get(uid)
            if record is not None:
                record.generated.append(int(token))
        return result

    def filtered(self: Any, keep: list[int]) -> Any:
        leaving = [i for i in range(len(self.uids)) if i not in set(keep)]
        if leaving and self.prompt_cache:
            self._eval_pending_state()
            for index in leaving:
                uid = self.uids[index]
                record = _RECORDS.pop(uid, None)
                if record is not None:
                    _keep_reply(self, index, record)
                _drop_deferred(uid)
        return drop(self, keep)

    batch_class._step = stepped
    batch_class.filter = filtered
    batch_class.reply_harvest_installed = True


def install_prefix_reuse() -> None:
    """Let mlx-vlm's prefix cache reuse prompts that contain images, and keep it cheap.

    Its block cache refuses any prefix that holds an image placeholder. That is conservative
    for a cache keyed by text alone; ours is also keyed by the image's content (the hash of its
    pixels salts every block), and the suffix after the placeholders is text, so such a prefix
    is exact. Two more changes: its free-memory probe starts a `vm_stat` process on every call
    (about 11 ms each, several per request), so it reads nothing instead (the engine has its own
    memory limits); and a batch that mixes cold and warm rows takes the deepstack features of
    its first row for all rows, so they are rebuilt from the rows that really carry an image.
    """
    require_supported_mlx_vlm()
    from mlx_vlm import apc  # noqa: PLC0415
    from mlx_vlm.generate import ar  # noqa: PLC0415

    generator = ar.BatchGenerator
    if getattr(generator, "prefix_reuse_installed", False):
        return
    apc._free_ram_bytes = lambda: None
    generator._apc_prefix_has_media_tokens = lambda self, ids, prefix: False
    build = generator._build_mixed_prompt_batch

    def build_mixed(self: Any, sequences: list[tuple[Any, ...]], picks: Any = None) -> Any:
        if picks is None:
            picks = [self._apc_pick_for(sequence) for sequence in sequences]
        batch = build(self, sequences, picks=picks)
        if batch is None:
            return None
        carrying = [
            sequence[3][DEEPSTACK]
            for sequence, pick in zip(sequences, picks, strict=True)
            if pick is None and sequence[3] and sequence[3].get(DEEPSTACK) is not None
        ]
        kwargs = batch._prompt_kwargs
        if carrying:
            kwargs[DEEPSTACK] = [
                mx.concatenate([rows[layer] for rows in carrying], axis=0)
                for layer in range(len(carrying[0]))
            ]
        else:
            kwargs.pop(DEEPSTACK, None)
        return batch

    generator._build_mixed_prompt_batch = build_mixed
    generator.prefix_reuse_installed = True


@dataclass(frozen=True, slots=True)
class _PromptColumns:
    """How far the prompt batch being read has come."""

    batch: Any
    done: int
    rows: int


def _prompt_columns(generator: Any) -> _PromptColumns | None:
    """The prompt batch of mlx-vlm's generator and its progress; None between prompts, and
    when this mlx-vlm does not keep the progress where it is expected (nothing is measured)."""
    batch = getattr(generator, "_prompt_batch", None)
    done = getattr(batch, "_processed_prompt_columns", None)
    if batch is None or done is None:
        return None
    return _PromptColumns(batch, int(done), len(batch.uids))


def _cache_states(batch: Any) -> list[Any]:
    return [entry.state for entry in batch.prompt_cache if hasattr(entry, "state")]


class _Runner:
    def __init__(
        self,
        inner: Any,
        manager: Any,
        *,
        whole_snapshots: bool = False,
        mtp: MtpDecoder | None = None,
        on_pass: Callable[[int, int], None] | None = None,
    ) -> None:
        self._inner = inner
        self._mtp = mtp
        self._manager = manager
        self._whole = whole_snapshots
        self._uids: set[int] = set()
        self._rows: dict[int, RowStats] = {}
        # Told the tokens and the working memory of each measured prompt pass; None: no measuring.
        self._on_pass = on_pass
        self._held = KvHeld()

    def insert(
        self,
        ids: list[int],
        *,
        max_tokens: int,
        kwargs: dict[str, Any],
        processors: list[Any],
        budget: Budget | None = None,
    ) -> int:
        if self._mtp is not None:
            kwargs = self._mtp.prompt_kwargs(kwargs)
        (uid,) = self._inner.insert(
            [ids],
            max_tokens=max_tokens,
            prompt_kwargs=[kwargs],
            logits_processors=[processors],
            thinking_budget_criteria=[budget],
        )
        self._uids.add(int(uid))
        self._rows[int(uid)] = RowStats()
        if self._mtp is not None:
            self._mtp.prompt_started(int(uid), ids)
        if self._manager is not None:
            _RECORDS[int(uid)] = _Record(
                self._manager, list(ids), int(kwargs.get("_apc_semantic_hash", 0)), [], self._whole
            )
        return int(uid)

    def remove(self, uid: int) -> bool:
        removed = bool(self._inner.remove(uid))
        if self._mtp is not None:
            self._mtp.forget(uid)
        _RECORDS.pop(uid, None)
        _drop_deferred(uid)
        self._uids.discard(uid)
        self._rows.pop(uid, None)
        self._note_kv()
        return removed

    def take_stats(self, uid: int) -> RowStats:
        return self._rows.pop(uid, None) or RowStats()

    def decode_step(self) -> list[Response]:
        mtp, batch = self._mtp, self._inner._generation_batch
        lone = mtp is not None and mtp.applies(batch)
        if mtp is not None and lone and mtp.wants(batch):
            return self._mtp_step(mtp, batch)
        responses: list[Response] = self._inner.decode_step()
        for response in responses:
            row = self._rows.get(response.uid)
            if row is not None:
                row.plain_steps += 1
            if mtp is not None:
                mtp.token_sent(response.uid, response.token)
                if response.finish_reason is not None:
                    mtp.forget(response.uid)
        if mtp is not None:
            if lone:
                mtp.plain_step(batch)
            else:
                mtp.interrupted()
        self._note_kv()
        return responses

    def _mtp_step(self, mtp: MtpDecoder, batch: Any) -> list[Response]:
        uid = int(batch.uids[0])
        with mx.stream(self._inner.stream):
            result = mtp.run(batch)
            record = _RECORDS.get(uid)
            if record is not None:
                record.generated.extend(result.tokens)
            if result.reason is not None:
                mtp.forget(uid)
                batch.filter([])
        self._count_pass(uid, mtp)
        self._note_kv()
        last = len(result.tokens) - 1
        return [
            batch.Response(uid, token, 0.0, result.reason if index == last else None)
            for index, token in enumerate(result.tokens)
        ]

    def _count_pass(self, uid: int, mtp: MtpDecoder) -> None:
        row, info = self._rows.get(uid), mtp.last
        if row is None or info is None:
            return
        if info.guesses:
            row.passes += 1
            row.drafted += info.guesses
            row.accepted += info.accepted
            row.long_passes += info.long_context
        row.pass_tokens += info.sent

    def prefill_step(self) -> dict[int, int]:
        self._store_deferred()
        if self._mtp is not None and self._inner.has_pending_prompts:
            self._mtp.interrupted()
        if self._on_pass is None or not self._inner.has_pending_prompts:
            # With no prompt waiting the step reads nothing: there is no pass to measure, and a
            # decode step must not pay for the memory counters of one.
            progress = self._inner.prefill_step()
        else:
            progress = self._measured_prefill_step(self._on_pass)
        self._note_kv()
        return {int(row.uid): int(row.cached_tokens) for row in progress}

    def _measured_prefill_step(self, on_pass: Callable[[int, int], None]) -> Any:
        """A prefill step whose working memory is measured: how far it raised MLX's memory,
        less the KV it appended. mlx-vlm leaves the evaluation of a chunk running; it is
        awaited here so that the peak belongs to this chunk."""
        from mlx_vlm.models.cache import cache_nbytes  # noqa: PLC0415

        earlier = _prompt_columns(self._inner)
        kv_before = int(cache_nbytes(earlier.batch.prompt_cache)) if earlier is not None else 0
        with PassPeak() as peak:
            progress = self._inner.prefill_step()
            columns = _prompt_columns(self._inner)
            if columns is not None:
                mx.eval(_cache_states(columns.batch))
        if columns is None:
            return progress
        continued = earlier is not None and earlier.batch is columns.batch
        start = earlier.done if earlier is not None and continued else 0
        appended = int(cache_nbytes(columns.batch.prompt_cache)) - (kv_before if continued else 0)
        working = max(0, peak.growth_bytes - max(0, appended))
        on_pass((columns.done - start) * columns.rows, working)
        return progress

    def _note_kv(self) -> None:
        """Remember the size of the decoding rows' cache for the monitor thread, which must
        not walk a cache the engine thread is changing."""
        from mlx_vlm.models.cache import cache_nbytes  # noqa: PLC0415

        batch = self._inner._generation_batch
        if batch is None:
            self._held = KvHeld()
            return
        uids = frozenset(int(uid) for uid in batch.uids)
        self._held = KvHeld(int(cache_nbytes(batch.prompt_cache)) if uids else 0, uids)

    def kv_held(self) -> KvHeld | None:
        return self._held

    def set_step(self, tokens: int) -> None:
        """A new bound of the prefill step; mlx-vlm reads it at every step."""
        self._inner.prefill_step_size = tokens

    def _store_deferred(self) -> None:
        """Store the prompts whose first token has gone out, while no other prompt waits for
        its prefill (a waiting prompt would pay for the storing)."""
        waiting = [uid for uid in self._uids if uid in _DEFERRED]
        if not waiting or self._inner.has_pending_prompts:
            return
        from mlx_vlm import apc  # noqa: PLC0415

        batch = self._inner._generation_batch
        batch._eval_pending_state()
        live = [int(uid) for uid in batch.uids]
        for uid in waiting:
            entry = _DEFERRED.pop(uid)
            try:
                if uid in live:
                    apc.commit_prefix_blocks(
                        entry.manager,
                        batch.prompt_cache,
                        entry.ids,
                        batch_idx=live.index(uid),
                        extra_hash=entry.extra_hash,
                        skip_first_n_tokens=entry.skip,
                        blocks_in_use=entry.blocks,
                    )
                else:
                    entry.manager.release(entry.blocks)
            except Exception as exc:  # noqa: BLE001 - a cache that cannot be filled must not stop a decode
                entry.manager.release(entry.blocks)
                log.get("vision").warning("prompt_cache_skipped", error=str(exc))

    @property
    def has_work(self) -> bool:
        return bool(self._inner.has_work)

    def close(self) -> None:
        for uid in self._uids:
            if self._mtp is not None:
                self._mtp.forget(uid)
            _RECORDS.pop(uid, None)
            _drop_deferred(uid)
        self._uids.clear()
        self._rows.clear()
        self._inner.close()


class MlxVlmBackend:
    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        image_cache_bytes: int = 0,
        prefill_rows: int = 2,
        mtp: MtpDecoder | None = None,
        prefill: PrefillSettings = DEFAULT_SETTINGS,
        sizing: Sizing = Sizing.FIXED,
        activation_bytes_per_token: int = 0,
        calibrated_activation_bytes_per_token: int = 0,
    ) -> None:
        self._mtp = mtp
        self._prefill = prefill
        self._sizing = sizing
        # The model's shape gives the first estimate; a measurement replaces it, from earlier
        # runs (the gateway hands it back) and from this engine's own prompt passes.
        self._activation_prior = activation_bytes_per_token
        self._activation_measured = calibrated_activation_bytes_per_token
        self._passes_measured = 0
        self._working_bytes = 0
        self._live_runners: weakref.WeakSet[_Runner] = weakref.WeakSet()
        self._step_tokens = prefill.step_tokens
        self._model = model
        self._processor = processor
        self._prefill_rows = prefill_rows
        self._prefix: Any = None
        self._whole_snapshots = False
        self._runners = 0
        # The prefix-cache patches are installed later; refuse now, while the engine can still
        # tell the gateway why it will not start.
        require_supported_mlx_vlm()
        install_deepstack_merge()
        install_padded_sparse_decode()
        install_plain_projections()
        install_prefill(model, prefill)
        tower = getattr(model, "vision_tower", None)
        if tower is not None and image_cache_bytes > 0:
            cache_vision_tower(tower, ImageFeatureCache(image_cache_bytes))

    def configure_prefix_cache(self, budget_bytes: int, kv_bytes_per_token: int) -> None:
        from mlx_vlm import apc  # noqa: PLC0415

        blocks = budget_bytes // max(1, PREFIX_BLOCK_TOKENS * kv_bytes_per_token)
        self._prefix = None
        mode = apc.model_apc_mode(self._model.language_model)
        if blocks < MIN_PREFIX_BLOCKS or mode is None:
            return
        self._whole_snapshots = mode == WHOLE_SNAPSHOTS
        install_prefix_reuse()
        install_reply_harvest()
        install_deferred_harvest()
        self._prefix = apc.APCManager(
            num_blocks=int(blocks),
            block_size=PREFIX_BLOCK_TOKENS,
            overrides={
                "memory_max_gb": budget_bytes / (1 << 30),
                "checkpoint_entries": auto_sizing.snapshot_entries(
                    budget_bytes, kv_bytes_per_token, self._sizing
                ),
                "checkpoint_interval_tokens": self._prefill.checkpoint_tokens,
            },
        )

    def bind_working(self, working_bytes: int) -> None:
        self._working_bytes = working_bytes
        self._bound_step()

    @property
    def activation_bytes_per_token(self) -> int:
        return self._activation_measured or self._activation_prior

    def _bound_step(self) -> None:
        step = auto_sizing.prefill_step_tokens(
            self._prefill.step_tokens,
            explicit=self._prefill.step_explicit,
            working=self._working_bytes,
            activation_bytes_per_token=self.activation_bytes_per_token,
            floor=MIN_VISION_PREFILL_TOKENS,
            mode=self._sizing,
        )
        if step == self._step_tokens:
            return
        log.get("modalities").info(
            "vision_prefill_step_bounded",
            configured=self._prefill.step_tokens,
            step=step,
            working=self._working_bytes,
            activation_bytes_per_token=self.activation_bytes_per_token,
            measured=self._activation_measured > 0,
        )
        self._step_tokens = step
        for runner in list(self._live_runners):
            runner.set_step(step)

    def _note_pass(self, tokens: int, working_bytes: int) -> None:
        """One prompt pass was measured. The first pass of the engine also pays for kernels
        and buffers that are set up once, and a short pass says little per token: neither
        counts. The most any other pass cost per token is what the step is bounded with."""
        self._passes_measured += 1
        if self._passes_measured <= WARMUP_PASSES or tokens < ACTIVATION_SAMPLE_MIN_TOKENS:
            return
        per_token = -(-working_bytes // tokens)
        if per_token <= self._activation_measured:
            return
        self._activation_measured = per_token
        self._bound_step()

    @property
    def prefill_step_tokens(self) -> int:
        return self._step_tokens

    def prefix_resident_bytes(self) -> int:
        return int(self._prefix.resident_bytes()) if self._prefix is not None else 0

    def _semantic_hash(self, pixels: Any, digest: bytes | None) -> int:
        from mlx_vlm import apc  # noqa: PLC0415

        if digest is not None:
            image_hash = int.from_bytes(digest[:HASH_SIGNED_BYTES], "little", signed=True)
        elif pixels is not None:
            image_hash = apc.hash_image_payload(pixel_values=pixels)
        else:
            image_hash = 0
        return int(
            apc.semantic_extra_hash(
                tenant=None,
                image_hash=image_hash,
                media=dict.fromkeys(MEDIA_KEYS),
                model=self._model.language_model,
                processor=self._processor,
            )
        )

    def embed(self, prompt: str, images: list[Any]) -> Embedded:
        from mlx_vlm.generate.dispatch import should_add_special_tokens  # noqa: PLC0415
        from mlx_vlm.utils import prepare_inputs  # noqa: PLC0415

        config = self._model.config
        digest = image_digest(images) if images else None
        inputs = prepare_inputs(
            self._processor,
            images=images or None,
            prompts=prompt,
            image_token_index=getattr(config, "image_token_index", None),
            add_special_tokens=should_add_special_tokens(config.model_type, self._processor),
        )
        extra = {
            key: value
            for key, value in inputs.items()
            if key not in ("input_ids", "pixel_values", "attention_mask")
        }
        return self._embed(
            inputs["input_ids"],
            inputs.get("pixel_values"),
            inputs.get("attention_mask"),
            extra,
            digest,
        )

    def embed_ids(self, ids: list[int]) -> Embedded:
        return self._embed(mx.array([ids]), None, None, {}, None)

    def _embed(
        self,
        input_ids: mx.array,
        pixels: Any,
        mask: Any,
        extra: dict[str, Any],
        digest: bytes | None,
    ) -> Embedded:
        token = IMAGE_DIGEST.set(digest)
        try:
            features = self._model.get_input_embeddings(input_ids, pixels, mask=mask, **extra)
        finally:
            IMAGE_DIGEST.reset(token)
        kwargs = {**extra, **{k: v for k, v in features.to_dict().items() if v is not None}}
        if self._prefix is not None:
            kwargs["_apc_semantic_hash"] = self._semantic_hash(pixels, digest)
        return Embedded(ids=cast(list[int], input_ids.squeeze(0).tolist()), kwargs=kwargs)

    @property
    def draft_stats(self) -> DraftStats | None:
        return self._mtp.stats if self._mtp is not None else None

    def runner(
        self, sampler: Sampler, *, greedy: bool, capacity: int, draft: bool = True
    ) -> Runner:
        from mlx_vlm.generate.ar import BatchGenerator  # noqa: PLC0415

        self._runners += 1
        inner = BatchGenerator(
            self._model.language_model,
            self._processor,
            sampler=sampler,
            greedy_sampling=greedy,
            compute_logprobs=False,
            completion_batch_size=capacity,
            prefill_batch_size=self._prefill_rows,
            prefill_step_size=self._step_tokens,
            manage_wired_limit=False,
            apc_manager=self._prefix,
        )
        if not hasattr(inner, "uid_count"):
            raise IncompatibleMlxVlm(
                "mlx-vlm's BatchGenerator no longer numbers requests by uid_count"
            )
        if not hasattr(inner, "_generation_batch"):
            raise IncompatibleMlxVlm("mlx-vlm's BatchGenerator no longer keeps _generation_batch")
        inner.uid_count = self._runners * _UID_SPAN
        runner = _Runner(
            inner,
            self._prefix,
            whole_snapshots=self._whole_snapshots,
            mtp=self._mtp if draft else None,
            on_pass=self._note_pass if self._measures_passes else None,
        )
        self._live_runners.add(runner)
        return runner

    @property
    def _measures_passes(self) -> bool:
        """Automatic sizing measures every engine, also one whose step the user set: the
        gateway keeps the measurement for the loads that leave the step open."""
        return self._sizing is Sizing.AUTO

    def detokenizer(self) -> Detokenizer:
        from mlx_vlm.tokenizer_utils import make_streaming_detokenizer  # noqa: PLC0415

        detokenizer: Detokenizer = make_streaming_detokenizer(self._processor)
        return detokenizer

    def wired(self) -> AbstractContextManager[Any]:
        from mlx_vlm.generate import generation_stream, wired_limit  # noqa: PLC0415

        return wired_limit(self._model, [generation_stream])  # type: ignore[no-any-return]

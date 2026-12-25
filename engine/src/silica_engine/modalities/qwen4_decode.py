"""Decoding Qwen4 through mlx-vlm: what the engine changes about a verify pass and the cache.

Past about 2000 tokens of context Qwen4 attends to a selection of blocks of the context instead
of all of it. mlx-vlm checks a guessed block of tokens against that selection two positions at a
time, so a pass of five positions runs the attention of each of the ten attention layers three
times. `install_wide_verify` runs all the positions of a pass through the indexed kernel at once.
Every position keeps the blocks it would select on its own and goes through the kernel the pairs
use, so the two agree; the weights are compared on a probe before it is switched on.

The pass that crosses into the selection stays with mlx-vlm. Its first positions still see the
whole context, and decoding reads those with the dense attention: the kernel would round them
another way, and tens of layers grow that rounding into other tokens.

Each attention layer also keeps the raw keys of its indexer, and mlx-vlm joins the history to the
new keys with a copy of the whole history at every step. `install_index_buffer` writes them into a
buffer that grows by a quarter when it is full, so a step copies only what it adds. The values
that come out are the same.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, cast

import mlx.core as mx

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error

LANGUAGE_MODULE: Final = "mlx_vlm.models.qwen4_exp.language"
KERNEL_MODULE: Final = "mlx_vlm.models.qwen4_exp.qsa_kernel"
WIDE_FLAG: Final = "silica_wide_verify"
WIDE_INSTALLED: Final = "silica_wide_verify_installed"
# Positions of the smallest pass that the stock code splits.
PAIR: Final = 2
# The probe lowers the number of blocks an attention layer keeps to this, so that a few dozen
# tokens of context are enough to reach the selection (the real figure needs about two thousand).
PROBE_TOPK: Final = 4
PROBE_WINDOWS: Final = (
    # (tokens of context before the pass, counted from the last one that sees the whole context;
    # positions in the pass): the first pass that is wholly inside the selection, an odd one deep
    # in it, and one that crosses into it, which must come out as mlx-vlm computes it.
    (0, 6),
    (17, 5),
    (-2, 6),
)
PROBE_SEED: Final = 20240612
# The buffer of index keys gains at least this many positions when it is full, and a quarter of
# its length when that is more.
INDEX_MIN_STEP: Final = 256
INDEX_GROWTH_DIVISOR: Final = 4
INDEX_FLAG: Final = "silica_index_buffer"
INDEX_INSTALLED: Final = "silica_index_buffer_installed"
INDEX_STOCK: Final = "silica_stock_update_indexer"
# The probe of the buffer: rows, width of an index key, and the appends and roll-backs it makes
# (a length to append, or minus the length to take back). It crosses the first growth of the buffer.
PROBE_ROWS: Final = 2
PROBE_INDEX_WIDTH: Final = 8
PROBE_APPENDS: Final = (INDEX_MIN_STEP + 44, 1, 1, -2, 3, 1, -1, INDEX_MIN_STEP, 1, -5, 2)

# What the wide pass takes from mlx-vlm; without all of it the pass stays off.
REQUIRED: Final = (
    f"{LANGUAGE_MODULE}:Qwen4ExpBatchInvariantForward._qsa_attention",
    f"{LANGUAGE_MODULE}:Qwen4ExpBatchInvariantForward._linear",
    f"{LANGUAGE_MODULE}:Qwen4ExpBatchInvariantForward._linears",
    f"{LANGUAGE_MODULE}:Qwen4ExpQSAIndexer.select_from_projected",
    f"{LANGUAGE_MODULE}:Qwen4ExpQSAIndexer.build_mask",
    f"{LANGUAGE_MODULE}:Qwen4ExpAttention._prepare_projected_qkv",
    f"{LANGUAGE_MODULE}:_qwen3_5_left_padding_info",
    f"{LANGUAGE_MODULE}:LanguageModel.speculative_logits_from_hidden",
    f"{KERNEL_MODULE}:dispatch_qsa_attention",
)
_log = log.get("vision")


def _language() -> Any:
    return importlib.import_module(LANGUAGE_MODULE)


def _indexers(model: Any) -> list[Any]:
    language_model = getattr(model, "language_model", None)
    modules = getattr(language_model, "modules", None)
    if modules is None:
        return []
    indexer = _language().Qwen4ExpQSAIndexer
    return [module for module in modules() if isinstance(module, indexer)]


def sparse_start_tokens(model: Any) -> int | None:
    """The context length at which attention starts to select blocks (None: it never does)."""
    found = _indexers(model)
    if not found:
        return None
    return int((found[0].block_topk + 1) * found[0].compress_ratio)


def wide_verify_enabled() -> bool:
    return bool(getattr(_language().Qwen4ExpBatchInvariantForward, WIDE_FLAG, False))


def _wide_applies(attention: Any, hidden: mx.array, cache: Any) -> bool:
    """Whether the stock code would split this pass into pairs."""
    if hidden.shape[1] <= PAIR or cache is None:
        return False
    padding = _language()._qwen3_5_left_padding_info(cache)
    if padding is not None and padding[1] != 0:
        return False
    past = getattr(cache, "index_offset", getattr(cache, "offset", 0))
    if isinstance(past, mx.array):
        return False
    indexer = attention.indexer
    sparse_start = (indexer.block_topk + 1) * indexer.compress_ratio
    # Every position must select: one that still sees the whole context is read densely by the
    # decoder, and the crossing pass is left to mlx-vlm, which gives each position its own path.
    return bool(int(past) + 1 >= sparse_start)


def _wide_attention(
    forward: Any, attention: Any, hidden: mx.array, cache: Any, position_ids: Any
) -> mx.array:
    """The sparse branch of mlx-vlm's `_qsa_attention`, for as many positions as the pass has."""
    from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention  # noqa: PLC0415

    indexer = attention.indexer
    projected = forward._linear(indexer.index_qk_proj, hidden)
    selection = indexer.select_from_projected(projected, cache, position_ids)
    batch, length, _ = hidden.shape
    q_proj, keys, values = forward._linears(
        (attention.q_proj, attention.k_proj, attention.v_proj), hidden
    )
    queries, keys, values, gate, _ = attention._prepare_projected_qkv(
        q_proj, keys, values, cache, position_ids, None, None
    )
    output = dispatch_qsa_attention(
        queries,
        keys,
        values,
        selection.selected_blocks,
        selection.query_ends,
        cache=cache,
        scale=attention.scale,
        block_size=indexer.compress_ratio,
        causal=True,
        mask=None,
        mask_factory=lambda: indexer.build_mask(selection),
        allow_sparse_decode=True,
    )
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    result: mx.array = forward._linear(attention.o_proj, output * mx.sigmoid(gate))
    return result


def install_wide_verify_hook() -> None:
    """Put the wide pass beside mlx-vlm's attention, switched off; once per process."""
    forward = _language().Qwen4ExpBatchInvariantForward
    if getattr(forward, WIDE_INSTALLED, False):
        return
    previous = forward._qsa_attention

    def attention_with_wide_pass(
        self: Any, attention: Any, hidden: mx.array, cache: Any, *rest: Any
    ) -> Any:
        position_ids, mask = rest
        if getattr(forward, WIDE_FLAG, False) and _wide_applies(attention, hidden, cache):
            return _wide_attention(self, attention, hidden, cache, position_ids)
        return previous(self, attention, hidden, cache, position_ids, mask)

    forward._qsa_attention = attention_with_wide_pass
    setattr(forward, WIDE_INSTALLED, True)
    setattr(forward, WIDE_FLAG, False)


def set_wide_verify(enabled: bool) -> None:
    """The bare switch, without the probe: `enable_wide_verify` is what the engine calls."""
    install_wide_verify_hook()
    setattr(_language().Qwen4ExpBatchInvariantForward, WIDE_FLAG, enabled)


@contextmanager
def _probe_topk(model: Any) -> Iterator[None]:
    indexers = _indexers(model)
    saved = [indexer.block_topk for indexer in indexers]
    for indexer in indexers:
        indexer.block_topk = min(indexer.block_topk, PROBE_TOPK)
    try:
        yield
    finally:
        for indexer, value in zip(indexers, saved, strict=True):
            indexer.block_topk = value


def verify_probe(model: Any, context: int, width: int, salt: int) -> mx.array:
    """The hidden states of a pass of `width` random tokens after `context` random ones."""
    lm = model.language_model
    key = mx.random.key(PROBE_SEED + salt)
    tokens = mx.random.randint(0, int(lm.args.vocab_size), (1, context + width), key=key)
    cache = lm.make_cache()
    lm(tokens[:, :context], cache=cache)
    hidden, _, transaction = lm.speculative_verify_hidden(tokens[:, context:], cache)
    transaction.abort()
    mx.eval(hidden)
    return hidden  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class WideVerifyCheck:
    """A pass checked whole against the same pass checked in pairs, over the probe passes."""

    # The largest difference of the hidden states, relative to their magnitude.
    relative_error: float
    # Positions whose most likely token differs: each would change what a pass accepts.
    token_flips: int

    @property
    def passed(self) -> bool:
        return self.token_flips == 0 and self.relative_error <= SELF_CHECK_RTOL


def _top_tokens(model: Any, hidden: mx.array) -> mx.array:
    logits = model.language_model.speculative_logits_from_hidden(hidden)
    return mx.argmax(logits, axis=-1)


def wide_verify_check(model: Any) -> WideVerifyCheck:
    """Compare the wide pass with mlx-vlm's pairs on the model's own weights (see
    PROBE_WINDOWS): how far the hidden states are apart, and whether any token changes."""
    previous = wide_verify_enabled()
    worst = 0.0
    flips = 0
    try:
        with _probe_topk(model):
            # The last context length at which a new position still sees the whole context.
            dense_end = (sparse_start_tokens(model) or 0) - 1
            for salt, (offset, width) in enumerate(PROBE_WINDOWS):
                context = dense_end + offset
                set_wide_verify(False)
                stock = verify_probe(model, context, width, salt)
                set_wide_verify(True)
                wide = verify_probe(model, context, width, salt)
                worst = max(worst, relative_error([stock], [wide]))
                differ = _top_tokens(model, stock) != _top_tokens(model, wide)
                flips += int(cast(int, mx.sum(differ).item()))
    finally:
        set_wide_verify(previous)
    return WideVerifyCheck(relative_error=worst, token_flips=flips)


def _missing() -> list[str]:
    missing: list[str] = []
    for path in REQUIRED:
        module_name, _, dotted = path.partition(":")
        target: Any = importlib.import_module(module_name)
        try:
            for name in dotted.split("."):
                target = getattr(target, name)
        except AttributeError:
            missing.append(path)
    return missing


def enable_wide_verify(model: Any, enabled: bool = True) -> bool:
    """Switch the wide pass on or off for this process; True when it is on afterwards.

    Switching on compares it with mlx-vlm's pairs on the loaded weights first and stays off,
    with a warning, when a token differs or the hidden states are further apart than the fast
    path's tolerance."""
    if not enabled or sparse_start_tokens(model) is None:
        set_wide_verify(False)
        return False
    missing = _missing()
    if missing:
        _log.warning("wide_verify_unavailable", missing=missing)
        set_wide_verify(False)
        return False
    check = wide_verify_check(model)
    if not check.passed:
        _log.warning(
            "wide_verify_self_check_failed",
            relative_error=check.relative_error,
            tolerance=SELF_CHECK_RTOL,
            token_flips=check.token_flips,
        )
        set_wide_verify(False)
        return False
    _log.info(
        "wide_verify_self_check",
        relative_error=check.relative_error,
        tolerance=SELF_CHECK_RTOL,
        token_flips=check.token_flips,
    )
    set_wide_verify(True)
    return True


# --- index keys without copying the history -------------------------------------------------


def _common_dtype(first: mx.Dtype, second: mx.Dtype) -> mx.Dtype:
    """The type a concatenation of the two would have."""
    return mx.concatenate([mx.zeros((0,), dtype=first), mx.zeros((0,), dtype=second)], axis=0).dtype


def _grown(buffer: mx.array, used: int, needed: int, axis: int) -> mx.array:
    """`buffer` with room for `needed` positions along `axis`; the first `used` are kept."""
    capacity = buffer.shape[axis]
    if needed <= capacity:
        return buffer
    target = max(needed, capacity + max(INDEX_MIN_STEP, capacity // INDEX_GROWTH_DIVISOR))
    shape = list(buffer.shape)
    shape[axis] = target
    grown = mx.zeros(shape, dtype=buffer.dtype)
    keep = [slice(None)] * buffer.ndim
    keep[axis] = slice(0, used)
    grown[tuple(keep)] = buffer[tuple(keep)]
    return grown


def _append(buffer: mx.array | None, used: int, new: mx.array, axis: int) -> mx.array:
    """Write `new` after the first `used` positions of `buffer` along `axis` (allocating the
    buffer for the first write); the result holds the used positions and the new ones."""
    length = new.shape[axis]
    if buffer is None:
        shape = list(new.shape)
        shape[axis] = length + INDEX_MIN_STEP
        buffer = mx.zeros(shape, dtype=new.dtype)
    dtype = _common_dtype(buffer.dtype, new.dtype)
    buffer = _grown(buffer.astype(dtype), used, used + length, axis)
    place = [slice(None)] * buffer.ndim
    place[axis] = slice(used, used + length)
    buffer[tuple(place)] = new.astype(dtype)
    return buffer


def _same_rank(cached: mx.array | None, new: mx.array) -> tuple[mx.array | None, mx.array]:
    """Positions are 2-D for text and 3-D for MRoPE; a cache that meets the other kind promotes
    the 2-D side, as mlx-vlm does."""
    if cached is None or cached.ndim == new.ndim:
        return cached, new
    if cached.ndim == 3 and new.ndim == 2:
        return cached, mx.broadcast_to(new[None], (cached.shape[0], *new.shape))
    if cached.ndim == 2 and new.ndim == 3:
        return mx.broadcast_to(cached[None], (new.shape[0], *cached.shape)), new
    raise ValueError(
        f"QSA position IDs must be 2-D text positions or 3-D MRoPE positions, got "
        f"cached={cached.shape} and current={new.shape}."
    )


def _buffered_update(
    cache: Any, keys: mx.array, position_ids: mx.array
) -> tuple[mx.array, mx.array]:
    used = 0 if cache.index_keys is None else cache.index_offset
    cached_positions, position_ids = _same_rank(cache.index_position_ids, position_ids)
    cache.index_keys = _append(cache.index_keys, used, keys, 1)
    cache.index_position_ids = _append(cached_positions, used, position_ids, -1)
    cache.index_offset = used + keys.shape[1]
    return (
        cache.index_keys[:, : cache.index_offset],
        cache.index_position_ids[..., : cache.index_offset],
    )


def install_index_buffer_hook() -> None:
    """Teach the batch cache of Qwen4's attention layers to keep index keys in a buffer, once per
    process; it stays off until `set_index_buffer`."""
    cache_class = _language().BatchQSAKVCache
    if getattr(cache_class, INDEX_INSTALLED, False):
        return
    update, finalize = cache_class.update_indexer, cache_class.finalize
    setattr(cache_class, INDEX_STOCK, update)

    def buffered_update(self: Any, keys: mx.array, position_ids: mx.array) -> Any:
        if getattr(cache_class, INDEX_FLAG, False):
            return _buffered_update(self, keys, position_ids)
        return update(self, keys, position_ids)

    def exact_finalize(self: Any) -> Any:
        # Rolling the rows by their right padding must not carry the unused end of a buffer in.
        if self.index_keys is not None and self.index_keys.shape[1] != self.index_offset:
            self.index_keys = self.index_keys[:, : self.index_offset]
            self.index_position_ids = self.index_position_ids[..., : self.index_offset]
        return finalize(self)

    cache_class.update_indexer = buffered_update
    cache_class.finalize = exact_finalize
    setattr(cache_class, INDEX_INSTALLED, True)
    setattr(cache_class, INDEX_FLAG, False)


def set_index_buffer(enabled: bool) -> None:
    """The bare switch, without the probe: `enable_index_buffer` is what the engine calls."""
    install_index_buffer_hook()
    setattr(_language().BatchQSAKVCache, INDEX_FLAG, enabled)


def index_buffer_enabled() -> bool:
    return bool(getattr(_language().BatchQSAKVCache, INDEX_FLAG, False))


def index_buffer_matches() -> bool:
    """Whether the buffer hands out exactly what mlx-vlm's own update does, over the appends and
    roll-backs of a decode (see PROBE_APPENDS), with 3-D positions and several rows."""
    cache_class = _language().BatchQSAKVCache
    install_index_buffer_hook()
    stock_update = getattr(cache_class, INDEX_STOCK)
    stock, buffered = cache_class([0] * PROBE_ROWS), cache_class([0] * PROBE_ROWS)
    key = mx.random.key(PROBE_SEED)
    position = 0
    for step in PROBE_APPENDS:
        if step < 0:
            for cache in (stock, buffered):
                cache.index_offset += step
            position += step
            continue
        key, draw = mx.random.split(key)
        keys = mx.random.normal((PROBE_ROWS, step, PROBE_INDEX_WIDTH), key=draw)
        positions = mx.broadcast_to(
            mx.arange(position, position + step, dtype=mx.int32), (3, PROBE_ROWS, step)
        )
        position += step
        wanted = stock_update(stock, keys, positions)
        got = _buffered_update(buffered, keys, positions)
        if not all(mx.array_equal(a, b).item() for a, b in zip(wanted, got, strict=True)):
            return False
        if stock.index_offset != buffered.index_offset:
            return False
    return True


def enable_index_buffer(enabled: bool = True) -> bool:
    """Switch the index-key buffer on or off for this process; True when it is on afterwards.
    Switching on runs the probe first and stays off, with a warning, if it finds a difference."""
    if enabled and not index_buffer_matches():
        _log.warning("index_buffer_self_check_failed")
        enabled = False
    set_index_buffer(enabled)
    return enabled

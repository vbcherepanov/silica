"""Reading the prompt of a Qwen4 model through mlx-vlm: what the engine changes about it.

mlx-vlm multiplies a few small quantised projections of Qwen4 (the injection gate of every
hyper-connection, the two gates of every GatedDeltaNet layer and the shared-expert gate) one token
row at a time, with a gather matmul of a single row, so that a long chunk rounds exactly as a
single-token step does. For a chunk of a prompt that exactness buys nothing a user can see and
costs a kernel launch pattern as long as the chunk. `install_plain_prefill` multiplies such a chunk
as a whole, once the weights have been compared on random inputs.
"""

from __future__ import annotations

import contextvars
import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx
import numpy as np

from silica_engine import log
from silica_engine.fastpath.check import SELF_CHECK_RTOL, probe_input, relative_error
from silica_engine.modalities import ngram_table
from silica_engine.modalities.ngram_table import HashParams, MappedTable

LANGUAGE_MODULE: Final = "mlx_vlm.models.qwen4_exp.language"
PROJECTION: Final = "_row_invariant_quantized_projection"
# A chunk this long or shorter keeps the row-wise multiplication: speculative verification and the
# last tokens of a prompt are as long as a decode block (8 positions in mlx-vlm), and they must
# round as a single step does.
PLAIN_PREFILL_MIN_TOKENS: Final = 16
PROBE_TOKENS: Final = 2 * PLAIN_PREFILL_MIN_TOKENS
# The modules that call the projection, and the attributes holding the projections.
PROJECTION_HOLDERS: Final = {
    "Qwen4ExpGatedResidual": ("block_inject_weight",),
    "Qwen4ExpGatedDeltaNet": ("in_proj_a", "in_proj_b"),
    "Qwen4ExpSparseMoeBlock": ("shared_expert_gate",),
}
INSTALLED_FLAG: Final = "silica_plain_prefill"

Projection = Callable[[Any, mx.array], mx.array]


def _language() -> Any:
    return importlib.import_module(LANGUAGE_MODULE)


def plain_prefill_installed() -> bool:
    return bool(getattr(getattr(_language(), PROJECTION), INSTALLED_FLAG, False))


def _plain_for(original: Projection) -> Projection:
    def projection(linear: Any, x: mx.array) -> mx.array:
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > PLAIN_PREFILL_MIN_TOKENS:
            return linear(x)  # type: ignore[no-any-return]
        return original(linear, x)

    projection.silica_plain_prefill = True  # type: ignore[attr-defined]
    projection.silica_original = original  # type: ignore[attr-defined]
    return projection


def _input_dims(linear: Any) -> int:
    if "scales" in linear:
        return int(linear["scales"].shape[-1]) * int(linear.group_size)
    return int(linear["weight"].shape[-1])


def _projections(model: Any) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    for module in model.modules():
        for name in PROJECTION_HOLDERS.get(type(module).__name__, ()):
            linear = module.get(name)
            if linear is not None:
                found.append((f"{type(module).__name__}.{name}", linear))
    return found


def _worst_error(model: Any, original: Projection) -> tuple[float, str]:
    worst, where = 0.0, ""
    for salt, (name, linear) in enumerate(_projections(model)):
        dtype = linear["scales"].dtype if "scales" in linear else linear["weight"].dtype
        x = probe_input((1, PROBE_TOKENS, _input_dims(linear)), dtype, salt)
        error = relative_error([original(linear, x)], [linear(x)])
        if error >= worst:
            worst, where = error, name
    return worst, where


def install_plain_prefill(model: Any) -> bool:
    """Multiply long prompt chunks of Qwen4 as a whole; False when the weights do not allow it.

    The projection of every layer is compared on random inputs, row by row against whole; the
    first one off by more than the fast path's tolerance leaves mlx-vlm's multiplication in place
    and logs why. Affects the whole process, once.
    """
    language = _language()
    current: Projection = getattr(language, PROJECTION)
    if getattr(current, INSTALLED_FLAG, False):
        return True
    error, where = _worst_error(model, current)
    if error > SELF_CHECK_RTOL:
        log.get("vision").warning(
            "plain_prefill_self_check_failed",
            component=where,
            relative_error=error,
            tolerance=SELF_CHECK_RTOL,
        )
        return False
    setattr(language, PROJECTION, _plain_for(current))
    return True


def restore_row_invariant() -> None:
    """Put mlx-vlm's own multiplication back (for tests and for comparing on and off)."""
    language = _language()
    current = getattr(language, PROJECTION)
    if getattr(current, INSTALLED_FLAG, False):
        setattr(language, PROJECTION, current.silica_original)


# --- reading ahead in the n-gram table ------------------------------------------------------------

READAHEAD_ATTRIBUTE: Final = "_silica_readahead"
PLAN_ATTRIBUTE: Final = "_silica_ngram_plan"
BATCH_CLASS: Final = "mlx_vlm.generate.ar:PromptProcessingBatch"
EMBEDDING_CLASS: Final = "Qwen4ExpNGramEmbedding"
PLE_CACHE_SLOT: Final = 3


@dataclass(slots=True)
class PromptPlan:
    """The prompt of a lone request as the PLE layers see it, in NumPy, before the model runs it.

    `histories` maps a layer to the tokens before the prompt (what its cache carried) followed
    by the prompt, which is all a layer needs to know which rows any chunk will read.
    """

    length: int
    histories: dict[int, np.ndarray[Any, Any]]


@dataclass(frozen=True, slots=True)
class Window:
    """The chunk of the prompt the model is about to run, for the PLE layers to look up."""

    ahead: Readahead
    plan: PromptPlan
    start: int

    def ids(self, layer: int, length: int) -> np.ndarray[Any, Any] | None:
        """Rows of `length` tokens from `start` for `layer`; None where the plan has no answer."""
        return self.ahead.rows(self.plan, layer, self.start, length)


ACTIVE: Final = contextvars.ContextVar[Window | None]("silica_ngram_window", default=None)


class Readahead:
    """Knows the hash of every PLE layer of a model and warms the table a chunk ahead."""

    def __init__(self, tables: list[ngram_table.MappedTable], layers: dict[int, HashParams]):
        self._tables = tables
        self._layers = layers

    def rows(
        self, plan: PromptPlan, layer: int, start: int, length: int
    ) -> np.ndarray[Any, Any] | None:
        params, history = self._layers.get(layer), plan.histories.get(layer)
        if params is None or history is None or length < 1 or start + length > plan.length:
            return None
        window = history[start : start + params.context_len + length]
        return ngram_table.row_ids(window, params, length)

    def plan(self, batch: Any) -> PromptPlan | None:
        """The plan of a batch that has not run yet: one row, its columns and its caches."""
        padded = batch._right_pad_per_row  # a lone row is padded by nothing
        if len(batch.uids) != 1 or (padded is not None and any(padded)):
            return None
        tokens = np.asarray(batch._input_ids, dtype=np.int64)
        if tokens.shape[0] != 1:
            return None
        histories: dict[int, np.ndarray[Any, Any]] = {}
        for layer, params in self._layers.items():
            carried = batch.prompt_cache[layer][PLE_CACHE_SLOT]
            context = ngram_table.initial_context(
                params, None if carried is None else np.asarray(carried)
            )
            if context.size != params.context_len:
                return None
            histories[layer] = np.concatenate([context, tokens[0]])
        return PromptPlan(int(tokens.shape[1]), histories)

    def warm(self, plan: PromptPlan, start: int, length: int) -> None:
        """Start reading the rows of the chunk `[start, start + length)` of the prompt."""
        for layer in self._layers:
            ids = self.rows(plan, layer, start, length)
            if ids is not None:
                for table in self._tables:
                    table.prefetch(ids)


def _next_chunk(batch: Any, start: int, remaining: int) -> tuple[int, int] | None:
    """Where the chunk after the one about to run starts, and how long it is.

    The rules of mlx-vlm's `prompt_step`: a step takes `prefill_step_size` columns but leaves the
    last one for the first token, and stops at a prefix-cache checkpoint. A wrong guess only
    warms rows nobody reads.
    """
    step = batch.prefill_step_size or remaining
    now = min(step, remaining - 1)
    checkpoint = batch._next_apc_checkpoint_column()
    if checkpoint is not None:
        now = min(now, checkpoint - start)
    left = remaining - now
    following = min(step, left - 1)
    return (start + now, following) if now > 0 and following > 0 else None


def _window(batch: Any) -> Window | None:
    ahead = getattr(batch.model, READAHEAD_ATTRIBUTE, None)
    if ahead is None:
        return None
    start = int(batch._processed_prompt_columns)
    plan = getattr(batch, PLAN_ATTRIBUTE, None)
    if plan is None and start == 0:
        plan = ahead.plan(batch)
        setattr(batch, PLAN_ATTRIBUTE, plan or False)
    if not plan:
        return None
    remaining = int(batch._input_ids.shape[1])
    if len(batch.uids) != 1 or plan.length - start != remaining:
        return None
    return Window(ahead, plan, start)


def _wrap_prompt_step(original: Callable[[Any], int]) -> Callable[[Any], int]:
    def prompt_step(batch: Any) -> int:
        window = _window(batch)
        if window is None:
            return original(batch)
        following = _next_chunk(batch, window.start, int(batch._input_ids.shape[1]))
        if following is not None:
            window.ahead.warm(window.plan, *following)
        token = ACTIVE.set(window)
        try:
            return original(batch)
        finally:
            ACTIVE.reset(token)

    prompt_step.silica_readahead = True  # type: ignore[attr-defined]
    prompt_step.silica_original = original  # type: ignore[attr-defined]
    return prompt_step


def _wrap_embedding(original: Callable[[Any, mx.array, Any], mx.array]) -> Any:
    def call(self: Any, input_ids: mx.array, cache: Any) -> mx.array:
        window = ACTIVE.get()
        table = self.ngram_embedding
        if window is None or cache is None or not isinstance(table, ngram_table.MappedTable):
            return original(self, input_ids, cache)
        rows = window.ids(int(self.layer_idx), int(input_ids.shape[-1]))
        if rows is None or input_ids.shape[0] != 1:
            return original(self, input_ids, cache)
        # mlx-vlm's own steps, except that the rows come from the plan instead of a graph that
        # the table would have to wait for.
        input_ids = input_ids.astype(mx.int64)
        previous = cache[PLE_CACHE_SLOT]
        if previous is None:
            previous = mx.full((1, self.context_len), self.eos_token_id, dtype=mx.int64)
        cache.update_window(
            PLE_CACHE_SLOT, mx.concatenate([previous, input_ids], axis=-1), self.context_len
        )
        embeddings = table.lookup(rows, ahead=True)
        return embeddings.reshape(*embeddings.shape[:-2], -1)

    call.silica_readahead = True  # type: ignore[attr-defined]
    call.silica_original = original  # type: ignore[attr-defined]
    return call


def _ple_embeddings(model: Any) -> list[Any]:
    return [m for m in model.modules() if type(m).__name__ == EMBEDDING_CLASS]


def install_ngram_readahead(model: Any) -> bool:
    """Look up the n-gram rows of a lone prompt from NumPy and read each chunk's rows ahead.

    `model` is the language model. Without a `MappedTable` in it, or with an mlx-vlm that lacks an
    attribute used here, nothing changes. The two mlx-vlm methods are wrapped once per process;
    only a model carrying the plan takes part.
    """
    embeddings = _ple_embeddings(model)
    tables = [e.ngram_embedding for e in embeddings if isinstance(e.ngram_embedding, MappedTable)]
    if not embeddings or len(tables) != len(embeddings):
        return False
    module_name, _, class_name = BATCH_CLASS.partition(":")
    batch_class = getattr(importlib.import_module(module_name), class_name)
    embedding_class = type(embeddings[0])
    missing = [
        name
        for name in ("prompt_step", "_next_apc_checkpoint_column")
        if not hasattr(batch_class, name)
    ]
    if missing:
        log.get("vision").warning("ngram_readahead_skipped", missing=missing)
        return False
    if not getattr(batch_class.prompt_step, "silica_readahead", False):
        batch_class.prompt_step = _wrap_prompt_step(batch_class.prompt_step)
    if not getattr(embedding_class.__call__, "silica_readahead", False):
        embedding_class.__call__ = _wrap_embedding(embedding_class.__call__)
    layers = {int(e.layer_idx): ngram_table.hash_params(e) for e in embeddings}
    unique = list({id(table): table for table in tables}.values())
    setattr(model, READAHEAD_ATTRIBUTE, Readahead(unique, layers))
    return True


def remove_ngram_readahead(model: Any) -> None:
    """Make `model` look rows up the way mlx-vlm does (the wrapped methods ignore it then)."""
    if hasattr(model, READAHEAD_ATTRIBUTE):
        delattr(model, READAHEAD_ATTRIBUTE)


# --- settings -------------------------------------------------------------------------------------

# mlx-vlm's own sizes: a prefill chunk, and the spacing of the prefix-cache checkpoints.
DEFAULT_STEP_TOKENS: Final = 2048
DEFAULT_CHECKPOINT_TOKENS: Final = 2048
QWEN4_LANGUAGE_MODULE: Final = LANGUAGE_MODULE


@dataclass(frozen=True, slots=True)
class PrefillSettings:
    """How the prompt of a Qwen4 model is read; the defaults are what mlx-vlm does alone."""

    plain: bool = True
    readahead: bool = True
    step_tokens: int = DEFAULT_STEP_TOKENS
    checkpoint_tokens: int = DEFAULT_CHECKPOINT_TOKENS
    # The step was set by the user: memory sizing leaves it alone.
    step_explicit: bool = False


DEFAULT_SETTINGS: Final = PrefillSettings()


def is_qwen4(model: Any) -> bool:
    language = getattr(model, "language_model", None)
    return type(language).__module__ == QWEN4_LANGUAGE_MODULE


def install_prefill(model: Any, settings: PrefillSettings) -> None:
    """Apply the Qwen4 settings to a loaded mlx-vlm model (the whole model, with its language
    model); any other model is left alone."""
    if not is_qwen4(model):
        return
    if settings.plain:
        install_plain_prefill(model)
    else:
        restore_row_invariant()
    if settings.readahead:
        install_ngram_readahead(model.language_model)
    else:
        remove_ngram_readahead(model.language_model)

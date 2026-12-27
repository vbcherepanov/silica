"""The decode step and the MTP verify pass of Qwen4 on the weights the prompt fast path merged.

mlx-vlm decodes one token, and verifies guessed tokens, through `Qwen4ExpBatchInvariantForward`,
which reads the weights out of the modules instead of calling them. The prompt fast path
(`accelerator`) leaves that forward alone, so every decode step still launched the router, the
shared gate, gate and up as separate kernels, and the glue between them one op at a time. With
`enable_fused_decode` the forward uses the merged weights and the fused MoE glue of the prompt
path for the blocks that have them; the stock path stays in place behind a switch and is what the
load-time check compares against.

Also here: how often the forward hands the GPU its queued work (`set_eval_stride`). mlx-vlm calls
`mx.async_eval` after every layer; a larger stride lets the graph of several layers be queued
before the first one runs.

The hyper-connections (80 of them in a 40-layer pass, eight tiny dependent kernels each) run as
two Metal kernels of `hyper_kernels` where the checkpoint's layout allows it. Their weights are
not merged (the down projection is 8-bit quantized and the injection gate dense, so there is no
one matmul to merge them into); the kernels read the stock weights where they are. They have their
own load-time check, like the merged forward, and stay off on their own when it fails.

Not touched, and why: attention (the indexer selects blocks between the projections); blocks whose
experts are paged from disk (their gather is the offload store's).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import mlx.core as mx

from silica_engine import log
from silica_engine.fastpath import hyper_kernels
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.fastpath.qwen4 import modules
from silica_engine.modalities.decode_options import AUTO_EVAL_STRIDE, MIN_EVAL_STRIDE

LANGUAGE_MODULE: Final = "mlx_vlm.models.qwen4_exp.language"
FORWARD_CLASS: Final = "Qwen4ExpBatchInvariantForward"
INSTALLED: Final = "silica_decode_installed"
FUSED_FLAG: Final = "silica_fused_decode"
HYPER_FLAG: Final = "silica_fused_hyper"
# Where a hyper-connection module keeps the geometry its kernels were checked for.
HYPER_ATTRIBUTE: Final = "_silica_hyper"
# Where the forward keeps mlx-vlm's own `_hyper_connection`, which the load-time check uses.
STOCK_HYPER_KEY: Final = "silica_stock_hyper"
STRIDE_ATTR: Final = "silica_eval_stride"
# Where mlx-vlm keeps the copy of the four GatedDeltaNet projections its width-one step makes.
STOCK_COPY_KEY: Final = "_fused_decode_linears"
# What the patches read of mlx-vlm; without all of it nothing is installed.
REQUIRED: Final = (
    f"{LANGUAGE_MODULE}:{FORWARD_CLASS}._feed_forward",
    f"{LANGUAGE_MODULE}:{FORWARD_CLASS}._gated_delta",
    f"{LANGUAGE_MODULE}:{FORWARD_CLASS}._hyper_connection",
    f"{LANGUAGE_MODULE}:{FORWARD_CLASS}._model",
    f"{LANGUAGE_MODULE}:_create_qwen3_5_attention_mask",
    f"{LANGUAGE_MODULE}:_create_qwen3_5_ssm_mask",
    f"{LANGUAGE_MODULE}:LanguageModel.speculative_verify_hidden",
    f"{LANGUAGE_MODULE}:LanguageModel.speculative_logits_from_hidden",
)
# The load-time check: a fixed prompt, then verify passes of 1..CHECK_WIDTH tokens after it.
CHECK_CONTEXT: Final = 24
CHECK_WIDTH: Final = 4
CHECK_SEED: Final = 20241209
# The hyper-connection check (see `HyperCheck`). Measured on the 35B checkpoint in float16 over the
# texts below, all 80 connections: relative difference to the stock ops at most 9.7e-4 (one unit in
# the last place of a float16 value near the largest), and at least 90 % of the outputs bit-equal.
# The bounds are ten times the first and about half the second, and a fifth of the 2e-2 of the
# end-to-end self-check: a wrong kernel is off by far more, a rounding of bfloat16 (8 times the
# unit) still passes.
HYPER_MAX_ERROR: Final = 1e-2
HYPER_MIN_EQUAL: Final = 0.5
HYPER_SCALE_FLOOR: Final = 1e-6
HYPER_CHECK_TEXTS: Final = (
    "The committee reviewed the proposal for the new bridge across the river, and after a long "
    "discussion about cost, safety and the effect on local traffic, it voted to approve the plan.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + "
    "fibonacci(n - 2)\n\nprint([fibonacci(i) for i in range(10)])",
    "Explain, step by step, how a transformer neural network processes a sentence, and why "
    "attention helps it use the words that came before.",
)
_log = log.get("fastpath")


def _language() -> Any:
    return importlib.import_module(LANGUAGE_MODULE)


def _forward_class() -> Any:
    return getattr(_language(), FORWARD_CLASS)


def missing() -> list[str]:
    """The entries of REQUIRED this mlx-vlm does not have."""
    found: list[str] = []
    for path in REQUIRED:
        module_name, _, dotted = path.partition(":")
        target: Any = importlib.import_module(module_name)
        try:
            for name in dotted.split("."):
                target = getattr(target, name)
        except AttributeError:
            found.append(path)
    return found


class _MergedProjections:
    """The forward as a GatedDeltaNet layer sees it, with its four projections as one matmul."""

    __slots__ = ("_forward", "_merged")

    def __init__(self, forward: Any, merged: modules.GdnMerged) -> None:
        self._forward = forward
        self._merged = merged

    def __getattr__(self, name: str) -> Any:
        return getattr(self._forward, name)

    def _linears(self, linears: Any, x: mx.array) -> tuple[mx.array, ...]:
        del linears
        return self._merged.in_proj.project(x, merged=True)


def _fusable_moe(block: Any) -> bool:
    if not modules.is_fused(block):
        return False
    merged = modules.merged_state(block)
    return isinstance(merged, modules.MoeMerged) and merged.gate_up is not None


def install_forward_hooks() -> bool:
    """Put the merged-weight paths and the eval stride beside mlx-vlm's forward, switched off at
    first (stock behaviour); once per process. False when this mlx-vlm lacks something."""
    forward = _forward_class()
    if getattr(forward, INSTALLED, False):
        return True
    absent = missing()
    if absent:
        _log.warning("fused_decode_unavailable", missing=absent)
        return False
    feed_forward, gated_delta, hyper_connection, run_layers = (
        forward._feed_forward,
        forward._gated_delta,
        forward._hyper_connection,
        forward._model,
    )
    language = _language()

    def fused_feed_forward(self: Any, block: Any, x: mx.array) -> Any:
        if getattr(forward, FUSED_FLAG, False) and x.ndim == 3 and _fusable_moe(block):
            return modules.moe_forward(block, modules.merged_state(block), x)
        return feed_forward(self, block, x)

    def fused_gated_delta(self: Any, layer: Any, inputs: mx.array, mask: Any, cache: Any) -> Any:
        if getattr(forward, FUSED_FLAG, False) and modules.is_fused(layer):
            merged = modules.merged_state(layer)
            if isinstance(merged, modules.GdnMerged):
                return gated_delta(_MergedProjections(self, merged), layer, inputs, mask, cache)
        return gated_delta(self, layer, inputs, mask, cache)

    def fused_hyper_connection(self: Any, module: Any, hidden: mx.array) -> Any:
        if getattr(forward, HYPER_FLAG, False):
            shape = getattr(module, HYPER_ATTRIBUTE, None)
            if (
                shape is not None
                and hidden.dtype == shape.dtype
                and hidden.shape[-1] == shape.width
            ):
                return hyper_kernels.hyper_connection(module, shape, hidden)
        return hyper_connection(self, module, hidden)

    def strided_model(self: Any, model: Any, *rest: Any) -> Any:
        stride = getattr(forward, STRIDE_ATTR, AUTO_EVAL_STRIDE)
        if stride == AUTO_EVAL_STRIDE:
            return run_layers(self, model, *rest)
        inputs, cache, inputs_embeds, position_ids = rest
        hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
        if cache is None:
            cache = [None] * len(model.layers)
        fa_mask = language._create_qwen3_5_attention_mask(hidden, cache[model.fa_idx])
        ssm_mask = language._create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
        for index, (layer, layer_cache) in enumerate(zip(model.layers, cache, strict=True), 1):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden = self._layer(layer, hidden, inputs, layer_mask, layer_cache, position_ids)
            if index % stride == 0:
                mx.async_eval(hidden)  # type: ignore[no-untyped-call]
        return hidden

    forward._feed_forward = fused_feed_forward
    forward._gated_delta = fused_gated_delta
    forward._hyper_connection = fused_hyper_connection
    setattr(forward, STOCK_HYPER_KEY, hyper_connection)
    forward._model = strided_model
    setattr(forward, INSTALLED, True)
    setattr(forward, FUSED_FLAG, False)
    setattr(forward, HYPER_FLAG, False)
    setattr(forward, STRIDE_ATTR, AUTO_EVAL_STRIDE)
    return True


def set_fused_decode(enabled: bool) -> None:
    """The bare switch, without the check: `enable_fused_decode` is what the engine calls."""
    if not enabled and not getattr(_forward_class(), INSTALLED, False):
        return
    if install_forward_hooks():
        setattr(_forward_class(), FUSED_FLAG, enabled)


def fused_decode_enabled() -> bool:
    return bool(getattr(_forward_class(), FUSED_FLAG, False))


def set_fused_hyper(enabled: bool) -> None:
    """The bare switch of the hyper-connection kernels, without the check."""
    if not enabled and not getattr(_forward_class(), INSTALLED, False):
        return
    if install_forward_hooks():
        setattr(_forward_class(), HYPER_FLAG, enabled)


def fused_hyper_enabled() -> bool:
    return bool(getattr(_forward_class(), HYPER_FLAG, False))


def set_eval_stride(stride: int) -> bool:
    """Hand the GPU its queued work every `stride` layers; True when the stride is in force."""
    if stride < MIN_EVAL_STRIDE:
        raise ValueError(f"the eval stride must be at least {MIN_EVAL_STRIDE}, got {stride}")
    if stride == AUTO_EVAL_STRIDE and not getattr(_forward_class(), INSTALLED, False):
        return True
    if not install_forward_hooks():
        return False
    setattr(_forward_class(), STRIDE_ATTR, stride)
    return True


def eval_stride() -> int:
    return int(getattr(_forward_class(), STRIDE_ATTR, AUTO_EVAL_STRIDE))


def _text_layers(model: Any) -> list[Any]:
    language_model = getattr(model, "language_model", None)
    inner = getattr(language_model, "model", None)
    return list(getattr(inner, "layers", ()))


@dataclass(frozen=True, slots=True)
class Coverage:
    """How many layers the merged forward reaches, and how many experts blocks stay paged."""

    moe: int
    gdn: int
    paged: int

    @property
    def any(self) -> bool:
        return self.moe > 0 or self.gdn > 0


def coverage(model: Any) -> Coverage:
    moe = gdn = paged = 0
    for layer in _text_layers(model):
        block = layer.get("mlp")
        if block is not None and modules.is_fused(block):
            if _fusable_moe(block):
                moe += 1
            else:
                paged += 1
        linear = layer.get("linear_attn")
        if linear is not None and modules.is_fused(linear):
            gdn += 1
    return Coverage(moe, gdn, paged)


def free_stock_copies(model: Any) -> int:
    """Drop the copies of the GatedDeltaNet projections mlx-vlm's width-one step cached; the
    layers that run on the merged weights do not read them. The number of layers freed."""
    freed = 0
    for layer in _text_layers(model):
        linear = layer.get("linear_attn")
        if linear is None or not modules.is_fused(linear):
            continue
        holder = linear.get("in_proj_qkv")
        if holder is not None and holder.pop(STOCK_COPY_KEY, None) is not None:
            freed += 1
    if freed:
        mx.clear_cache()
    return freed


@dataclass(frozen=True, slots=True)
class DecodeCheck:
    """Stock and merged forward over the same passes: logits compared as the fast path's own
    self-check does, and the positions whose most likely token differs."""

    relative_error: float
    token_flips: int

    @property
    def passed(self) -> bool:
        return self.relative_error <= SELF_CHECK_RTOL


def _passes(model: Any, tokens: mx.array | None = None) -> list[mx.array]:
    """Logits of verify passes of 1..CHECK_WIDTH tokens after a prompt, each rolled back: the
    last CHECK_WIDTH tokens of `tokens` (a fixed random text by default) are the ones verified."""
    lm = model.language_model
    if tokens is None:
        key = mx.random.key(CHECK_SEED)
        vocab = int(lm.args.vocab_size)
        tokens = mx.random.randint(0, vocab, (1, CHECK_CONTEXT + CHECK_WIDTH), key=key)
    context = int(tokens.shape[1]) - CHECK_WIDTH
    cache = lm.make_cache()
    lm(tokens[:, :context], cache=cache)
    logits: list[mx.array] = []
    for width in range(1, CHECK_WIDTH + 1):
        hidden, _, transaction = lm.speculative_verify_hidden(
            tokens[:, context : context + width], cache
        )
        transaction.abort()
        logits.append(lm.speculative_logits_from_hidden(hidden))
    mx.eval(logits)
    return logits


def _compare(model: Any, switch: Callable[[bool], None], restore: bool) -> DecodeCheck:
    """The check passes with `switch` off and on, then `switch(restore)`."""
    try:
        switch(False)
        stock = _passes(model)
        switch(True)
        changed = _passes(model)
    finally:
        switch(restore)
    flips = sum(
        int(cast(int, mx.sum(mx.argmax(a, axis=-1) != mx.argmax(b, axis=-1)).item()))
        for a, b in zip(stock, changed, strict=True)
    )
    return DecodeCheck(relative_error(stock, changed), flips)


def decode_check(model: Any) -> DecodeCheck:
    """Run the check passes on the stock forward and on the merged one."""
    return _compare(model, set_fused_decode, fused_decode_enabled())


@dataclass(frozen=True, slots=True)
class HyperCheck:
    """The hyper-connection kernels against mlx-vlm's ops, connection by connection.

    Both run on the input the stock forward gives the connection (teacher-forced), so a
    difference is the kernels' own and cannot grow through the layers: an end-to-end comparison
    also moves near-tie expert choices, and from there the logits differ by far more than any
    rounding does. `worst_error` is the largest relative difference of a connection (largest
    absolute difference over the largest reference value), `least_equal` the smallest share of
    outputs that are bit-equal; `*_at` names where."""

    worst_error: float
    worst_at: str
    least_equal: float
    least_equal_at: str
    connections: int

    @property
    def passed(self) -> bool:
        return self.worst_error <= HYPER_MAX_ERROR and self.least_equal >= HYPER_MIN_EQUAL


def check_prompts(tokenizer: Any) -> list[list[int]]:
    """The check texts as token ids, the ones too short for a check pass left out."""
    texts = (tokenizer.encode(text) for text in HYPER_CHECK_TEXTS)
    return [list(map(int, ids)) for ids in texts if len(ids) > CHECK_WIDTH + 1]


def _connection_names(model: Any) -> dict[int, str]:
    return {
        id(module): f"layer {index} {kind}"
        for index, layer in enumerate(_text_layers(model))
        for kind, module in (
            ("attn", layer.get("attn_hyper_connection")),
            ("mlp", layer.get("mlp_hyper_connection")),
        )
        if module is not None
    }


def hyper_check(model: Any, prompts: Sequence[Sequence[int]]) -> HyperCheck:
    """Run verify passes of 1..CHECK_WIDTH tokens over each of `prompts` on the stock forward,
    and at every connection that has kernels compare them with the stock ops on the same input."""
    forward = _forward_class()
    hook = forward._hyper_connection
    stock = getattr(forward, STOCK_HYPER_KEY)
    names = _connection_names(model)
    seen: dict[str, list[tuple[mx.array, mx.array, mx.array]]] = {}

    def compare(self: Any, module: Any, hidden: mx.array) -> Any:
        expected = stock(self, module, hidden)
        shape = getattr(module, HYPER_ATTRIBUTE, None)
        if shape is not None and hidden.dtype == shape.dtype and hidden.shape[-1] == shape.width:
            got = hyper_kernels.hyper_connection(module, shape, hidden)
            reference, candidate = (expected[0], expected[2]), (got[0], got[2])
            worst = mx.maximum(
                *(
                    mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()
                    for a, b in zip(reference, candidate, strict=True)
                )
            )
            scale = mx.maximum(*(mx.abs(a.astype(mx.float32)).max() for a in reference))
            equal = sum((a == b).sum() for a, b in zip(reference, candidate, strict=True))
            total = sum(a.size for a in reference)
            seen.setdefault(names[id(module)], []).append((worst, scale, equal / total))
        return expected

    forward._hyper_connection = compare
    try:
        for ids in prompts:
            _passes(model, mx.array([list(ids)]))
    finally:
        forward._hyper_connection = hook
    summary = {
        name: (
            max(float(w) / (float(sc) + HYPER_SCALE_FLOOR) for w, sc, _ in rows),
            min(float(share) for _, _, share in rows),
        )
        for name, rows in seen.items()
    }
    worst = max(summary.items(), key=lambda item: item[1][0], default=("", (0.0, 1.0)))
    least = min(summary.items(), key=lambda item: item[1][1], default=("", (0.0, 1.0)))
    return HyperCheck(worst[1][0], worst[0], least[1][1], least[0], len(summary))


def enable_fused_decode(
    model: Any, enabled: bool = True, *, check: Callable[[Any], DecodeCheck] = decode_check
) -> bool:
    """Switch the merged-weight decode and verify on or off; True when it is on afterwards.

    Switching on needs the prompt fast path's merged modules, compares the two forwards on the
    loaded weights first, and stays off with a warning when they are further apart than the fast
    path's tolerance. A model with experts paged from disk keeps the stock forward."""
    if not enabled or not install_forward_hooks():
        set_fused_decode(False)
        return False
    reach = coverage(model)
    if not reach.any or reach.paged:
        _log.info(
            "fused_decode_skipped",
            reason="experts_paged" if reach.paged else "no_merged_modules",
            moe=reach.moe,
            gated_delta_net=reach.gdn,
        )
        set_fused_decode(False)
        return False
    result = check(model)
    free_stock_copies(model)
    if not result.passed:
        _log.warning(
            "fused_decode_self_check_failed",
            relative_error=result.relative_error,
            tolerance=SELF_CHECK_RTOL,
            token_flips=result.token_flips,
        )
        set_fused_decode(False)
        return False
    _log.info(
        "fused_decode_self_check",
        relative_error=result.relative_error,
        tolerance=SELF_CHECK_RTOL,
        token_flips=result.token_flips,
        moe=reach.moe,
        gated_delta_net=reach.gdn,
    )
    set_fused_decode(True)
    return True


def _hyper_modules(model: Any) -> list[Any]:
    return [
        module
        for layer in _text_layers(model)
        for module in (layer.get("attn_hyper_connection"), layer.get("mlp_hyper_connection"))
        if module is not None
    ]


def plan_hyper(model: Any) -> tuple[int, int]:
    """Mark the hyper-connections the kernels can run; how many are marked, and how many there
    are. The last mixer in front of the head has no injection gate and stays stock."""
    marked = 0
    modules_found = _hyper_modules(model)
    for module in modules_found:
        shape = hyper_kernels.plan(module)
        setattr(module, HYPER_ATTRIBUTE, shape)
        marked += shape is not None
    return marked, len(modules_found)


def enable_fused_hyper(
    model: Any,
    prompts: Sequence[Sequence[int]],
    enabled: bool = True,
    *,
    check: Callable[[Any, Sequence[Sequence[int]]], HyperCheck] = hyper_check,
) -> bool:
    """Switch the hyper-connection kernels on or off; True when they are on afterwards.

    Switching on runs `check` over `prompts` (real text, as token ids) first: every connection
    must agree with mlx-vlm's ops on its own input (`HyperCheck`). One that does not keeps all of
    them stock, with a warning that names it. Connections whose layout the kernels do not tile
    stay stock on their own."""
    if not enabled or not install_forward_hooks():
        set_fused_hyper(False)
        return False
    marked, total = plan_hyper(model)
    if not marked or not prompts:
        _log.info(
            "fused_hyper_skipped",
            reason="unsupported_layout" if not marked else "no_check_prompts",
            hyper_connections=total,
        )
        set_fused_hyper(False)
        return False
    result = check(model, prompts)
    fields = {
        "worst_error": result.worst_error,
        "worst_at": result.worst_at,
        "max_error": HYPER_MAX_ERROR,
        "least_equal": result.least_equal,
        "least_equal_at": result.least_equal_at,
        "min_equal": HYPER_MIN_EQUAL,
        "hyper_connections": marked,
    }
    if not result.passed:
        _log.warning("fused_hyper_self_check_failed", **fields)
        set_fused_hyper(False)
        return False
    _log.info("fused_hyper_self_check", stock_hyper_connections=total - marked, **fields)
    set_fused_hyper(True)
    return True


def configure(
    model: Any,
    *,
    fused: bool,
    hyper: bool,
    eval_stride: int | None,
    check_prompts: Sequence[Sequence[int]] = (),
) -> None:
    """Apply the engine's decode options: the merged-weight forward (`fused`) and the
    hyper-connection kernels (`hyper`, checked on `check_prompts`), both of which the caller has
    already tied to the prompt fast path being on, and the eval stride (None is `auto`)."""
    stride = AUTO_EVAL_STRIDE if eval_stride is None else eval_stride
    if set_eval_stride(stride) and stride != AUTO_EVAL_STRIDE:
        _log.info("decode_eval_stride", stride=stride)
    enable_fused_decode(model, fused)
    enable_fused_hyper(model, check_prompts, hyper)

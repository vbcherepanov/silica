"""Hidden states of a decoder-only LM at the last real token of each right-padded sequence.

Right padding is safe without an attention mask: attention is causal, so a pad token only
influences positions after it, and those are never read.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Final, cast

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from silica_engine import log
from silica_engine.modalities.mlx_peak import PassPeak

PAD_ID: Final = 0
# A batch whose longest member is at least this long is not padded for much shorter ones.
BUCKET_FLOOR_TOKENS: Final = 64
# Shortest member of such a batch, as a share of its longest: padding waste stays under 2x.
BUCKET_MIN_FILL: Final = 0.5


# The body's bfloat16 arrays are copied to float16 for the forward pass, when the copy fits.
# Measured on an M2 Max (Qwen3-Embedding-0.6B, 4-bit): +33-38% tokens/s from one text to 32
# texts, because the GPU has no bfloat16 arithmetic; the 4-bit weights themselves are shared.
HALF_TWIN_MAX_BYTES: Final = 1024**3


# What a pass of a full token budget costs is measured on a pass of 1/PASS_SAMPLE_DIVISOR of it,
# over at most PASS_SAMPLE_ROWS rows, and scaled up: measuring the full pass would need the very
# memory the measurement is for.
PASS_SAMPLE_DIVISOR: Final = 8
PASS_SAMPLE_ROWS: Final = 8
# The sample grows in steps of PASS_SAMPLE_STEP in width from PASS_SAMPLE_MIN_WIDTH, and under a
# memory ceiling stops before a step that would raise memory by more than PASS_HEADROOM_SHARE of
# what is left below it: a sample that crosses a kernel ceiling is not a measurement but a SIGKILL.
PASS_SAMPLE_STEP: Final = 2
PASS_SAMPLE_MIN_WIDTH: Final = 16
PASS_HEADROOM_SHARE: Final = 0.75


class UnsupportedArchitecture(ValueError):
    """The loaded model does not expose a transformer body this module can pool."""


def plan_batches(lengths: Sequence[int], max_items: int, token_budget: int) -> list[list[int]]:
    """Group item indexes into batches of similar length, longest first.

    A batch is padded to its longest member, so it holds at most `token_budget` padded tokens
    and `max_items` items. Above `BUCKET_FLOOR_TOKENS` a member shorter than `BUCKET_MIN_FILL` of
    the batch head starts a new batch, so one long text does not make short ones pay for padding.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    current: list[int] = []
    for index in order:
        if current and (
            len(current) >= max_items
            or (len(current) + 1) * lengths[current[0]] > token_budget
            or (
                lengths[current[0]] >= BUCKET_FLOOR_TOKENS
                and lengths[index] < lengths[current[0]] * BUCKET_MIN_FILL
            )
        ):
            batches.append(current)
            current = []
        current.append(index)
    if current:
        batches.append(current)
    return batches


def live_batches(
    lengths: Sequence[int],
    owners: Sequence[int],
    is_dead: Callable[[int], bool],
    max_items: int,
    token_budget: int,
) -> Iterator[list[int]]:
    """`plan_batches` over the items of several requests, without the items of dead requests.

    `owners[i]` is the request item `i` belongs to; `is_dead` is asked again before every batch,
    so a request cancelled mid-run stops costing forward passes at once.
    """
    for batch in plan_batches(lengths, max_items, token_budget):
        kept = [i for i in batch if not is_dead(owners[i])]
        if kept:
            yield kept


def body_of(model: Any) -> Any:
    body = getattr(model, "model", None)
    if body is None or not callable(body):
        raise UnsupportedArchitecture(
            f"{type(model).__name__} has no `.model` transformer body to take hidden states from"
        )
    return body


def _bfloat16_bytes(body: Any) -> int:
    return sum(
        int(array.nbytes)
        for _, array in tree_flatten(body.parameters())
        if array.dtype == mx.bfloat16
    )


def _halved(node: Any) -> Any:
    """A copy of `node` whose bfloat16 arrays are float16; every other array is shared."""
    if isinstance(node, mx.array):
        return node.astype(mx.float16) if node.dtype == mx.bfloat16 else node
    if isinstance(node, nn.Module):
        clone = copy.copy(node)
        for key, value in node.items():
            dict.__setitem__(clone, key, _halved(value))
        return clone
    if isinstance(node, list):
        return [_halved(item) for item in node]
    if isinstance(node, dict):
        return {key: _halved(value) for key, value in node.items()}
    return node


class Bodies:
    """The transformer body as stored, and a float16 twin that runs faster.

    The twin shares the quantized weights with the original and copies only the bfloat16
    scales, biases and norms, so it costs a few tens of MB. A batch whose float16 states are not
    finite (a model with activations beyond 65504) is run again on the original body, and the
    twin is dropped for good.
    """

    def __init__(self, compact: Any, half: Any | None = None, extra_bytes: int = 0) -> None:
        self.compact = compact
        self.half = half
        self.extra_bytes = extra_bytes
        self.native_dtype = compact.norm.weight.dtype if hasattr(compact, "norm") else mx.bfloat16

    @classmethod
    def of(cls, model: Any, max_extra_bytes: int = HALF_TWIN_MAX_BYTES) -> Bodies:
        """The body of `model` with a float16 twin when it has bfloat16 arrays and the copy fits
        in `max_extra_bytes`."""
        body = body_of(model)
        needed = _bfloat16_bytes(body)
        if needed == 0 or needed > max_extra_bytes:
            return cls(body)
        twin = _halved(body)
        mx.eval(twin.parameters())
        return cls(body, twin, needed)

    def drop_half(self) -> None:
        self.half = None
        self.extra_bytes = 0


def last_hidden(
    model: Any, sequences: Sequence[Sequence[int]], bodies: Bodies | None = None
) -> mx.array:
    """(batch, hidden) states after the final norm at the last token of every sequence."""
    lengths = [len(s) for s in sequences]
    width = max(lengths)
    padded = [[*s, *([PAD_ID] * (width - len(s)))] for s in sequences]
    body = body_of(model) if bodies is None else bodies.half or bodies.compact
    hidden = body(mx.array(padded))
    rows = mx.arange(len(sequences))
    return cast(mx.array, hidden[rows, mx.array(lengths) - 1])


def pooled_states(model: Any, sequences: Sequence[Sequence[int]], bodies: Bodies) -> mx.array:
    """`last_hidden`, evaluated, on the fastest body whose states are finite."""
    states = last_hidden(model, sequences, bodies)
    if bodies.half is None:
        mx.eval(states)
        return states
    finite = mx.all(mx.isfinite(states))
    mx.eval(states, finite)
    if bool(finite.item()):
        return states
    log.get("modalities").warning("half_precision_overflow", batch=len(sequences))
    bodies.drop_half()
    states = last_hidden(model, sequences, bodies)
    mx.eval(states)
    return states


def project_to_vocab(model: Any, hidden: mx.array) -> mx.array:
    """Output-head logits for a (batch, hidden) array."""
    if getattr(model, "lm_head", None) is not None:
        return cast(mx.array, model.lm_head(hidden))
    return cast(mx.array, body_of(model).embed_tokens.as_linear(hidden))


class PassBudget:
    """Tokens one forward pass may hold: the full budget, lowered to what the memory given to the
    pass holds once the cost of a token is measured.

    A pass pads its rows to the longest, so its memory follows `rows x width` tokens whatever
    they say. A request alone always runs, so a pass never holds less than one row.
    """

    def __init__(self, full_tokens: int, max_rows: int, max_width: int) -> None:
        self._full = full_tokens
        self._rows = max(1, min(max_rows, PASS_SAMPLE_ROWS))
        self._width = max(1, min(max_width, full_tokens // (PASS_SAMPLE_DIVISOR * self._rows)))
        self.tokens = full_tokens
        self.bytes_per_token = 0
        self.capped = False

    def measure(
        self, run: Callable[[list[list[int]]], object], token_id: int, headroom_bytes: int = 0
    ) -> int:
        """Run `run` on samples of growing width and return what a pass of the full budget costs;
        0 when the sample raised MLX's memory by nothing, and 0 when the headroom stopped the
        samples short: a measurement that did not reach the full sample must not be scaled into a
        demand for memory, it only bounds the passes (`bytes_per_token`, the cost of the last
        sample per token, which small samples overstate: smaller passes, never larger).

        `headroom_bytes` is the memory left below the ceiling the process runs under (0: no
        ceiling). A sample whose cost, predicted from the one before at its cost per token, would
        eat into the headroom is not run. The cost of the full budget is the fixed part of the
        last sample plus the slope between the last two times the budget: a pass has a cost that
        does not follow its tokens, and charging it to every token would overstate the budget by
        the ratio of the budget to the sample."""
        allowed = int(headroom_bytes * PASS_HEADROOM_SHARE)
        self.capped = False
        samples: list[tuple[int, int]] = []
        for width in self._sample_widths():
            tokens = self._rows * width
            if samples and headroom_bytes > 0 and self.bytes_per_token * tokens > allowed:
                self.capped = True
                break
            sample = [[token_id] * width for _ in range(self._rows)]
            with PassPeak() as peak:
                run(sample)
            samples.append((tokens, peak.growth_bytes))
            self.bytes_per_token = -(-peak.growth_bytes // tokens)
        return 0 if self.capped else self._full_cost(samples)

    def _full_cost(self, samples: list[tuple[int, int]]) -> int:
        tokens, growth = samples[-1]
        if len(samples) > 1:
            before_tokens, before_growth = samples[-2]
            slope = (growth - before_growth) / (tokens - before_tokens)
            if slope > 0:
                fixed = max(0.0, growth - slope * tokens)
                return max(growth, int(fixed + slope * self._full))
        return self.bytes_per_token * self._full

    def _sample_widths(self) -> list[int]:
        widths = [self._width]
        while widths[0] > PASS_SAMPLE_MIN_WIDTH:
            widths.insert(0, max(PASS_SAMPLE_MIN_WIDTH, widths[0] // PASS_SAMPLE_STEP))
        return widths

    def bind(self, budget_bytes: int) -> None:
        """Hold the passes to `budget_bytes`; 0, or a model not measured, keeps the full budget."""
        if self.bytes_per_token > 0 and budget_bytes > 0:
            self.tokens = max(1, min(self._full, budget_bytes // self.bytes_per_token))

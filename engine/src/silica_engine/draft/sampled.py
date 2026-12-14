"""Accepting draft tokens, for greedy and for sampled generation.

Greedy: a draft token is kept while it equals the model's best token, and only where that best
token is clear of a numerical tie. Plain decoding runs one-token steps, a verify pass runs
several positions with different matrix kernels, so their logits differ in the last bits; where
two tokens are that close the verify pass does not decide, and the plain step does.

Sampled: the draft is a single deterministic guess x, so speculative sampling reduces to
"keep x with probability p(x); otherwise draw from p with x removed and renormalised", where
p is the distribution the plain sampler would draw from at that position (after temperature,
top-k, top-p and min-p). Either way every emitted token has exactly the plain distribution.
The first rejection ends the pass; if nothing is rejected, one extra token is drawn from the
distribution after the last draft.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, cast

import mlx.core as mx

from silica_engine.protocol import Sampling
from silica_engine.sampling import SamplerFactory, top_candidates

# Units in the last place within which a verify pass cannot tell two logits apart.
TIE_ULPS: Final = 8


@dataclass(frozen=True, slots=True)
class CandidateView:
    """The plain sampler's filtering, exposed as a distribution instead of a draw."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float

    @property
    def greedy(self) -> bool:
        return self.temperature == 0

    def filtered(self, logprobs: mx.array) -> tuple[mx.array | None, mx.array]:
        """Candidate token ids (None: all, in order) and their filtered logits, per row."""
        ids: mx.array | None = None
        if 0 < self.top_k < logprobs.shape[-1]:
            logprobs, ids = top_candidates(logprobs, self.top_k)
        elif self.top_p < 1.0:
            ids = mx.argsort(-logprobs, axis=-1)
            logprobs = mx.take_along_axis(logprobs, ids, axis=-1)
        logits = logprobs.astype(mx.float32) * (1.0 / self.temperature)
        if self.top_p < 1.0 or self.min_p > 0:
            probs = mx.softmax(logits, axis=-1)
            if self.top_p < 1.0:
                mass_before = mx.cumsum(probs, axis=-1) - probs
                logits = mx.where(mass_before < self.top_p, logits, -mx.inf)
            if self.min_p > 0:
                floor = self.min_p * probs.max(axis=-1, keepdims=True)
                logits = mx.where(probs >= floor, logits, -mx.inf)
        return ids, logits


def view_of(factory: SamplerFactory, sampling: Sampling | None) -> CandidateView:
    resolved = factory.resolve(sampling)
    return CandidateView(
        temperature=resolved.temperature,
        top_p=resolved.top_p,
        top_k=resolved.top_k,
        min_p=resolved.min_p,
    )


def tie_threshold(logits: mx.array) -> mx.array:
    """How close two logits must be before a multi-position pass cannot be trusted to rank them.

    A pass over several positions uses different matrix kernels from a one-token step, so its
    logits differ from the plain ones by a few units in the last place of the dtype.
    """
    eps = TIE_ULPS * float(mx.finfo(logits.dtype).eps)
    return eps * mx.maximum(mx.abs(logits).max(axis=-1), 1.0)


def accept_greedy(logits: mx.array, drafts: list[int]) -> tuple[int, int | None]:
    """(drafts kept, the token that follows them) for `len(drafts)+1` rows of logits.

    The second value is None when the model's choice after the kept drafts is too close to
    call: the plain one-token step has to decide it.
    """
    top = mx.topk(logits, 2, axis=-1)
    unsure = mx.abs(top[:, 0] - top[:, 1]) < tie_threshold(logits)
    best, flagged = mx.argmax(logits, axis=-1), unsure
    mx.eval(best, flagged)
    choice = cast(list[int], best.tolist())
    close = cast(list[bool], flagged.tolist())
    kept = 0
    while kept < len(drafts) and not close[kept] and choice[kept] == drafts[kept]:
        kept += 1
    return kept, None if close[kept] else choice[kept]


def accept_sampled(view: CandidateView, logprobs: mx.array, drafts: list[int]) -> tuple[int, int]:
    count = len(drafts)
    ids, logits = view.filtered(logprobs)
    width = logits.shape[-1]
    guess = mx.array(drafts, dtype=mx.int32)[:, None]
    position = mx.arange(width)[None, :]
    is_guess = (ids[:count] if ids is not None else position) == guess
    probs = mx.softmax(logits[:count], axis=-1)
    chance = mx.sum(mx.where(is_guess, probs, 0.0), axis=-1)
    kept_flags = mx.random.uniform(shape=(count,)) < chance
    redraw = mx.random.categorical(mx.where(is_guess, -mx.inf, logits[:count]), axis=-1)
    final = mx.random.categorical(logits[count], axis=-1)
    if ids is not None:
        redraw = mx.take_along_axis(ids[:count], redraw[:, None], axis=-1)[:, 0]
        final = ids[count][final]
    mx.eval(kept_flags, redraw, final)
    flags = cast(list[bool], kept_flags.tolist())
    kept = 0
    while kept < count and flags[kept]:
        kept += 1
    if kept < count:
        return kept, int(cast(int, redraw[kept].item()))
    return kept, int(cast(int, final.item()))

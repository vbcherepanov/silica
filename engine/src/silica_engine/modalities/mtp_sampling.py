"""Speculative sampling for the MTP head: guesses that keep the distribution of the model.

A guess is drawn from the head's distribution q, shaped by the request's sampling parameters. The
model's own distribution p (shaped the same way) then decides: the guess stays with probability
min(1, p/q), and the first guess that does not stay is replaced by a draw from the normalised
excess of p over q. The token that comes out of each position is then distributed exactly as p, so
the head changes the speed of a sampled answer and never its distribution.
"""

from __future__ import annotations

from collections.abc import Callable

import mlx.core as mx

from silica_engine.sampling import Transform

# Hands out the key of the next random draw. A request with a seed has one (its own chain of
# keys); without one the draws come from MLX's global stream.
KeySource = Callable[[], mx.array]


class DraftRecorder:
    """The sampler the head draws its guesses with: it keeps the distribution of each guess.

    The head calls its sampler once per guess, in order, with the raw logits of shape
    (1, 1, vocab) and wants a token of shape (1, 1) back."""

    def __init__(self, transform: Transform, keys: KeySource | None = None) -> None:
        self._transform = transform
        self._keys = keys
        self.distributions: list[mx.array] = []

    def clear(self) -> None:
        self.distributions.clear()

    def __call__(self, logits: mx.array) -> mx.array:
        vocab = logits.shape[-1]
        flat = logits.reshape(-1, vocab).astype(mx.float32)
        logprobs = flat - mx.logsumexp(flat, axis=-1, keepdims=True)
        candidates, ids = self._transform.candidates(logprobs)
        choice = mx.random.categorical(
            candidates, key=self._keys() if self._keys is not None else None
        )
        token = (
            choice if ids is None else mx.take_along_axis(ids, choice[..., None], axis=-1)[..., 0]
        )
        self.distributions.append(Transform.expand(candidates, ids, vocab)[0])
        return token.reshape(1, 1)

    def stacked(self, guesses: int) -> mx.array:
        """The distributions of the `guesses` guesses of the last block, as (guesses, vocab)."""
        if len(self.distributions) != guesses:
            raise RuntimeError(
                f"the head drew {len(self.distributions)} guesses, the pass reads {guesses}"
            )
        return mx.stack(self.distributions)


def verify_guesses(
    p: mx.array, q: mx.array, guesses: mx.array, keys: KeySource | None = None
) -> tuple[mx.array, mx.array]:
    """Decide the guesses of one pass (or of many independent passes: leading dimensions stay).

    `p` is the model's distribution after each position, (..., guesses + 1, vocab); `q` the
    distribution each guess was drawn from, (..., guesses, vocab); `guesses` the tokens
    (..., guesses).

    Returns the token each position puts out and whether each guess stays. Past the first guess
    that does not stay the tokens mean nothing: the pass ends there. A position without a guess
    (the last) draws from p.

    With `keys` the two draws (the uniform numbers, then the replacements) take their keys from
    it, in that order; without, they come from MLX's global stream."""
    count = guesses.shape[-1]
    ahead = p[..., :count, :]
    index = guesses[..., None]
    p_guess = mx.take_along_axis(ahead, index, axis=-1)[..., 0]
    q_guess = mx.take_along_axis(q, index, axis=-1)[..., 0]
    uniform = mx.random.uniform(shape=p_guess.shape, key=keys() if keys is not None else None)
    stays = uniform * q_guess < p_guess
    excess = mx.maximum(ahead - q, 0.0)
    # No excess means p and q agree and the guess always stays; p keeps the draw defined anyway.
    excess = mx.where(excess.sum(axis=-1, keepdims=True) > 0, excess, ahead)
    weights = mx.concatenate([excess, p[..., count:, :]], axis=-2)
    drawn = mx.random.categorical(mx.log(weights), key=keys() if keys is not None else None).astype(
        guesses.dtype
    )
    tail = mx.zeros((*guesses.shape[:-1], 1), dtype=guesses.dtype)
    kept = mx.concatenate([guesses, tail], axis=-1)
    last = mx.zeros((*stays.shape[:-1], 1), dtype=mx.bool_)
    return mx.where(mx.concatenate([stays, last], axis=-1), kept, drawn), stays

"""Samplers and logits processors built from request parameters."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import mlx.core as mx
from mlx_lm.sample_utils import make_logits_processors

from silica_engine.errors import InvalidRequest
from silica_engine.protocol import Sampling

Sampler = Callable[[mx.array], mx.array]
Draw = Callable[[mx.array], mx.array]
LogitsProcessor = Callable[[mx.array, mx.array], mx.array]

OPENAI_DEFAULT_TEMPERATURE: Final = 1.0
SAMPLER_CACHE_SIZE: Final = 256
MAX_LOGIT_BIAS: Final = 100.0
# A repetition penalty of 1 changes nothing, but any processor sends the batch generator down its
# slow path (a host round trip per token), so it is not installed.
NEUTRAL_REPETITION_PENALTY: Final = 1.0
MAX_SEED: Final = 2**64 - 1
TOP_K_CHUNK: Final = 512
# The chunked search pays off only while its candidate pool is well below the vocabulary.
TOP_K_POOL_MAX_FRACTION: Final = 0.5


@dataclass(frozen=True, slots=True)
class SamplingDefaults:
    temperature: float = OPENAI_DEFAULT_TEMPERATURE
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float | None = None

    @classmethod
    def from_model(cls, model_dir: Path) -> SamplingDefaults:
        """Defaults the model author shipped in generation_config.json, as vLLM applies them."""
        path = model_dir / "generation_config.json"
        if not path.is_file():
            return cls()
        try:
            raw: dict[str, Any] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return cls()
        sample = raw.get("do_sample", True)
        return cls(
            temperature=float(raw.get("temperature", OPENAI_DEFAULT_TEMPERATURE))
            if sample
            else 0.0,
            top_p=float(raw.get("top_p", 1.0)),
            top_k=int(raw.get("top_k", 0)),
            min_p=float(raw.get("min_p", 0.0)),
            repetition_penalty=(
                float(raw["repetition_penalty"]) if raw.get("repetition_penalty") else None
            ),
        )


@dataclass(frozen=True, slots=True)
class Resolved:
    temperature: float
    top_p: float
    top_k: int
    min_p: float


class SamplerFactory:
    def __init__(self, defaults: SamplingDefaults, vocab_size: int) -> None:
        self._defaults = defaults
        self._vocab_size = vocab_size
        # Sequences that share a sampler object are sampled in one batched call.
        self._shared: OrderedDict[Resolved, Sampler] = OrderedDict()

    def resolve(self, sampling: Sampling | None) -> Resolved:
        d = self._defaults
        s = sampling or Sampling()
        resolved = Resolved(
            temperature=d.temperature if s.temperature is None else s.temperature,
            top_p=d.top_p if s.top_p is None else s.top_p,
            top_k=d.top_k if s.top_k is None else s.top_k,
            min_p=d.min_p if s.min_p is None else s.min_p,
        )
        if resolved.temperature < 0:
            raise InvalidRequest("temperature must be >= 0")
        if not 0 < resolved.top_p <= 1:
            raise InvalidRequest("top_p must be within (0, 1]")
        if resolved.top_k < 0:
            raise InvalidRequest("top_k must be >= 0")
        if not 0 <= resolved.min_p <= 1:
            raise InvalidRequest("min_p must be within [0, 1]")
        return resolved

    def validate(self, sampling: Sampling | None) -> None:
        """Reject bad parameters. Pure Python, safe to call off the engine thread."""
        self.resolve(sampling)
        s = sampling or Sampling()
        self._logit_bias(s.logit_bias)
        repetition = s.repetition_penalty
        if repetition is not None and repetition <= 0:
            raise InvalidRequest("repetition_penalty must be > 0")
        if s.seed is not None and not 0 <= s.seed <= MAX_SEED:
            raise InvalidRequest(f"seed must be within 0..{MAX_SEED}")

    def sampler(self, sampling: Sampling | None) -> Sampler:
        resolved = self.resolve(sampling)
        seed = sampling.seed if sampling is not None else None
        if seed is not None and resolved.temperature > 0:
            return SeededSampler(resolved, seed)
        shared = self._shared.get(resolved)
        if shared is None:
            shared = _make_sampler(resolved, mx.random.categorical)
            self._shared[resolved] = shared
            if len(self._shared) > SAMPLER_CACHE_SIZE:
                self._shared.popitem(last=False)
        else:
            self._shared.move_to_end(resolved)
        return shared

    def logits_processors(self, sampling: Sampling | None) -> list[LogitsProcessor]:
        s = sampling or Sampling()
        repetition = (
            self._defaults.repetition_penalty
            if s.repetition_penalty is None
            else s.repetition_penalty
        )
        if repetition == NEUTRAL_REPETITION_PENALTY:
            repetition = None
        processors: list[LogitsProcessor] = make_logits_processors(
            logit_bias=self._logit_bias(s.logit_bias),
            repetition_penalty=repetition,
            presence_penalty=s.presence_penalty,
            frequency_penalty=s.frequency_penalty,
        )
        return processors

    def _logit_bias(self, raw: dict[str, float] | None) -> dict[int, float] | None:
        if not raw:
            return None
        bias: dict[int, float] = {}
        for key, value in raw.items():
            try:
                token = int(key)
            except ValueError as exc:
                raise InvalidRequest(f"logit_bias key {key!r} is not a token id") from exc
            if not 0 <= token < self._vocab_size:
                raise InvalidRequest(f"logit_bias token id {token} is outside the vocabulary")
            if not -MAX_LOGIT_BIAS <= value <= MAX_LOGIT_BIAS:
                raise InvalidRequest(
                    f"logit_bias values must be within [-{MAX_LOGIT_BIAS}, {MAX_LOGIT_BIAS}]"
                )
            bias[token] = value
        return bias


class SeededSampler:
    """A sampler with its own random stream, so a seeded request can share a batch.

    Every draw consumes one key and the keys are kept, so the stream can be wound back to an
    earlier draw: a sequence that is taken out of the batch loses the token it had already
    sampled, and must draw that position again with the same key.
    """

    def __init__(self, resolved: Resolved, seed: int) -> None:
        self._keys = [mx.random.key(seed)]
        self._sample = _make_sampler(resolved, self._draw)

    @property
    def draws(self) -> int:
        return len(self._keys) - 1

    def rewind(self, draws: int) -> None:
        """Forget every draw after the first `draws`."""
        del self._keys[max(draws, 0) + 1 :]

    @property
    def transform(self) -> Transform:
        """What the request's parameters do to a distribution, as `TransformSampler` keeps it."""
        if not isinstance(self._sample, TransformSampler):
            raise AttributeError("a request that always takes the best token has no transform")
        return self._sample.transform

    def next_key(self) -> mx.array:
        """The key of the next draw of this request, whoever makes it (the sampler, or the
        speculative checks of the MTP head); each call consumes one key of the chain."""
        state, key = mx.random.split(self._keys[-1], 2)
        self._keys.append(state)
        return key

    def _draw(self, logits: mx.array) -> mx.array:
        return mx.random.categorical(logits, key=self.next_key())

    def __call__(self, logprobs: mx.array) -> mx.array:
        return self._sample(logprobs)


class Transform:
    """What a request's sampling parameters do to the log-probabilities before a token is drawn:
    temperature, then top-k, top-p and min-p, in the order vLLM and transformers apply them.

    With top-k set, only the k best tokens are ever sorted, not the whole vocabulary.
    """

    def __init__(self, resolved: Resolved) -> None:
        self.resolved = resolved
        self._inverse_temperature = 1.0 / resolved.temperature
        self._nucleus = resolved.top_p < 1.0

    def candidates(self, logprobs: mx.array) -> tuple[mx.array, mx.array | None]:
        """The logits of the tokens that may be drawn and, unless that is the whole row in
        vocabulary order, the token id of each."""
        top_k, top_p, min_p = self.resolved.top_k, self.resolved.top_p, self.resolved.min_p
        ids: mx.array | None = None
        if 0 < top_k < logprobs.shape[-1]:
            logprobs, ids = top_candidates(logprobs, top_k)
        elif self._nucleus:
            ids = mx.argsort(-logprobs, axis=-1)
            logprobs = mx.take_along_axis(logprobs, ids, axis=-1)
        logits = logprobs.astype(mx.float32) * self._inverse_temperature
        if self._nucleus or min_p > 0:
            probs = mx.softmax(logits, axis=-1)
            if self._nucleus:
                # Rows are sorted best first here, so this is the mass ahead of each token.
                mass_before = mx.cumsum(probs, axis=-1) - probs
                logits = mx.where(mass_before < top_p, logits, -mx.inf)
            if min_p > 0:
                floor = min_p * probs.max(axis=-1, keepdims=True)
                logits = mx.where(probs >= floor, logits, -mx.inf)
        return logits, ids

    def distribution(self, logprobs: mx.array) -> mx.array:
        """The probability of every token of the vocabulary (zero where the row cannot draw it)."""
        logits, ids = self.candidates(logprobs)
        return self.expand(logits, ids, logprobs.shape[-1])

    @staticmethod
    def expand(logits: mx.array, ids: mx.array | None, vocab: int) -> mx.array:
        """Probabilities over the whole vocabulary from the candidates of `candidates`."""
        if ids is not None:
            full = mx.full((*logits.shape[:-1], vocab), -mx.inf, dtype=logits.dtype)
            logits = mx.put_along_axis(full, ids, logits, axis=-1)
        return mx.softmax(logits, axis=-1)


class TransformSampler:
    """A sampler that keeps its transform, so a caller can read the distribution it draws from."""

    def __init__(self, transform: Transform, draw: Draw) -> None:
        self.transform = transform
        self._draw = draw

    def __call__(self, logprobs: mx.array) -> mx.array:
        logits, ids = self.transform.candidates(logprobs)
        choice = self._draw(logits)
        if ids is None:
            return choice
        return mx.take_along_axis(ids, choice[..., None], axis=-1).squeeze(-1)


def _make_sampler(resolved: Resolved, draw: Draw) -> Sampler:
    if resolved.temperature == 0:
        return _greedy
    return TransformSampler(Transform(resolved), draw)


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def top_candidates(logprobs: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    """The `top_k` largest entries of each row, best first, and their token ids.

    The best k tokens can only sit in the k chunks with the largest maxima, so a row is
    reduced to those chunks before anything is sorted.
    """
    batch, vocab = logprobs.shape
    chunks = vocab // TOP_K_CHUNK
    pool_size = top_k * TOP_K_CHUNK
    if vocab % TOP_K_CHUNK != 0 or top_k >= chunks or pool_size > vocab * TOP_K_POOL_MAX_FRACTION:
        ids = mx.argsort(-logprobs, axis=-1)[..., :top_k]
        return mx.take_along_axis(logprobs, ids, axis=-1), ids
    grid = logprobs.reshape(batch, chunks, TOP_K_CHUNK)
    best_chunks = mx.argpartition(-grid.max(axis=-1), kth=top_k - 1, axis=-1)[..., :top_k]
    pool = mx.take_along_axis(grid, best_chunks[..., None], axis=1).reshape(batch, pool_size)
    order = mx.argsort(-pool, axis=-1)[..., :top_k]
    chunk_of = mx.take_along_axis(best_chunks, order // TOP_K_CHUNK, axis=-1)
    ids = chunk_of * TOP_K_CHUNK + order % TOP_K_CHUNK
    return mx.take_along_axis(pool, order, axis=-1), ids

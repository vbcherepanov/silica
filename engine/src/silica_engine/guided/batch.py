"""Batches that apply grammar masks to the sequences that carry a `Guard`.

A guard rides along as an element of a sequence's list of logits processors, so every piece of
mlx-lm's bookkeeping (extend, filter, split) moves it with its sequence. The batch recognises
guards by type and handles them itself; unguarded sequences go through the exact code of
`GenerationBatch._step`, and a batch without guards is decoded by it unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, cast

import mlx.core as mx
from mlx_lm.generate import GenerationBatch, PromptProcessingBatch, _right_pad_prompts
from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

from silica_engine.batch_memory import StreamedBatch, detach, settled_finalize, split_layers
from silica_engine.guided.bitmask import allowed_everything, apply_bitmask
from silica_engine.guided.guard import Guard
from silica_engine.lasthead import LastLogits


def guards_of(batch: Any) -> list[tuple[int, Guard]]:
    """The (row, guard) pairs of a batch."""
    found: list[tuple[int, Guard]] = []
    for row, processors in enumerate(batch.logits_processors or []):
        for processor in processors or ():
            if isinstance(processor, Guard):
                found.append((row, processor))
    return found


# A finished row whose state has no room yet stays in the batch for at most this many steps.
MAX_STATE_DEFER_STEPS: Final = 16


@dataclass(slots=True)
class _Lingering:
    """A row that has finished and answered, and stays in the batch only to be copied out."""

    tokens: int
    steps_left: int


class GuidedGenerationBatch(StreamedBatch, GenerationBatch):  # type: ignore[misc]
    # Asked, with the number of tokens a finished row holds, whether its KV state is wanted;
    # None keeps every row's. A row nobody wants is not copied out of the batch at all.
    state_gate: Callable[[int], bool] | None = None
    # Asked when the gate said no: would the state be wanted if there were room for it? A row
    # for which it is stays in the batch, as a lingering row, until a later step has the room.
    state_wait: Callable[[int], bool] | None = None
    # Set when the batch was empty and a prompt pass has just given it rows with a first token
    # ready; `early` then receives that token before the next step is built (see `next`).
    first_pending: bool = False
    early: Callable[[list[Any]], None] | None = None
    _next_tokens: Any
    _next_logprobs: Any
    uids: Any
    prompt_cache: Any
    tokens: Any
    samplers: Any
    logits_processors: Any

    def _step(self) -> tuple[list[int], list[mx.array]]:
        known = self.__dict__.pop("_known_step", None)
        if known is not None:
            return cast("tuple[list[int], list[mx.array]]", known)
        guards = guards_of(self)
        if not guards:
            return super()._step()  # type: ignore[no-any-return]

        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens

        logits = self.model(inputs[:, None], cache=self.prompt_cache)[:, -1, :]
        # Start the forward pass now: the mask is computed on the CPU while the GPU runs it.
        mx.async_eval(logits)  # type: ignore[no-untyped-call]

        token_context: list[mx.array] = []
        if any(self._plain_processors(row) for row in range(len(self.uids))):
            rows = []
            for row in range(len(self.uids)):
                sample = logits[row : row + 1]
                processors = self._plain_processors(row)
                if processors:
                    context = self._token_context[row].update_and_fetch(inputs[row : row + 1])
                    token_context.append(context)
                    for processor in processors:
                        sample = processor(context, sample)
                rows.append(sample)
            logits = mx.concatenate(rows, axis=0)

        logits = self._mask(logits, inputs, guards)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        samplers = [
            self.fallback_sampler if s is None else s
            for s in (self.samplers or [None] * len(self.uids))
        ]
        if not samplers or all(s is samplers[0] for s in samplers):
            sampled = (samplers[0] if samplers else self.fallback_sampler)(logprobs)
        else:
            sampled = mx.concatenate(
                [s(logprobs[row : row + 1]) for row, s in enumerate(samplers)], axis=0
            )

        self._next_tokens = sampled
        self._next_logprobs = list(logprobs)
        mx.async_eval(self._next_tokens, self._next_logprobs, token_context)  # type: ignore[no-untyped-call]

        mx.eval(inputs, self._current_logprobs)
        tokens = cast(list[int], inputs.tolist())
        for history, token in zip(self.tokens, tokens, strict=True):
            history.append(token)
        return tokens, self._current_logprobs

    @property
    def _lingering(self) -> dict[int, _Lingering]:
        return cast("dict[int, _Lingering]", self.__dict__.setdefault("_lingering_rows", {}))

    @property
    def lingering(self) -> int:
        """Rows that have finished and wait for room to be copied out."""
        return len(self._lingering)

    def lingering_uids(self) -> set[int]:
        """The ids of the rows that have finished and wait for room to be copied out."""
        return set(self._lingering)

    def release_lingering(self) -> int:
        """Give up the rows that wait for room to be copied out: their memory is needed more than
        their state. Returns how many were released."""
        released = len(self._lingering)
        if released:
            keep = [i for i, uid in enumerate(self.uids) if uid not in self._lingering]
            self._lingering.clear()
            super().filter(keep)
        return released

    def filter(self, keep: list[int]) -> None:
        if self._lingering:
            waiting = {i for i, uid in enumerate(self.uids) if uid in self._lingering}
            keep = sorted({*keep, *waiting})
        super().filter(keep)

    def next(self) -> list[Any]:
        if self.first_pending:
            self.first_pending = False
            if self.early is not None and self.uids:
                return self._next_with_early_first_token(self.early)
        return self._respond()

    def _next_with_early_first_token(self, deliver: Callable[[list[Any]], None]) -> list[Any]:
        """The first token of rows that have just started, handed to `deliver` before the step
        that follows it is built: the step takes about as long as a decode step, and the client
        has waited for this token long enough. Returns what is left to hand back: nothing."""
        mx.eval(self._next_tokens, self._next_logprobs)
        first = cast(list[int], self._next_tokens.tolist())
        for history, token in zip(self.tokens, first, strict=True):
            history.append(token)
        self._known_step = (first, self._next_logprobs)
        responses = self._respond()
        # What `deliver` does may take rows out (a stop string in the first token). That is the
        # caller's own removal, outside of a decode step: a finished row's state gate does not
        # apply to it, or the removed row would stay behind waiting for room.
        gate, wait = self.state_gate, self.state_wait
        self.state_gate = self.state_wait = None
        try:
            deliver(responses)
        finally:
            self.state_gate, self.state_wait = gate, wait
        if self.uids:
            # The step that sends the token on adds it to the history itself.
            for history in self.tokens:
                history.pop()
            self._step()
        return []

    def _respond(self) -> list[Any]:
        responses: list[Any] = super().next()
        for response in responses:
            tokens = self.__dict__.get("_late_tokens", {}).pop(response.uid, None)
            if tokens is not None and response.all_tokens is not None:
                response.all_tokens = list(response.all_tokens)[:tokens]
        return responses

    def extract_cache(self, idx: int) -> list[Any]:
        """The KV state of one row as a cache of its own, already detached from the batch: a
        lazy slice would keep the whole batch alive until it is evaluated.

        When the memory has no room for the copy now, a row that is worth caching is not given
        up: it keeps decoding silently (its answer is already out) and is asked again at the
        next step, until the room is there. The tokens it decodes meanwhile are cut off the
        copy."""
        uid = self.uids[idx]
        late = self._lingering.pop(uid, None)
        length = len(self.tokens[idx]) if late is None else late.tokens
        if self.state_gate is not None and not self.state_gate(length):
            self._defer(idx, uid, length, late)
            return []
        cache: list[Any] = super().extract_cache(idx)
        for layer in cache:
            detach(layer)
        if late is not None:
            extra = len(self.tokens[idx]) - late.tokens
            if extra > 0:
                trim_prompt_cache(cache, extra)
            self.__dict__.setdefault("_late_tokens", {})[uid] = late.tokens
        return cache

    def _defer(self, idx: int, uid: int, length: int, late: _Lingering | None) -> None:
        steps = MAX_STATE_DEFER_STEPS if late is None else late.steps_left - 1
        row_processors = self.logits_processors[idx] if self.logits_processors else None
        if (
            steps <= 0
            or self.state_wait is None
            or row_processors
            or not can_trim_prompt_cache(self.prompt_cache)
            or not self.state_wait(length)
        ):
            return
        # The row finishes again at the next step, whatever it samples.
        self.max_tokens[idx] = 0
        self._lingering[uid] = _Lingering(tokens=length, steps_left=steps)

    def _plain_processors(self, row: int) -> list[Any]:
        processors = self.logits_processors[row] if self.logits_processors else None
        return [p for p in processors or () if not isinstance(p, Guard)]

    def _mask(
        self, logits: mx.array, inputs: mx.array, guards: list[tuple[int, Guard]]
    ) -> mx.array:
        # `inputs` was sampled by the previous step, which is already running or done.
        previous = cast(list[int], inputs.tolist())
        bits = allowed_everything(len(self.uids), logits.shape[-1])
        constrained = False
        for row, guard in guards:
            if guard.primed:
                guard.advance(previous[row])
            guard.primed = True
            if guard.constraining:
                guard.fill(bits[row])
                constrained = constrained or guard.failed is None
        return apply_bitmask(logits, bits) if constrained else logits


class _Replay:
    """Stands in for the model during the first step of a row whose logits are already known."""

    def __init__(self, logits: mx.array) -> None:
        self._logits = logits[:, None, :]

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        return self._logits


class GuidedPromptBatch(StreamedBatch, PromptProcessingBatch):  # type: ignore[misc]
    """Hands a finished prompt over to a `GuidedGenerationBatch`."""

    uids: Any
    prompt_cache: Any
    tokens: Any
    samplers: Any
    logits_processors: Any
    max_tokens: Any

    def prompt(self, tokens: list[list[int]]) -> None:
        restore = settled_finalize(self.prompt_cache)
        try:
            super().prompt(tokens)
        finally:
            restore()

    def prompt_through_last(self, rows: list[list[int]], head: LastLogits) -> mx.array:
        """Process whole prompts, last token included, in one pass; the logits at each row's last
        token, ready to be sampled. `rows` are right-padded to the longest one.

        The last token is not added to the history: the first decode step adds it, as it
        does for a row whose last token it processes itself."""
        for history, row in zip(self.tokens, rows, strict=True):
            history.extend(row[:-1])
        lengths = [len(row) for row in rows]
        longest = max(lengths)
        padding = [longest - length for length in lengths]
        padded = max(padding) > 0
        if padded:
            batch = _right_pad_prompts(rows, max_length=longest)
            for layer in self.prompt_cache:
                layer.prepare(lengths=lengths, right_padding=padding)
        else:
            batch = mx.array(rows)
        logits = head(batch, self.prompt_cache, mx.array(lengths) - 1)
        if padded:
            restore = settled_finalize(self.prompt_cache)
            try:
                for layer in self.prompt_cache:
                    layer.finalize()
            finally:
                restore()
        mx.eval([layer.state for layer in self.prompt_cache], logits)
        return logits

    def generate_from_logits(
        self, last_tokens: list[int], logits: mx.array
    ) -> GuidedGenerationBatch:
        """Start generation of rows whose prompt, last token included, is in the cache and whose
        first logits are `logits`: the first step samples from them instead of running the
        model on `last_tokens`."""
        generation = GuidedGenerationBatch(
            _Replay(logits),
            self.uids,
            mx.array(last_tokens),
            self.prompt_cache,
            self.tokens,
            self.samplers,
            self.fallback_sampler,
            self.logits_processors,
            self.stop_sequences,
            self.max_tokens,
        )
        generation.model = self.model
        self._release()
        return generation

    def _release(self) -> None:
        self.uids = []
        self.prompt_cache = []
        self.tokens = []
        self.samplers = []
        self.logits_processors = []
        self.max_tokens = []

    def split(self, indices: list[int]) -> GuidedPromptBatch:
        take = sorted(indices)
        keep = sorted(set(range(len(self.uids))) - set(take))
        layers, self.prompt_cache = self.prompt_cache, []
        taken: GuidedPromptBatch = super().split(indices)
        self.prompt_cache, taken.prompt_cache = split_layers(layers, keep, take)
        return taken

    def generate(self, tokens: list[list[int]]) -> GuidedGenerationBatch:
        if any(len(t) > 1 for t in tokens):
            self.prompt([t[:-1] for t in tokens])
        last_token = mx.array([t[-1] for t in tokens])
        generation = GuidedGenerationBatch(
            self.model,
            self.uids,
            last_token,
            self.prompt_cache,
            self.tokens,
            self.samplers,
            self.fallback_sampler,
            self.logits_processors,
            self.stop_sequences,
            self.max_tokens,
        )
        self._release()
        return generation

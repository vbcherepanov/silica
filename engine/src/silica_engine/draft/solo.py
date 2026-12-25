"""Decoding one sequence on its own, with draft-and-verify.

This mirrors what `mlx_lm`'s batch generator does for a batch of one, step for step, so plain
steps cost and produce exactly the same: the next token is sampled on the GPU and its
evaluation overlaps with the host work of emitting the previous one. On top of that a step can
be a verify pass: the pending token plus K drafted tokens go through the model together and
the longest prefix the model agrees with is kept.

Invariant between steps: `cache` holds every token in `fed`; `_pending` is the token sampled
from the last position, not yet fed and not yet emitted (`_pending_lp` is the log-probability
row it was drawn from). A step emits tokens only after they are fed, like the batch generator.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, runtime_checkable

import mlx.core as mx

from silica_engine.draft import state
from silica_engine.draft.policy import DraftPolicy
from silica_engine.draft.sampled import CandidateView, accept_greedy, accept_sampled
from silica_engine.draft.source import DraftSource
from silica_engine.draft.stats import DraftStats

CLEAR_CACHE_EVERY_STEPS: Final = 512
FIN_STOP: Final = "stop"
FIN_LENGTH: Final = "length"

async_eval: Callable[..., None] = mx.async_eval


def as_int(value: Any) -> int:
    return int(value)


Sampler = Callable[[mx.array], mx.array]
LogitsProcessor = Callable[[mx.array, mx.array], mx.array]


@runtime_checkable
class StatefulProcessor(Protocol):
    """A logits processor that follows the sequence token by token (a reasoning budget).

    A verify pass shows it draft tokens the model may reject, so its state is marked after every
    position and put back to the mark of the last settled one."""

    def checkpoint(self) -> Any:
        """The state after the tokens seen so far; cheap, taken once per verified position."""
        ...

    def restore(self, saved: Any) -> None:
        """Go back to a state `checkpoint` returned."""
        ...


@dataclass(slots=True)
class TokenOut:
    uid: int
    token: int
    logprobs: mx.array
    finish_reason: str | None
    prompt_cache: list[Any] | None
    all_tokens: list[int] | None


@dataclass(slots=True)
class PromptOut:
    uid: int
    progress: tuple[int, int]
    end_of_segment: bool
    end_of_prompt: bool


class Context:
    """Token history on the device for logits processors, appended to and cut back cheaply."""

    STEP = 256

    def __init__(self, tokens: Sequence[int]) -> None:
        self._buffer = mx.array(list(tokens), dtype=mx.int32)
        self._size = len(tokens)

    def extend(self, tokens: mx.array) -> mx.array:
        start = self._size
        end = start + tokens.size
        capacity = -(-end // self.STEP) * self.STEP
        if capacity > self._buffer.size:
            pad = mx.zeros(capacity - self._buffer.size, dtype=mx.int32)
            self._buffer = mx.concatenate([self._buffer, pad])
        self._buffer[start:end] = tokens.astype(mx.int32)
        self._size = end
        return self._buffer[:end]

    def view(self, size: int) -> mx.array:
        return self._buffer[:size]

    def cut(self, size: int) -> None:
        self._size = size


class Solo:
    def __init__(
        self,
        *,
        model: Any,
        uid: int,
        cache: list[Any],
        fed: list[int],
        todo: list[int],
        max_tokens: int,
        sampler: Sampler,
        processors: list[LogitsProcessor],
        view: CandidateView,
        source: DraftSource,
        stop_ids: frozenset[int],
        stats: DraftStats,
        policy: DraftPolicy | None = None,
    ) -> None:
        if not todo:
            raise ValueError("a sequence needs at least one token to start from")
        self.uid = uid
        self.cache = cache
        self.fed = fed
        self.finished = False
        self._model = model
        self._todo = todo
        self._total = len(todo)
        self._remaining = max_tokens
        self.sampler = sampler
        self.processors = processors
        self._view = view
        self._source = source
        self._stop_ids = stop_ids
        self._stats = stats
        self._policy = policy or DraftPolicy()
        self._context = Context(fed) if processors else None
        self._stateful: list[StatefulProcessor] = []
        for processor in processors:
            if isinstance(processor, StatefulProcessor):
                self._stateful.append(processor)
        self._recurrent = state.has_recurrent(cache)
        self._pending: mx.array | None = None
        self._pending_lp: mx.array | None = None
        self._steps = 0
        self._synced = True

    @property
    def remaining(self) -> int:
        return self._remaining

    @property
    def todo(self) -> list[int]:
        return self._todo

    @property
    def decoding(self) -> bool:
        return self._pending is not None

    @property
    def policy(self) -> DraftPolicy:
        return self._policy

    # --- prompt --------------------------------------------------------------------------------

    def prefill(self, step_size: int) -> PromptOut:
        """Feed one chunk of the prompt; the last prompt token starts decoding."""
        body = len(self._todo) - 1
        chunk = min(step_size, body)
        if chunk > 0:
            tokens = self._todo[:chunk]
            self._model(mx.array([tokens]), cache=self.cache)
            mx.eval([entry.state for entry in self.cache])
            mx.clear_cache()
            self.fed.extend(tokens)
            self._source.observe(tokens)
            if self._context is not None:
                self._context.extend(mx.array(tokens))
            self._todo = self._todo[chunk:]
        done = len(self._todo) == 1
        if done:
            last = self._todo[0]
            self._todo = []
            self.fed.append(last)
            self._source.observe([last])
            self._advance(mx.array([last], dtype=mx.uint32))
        progress = self._total if done else self._total - len(self._todo)
        return PromptOut(self.uid, (progress, self._total), done, done)

    # --- decoding ------------------------------------------------------------------------------

    def step(self) -> list[TokenOut]:
        started = time.perf_counter()
        if self._policy.ready() and self._remaining >= 2 and self._source.has_candidate():
            produced = self._speculate(started)
            if produced is not None:
                return produced
        produced = self._plain()
        if self._synced:
            self._synced = False
        else:
            self._policy.record_plain(time.perf_counter() - started)
        self._policy.tick()
        return produced

    def flush(self) -> TokenOut | None:
        """Emit the pending token (used when the sequence leaves this decoder)."""
        if self._pending is None or self._pending_lp is None:
            return None
        mx.eval(self._pending, self._pending_lp)
        token = as_int(self._pending.item())
        row = self._pending_lp
        self._pending = None
        out = self._emit([token], [row], fed_all=[])
        return out[0]

    def _advance(self, inputs: mx.array) -> None:
        """Feed `inputs` (one token), sample the next one and start evaluating it."""
        logits = self._model(inputs[:, None], cache=self.cache)[:, -1, :]
        if self.processors and self._context is not None:
            context = self._context.extend(inputs)
            for processor in self.processors:
                logits = processor(context, logits)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampled = self.sampler(logprobs)
        row = logprobs[0]
        async_eval(sampled, row)
        self._pending = sampled
        self._pending_lp = row

    def _plain(self) -> list[TokenOut]:
        current, current_lp = self._pending, self._pending_lp
        if current is None or current_lp is None:
            raise RuntimeError("step before the prompt was processed")
        self._advance(current)
        mx.eval(current, current_lp)
        token = as_int(current.item())
        self._steps += 1
        if self._steps % CLEAR_CACHE_EVERY_STEPS == 0:
            mx.clear_cache()
        return self._emit([token], [current_lp], fed_all=[token])

    def _speculate(self, started: float) -> list[TokenOut] | None:
        """A verify pass, or None if there turned out to be nothing to verify."""
        pending, pending_lp = self._pending, self._pending_lp
        if pending is None or pending_lp is None:
            return None
        mx.eval(pending, pending_lp)
        first = as_int(pending.item())
        self._synced = True
        room = min(self._policy.limit(), self._remaining - 1)
        drafts = self._source.propose([first], room)
        if not drafts or not state.can_trim(self.cache, 1 + len(drafts)):
            self._policy.record_failure()
            return None
        inputs = [first, *drafts]
        kept, extra, rows = self._verify(inputs)
        self._stats.passes += 1
        self._stats.drafted += len(drafts)
        self._stats.accepted += kept
        if extra is None:
            # Undecided: inputs[:kept] are settled, inputs[kept] goes through a plain step.
            settled = inputs[:kept]
            sources = [pending_lp, *[rows[i] for i in range(kept - 1)]]
            self._pending = mx.array([inputs[kept]], dtype=mx.uint32)
            self._pending_lp = rows[kept - 1] if kept > 0 else pending_lp
        else:
            settled = inputs[: kept + 1]
            sources = [pending_lp, *[rows[i] for i in range(kept)]]
            self._pending = mx.array([extra], dtype=mx.uint32)
            self._pending_lp = rows[kept]
        produced = self._emit(settled, sources[: len(settled)], fed_all=settled)
        self._policy.record_verify(
            emitted=len(produced),
            drafted=len(drafts),
            accepted=kept,
            elapsed_s=time.perf_counter() - started,
        )
        self._policy.tick(len(produced))
        return produced

    def _verify(self, inputs: list[int]) -> tuple[int, int | None, mx.array]:
        """Run the pass; leave the cache holding exactly the settled positions."""
        base = len(self.fed)
        snapshot = state.snapshot(self.cache) if self._recurrent else None
        if self._recurrent:
            state.record(self.cache, True)
        logits = self._model(mx.array([inputs]), cache=self.cache)[0]
        logits, marks = self._process(logits, inputs, base)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        drafts = inputs[1:]
        extra: int | None
        if self._view.greedy:
            kept, extra = accept_greedy(logits, drafts)
        else:
            kept, extra = accept_sampled(self._view, logprobs, drafts)
        settled = kept + 1 if extra is not None else kept
        if self._recurrent:
            state.record(self.cache, False)
        if settled < len(inputs):
            self._rollback(inputs, settled, snapshot)
        if self._recurrent:
            state.release(self.cache)
        if self._context is not None:
            self._context.cut(base + settled)
        if marks:
            # The processors saw every draft; only the settled ones are part of the sequence.
            for processor, saved in zip(self._stateful, marks[settled], strict=True):
                processor.restore(saved)
        return kept, extra, logprobs

    def _process(
        self, logits: mx.array, inputs: list[int], base: int
    ) -> tuple[mx.array, list[list[Any]]]:
        """The rows of a verify pass after the logits processors, each row with the context it
        would have in a plain step, and the marks of the stateful processors: marks[n] is their
        state after the first n inputs (empty when there are none)."""
        marks: list[list[Any]] = []
        if not self.processors or self._context is None:
            return logits, marks
        rows = []
        context = self._context.extend(mx.array(inputs))
        if self._stateful:
            marks.append([processor.checkpoint() for processor in self._stateful])
        for index in range(len(inputs)):
            row = logits[index : index + 1]
            for processor in self.processors:
                row = processor(context[: base + index + 1], row)
            rows.append(row)
            if self._stateful:
                marks.append([processor.checkpoint() for processor in self._stateful])
        return mx.concatenate(rows, axis=0), marks

    def _rollback(self, inputs: list[int], settled: int, snapshot: state.Snapshot | None) -> None:
        if snapshot is None:
            state.trim(self.cache, len(inputs) - settled)
            return
        if state.rewind(self.cache, settled):
            state.trim(self.cache, len(inputs) - settled)
            return
        state.restore(self.cache, snapshot)
        state.trim(self.cache, len(inputs))
        if settled > 0:
            self._model(mx.array([inputs[:settled]]), cache=self.cache)
            mx.eval([entry.state for entry in self.cache])

    # --- emission ------------------------------------------------------------------------------

    def _emit(
        self, tokens: list[int], rows: list[mx.array], *, fed_all: list[int]
    ) -> list[TokenOut]:
        """Account for tokens that are now in the cache; stop at the first that ends the stream."""
        self.fed.extend(fed_all)
        self._source.observe(tokens)
        out: list[TokenOut] = []
        for token, row in zip(tokens, rows, strict=True):
            self._remaining -= 1
            reason: str | None = None
            if self._remaining <= 0:
                reason = FIN_LENGTH
            if token in self._stop_ids:
                reason = FIN_STOP
            done = reason is not None
            out.append(
                TokenOut(
                    uid=self.uid,
                    token=token,
                    logprobs=row,
                    finish_reason=reason,
                    prompt_cache=self.cache if done else None,
                    all_tokens=list(self.fed) if done else None,
                )
            )
            if done:
                self.finished = True
                break
        return out

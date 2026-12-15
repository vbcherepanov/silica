"""Requests of the vision kind that decode together, and the frames each of them sends.

Rows that share a sampler decode in one batch; a request with another sampling setup (or a seed)
gets a batch of its own, because the batch samples all its rows with one sampler. Each row keeps
its own text pipeline, grammar guard and stop strings, so what a client receives does not depend
on who else was decoding.
"""

from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from silica_engine.modalities.base import JobContext, RowDone
from silica_engine.modalities.vision_backend import (
    BatchBackend,
    Detokenizer,
    Embedded,
    Response,
    Runner,
)
from silica_engine.protocol import (
    Accepted,
    Delta,
    DeltaError,
    Sampling,
    Step,
    Timing,
    Usage,
)
from silica_engine.sampling import Resolved, SamplerFactory
from silica_engine.textstream import CHANNEL_CONTENT, Chunk, TextPipeline

if TYPE_CHECKING:
    from silica_engine.guided.guard import Guard

FIN_STOP: Final = "stop"
FIN_LENGTH: Final = "length"
FIN_CANCELLED: Final = "cancelled"
FIN_TOOL_CALLS: Final = "tool_calls"
FIN_ERROR: Final = "error"
STOP_REASON: Final = "stop"


@dataclass(slots=True)
class Run:
    """One generation in flight: its text pipeline and, for a constrained request, its guard."""

    pipeline: TextPipeline
    guard: Guard | None
    echo_text: str | None


@dataclass(slots=True)
class Tally:
    """Counts of one request, for its closing frame."""

    started: float = field(default_factory=time.perf_counter)
    first_at: float | None = None
    sent_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0


@dataclass(slots=True)
class Request:
    """What the frames of one request need: where they go and what it has done so far."""

    request_id: str
    ctx: JobContext
    run: Run
    tally: Tally


def send(request: Request, chunks: list[Chunk], new_tokens: int) -> None:
    """One `step` frame with the text chunks a token produced; the first delta counts the tokens."""
    deltas = [Delta(id=request.request_id, c=channel, t=text) for channel, text in chunks]
    if not deltas and new_tokens:
        deltas = [Delta(id=request.request_id)]
    if not deltas:
        return
    deltas[0].n = new_tokens
    request.ctx.emit(Step(d=deltas))
    request.ctx.counters.steps += 1


def accepted(request: Request) -> None:
    request.tally.first_at = time.perf_counter()
    request.ctx.emit(Accepted(id=request.request_id, prompt_tokens=request.tally.prompt_tokens))


def close(request: Request, fin: str, failure: str | None = None) -> None:
    """The closing frame: finish reason, usage, timing, tool calls, constraint failure."""
    tally, ctx = request.tally, request.ctx
    calls = request.run.pipeline.tool_calls if fin == FIN_STOP else []
    end = time.perf_counter()
    first = tally.first_at or end
    ctx.counters.prompt_tokens += tally.prompt_tokens
    ctx.counters.generation_tokens += tally.sent_tokens
    ctx.counters.input_tokens += tally.prompt_tokens
    ctx.emit(
        Step(
            d=[
                Delta(
                    id=request.request_id,
                    fin=FIN_TOOL_CALLS if calls else fin,
                    usage=Usage(
                        prompt_tokens=tally.prompt_tokens,
                        completion_tokens=tally.sent_tokens,
                        cached_tokens=tally.cached_tokens,
                    ),
                    timing=Timing(
                        queue_ms=ctx.queue_ms,
                        prefill_ms=(first - tally.started) * 1000.0,
                        decode_ms=(end - first) * 1000.0,
                    ),
                    tool_calls=calls or None,
                    err=(
                        DeltaError(code="internal", message=f"constraint failed: {failure}")
                        if failure is not None
                        else None
                    ),
                )
            ]
        )
    )


@dataclass(slots=True)
class Row(Request):
    detokenizer: Detokenizer
    tokens: int  # prompt and room to generate: what the row may occupy in the KV cache


@dataclass(slots=True)
class Group:
    runner: Runner
    rows: dict[int, Row] = field(default_factory=dict)


class BatchEngine:
    def __init__(
        self,
        backend: BatchBackend,
        samplers: SamplerFactory,
        *,
        capacity: int,
        kv_bytes_per_token: int,
        prefix_share: float,
    ) -> None:
        self._prefix_share = prefix_share
        self._backend = backend
        self._samplers = samplers
        self._capacity = capacity
        self._kv_bytes = kv_bytes_per_token
        self._budget = 0
        self._groups: dict[tuple[Resolved, str | None], Group] = {}
        self._wired = ExitStack()

    def bind_budget(self, kv_budget_bytes: int) -> None:
        """Share the memory between rows in flight and the cache of finished prompts."""
        prefix = int(kv_budget_bytes * self._prefix_share)
        self._budget = kv_budget_bytes - prefix
        self._backend.configure_prefix_cache(prefix, self._kv_bytes)

    @property
    def capacity(self) -> int:
        return self._capacity

    def active(self) -> int:
        return sum(len(group.rows) for group in self._groups.values())

    def fits(self, tokens: int) -> bool:
        """Whether a row of `tokens` can join. A batch pads every row to the longest, so the
        cost is rows x longest. A request alone always runs, whatever it costs."""
        rows = [row.tokens for group in self._groups.values() for row in group.rows.values()]
        if not rows or not self._budget or not self._kv_bytes:
            return True
        return (len(rows) + 1) * max(*rows, tokens) * self._kv_bytes <= self._budget

    def embed(self, prompt: str, images: list[Any]) -> Embedded:
        return self._backend.embed(prompt, images)

    def embed_ids(self, ids: list[int]) -> Embedded:
        return self._backend.embed_ids(ids)

    def add(
        self,
        *,
        request_id: str,
        ctx: JobContext,
        run: Run,
        embedded: Embedded,
        sampling: Sampling | None,
        max_tokens: int,
        tokens: int,
    ) -> None:
        resolved = self._samplers.resolve(sampling)
        seeded = sampling is not None and sampling.seed is not None and resolved.temperature > 0
        key = (resolved, request_id if seeded else None)
        group = self._groups.get(key)
        if group is None:
            group = Group(
                self._backend.runner(
                    self._samplers.sampler(sampling),
                    greedy=resolved.temperature == 0,
                    capacity=self._capacity,
                    # A seed promises the same stream every time; guesses change how the
                    # random numbers are spent.
                    draft=not seeded,
                )
            )
        processors = self._samplers.logits_processors(sampling)
        if run.guard is not None:
            processors = [*processors, run.guard]
        uid = group.runner.insert(
            embedded.ids, max_tokens=max_tokens, kwargs=embedded.kwargs, processors=processors
        )
        if not self._groups:
            self._wired.enter_context(self._backend.wired())
        self._groups[key] = group
        tally = Tally(prompt_tokens=len(embedded.ids))
        group.rows[uid] = Row(request_id, ctx, run, tally, self._backend.detokenizer(), tokens)

    # --- stepping ------------------------------------------------------------------------------

    def step(self) -> list[RowDone]:
        done: list[RowDone] = []
        for key, group in list(self._groups.items()):
            self._cancel(group, done)
            if group.rows:
                responses = group.runner.decode_step()
                self._count_drafts(group)
                for response in responses:
                    row = group.rows.get(response.uid)
                    if row is not None:
                        self._token(group, response.uid, row, response, done)
                for uid, cached in group.runner.prefill_step().items():
                    prefilled = group.rows.get(uid)
                    if prefilled is not None:
                        prefilled.tally.cached_tokens = cached
            if not group.rows:
                group.runner.close()
                del self._groups[key]
        if not self._groups:
            self._wired.close()
            self._wired = ExitStack()
        return done

    def _count_drafts(self, group: Group) -> None:
        stats = self._backend.draft_stats
        if stats is None:
            return
        counters = next(iter(group.rows.values())).ctx.counters
        counters.draft_tokens = stats.drafted
        counters.draft_accepted = stats.accepted
        counters.draft_passes = stats.passes

    def _cancel(self, group: Group, done: list[RowDone]) -> None:
        for uid, row in list(group.rows.items()):
            if row.ctx.cancel.is_set():
                group.runner.remove(uid)
                del group.rows[uid]
                close(row, FIN_CANCELLED)
                done.append(RowDone(row.request_id, cancelled=True))

    def _token(
        self,
        group: Group,
        uid: int,
        row: Row,
        response: Response,
        done: list[RowDone],
    ) -> None:
        token, reason = response.token, response.finish_reason
        tally, pipeline = row.tally, row.run.pipeline
        if tally.first_at is None:
            accepted(row)
        tally.sent_tokens += 1
        detokenizer = row.detokenizer
        if reason == STOP_REASON:
            # The end-of-sequence token itself is never shown.
            detokenizer.finalize()
            chunks = pipeline.finish_text(detokenizer.last_segment)
        else:
            detokenizer.add_token(token)
            chunks = pipeline.push_text(detokenizer.last_segment)
            if reason is not None:
                detokenizer.finalize()
                chunks += pipeline.finish_text(detokenizer.last_segment)
        if row.run.echo_text is not None:
            chunks.insert(0, (CHANNEL_CONTENT, row.run.echo_text))
            row.run.echo_text = None
        send(row, chunks, 1)
        failure = row.run.guard.failed if row.run.guard is not None else None
        fin: str | None = None
        if failure is not None:
            fin = FIN_ERROR
        elif pipeline.stopped:
            fin = FIN_STOP
        elif reason is not None:
            fin = FIN_STOP if reason == STOP_REASON else FIN_LENGTH
        if fin is None:
            return
        if reason is None:
            group.runner.remove(uid)
        del group.rows[uid]
        close(row, fin, failure)
        done.append(RowDone(row.request_id))

    def abort(self) -> list[str]:
        ids = [row.request_id for group in self._groups.values() for row in group.rows.values()]
        for group in self._groups.values():
            group.runner.close()
        self._groups.clear()
        self._wired.close()
        self._wired = ExitStack()
        return ids

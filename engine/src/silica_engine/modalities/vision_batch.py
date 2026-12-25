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

from silica_engine import log
from silica_engine.draft.stats import RowStats
from silica_engine.memory import Sampled
from silica_engine.modalities.base import JobContext, MemoryInUse, RowDone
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
from silica_engine.thinking import Budget, FirstToken

if TYPE_CHECKING:
    from silica_engine.guided.guard import Guard

_log = log.get("vision_batch")

# The cache of finished prompts sums its blocks to answer: asked at most this often.
PREFIX_BYTES_INTERVAL_S: Final = 1.0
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
    budget: Budget | None = None


@dataclass(slots=True)
class Tally:
    """Counts of one request, for its closing frame."""

    started: float = field(default_factory=time.perf_counter)
    first_at: float | None = None
    sent_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    # Prefill steps taken before the first token, tokens produced inside the reasoning block,
    # and the sampling temperature: what the closing log line reports.
    prefill_chunks: int = 0
    reasoning_tokens: int = 0
    temperature: float = 0.0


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


def log_stats(request: Request, fin: str, stats: RowStats, span: tuple[float, float]) -> None:
    """One line per finished request with what the speed of its decoding depends on."""
    tally = request.tally
    first, end = span
    budget = request.run.budget
    _log.info(
        "vision_request_stats",
        id=request.request_id,
        fin=fin,
        prompt_tokens=tally.prompt_tokens,
        cached_tokens=tally.cached_tokens,
        prefill_s=round(first - tally.started, 4),
        prefill_chunks=tally.prefill_chunks,
        decode_s=round(end - first, 4),
        completion_tokens=tally.sent_tokens,
        reasoning_tokens=tally.reasoning_tokens,
        forced_tokens=budget.forced_tokens if budget is not None else 0,
        thinking_budget=budget.limit if budget is not None else None,
        thinking_budget_auto=budget is not None and budget.automatic,
        thinking_cut=budget is not None and budget.cut,
        plain_steps=stats.plain_steps,
        mtp_passes=stats.passes,
        mtp_tokens=stats.pass_tokens,
        drafted_tokens=stats.drafted,
        accepted_tokens=stats.accepted,
        mean_draft_depth=round(stats.mean_depth, 3),
        long_context_passes=stats.long_passes,
        temperature=tally.temperature,
    )


def close(
    request: Request, fin: str, failure: str | None = None, stats: RowStats | None = None
) -> None:
    """The closing frame: finish reason, usage, timing, tool calls, constraint failure."""
    tally, ctx = request.tally, request.ctx
    calls = request.run.pipeline.tool_calls if fin == FIN_STOP else []
    end = time.perf_counter()
    first = tally.first_at or end
    budget = request.run.budget
    log_stats(request, fin, stats or RowStats(), (first, end))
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
                        reasoning_tokens=tally.reasoning_tokens,
                        thinking_budget=budget.limit if budget is not None else None,
                        thinking_budget_auto=budget is not None and budget.automatic,
                        thinking_cut=budget is not None and budget.cut,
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
        seeded_draft: bool = True,
    ) -> None:
        self._seeded_draft = seeded_draft
        self._prefix_share = prefix_share
        self._backend = backend
        self._samplers = samplers
        self._capacity = capacity
        self._kv_bytes = kv_bytes_per_token
        self._budget = 0
        self._groups: dict[tuple[Resolved, str | None], Group] = {}
        self._wired = ExitStack()
        self._prefix_bytes = Sampled(backend.prefix_resident_bytes, PREFIX_BYTES_INTERVAL_S)

    def bind_budget(self, kv_budget_bytes: int, working_bytes: int = 0) -> None:
        """Share the memory between rows in flight and the cache of finished prompts."""
        prefix = int(kv_budget_bytes * self._prefix_share)
        self._budget = kv_budget_bytes - prefix
        self._backend.configure_prefix_cache(prefix, self._kv_bytes)
        if working_bytes > 0:
            self._backend.bind_working(working_bytes)

    def memory_in_use(self) -> MemoryInUse:
        """KV of the rows in flight and of the cache of finished prompts. Rows that decode are
        counted as allocated; rows still reading their prompt, and a runner that cannot tell,
        by the estimate (a batch pads every row to its longest). Read from the monitor thread:
        the groups are copied first."""
        rows = 0
        for group in list(self._groups.values()):
            held = group.runner.kv_held()
            decoding = held.uids if held is not None else frozenset()
            rows += held.nbytes if held is not None else 0
            reading = [
                row.tally.prompt_tokens + row.tally.sent_tokens
                for uid, row in list(group.rows.items())
                if uid not in decoding
            ]
            if reading:
                rows += len(reading) * max(reading) * self._kv_bytes
        return MemoryInUse(
            rows_bytes=rows,
            prefix_bytes=self._prefix_bytes.read(),
            activation_bytes_per_token=self._backend.activation_bytes_per_token,
        )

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
                    # A seed promises the same stream every time. The head's draws come from
                    # the request's own keys then, so guessing keeps the promise; `mtp_seeded`
                    # off gives it up for plain decoding.
                    draft=self._seeded_draft or not seeded,
                )
            )
        processors = self._samplers.logits_processors(sampling)
        if run.guard is not None:
            processors = [*processors, run.guard]
        first = run.budget.first() if run.budget is not None else None
        if first is not None:
            # The batch samples the first token before it asks the budget about anything.
            processors = [*processors, FirstToken(first)]
        uid = group.runner.insert(
            embedded.ids,
            max_tokens=max_tokens,
            kwargs=embedded.kwargs,
            processors=processors,
            budget=run.budget,
        )
        if not self._groups:
            self._wired.enter_context(self._backend.wired())
        self._groups[key] = group
        # What `fits` charges a row: its prompt and its answer at their full length.
        ctx.kv_reserved_bytes = tokens * self._kv_bytes
        tally = Tally(prompt_tokens=len(embedded.ids), temperature=resolved.temperature)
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
                waiting = [r for r in group.rows.values() if r.tally.first_at is None]
                for uid, cached in group.runner.prefill_step().items():
                    prefilled = group.rows.get(uid)
                    if prefilled is not None:
                        prefilled.tally.cached_tokens = cached
                for row in waiting:
                    row.tally.prefill_chunks += 1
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
                stats = group.runner.take_stats(uid)
                group.runner.remove(uid)
                del group.rows[uid]
                close(row, FIN_CANCELLED, stats=stats)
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
        tally.reasoning_tokens += pipeline.reasoning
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
        stats = group.runner.take_stats(uid)
        if reason is None:
            group.runner.remove(uid)
        del group.rows[uid]
        close(row, fin, failure, stats)
        done.append(RowDone(row.request_id))

    def abort(self) -> list[str]:
        ids = [row.request_id for group in self._groups.values() for row in group.rows.values()]
        for group in self._groups.values():
            group.runner.close()
        self._groups.clear()
        self._wired.close()
        self._wired = ExitStack()
        return ids

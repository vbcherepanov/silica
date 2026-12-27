"""Embeddings: last-token pooling of a decoder-only model, L2 normalised."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import mlx.core as mx
import numpy as np

from silica_engine.modalities.base import (
    Description,
    JobCancelled,
    JobContext,
    MergePolicy,
    Prepared,
)
from silica_engine.modalities.capabilities import (
    BATCH_TOKEN_BUDGET,
    MERGE_TOKEN_CAP,
    MIN_DIMENSIONS,
    embedding_capabilities,
)
from silica_engine.modalities.errors import (
    InputTooLong,
    InvalidRequest,
    TooManyItems,
    UnsupportedFeature,
)
from silica_engine.modalities.frames import Cancelled, ComputeTiming, Embed, Embeddings, PromptUsage
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.lm_pool import (
    HALF_TWIN_MAX_BYTES,
    Bodies,
    PassBudget,
    live_batches,
    pooled_states,
)
from silica_engine.modalities.options import ModalityOptions

NORM_EPSILON: Final = 1e-12
WARMUP_TOKENS: Final = 8
QUERY_TEMPLATE: Final = "Instruct: {instruction}\nQuery:{text}"


@dataclass(frozen=True, slots=True)
class EmbedJob:
    sequences: list[list[int]]
    dimensions: int | None


class EmbeddingHandler:
    kind: ClassVar[Kind] = Kind.EMBEDDING
    ops: ClassVar[tuple[type, ...]] = (Embed,)

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        eos_id: int,
        hidden_size: int,
        model_bytes: int,
        options: ModalityOptions,
        vocab_size: int = 0,
        spare_bytes: int = HALF_TWIN_MAX_BYTES,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._eos_id = eos_id
        self._hidden_size = hidden_size
        self._bodies = Bodies.of(model, spare_bytes)
        self._model_bytes = model_bytes + self._bodies.extra_bytes
        self._options = options
        self._vocab_size = vocab_size
        self._pass = PassBudget(BATCH_TOKEN_BUDGET, options.max_batch, options.max_input_tokens)

    def describe(self) -> Description:
        return Description(
            model_bytes=self._model_bytes,
            max_model_len=self._options.max_input_tokens,
            vocab_size=self._vocab_size,
            capabilities=embedding_capabilities(self._hidden_size, self._options),
        )

    def warm_up(self) -> None:
        """Compile the kernels now, so the first request does not pay for it."""
        pooled_states(self._model, [[self._eos_id] * WARMUP_TOKENS], self._bodies)

    def measure_pass(self, headroom_bytes: int = 0) -> int:
        """Bytes a pass of BATCH_TOKEN_BUDGET tokens raises memory by, measured on a smaller one."""
        self.warm_up()
        return self._pass.measure(
            lambda batch: pooled_states(self._model, batch, self._bodies),
            self._eos_id,
            headroom_bytes,
        )

    def bind_pass_memory(self, budget_bytes: int) -> None:
        self._pass.bind(budget_bytes)

    def prepare(self, op: Embed) -> Prepared[EmbedJob]:
        if op.items is not None:
            raise UnsupportedFeature("this model embeds text only; send input strings")
        if not op.input:
            raise InvalidRequest("input must be a non-empty list")
        if len(op.input) > self._options.max_batch:
            raise TooManyItems(
                f"{len(op.input)} inputs exceed the batch limit of {self._options.max_batch}"
            )
        for index, text in enumerate(op.input):
            if not text.strip():
                raise InvalidRequest(f"input[{index}] is empty")
        if op.dimensions is not None and not MIN_DIMENSIONS <= op.dimensions <= self._hidden_size:
            raise InvalidRequest(f"dimensions must be within {MIN_DIMENSIONS}..{self._hidden_size}")
        if op.instruction is not None and not op.instruction.strip():
            raise InvalidRequest("instruction must not be empty")
        return Prepared(id=op.id, data=EmbedJob(self._encode(op), op.dimensions))

    def _encode(self, job: Embed) -> list[list[int]]:
        limit = self._options.max_input_tokens
        encoded: list[list[int]] = []
        for index, raw in enumerate(job.input):
            text = (
                raw
                if job.instruction is None
                else QUERY_TEMPLATE.format(instruction=job.instruction, text=raw)
            )
            ids = list(self._tokenizer.encode(text))
            if not ids or ids[-1] != self._eos_id:
                ids.append(self._eos_id)
            if len(ids) > limit:
                if not job.truncate:
                    raise InputTooLong(
                        f"input[{index}] is {len(ids)} tokens; the limit is {limit} "
                        "(pass truncate to cut it)"
                    )
                ids = [*ids[: limit - 1], self._eos_id]
            encoded.append(ids)
        return encoded

    @property
    def merge_policy(self) -> MergePolicy:
        return MergePolicy(
            max_items=self._options.max_batch,
            max_tokens=MERGE_TOKEN_CAP,
            wait_s=self._options.merge_wait_ms / 1000.0,
        )

    def size(self, job: Prepared[EmbedJob]) -> tuple[int, int]:
        sequences = job.data.sequences
        return len(sequences), sum(len(s) for s in sequences)

    def execute(self, job: Prepared[EmbedJob], ctx: JobContext) -> None:
        failed = self.execute_many([(job, ctx)])
        if failed:
            raise failed[job.id]

    def execute_many(
        self, entries: Sequence[tuple[Prepared[EmbedJob], JobContext]]
    ) -> dict[str, Exception]:
        failed: dict[str, Exception] = {}

        def dead(owner: int) -> bool:
            job, ctx = entries[owner]
            if job.id in failed:
                return True
            if ctx.cancel.is_set():
                failed[job.id] = JobCancelled()
                return True
            return False

        flat = [seq for job, _ in entries for seq in job.data.sequences]
        owners = [k for k, (job, _) in enumerate(entries) for _ in job.data.sequences]
        pooled = np.empty((len(flat), self._hidden_size), dtype=np.float32)
        for batch in live_batches(
            [len(s) for s in flat], owners, dead, self._options.max_batch, self._pass.tokens
        ):
            states = pooled_states(self._model, [flat[i] for i in batch], self._bodies)
            pooled[batch] = np.array(states.astype(mx.float32))
        start = 0
        for k, (job, ctx) in enumerate(entries):
            count = len(job.data.sequences)
            rows = pooled[start : start + count]
            start += count
            if not dead(k):
                self._answer(job, ctx, rows)
        return failed

    def _answer(self, job: Prepared[EmbedJob], ctx: JobContext, rows: np.ndarray) -> None:
        dims = job.data.dimensions or self._hidden_size
        cut = rows[:, :dims]
        norm = np.maximum(np.linalg.norm(cut, axis=-1, keepdims=True), NORM_EPSILON)
        vectors = np.ascontiguousarray(cut / norm, dtype="<f4")
        tokens = sum(len(s) for s in job.data.sequences)
        ctx.counters.items += len(vectors)
        ctx.counters.input_tokens += tokens
        ctx.emit(
            Embeddings(
                id=job.id,
                count=len(vectors),
                dimensions=dims,
                data=base64.b64encode(vectors.tobytes()).decode("ascii"),
                usage=PromptUsage(prompt_tokens=tokens),
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=ctx.elapsed_ms()),
            )
        )

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)

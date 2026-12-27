"""Reranking with a yes/no instruction model (Qwen3-Reranker): P(yes) per query-document pair."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final, cast

import mlx.core as mx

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
    rerank_capabilities,
)
from silica_engine.modalities.errors import InputTooLong, InvalidRequest, TooManyItems
from silica_engine.modalities.frames import Cancelled, ComputeTiming, PromptUsage, Rerank, Scores
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.lm_pool import (
    HALF_TWIN_MAX_BYTES,
    Bodies,
    PassBudget,
    live_batches,
    pooled_states,
    project_to_vocab,
)
from silica_engine.modalities.options import ModalityOptions

DEFAULT_INSTRUCTION: Final = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
PREFIX: Final = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX: Final = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PAIR_TEMPLATE: Final = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


@dataclass(frozen=True, slots=True)
class RerankJob:
    pairs: list[list[int]]


class RerankHandler:
    kind: ClassVar[Kind] = Kind.RERANK
    ops: ClassVar[tuple[type, ...]] = (Rerank,)

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        model_bytes: int,
        options: ModalityOptions,
        vocab_size: int = 0,
        spare_bytes: int = HALF_TWIN_MAX_BYTES,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._bodies = Bodies.of(model, spare_bytes)
        self._model_bytes = model_bytes + self._bodies.extra_bytes
        self._options = options
        self._vocab_size = vocab_size
        self._yes = int(tokenizer.convert_tokens_to_ids("yes"))
        self._no = int(tokenizer.convert_tokens_to_ids("no"))
        self._prefix = list(tokenizer.encode(PREFIX))
        self._suffix = list(tokenizer.encode(SUFFIX))
        self._pass = PassBudget(BATCH_TOKEN_BUDGET, options.max_batch, options.max_input_tokens)

    def describe(self) -> Description:
        return Description(
            model_bytes=self._model_bytes,
            max_model_len=self._options.max_input_tokens,
            vocab_size=self._vocab_size,
            capabilities=rerank_capabilities(self._options),
        )

    def warm_up(self) -> None:
        """Compile the kernels now, so the first request does not pay for it."""
        pair = [*self._prefix, self._yes, *self._suffix]
        hidden = pooled_states(self._model, [pair], self._bodies)
        mx.eval(project_to_vocab(self._model, hidden.astype(self._bodies.native_dtype)))

    def measure_pass(self, headroom_bytes: int = 0) -> int:
        """Bytes a pass of BATCH_TOKEN_BUDGET tokens raises memory by, measured on a smaller one."""
        self.warm_up()
        return self._pass.measure(self._score, self._yes, headroom_bytes)

    def bind_pass_memory(self, budget_bytes: int) -> None:
        self._pass.bind(budget_bytes)

    def _score(self, pairs: Sequence[Sequence[int]]) -> list[float]:
        """P(yes) of each pair, evaluated."""
        hidden = pooled_states(self._model, pairs, self._bodies)
        logits = project_to_vocab(self._model, hidden.astype(self._bodies.native_dtype))
        logits = logits.astype(mx.float32)
        two = mx.stack([logits[:, self._no], logits[:, self._yes]], axis=-1)
        probability = mx.softmax(two, axis=-1)[:, 1]
        mx.eval(probability)
        return [float(value) for value in cast(list[float], probability.tolist())]

    def prepare(self, op: Rerank) -> Prepared[RerankJob]:
        if not op.query.strip():
            raise InvalidRequest("query is empty")
        if not op.documents:
            raise InvalidRequest("documents must be a non-empty list")
        if len(op.documents) > self._options.max_batch:
            raise TooManyItems(
                f"{len(op.documents)} documents exceed the limit of {self._options.max_batch}"
            )
        for index, document in enumerate(op.documents):
            if not document.strip():
                raise InvalidRequest(f"documents[{index}] is empty")
        if op.instruction is not None and not op.instruction.strip():
            raise InvalidRequest("instruction must not be empty")
        return Prepared(id=op.id, data=RerankJob(self._encode(op)))

    def _encode(self, job: Rerank) -> list[list[int]]:
        room = self._options.max_input_tokens - len(self._prefix) - len(self._suffix)
        if room <= 0:
            raise InvalidRequest("max_input_tokens leaves no room for the reranking template")
        pairs: list[list[int]] = []
        for index, document in enumerate(job.documents):
            content = PAIR_TEMPLATE.format(
                instruction=job.instruction or DEFAULT_INSTRUCTION,
                query=job.query,
                document=document,
            )
            ids = list(self._tokenizer.encode(content))
            if len(ids) > room:
                if not job.truncate:
                    raise InputTooLong(
                        f"pair {index} is {len(ids) + len(self._prefix) + len(self._suffix)} "
                        f"tokens; the limit is {self._options.max_input_tokens} "
                        "(pass truncate to cut it)"
                    )
                ids = ids[:room]
            pairs.append([*self._prefix, *ids, *self._suffix])
        return pairs

    @property
    def merge_policy(self) -> MergePolicy:
        return MergePolicy(
            max_items=self._options.max_batch,
            max_tokens=MERGE_TOKEN_CAP,
            wait_s=self._options.merge_wait_ms / 1000.0,
        )

    def size(self, job: Prepared[RerankJob]) -> tuple[int, int]:
        pairs = job.data.pairs
        return len(pairs), sum(len(p) for p in pairs)

    def execute(self, job: Prepared[RerankJob], ctx: JobContext) -> None:
        failed = self.execute_many([(job, ctx)])
        if failed:
            raise failed[job.id]

    def execute_many(
        self, entries: Sequence[tuple[Prepared[RerankJob], JobContext]]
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

        flat = [pair for job, _ in entries for pair in job.data.pairs]
        owners = [k for k, (job, _) in enumerate(entries) for _ in job.data.pairs]
        scores = [0.0] * len(flat)
        for batch in live_batches(
            [len(p) for p in flat], owners, dead, self._options.max_batch, self._pass.tokens
        ):
            for slot, value in zip(batch, self._score([flat[i] for i in batch]), strict=True):
                scores[slot] = value
        start = 0
        for k, (job, ctx) in enumerate(entries):
            count = len(job.data.pairs)
            own = scores[start : start + count]
            start += count
            if not dead(k):
                tokens = sum(len(p) for p in job.data.pairs)
                ctx.counters.items += count
                ctx.counters.input_tokens += tokens
                ctx.emit(
                    Scores(
                        id=job.id,
                        scores=own,
                        usage=PromptUsage(prompt_tokens=tokens),
                        timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=ctx.elapsed_ms()),
                    )
                )
        return failed

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)

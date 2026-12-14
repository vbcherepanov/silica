"""`BatchGenerator` with decoding and prompt processing as two separate calls.

`BatchGenerator.next()` decodes the running sequences, then spends a whole prompt-processing
chunk on the waiting ones, and only then returns. Tokens produced by the decode half therefore
reach the caller after the chunk is done, and a sequence whose prompt has just been processed
only joins the decoding batch at the start of the next chunk: its first token waits for a chunk
of somebody else's prompt. Here the halves are separate, so the caller can write the tokens out
between them, and a finished prompt joins the decoding batch in the same call that finishes it.

The bookkeeping is the one of mlx-lm 0.32 (`BatchGenerator._next`); `tests/test_batching.py`
checks that both produce the same tokens.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Final

import mlx.core as mx
from mlx_lm.generate import BatchGenerator, PromptProcessingBatch

from silica_engine.guided.batch import GuidedGenerationBatch, GuidedPromptBatch
from silica_engine.lasthead import LastLogits, last_logits_of

CACHE_CLEAR_EVERY_STEPS: Final = 512


class PhasedBatchGenerator(BatchGenerator):  # type: ignore[misc]
    _currently_processing: list[list[Any]]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Asked, for every sequence that finishes in `decode`, whether its KV state is wanted
        # (see `GuidedGenerationBatch.state_gate`); None keeps all.
        self.state_gate: Callable[[int], bool] | None = None
        # Asked when `state_gate` said no: is the state worth waiting for room?
        self.state_wait: Callable[[int], bool] | None = None
        # Batches that apply the grammar masks of sequences carrying a `Guard`; for every other
        # sequence they decode exactly as mlx-lm's own.
        self._prompt_batch = GuidedPromptBatch.empty(
            self.model, self.sampler, prefill_step_size=self.prefill_step_size
        )
        self._generation_batch = GuidedGenerationBatch.empty(self.model, self.sampler)
        self._head: LastLogits | None = last_logits_of(self.model)
        # Receives the first token of rows a prompt pass has just started, ahead of the step
        # that follows it (see `GuidedGenerationBatch.next`); None delivers it with that step.
        self.early_sink: Callable[[list[Any]], None] | None = None
        self._cache_clear_due = False

    @property
    def lingering(self) -> int:
        """Finished rows still in the batch, waiting for room to be copied out."""
        return int(self._generation_batch.lingering)

    def lingering_uids(self) -> set[int]:
        """The ids of the finished rows that still wait for room to be copied out."""
        return set(self._generation_batch.lingering_uids())

    def release_lingering(self) -> int:
        """Drop the finished rows that still wait for room to be copied out."""
        return int(self._generation_batch.release_lingering())

    def decode(self) -> list[Any]:
        """One decode step for every running sequence."""
        if len(self._generation_batch) == 0:
            return []
        with mx.stream(self._stream):
            started = time.perf_counter()
            self._generation_batch.state_gate = self.state_gate
            self._generation_batch.state_wait = self.state_wait
            self._generation_batch.early = self.early_sink
            try:
                responses: list[Any] = self._generation_batch.next()
            finally:
                self._generation_batch.state_gate = None
                self._generation_batch.state_wait = None
                self._generation_batch.early = None
            self._counters.decode_time += time.perf_counter() - started
            self._counters.generation_tokens += len(responses)
            self._counters.generation_steps += 1
            if self._counters.generation_steps % CACHE_CLEAR_EVERY_STEPS == 0:
                mx.clear_cache()
        return responses

    def prefill(self) -> list[Any]:
        """Admit waiting prompts, process one chunk of them, and start generation for every
        sequence whose prompt is consumed. Returns the prompt-progress responses."""
        if len(self._generation_batch) >= self.completion_batch_size:
            if not (self.lingering and self._has_waiting_prompts()):
                return []
            # Finished rows that wait for room to be copied out hold slots the waiting
            # prompts need: the slot is worth more than their state.
            self.release_lingering()
            if len(self._generation_batch) >= self.completion_batch_size:
                return []
        with mx.stream(self._stream):
            room = min(
                self.prefill_batch_size - len(self._prompt_batch),
                self.completion_batch_size - len(self._generation_batch),
                len(self._unprocessed_sequences),
            )
            if room > 0:
                self._prompt_batch.extend(self._make_batch(room))
            responses = self._start_generation()
            head = self._head if self._finishes_in_one_pass() else None
            prompts = []
            for index, entry in enumerate(self._currently_processing):
                response = PromptProcessingBatch.Response(
                    self._prompt_batch.uids[index], 0, False, False
                )
                segments = entry[0]
                if head is not None:
                    # Everything that is left, last token included, goes in this pass.
                    prompts.append(segments[0] + segments[1])
                    segments.clear()
                    response.end_of_segment = True
                else:
                    size = min(len(segments[0]), self.prefill_step_size)
                    prompts.append(segments[0][:size])
                    segments[0] = segments[0][size:]
                    if len(segments[0]) == 0:
                        segments.pop(0)
                        response.end_of_segment = True
                entry[1] += len(prompts[-1])
                response.progress = (entry[1], entry[2])
                responses.append(response)
            self._counters.prompt_tokens += sum(len(chunk) for chunk in prompts)
            started = time.perf_counter()
            if head is None:
                self._prompt_batch.prompt(prompts)
            else:
                logits = self._prompt_batch.prompt_through_last(prompts, head)
            self._counters.prompt_time += time.perf_counter() - started
            if head is None:
                responses.extend(self._start_generation())
            else:
                responses.extend(self._start_generation_from(prompts, logits))
        return responses

    def _has_waiting_prompts(self) -> bool:
        return bool(self._unprocessed_sequences) or len(self._prompt_batch) > 0

    def clear_cache_if_due(self) -> None:
        """Free the buffers a finished prompt pass left behind. It is not done inside the pass:
        the first token of its sequences is worth more than the few milliseconds."""
        if self._cache_clear_due:
            self._cache_clear_due = False
            mx.clear_cache()

    def _finishes_in_one_pass(self) -> bool:
        """Whether every row in the prompt batch gets the rest of its prompt, last token
        included, in one pass: only the last token is left behind the chunk."""
        rows = self._currently_processing
        if self._head is None or not rows:
            return False
        return all(
            len(entry[0]) == 2
            and len(entry[0][1]) == 1
            and len(entry[0][0]) <= self.prefill_step_size
            for entry in rows
        )

    def _start_generation_from(self, prompts: list[list[int]], logits: mx.array) -> list[Any]:
        """Move every row of the prompt batch into the decoding batch; `logits` are the ones its
        last token produced."""
        progress = [(entry[2],) * 2 for entry in self._currently_processing]
        uids = list(self._prompt_batch.uids)
        self._currently_processing = []
        batch = self._prompt_batch.generate_from_logits([row[-1] for row in prompts], logits)
        was_empty = len(self._generation_batch) == 0
        self._generation_batch.extend(batch)
        self._generation_batch.first_pending = was_empty
        self._cache_clear_due = True
        return [
            PromptProcessingBatch.Response(uid, done, True, True)
            for uid, done in zip(uids, progress, strict=True)
        ]

    def next(self) -> tuple[list[Any], list[Any]]:
        generated = self.decode()
        return self.prefill(), generated

    def _start_generation(self) -> list[Any]:
        """Move every sequence that has only its last prompt token left into the decoding batch."""
        ready = [
            index
            for index, entry in enumerate(self._currently_processing)
            if len(entry[0]) == 1 and len(entry[0][0]) == 1
        ]
        if not ready:
            return []
        last_inputs = [self._currently_processing[index][0][0] for index in ready]
        progress = [(self._currently_processing[index][2],) * 2 for index in ready]
        kept = [i for i in range(len(self._currently_processing)) if i not in set(ready)]
        self._currently_processing = [self._currently_processing[i] for i in kept]
        if len(ready) == len(self._prompt_batch):
            # Every row is done: the batch itself becomes the decoding batch, no row is cut out.
            batch = self._prompt_batch.generate(last_inputs)
        else:
            batch = self._prompt_batch.split(ready).generate(last_inputs)
        self._generation_batch.extend(batch)
        return [
            PromptProcessingBatch.Response(batch.uids[index], done, True, True)
            for index, done in enumerate(progress)
        ]

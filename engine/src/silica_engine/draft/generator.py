"""A batch generator that decodes a lone sequence with draft-and-verify.

It wraps `mlx_lm`'s `BatchGenerator` and has the same surface the scheduler uses. While exactly
one sequence is running in the whole engine and that sequence may be drafted, the wrapper
decodes it itself (`Solo`). The moment anything else needs the GPU, the sequence is handed to
the batch generator, which carries on from the same cache; the batched path is unchanged.

Handing over costs nothing but one fed token: the pending token is emitted here and the batch
generator receives it as the last token of the prompt. A sequence is never taken back from the
batch generator, which keeps no earlier recurrent state to roll back to.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from silica_engine.batching import PhasedBatchGenerator
from silica_engine.draft import state
from silica_engine.draft.sampled import CandidateView
from silica_engine.draft.solo import LogitsProcessor, Sampler, Solo, TokenOut
from silica_engine.draft.source import DraftSourceFactory
from silica_engine.draft.stats import DraftStats

SOLO_UID_BASE: Final = 1 << 40


@dataclass(frozen=True, slots=True)
class DraftPlan:
    """What a request needs to be drafted: how its sampler filters the distribution."""

    view: CandidateView


class DraftingGenerator:
    def __init__(
        self,
        model: Any,
        *,
        stop_tokens: Sequence[Sequence[int]],
        completion_batch_size: int,
        prefill_batch_size: int,
        sources: DraftSourceFactory,
        busy_elsewhere: Callable[[], int],
        stats: DraftStats,
    ) -> None:
        self._model = model
        self._inner = PhasedBatchGenerator(
            model,
            stop_tokens=stop_tokens,
            completion_batch_size=completion_batch_size,
            prefill_batch_size=prefill_batch_size,
        )
        self._stop_ids = frozenset(token for group in stop_tokens for token in group)
        self._sources = sources
        self._busy_elsewhere = busy_elsewhere
        self._stats = stats
        self._uids = itertools.count(SOLO_UID_BASE)
        self._solo: Solo | None = None
        self._aliases: dict[int, int] = {}
        self._carry: list[TokenOut] = []
        self._batched = 0
        # Rows that finished, were counted out of `_batched` and still wait in the batch.
        self._counted_out: set[int] = set()
        self._step_size = int(self._inner.prefill_step_size)

    @property
    def prefill_step_size(self) -> int:
        return self._step_size

    @prefill_step_size.setter
    def prefill_step_size(self, value: int) -> None:
        self._step_size = value
        self._inner.prefill_step_size = value

    @property
    def prefill_batch_size(self) -> int:
        return int(self._inner.prefill_batch_size)

    @prefill_batch_size.setter
    def prefill_batch_size(self, value: int) -> None:
        self._inner.prefill_batch_size = value

    @property
    def state_gate(self) -> Callable[[int], bool] | None:
        return self._inner.state_gate

    @state_gate.setter
    def state_gate(self, value: Callable[[int], bool] | None) -> None:
        self._inner.state_gate = value

    @property
    def lingering(self) -> int:
        return int(self._inner.lingering)

    def release_lingering(self) -> int:
        return int(self._inner.release_lingering())

    def clear_cache_if_due(self) -> None:
        self._inner.clear_cache_if_due()

    @property
    def early_sink(self) -> Callable[[list[Any]], None] | None:
        return self._inner.early_sink

    @early_sink.setter
    def early_sink(self, value: Callable[[list[Any]], None] | None) -> None:
        self._inner.early_sink = value

    @property
    def state_wait(self) -> Callable[[int], bool] | None:
        return self._inner.state_wait

    @state_wait.setter
    def state_wait(self, value: Callable[[int], bool] | None) -> None:
        self._inner.state_wait = value

    @property
    def active(self) -> int:
        """Sequences this generator holds, in either mode."""
        return self._batched + (1 if self._solo is not None else 0)

    @property
    def prompt_cache_nbytes(self) -> int:
        solo = sum(int(entry.nbytes) for entry in self._solo.cache) if self._solo else 0
        return int(self._inner.prompt_cache_nbytes) + solo

    def close(self) -> None:
        self._inner.close()

    # --- insertion -----------------------------------------------------------------------------

    def insert(
        self,
        prompts: list[list[int]],
        *,
        max_tokens: list[int],
        caches: list[list[Any]] | None,
        all_tokens: list[list[int]],
        samplers: list[Sampler],
        logits_processors: list[list[LogitsProcessor]],
        plans: list[DraftPlan | None],
    ) -> list[int]:
        """One sequence at a time, like the scheduler calls it."""
        (plan,) = plans
        had_solo = self._solo is not None
        if had_solo:
            self._hand_back()
        cache = caches[0] if caches is not None else None
        if plan is not None and not had_solo and self._can_start_solo():
            cache = cache if cache is not None else make_prompt_cache(self._model)
            if state.supported(cache):
                return [
                    self._start_solo(
                        prompt=prompts[0],
                        max_tokens=max_tokens[0],
                        cache=cache,
                        fed=all_tokens[0],
                        sampler=samplers[0],
                        processors=logits_processors[0],
                        plan=plan,
                    )
                ]
        (inner_uid,) = self._inner.insert(
            prompts,
            max_tokens=max_tokens,
            caches=[cache] if cache is not None else None,
            all_tokens=all_tokens,
            samplers=samplers,
            logits_processors=logits_processors,
        )
        self._batched += 1
        return [inner_uid]

    def insert_segments(self, segments: list[list[list[int]]], **options: Any) -> list[int]:
        """A sequence whose prompt is processed in parts, so that the state after the first part
        can be kept (a checkpoint). It always goes to the batch generator, which does that."""
        options.pop("plans", None)
        if self._solo is not None:
            self._hand_back()
        (inner_uid,) = self._inner.insert_segments(segments, **options)
        self._batched += 1
        return [inner_uid]

    def extract_cache(self, uids: list[int]) -> dict[int, tuple[list[Any], list[int]]]:
        """The cache of batched sequences, copied out while they keep running."""
        inner = {next((k for k, v in self._aliases.items() if v == uid), uid): uid for uid in uids}
        found = self._inner.extract_cache(list(inner))
        return {inner[uid]: entry for uid, entry in found.items()}

    def _can_start_solo(self) -> bool:
        return self.active == 0 and self._busy_elsewhere() == 0

    def _start_solo(
        self,
        *,
        prompt: list[int],
        max_tokens: int,
        cache: list[Any],
        fed: list[int],
        sampler: Sampler,
        processors: list[LogitsProcessor],
        plan: DraftPlan,
    ) -> int:
        uid = next(self._uids)
        self._solo = Solo(
            model=self._model,
            uid=uid,
            cache=cache,
            fed=list(fed),
            todo=list(prompt),
            max_tokens=max_tokens,
            sampler=sampler,
            processors=processors,
            view=plan.view,
            source=self._sources(fed),
            stop_ids=self._stop_ids,
            stats=self._stats,
        )
        return uid

    # --- stepping ------------------------------------------------------------------------------

    def next(self) -> tuple[list[Any], list[Any]]:
        generated = self.decode()
        return self.prefill(), generated

    def decode(self) -> list[Any]:
        """One decode step for the running sequences; the tokens of a sequence handed to the
        batch generator on the way come with it."""
        carried, self._carry = self._carry, []
        solo = self._solo
        if solo is not None:
            if self._busy_elsewhere() > 0:
                self._hand_back()
                carried, self._carry = carried + self._carry, []
                return list(carried)
            if not solo.decoding:
                return list(carried)
            with mx.stream(self._inner.stream):
                produced = solo.step()
            if solo.finished:
                self._solo = None
            return [*carried, *produced]
        generated = self._inner.decode()
        lingering = self._inner.lingering_uids()
        # A finished row that waits for room to be copied out finishes again at every step.
        self._counted_out &= lingering
        for response in generated:
            inner_uid = response.uid
            response.uid = self._aliases.get(inner_uid, inner_uid)
            if response.finish_reason is None or inner_uid in self._counted_out:
                continue
            self._batched -= 1
            if inner_uid in lingering:
                self._counted_out.add(inner_uid)
        return [*carried, *generated]

    def prefill(self) -> list[Any]:
        """One chunk of prompt processing for the waiting sequences."""
        solo = self._solo
        if solo is not None:
            if solo.decoding:
                return []
            with mx.stream(self._inner.stream):
                return [solo.prefill(self._step_size)]
        prompts = self._inner.prefill()
        for response in prompts:
            response.uid = self._aliases.get(response.uid, response.uid)
        return prompts

    def _hand_back(self) -> None:
        """Move the solo sequence into the batch generator; tokens emitted on the way are kept
        for the next `next()` call."""
        solo = self._solo
        if solo is None:
            return
        self._solo = None
        if solo.decoding:
            flushed = solo.flush()
            if flushed is None:
                raise RuntimeError("a decoding sequence always has a pending token")
            self._carry.append(flushed)
            if solo.finished:
                return
            prompt = [flushed.token]
        else:
            prompt = solo.todo
        (inner_uid,) = self._inner.insert(
            [prompt],
            max_tokens=[solo.remaining],
            caches=[solo.cache],
            all_tokens=[solo.fed],
            samplers=[solo.sampler],
            logits_processors=[solo.processors],
        )
        self._aliases[inner_uid] = solo.uid
        self._batched += 1

    # --- removal -------------------------------------------------------------------------------

    def remove(
        self, uids: list[int], return_prompt_caches: bool = False
    ) -> dict[int, tuple[list[Any], list[int]]]:
        results: dict[int, tuple[list[Any], list[int]]] = {}
        for uid in uids:
            solo = self._solo
            if solo is not None and solo.uid == uid:
                if return_prompt_caches:
                    results[uid] = (solo.cache, list(solo.fed))
                self._solo = None
                continue
            inner_uid = next((k for k, v in self._aliases.items() if v == uid), uid)
            removed = self._inner.remove([inner_uid], return_prompt_caches=return_prompt_caches)
            if inner_uid in removed:
                results[uid] = removed[inner_uid]
            self._aliases.pop(inner_uid, None)
            self._batched -= 1
        return results

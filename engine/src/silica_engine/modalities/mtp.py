"""Decoding with a model's own next-token head (MTP): guess a few tokens, check them in one pass.

The head proposes tokens from the model's last hidden state, the model reads them all in one
forward pass, and the ones it would have produced itself are kept. Every kept token is the
model's own choice at that position, so the head changes the speed and never the distribution.

It works on mlx-vlm's plain decode batch while that batch has a single row. A pass leaves the
batch as a plain step does (the cache holds what was sent, one sampled token waits), so the two
can alternate at any token, and a second request can join at any time.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import mlx.core as mx

from silica_engine import log
from silica_engine.draft.stats import DraftStats
from silica_engine.modalities import head_prefill, mtp_warmup, step_timing
from silica_engine.modalities.draft_vocab import RECENT_CONTEXT_TOKENS, SHORT_VOCAB_ROWS, ShortVocab
from silica_engine.modalities.mtp_head import CONFIG_FILE, HeadSource
from silica_engine.modalities.mtp_options import (
    DEFAULT_COST_RECOVERY,
    DEFAULT_DEPTH_COST,
    DEFAULT_DRAFT_VOCAB,
    DEFAULT_HEAD_PREFILL,
    DEFAULT_SAMPLING,
    DEPTH_COST_PER_WIDTH,
    DRAFT_VOCAB_SHORT,
    SAMPLING_SPECULATIVE,
)
from silica_engine.modalities.mtp_sampling import DraftRecorder, KeySource, verify_guesses
from silica_engine.modalities.ngram_host import HostIds
from silica_engine.offload import blocks as offload_blocks
from silica_engine.sampling import SeededSampler, Transform
from silica_engine.thinking import Budget, FirstToken

MAX_GUESSES: Final = 4
# How often the guess at each depth is right, before this answer has shown its own numbers.
PRIOR_ACCEPTANCE: Final = (0.8, 0.7, 0.65, 0.6)
# The same for sampled answers: a guess then has to match a draw, not the best token.
SAMPLED_PRIOR_ACCEPTANCE: Final = (0.65, 0.55, 0.5, 0.45)
ACCEPTANCE_ALPHA: Final = 0.1
# The price of a pass with one guess and of each further guess, in plain steps, until measured
# (Qwen4-35B-A3B on an M2 Max).
PRIOR_FIRST_COST: Final = 1.35
PRIOR_EXTRA_COST: Final = 0.28
COST_ALPHA: Final = 0.2
# A pass with one guess says nothing about deeper ones, so their price drifts back to the prior at
# this rate: otherwise one slow pass could keep the depth at 1 until the engine restarts.
COST_RECOVERY_ALPHA: Final = 0.02
PLAIN_ALPHA: Final = 0.1
PLAIN_WARMUP_STEPS: Final = 4
# A sample this many times the estimate had other work in between (a prefill, another batch).
OUTLIER: Final = 3.0
# Per-width cost model (`--mtp-depth-cost per_width`).
# A sample above this multiple of the estimate had other work in between. Honest passes of one
# width vary by about 3% (26.7-28.4 ms), so 1.5 keeps all of them and drops a load burst, which
# slows a pass by 2x and more.
WIDTH_OUTLIER: Final = 1.5
# The first sample of a width has no estimate yet; it is judged against the neighbours' guess,
# which can be off by the whole extra cost of a guess, so the limit is looser (as in `OUTLIER`).
FIRST_SAMPLE_OUTLIER: Final = 3.0
# The floor follows the fastest recent samples: it falls to a faster sample at once and rises
# by this fraction per rejected sample, so a lasting slowdown (a hot machine) is let through
# after about 150 passes while a burst of a few seconds is not.
FLOOR_DOWN_ALPHA: Final = 0.5
FLOOR_DRIFT: Final = 0.003
# A sample this close to the floor is the new normal, whatever the estimate says.
FLOOR_SLACK: Final = 1.15
# Each extra guess costs about the prior's share of a plain step; a slope measured from two
# widths is kept within these multiples of it, so one noisy pair cannot make depth free or dear.
SLOPE_MIN_RATIO: Final = 0.25
SLOPE_MAX_RATIO: Final = 4.0
# A plain step costs this share of a pass with one guess: learned when both are measured, kept
# within these bounds. It prices plain steps while none run (a policy that guesses all the time).
PLAIN_RATIO_ALPHA: Final = 0.2
MIN_PLAIN_RATIO: Final = 0.4
MAX_PLAIN_RATIO: Final = 0.95
# A width is first priced from several samples that agree, never from one: a slow pass seeds
# nothing. The lowest SEED_SAMPLES of the last SEED_WINDOW samples must lie within
# SEED_AGREEMENT of each other (honest passes differ by about 3%); their median is the estimate.
SEED_SAMPLES: Final = 3
SEED_WINDOW: Final = 6
SEED_AGREEMENT: Final = 1.25
# An estimate falls toward a faster sample quicker than it rises: rising is guarded by the
# outlier rule, falling needs no guard.
FALL_ALPHA: Final = 0.5
# A width narrower than the chosen one that has not been sampled for this many passes is tried
# once: its price may be an old one that a wider width's measurement has since put in doubt.
EXPLORE_PASSES: Final = 48
# A pause may be extended only once this many cost samples of the new probe were taken.
MIN_FRESH_SAMPLES: Final = 5
# Widths are measured one by one and rejected samples never reach them, so a width that is not
# in use needs a much slower drift back than the single extra-cost average does.
WIDTH_RECOVERY_ALPHA: Final = 0.005
# Guessing has to beat plain steps by this factor, or measurement noise would decide.
MIN_SPEEDUP: Final = 1.03
MIN_PASSES: Final = 8
PAYING_PASSES: Final = 32
# The first pause is short: the acceptance it is decided on is an average over about ten
# passes, and stopping by mistake costs more per token than guessing on does when it is right
# to stop. A text that keeps failing doubles the pause every time.
MIN_PAUSE_TOKENS: Final = 16
MAX_PAUSE_TOKENS: Final = 512
CLEAR_CACHE_PASSES: Final = 256
# Answers whose recent tokens are kept for the short vocabulary at once.
MAX_TRACKED_ANSWERS: Final = 16
_log = log.get("vision")


def load_head(source: HeadSource, model: Any) -> Any:
    """The head, ready to propose tokens for `model`.

    A split head is loaded from its folder. A checkpoint that carries the head is read the way
    mlx-vlm's splitter reads it, but the result stays in memory: nothing is written to the
    model folder."""
    if source.embedded:
        head = _embedded_head(source.path)
    else:
        from mlx_vlm.speculative.drafters import load_drafter  # noqa: PLC0415

        head, _ = load_drafter(str(source.path))
    wanted = model.language_model.args
    if (head.args.hc_count, head.args.hidden_size) != (wanted.hc_count, wanted.hidden_size):
        raise ValueError(f"the MTP head in {source.path} was made for another model")
    return head


def _embedded_head(model_dir: Path) -> Any:
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import (  # noqa: PLC0415
        Qwen4ExpMTPSplitter,
    )

    config = json.loads((model_dir / CONFIG_FILE).read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{model_dir / CONFIG_FILE} is not a JSON object")
    return Qwen4ExpMTPSplitter().load(model_dir, source_config=config)


_WIDTHS: Final = tuple(range(1, MAX_GUESSES + 1))


@dataclass(slots=True)
class _Track:
    """The running price of one kind of step: an average that ignores samples taken while the
    machine did other work, and a floor that lets a lasting slowdown through."""

    value: float = 0.0
    floor: float = 0.0
    pending: list[float] = field(default_factory=list)

    def reset(self, sample: float) -> None:
        self.value = self.floor = sample
        self.pending.clear()

    def seed(self, sample: float) -> bool:
        """Collect a first sample; the track gets a value once several of them agree."""
        self.pending.append(sample)
        del self.pending[:-SEED_WINDOW]
        ordered = sorted(self.pending)
        for at in range(len(ordered) - SEED_SAMPLES + 1):
            group = ordered[at : at + SEED_SAMPLES]
            if group[-1] <= SEED_AGREEMENT * group[0]:
                self.reset(group[SEED_SAMPLES // 2])
                return True
        return False

    def offer(self, sample: float, outlier: float) -> bool:
        """Take `sample` into the average unless it is an outlier; whether it was taken."""
        if sample < self.floor:
            self.floor += FLOOR_DOWN_ALPHA * (sample - self.floor)
        else:
            self.floor = min(self.floor * (1.0 + FLOOR_DRIFT), sample)
        if sample > outlier * self.value and sample > FLOOR_SLACK * self.floor:
            return False
        self.value += (FALL_ALPHA if sample < self.value else COST_ALPHA) * (sample - self.value)
        return True


class MtpPolicy:
    """Whether to guess, and how many tokens, from what both ways cost and yield right now.

    The cost estimates outlive a request: they belong to the machine, and it slows down as it
    heats up. The acceptance belongs to the text being written and starts over with each answer.

    An untimed policy never reads a clock: it weighs the two ways by their prior costs and learns
    only the acceptance, so its choices follow the tokens alone. A seeded request needs that to
    get the same answer in every run.
    """

    def __init__(
        self,
        *,
        timed: bool = True,
        cost_recovery: bool = DEFAULT_COST_RECOVERY,
        depth_cost: str = DEFAULT_DEPTH_COST,
    ) -> None:
        self._timed = timed
        self._cost_recovery = cost_recovery
        # An untimed policy has no measurements to model: it prices by the priors, as before.
        self._per_width = timed and depth_cost == DEPTH_COST_PER_WIDTH
        self._widths = [_Track() for _ in range(MAX_GUESSES)]
        self._plain_track = _Track()
        self._plain_ratio: float | None = None
        self._cold: set[int] = set()
        # Cost samples taken since the last pause.
        self._fresh = 0
        # Passes since each width was last sampled.
        self._idle = [0] * MAX_GUESSES
        # Unit of the prior costs: an untimed policy counts a plain step as 1.
        self._plain_s = 0.0 if timed else 1.0
        self._plain_samples = 0 if timed else PLAIN_WARMUP_STEPS
        self._first_s = 0.0 if timed else PRIOR_FIRST_COST
        self._extra_s = 0.0 if timed else PRIOR_EXTRA_COST
        self._sampled = False
        self.begin()

    def begin(self) -> None:
        """A new answer starts."""
        self._acceptance = {False: list(PRIOR_ACCEPTANCE), True: list(SAMPLED_PRIOR_ACCEPTANCE)}
        self._passes = 0
        self._pause = 0
        self._next_pause = MIN_PAUSE_TOKENS

    def use(self, sampled: bool) -> None:
        """Whether the next passes guess for a sampled answer; each kind learns its own rates."""
        self._sampled = sampled

    @property
    def _rates(self) -> list[float]:
        return self._acceptance[self._sampled]

    @property
    def acceptance(self) -> tuple[float, ...]:
        return tuple(self._rates)

    def record_plain(self, elapsed_s: float) -> None:
        self._pause = max(self._pause - 1, 0)
        if not self._timed:
            return
        if self._per_width:
            self._record_plain_per_width(elapsed_s)
            return
        if self._plain_samples < PLAIN_WARMUP_STEPS:
            self._plain_samples += 1
            self._plain_s = elapsed_s
            return
        if elapsed_s < OUTLIER * self._plain_s:
            self._plain_s += PLAIN_ALPHA * (elapsed_s - self._plain_s)

    def record_pass(self, *, guesses: int, accepted: int, elapsed_s: float | None) -> None:
        self._passes += 1
        rates = self._rates
        for depth in range(min(accepted + 1, guesses)):
            hit = 1.0 if depth < accepted else 0.0
            rates[depth] += ACCEPTANCE_ALPHA * (hit - rates[depth])
        if accepted == guesses < MAX_GUESSES:
            # The next depth is not tried yet; text this predictable is worth a longer guess.
            reached = rates[guesses - 1]
            untried = max(reached - rates[guesses], 0.0)
            rates[guesses] += ACCEPTANCE_ALPHA * untried
        if self._per_width:
            self._idle = [count + 1 for count in self._idle]
            if elapsed_s is not None:
                self._idle[guesses - 1] = 0
                self._record_width(guesses, elapsed_s)
            return
        if self._timed and elapsed_s is not None and elapsed_s < OUTLIER * self._cost(guesses):
            extra = guesses - 1
            error = COST_ALPHA * (elapsed_s - self._cost(guesses)) / (1 + extra * extra)
            self._first_s += error
            self._extra_s = max(self._extra_s + error * extra, 0.0)
            if self._cost_recovery and guesses == 1:
                prior = PRIOR_EXTRA_COST * self._plain_s
                self._extra_s += COST_RECOVERY_ALPHA * (prior - self._extra_s)

    @property
    def plain_cost(self) -> float:
        """What the policy now takes a plain step to cost, in seconds."""
        return self._plain_s

    def _cost(self, guesses: int) -> float:
        if self._per_width:
            return self.width_costs()[guesses - 1]
        return self._first_s + (guesses - 1) * self._extra_s

    def _record_plain_per_width(self, elapsed_s: float) -> None:
        track = self._plain_track
        if self._plain_samples < PLAIN_WARMUP_STEPS:
            self._plain_samples += 1
            track.reset(elapsed_s)
        elif not track.offer(elapsed_s, WIDTH_OUTLIER):
            return
        self._plain_s = track.value
        one = self._widths[0]
        if one.value > 0.0 and self._plain_samples >= PLAIN_WARMUP_STEPS:
            seen = track.value / one.value
            ratio = self._plain_ratio
            ratio = seen if ratio is None else ratio + PLAIN_RATIO_ALPHA * (seen - ratio)
            self._plain_ratio = min(max(ratio, MIN_PLAIN_RATIO), MAX_PLAIN_RATIO)

    def _record_width(self, guesses: int, elapsed_s: float) -> None:
        if guesses not in self._cold:
            # Kernels are specialised per width: the first pass of one is a compile, not a cost.
            self._cold.add(guesses)
            return
        track = self._widths[guesses - 1]
        if track.value > 0.0:
            if not track.offer(elapsed_s, WIDTH_OUTLIER):
                return
            self._fresh += 1
        else:
            if elapsed_s >= FIRST_SAMPLE_OUTLIER * self.width_costs()[guesses - 1]:
                return
            self._fresh += 1
            if not track.seed(elapsed_s):
                return
        if guesses == 1 and self._plain_ratio is not None:
            # No plain step may run for a long while; the pass of one guess keeps its price fresh.
            self._plain_s = track.value * self._plain_ratio
        if self._cost_recovery:
            self._recover_wider(guesses)

    def _recover_wider(self, guesses: int) -> None:
        """Let a width that is not measured now drift to what its narrower neighbour implies, so
        one slow spell cannot keep the depth below it for good."""
        base = self._widths[guesses - 1].value
        slope = PRIOR_EXTRA_COST * self._plain_s
        for width in range(guesses + 1, MAX_GUESSES + 1):
            track = self._widths[width - 1]
            if track.value > 0.0:
                implied = base + slope * (width - guesses)
                track.value += WIDTH_RECOVERY_ALPHA * (implied - track.value)

    def width_costs(self) -> list[float]:
        """The price of a pass of 1..MAX_GUESSES guesses: measured, or worked out from the widths
        that are; never falling as the width grows."""
        plain = self._plain_s
        prior_slope = PRIOR_EXTRA_COST * plain
        measured = {w: self._widths[w - 1].value for w in range(1, MAX_GUESSES + 1)}
        measured = {w: c for w, c in measured.items() if c > 0.0}
        if not measured:
            return [(PRIOR_FIRST_COST + (w - 1) * PRIOR_EXTRA_COST) * plain for w in _WIDTHS]
        known = sorted(measured)

        def slope(low: int, high: int) -> float:
            found = (measured[high] - measured[low]) / (high - low)
            return min(max(found, SLOPE_MIN_RATIO * prior_slope), SLOPE_MAX_RATIO * prior_slope)

        costs: list[float] = []
        for width in _WIDTHS:
            if width in measured:
                cost = measured[width]
            else:
                below = [w for w in known if w < width]
                above = [w for w in known if w > width]
                if below and above:
                    cost = measured[below[-1]] + slope(below[-1], above[0]) * (width - below[-1])
                elif below:
                    step = slope(below[-2], below[-1]) if len(below) > 1 else prior_slope
                    cost = measured[below[-1]] + step * (width - below[-1])
                else:
                    step = slope(above[0], above[1]) if len(above) > 1 else prior_slope
                    cost = max(measured[above[0]] - step * (above[0] - width), plain)
            costs.append(cost)
        # A narrower pass never costs more than a wider one: where a measurement says otherwise
        # the narrower price is the stale or inflated one, so it is the one that gives way.
        for at in range(len(costs) - 2, -1, -1):
            costs[at] = min(costs[at], costs[at + 1])
        return costs

    def _speed(self, guesses: int) -> float:
        tokens = kept = 1.0
        for rate in self._rates[:guesses]:
            kept *= rate
            tokens += kept
        return tokens / self._cost(guesses)

    def guesses(self) -> int:
        """How many tokens to guess for the next pass; 0 asks for a plain step."""
        if self._plain_samples < PLAIN_WARMUP_STEPS or self._pause > 0:
            return 0
        if self._first_s == 0.0 and not self._per_width:
            self._first_s = PRIOR_FIRST_COST * self._plain_s
            self._extra_s = PRIOR_EXTRA_COST * self._plain_s
        best = max(range(1, MAX_GUESSES + 1), key=self._speed)
        if self._per_width:
            best = self._explore(best)
        if self._passes < MIN_PASSES or self._speed(best) * self._plain_s >= MIN_SPEEDUP:
            return best
        if self._per_width and self._fresh < MIN_FRESH_SAMPLES and self._passes < PAYING_PASSES:
            # The prices are from before the pause: drafting goes on until fresh ones say it loses.
            return best
        self._stop()
        return 0

    def _heal(self) -> None:
        """Bring a measured price down to the cheapest wider one: a narrower pass cannot cost
        more, so a higher figure was a slow sample's, and nothing else would correct it."""
        costs = self.width_costs()
        for track, cost in zip(self._widths, costs, strict=True):
            if track.value > cost > 0.0:
                track.value = track.floor = min(track.floor, cost) if track.floor else cost

    def _explore(self, best: int) -> int:
        """`best`, or a narrower width that has not been sampled for a long time."""
        self._heal()
        for width in range(1, best):
            if self._idle[width - 1] >= EXPLORE_PASSES:
                return width
        return best

    def _stop(self) -> None:
        if self._passes >= PAYING_PASSES:
            self._next_pause = MIN_PAUSE_TOKENS
        self._pause = self._next_pause
        _log.info(
            "mtp_paused",
            passes=self._passes,
            sampled=self._sampled,
            timed=self._timed,
            acceptance=[round(rate, 3) for rate in self._rates],
            plain_ms=round(self._plain_s * step_timing.MS, 3),
            first_ms=round(self._first_s * step_timing.MS, 3),
            extra_ms=round(self._extra_s * step_timing.MS, 3),
            width_ms=[round(cost * step_timing.MS, 3) for cost in self.width_costs()]
            if self._per_width
            else None,
            pause_tokens=self._pause,
        )
        self._next_pause = min(self._next_pause * 2, MAX_PAUSE_TOKENS)
        self._passes = 0
        self._fresh = 0
        # The text may have changed by then: the next try starts half way back to the prior.
        prior = SAMPLED_PRIOR_ACCEPTANCE if self._sampled else PRIOR_ACCEPTANCE
        self._acceptance[self._sampled] = [
            (seen + start) / 2 for seen, start in zip(self._rates, prior, strict=True)
        ]


@dataclass(slots=True)
class _Session:
    """The answer being guessed at: whose it is, how long it was, and the guesses that wait."""

    uid: int
    sent: int
    # Tokens of the answer sent before this session started.
    start: int = 0
    proposals: mx.array | None = None
    # How each proposal was drawn, when the answer is sampled: (guesses, vocab).
    distributions: mx.array | None = None


@dataclass(slots=True)
class PassResult:
    tokens: list[int]
    reason: str | None


@dataclass(frozen=True, slots=True)
class PassInfo:
    """What the last pass did, for the counters of the request it served."""

    guesses: int
    accepted: int
    sent: int
    long_context: bool


@dataclass(slots=True)
class _Clock:
    """Time between the ends of consecutive steps of one kind."""

    kind: str = ""
    at: float = field(default=0.0)

    def lap(self, kind: str) -> float | None:
        now = time.perf_counter()
        elapsed = now - self.at if self.kind == kind else None
        self.kind, self.at = kind, now
        return elapsed

    def reset(self) -> None:
        self.kind = ""


class MtpDecoder:
    def __init__(
        self,
        model: Any,
        head: Any,
        policy: MtpPolicy | None = None,
        *,
        long_context_tokens: int | None = None,
        sampling: str = DEFAULT_SAMPLING,
        prefill_head: bool = DEFAULT_HEAD_PREFILL,
        cost_recovery: bool = DEFAULT_COST_RECOVERY,
        depth_cost: str = DEFAULT_DEPTH_COST,
        draft_vocab: str = DEFAULT_DRAFT_VOCAB,
        stop_tokens: Iterable[int] = (),
        short_rows: int = SHORT_VOCAB_ROWS,
        seeded_policy: MtpPolicy | None = None,
        host_ids: HostIds | None = None,
    ) -> None:
        self.prefill_head = prefill_head
        self._host = host_ids
        self._stops = tuple(stop_tokens)
        self._recent: OrderedDict[int, deque[int]] = OrderedDict()
        self._short = (
            ShortVocab.build(model.language_model, short_rows)
            if draft_vocab == DRAFT_VOCAB_SHORT
            else None
        )
        self._speculative_sampling = sampling == SAMPLING_SPECULATIVE
        self._long_context = long_context_tokens
        self.last: PassInfo | None = None
        self._lm = model.language_model
        # Experts kept on disk: a pass may not route more positions than a layer's table holds,
        # one of them the waiting token.
        self._offload = offload_blocks.store_of(model)
        self._head = head
        self._policy = policy or MtpPolicy(cost_recovery=cost_recovery, depth_cost=depth_cost)
        self._seeded_policy = seeded_policy or MtpPolicy(timed=False)
        self._session: _Session | None = None
        self._answer: int | None = None
        self._clock = _Clock()
        self._timer = step_timing.timer()
        self.stats = DraftStats()

    def warm_up(self) -> None:
        """Compile the kernels of every verify width and of the head on a dummy prompt; the
        decoder, its policies and its counters are as they were."""
        mtp_warmup.warm_up(self._lm, self._head, self._widest())

    def prompt_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The arguments of a prompt's forward pass with what the head needs of it."""
        if self.prefill_head and head_prefill.tail_capture_enabled():
            return {**kwargs, **head_prefill.CAPTURE_KWARGS}
        return kwargs

    def prompt_started(self, uid: int, ids: list[int]) -> None:
        """A request was admitted: its last tokens are the context the short vocabulary covers."""
        if self._host is not None:
            self._host.begin(uid, ids)
        if self._short is None:
            return
        self._recent[uid] = deque(ids[-RECENT_CONTEXT_TOKENS:], maxlen=RECENT_CONTEXT_TOKENS)
        while len(self._recent) > MAX_TRACKED_ANSWERS:
            self._recent.popitem(last=False)

    def token_sent(self, uid: int, token: int) -> None:
        """A plain step sent `token` of the answer to `uid`."""
        if self._host is not None:
            self._host.commit(uid, (token,))
        recent = self._recent.get(uid)
        if recent is not None:
            recent.append(token)
        head_prefill.TAILS.note_first(uid, token)

    def forget(self, uid: int) -> None:
        """The request is over."""
        if self._host is not None:
            self._host.forget(uid)
        self._recent.pop(uid, None)
        head_prefill.TAILS.discard(uid)
        if not self._timer.empty:
            _log.info("mtp_step_timing", uid=uid, **self._timer.report())
            self._timer = step_timing.timer()

    @staticmethod
    def applies(batch: Any) -> bool:
        """One row, past its first token, whose tokens nothing but the sampler and the thinking
        budget decide. The budget is part of the pass (see `_within_budget`); the processor that
        forces the first token of a zero budget has done its work by then."""
        return (
            len(batch.uids) == 1
            and batch._num_tokens[0] > 0
            and batch._next_tokens is not None
            and not any(
                not isinstance(processor, FirstToken)
                for processors in batch.logits_processors
                for processor in processors or ()
            )
        )

    def interrupted(self) -> None:
        """Other work ran since the last step: its time is not the step's."""
        self._clock.reset()
        self._timer.interrupted()
        if self._host is not None:
            self._host.disarm()

    def _policy_of(self, batch: Any) -> MtpPolicy:
        """The policy that serves the row: a seeded row's choices must not depend on timing."""
        return self._seeded_policy if isinstance(batch.sampler, SeededSampler) else self._policy

    @staticmethod
    def _keys(batch: Any) -> KeySource | None:
        """The key source of a seeded row; None draws from MLX's global stream."""
        sampler = batch.sampler
        return sampler.next_key if isinstance(sampler, SeededSampler) else None

    def plain_step(self, batch: Any) -> None:
        """A plain step of a lone row ended."""
        if self._host is not None:
            self._host.disarm()
        elapsed = self._clock.lap("plain")
        if elapsed is not None:
            self._policy_of(batch).record_plain(elapsed)
            self._timer.plain(elapsed)

    def _widest(self) -> int:
        store = self._offload
        return MAX_GUESSES if store is None else max(store.row_capacity() - 1, 0)

    def wants(self, batch: Any) -> bool:
        uid = int(batch.uids[0])
        if self._host is not None:
            self._host.arm(uid, int(batch._num_tokens[0]))
        if uid != self._answer:
            self._answer = uid
            self._session = None
            self._policy_of(batch).begin()
        policy = self._policy_of(batch)
        policy.use(self._transform(batch) is not None)
        budget = self._budget(batch)
        if budget is not None and budget.forcing:
            # The tokens that close the reasoning are given, not guessed: a plain step sends them.
            self._session = None
            return False
        session = self._session
        if session is not None and session.sent == batch._num_tokens[0]:
            return True
        self._session = None
        return min(policy.guesses(), self._widest()) > 0

    def run(self, batch: Any) -> PassResult:
        """One pass: the waiting token and the guesses after it go through the model together.

        Returns the tokens to send. The cache then holds exactly those, and the token the model
        chose after them waits in the batch, as after a plain step.
        """
        session = self._session or _Session(
            int(batch.uids[0]), batch._num_tokens[0], batch._num_tokens[0]
        )
        fresh = self._session is None
        # A pass that fails half way leaves nothing to continue from.
        self._session = None
        proposals = session.proposals
        waiting = batch._next_tokens
        inputs = waiting[:, None]
        if proposals is not None:
            inputs = mx.concatenate([inputs, proposals.astype(waiting.dtype)], axis=1)
        timer = self._timer
        width = int(inputs.shape[1]) - 1
        timer.start(width)
        hidden, transaction = self._forward(batch, inputs)
        try:
            targets, stays = self._targets(batch, hidden, inputs, session)
            mx.eval(targets, inputs, *(() if stays is None else (stays,)))
            timer.lap(width, step_timing.VERIFY)
            read = cast(list[int], inputs[0].tolist())
            chosen = cast(list[int], targets.tolist())
            stayed = None if stays is None else cast(list[bool], stays.tolist())
            guesses = len(read) - 1
            accepted = 0
            while accepted < guesses and (
                stayed[accepted] if stayed is not None else read[accepted + 1] == chosen[accepted]
            ):
                accepted += 1
            kept, following = self._within_budget(batch, read[: accepted + 1], None)
            sent, reason = self._until_end(batch, kept)
        except BaseException:
            transaction.abort()
            raise
        accepted = min(accepted, len(sent) - 1)
        transaction.commit([len(sent)])
        if following is None:
            following = chosen[len(sent) - 1]
        self._advance(batch, session, sent, following)
        self._count(batch, guesses, accepted, len(sent))
        timer.lap(width, step_timing.ACCEPT)
        budget = self._budget(batch)
        if reason is None and not (budget is not None and budget.forcing):
            session.sent = batch._num_tokens[0]
            self._guess(batch, session, hidden, len(sent) - 1, following, fresh=fresh)
            if timer.measures and session.proposals is not None:
                # The head's work is waited for here only to be measured apart.
                mx.eval(session.proposals)
        timer.lap(width, step_timing.HEAD)
        timer.end(width, len(sent))
        return PassResult(sent, reason)

    def _forward(self, batch: Any, inputs: mx.array) -> tuple[mx.array, Any]:
        """Build the verify pass; returns the hidden states and the cache transaction."""
        self._lm._rope_deltas = batch._rope_deltas
        self._lm._position_ids = None
        try:
            hidden, _, transaction = self._lm.speculative_verify_hidden(inputs, batch.prompt_cache)
        finally:
            # The PLE layers are done with the history once the pass is built; the head's own
            # layers must not be served from it.
            if self._host is not None:
                self._host.disarm()
        return hidden, transaction

    def _advance(self, batch: Any, session: _Session, sent: list[int], following: int) -> None:
        """Leave the batch as a plain step would: `sent` is out, `following` waits."""
        batch._current_tokens = None
        batch._next_tokens = mx.array([following], dtype=batch._next_tokens.dtype)
        batch._num_tokens[0] += len(sent)
        if self._host is not None:
            self._host.commit(session.uid, sent)
            self._host.expect(session.uid, following)
        recent = self._recent.get(session.uid)
        if recent is not None:
            recent.extend(sent)

    def _count(self, batch: Any, guesses: int, accepted: int, sent: int) -> None:
        elapsed = self._clock.lap("pass")
        self.last = PassInfo(guesses, accepted, sent, self._is_long(batch))
        if not guesses:
            return
        self.stats.passes += 1
        self.stats.drafted += guesses
        self.stats.accepted += accepted
        self._policy_of(batch).record_pass(guesses=guesses, accepted=accepted, elapsed_s=elapsed)
        if self.stats.passes % CLEAR_CACHE_PASSES == 0:
            mx.clear_cache()

    def _transform(self, batch: Any) -> Transform | None:
        """How the request shapes its distribution, when its answer is sampled and the guesses
        are checked against that distribution (None: they have to equal the drawn token)."""
        if not self._speculative_sampling or batch.greedy_sampling:
            return None
        found = getattr(batch.sampler, "transform", None)
        return found if isinstance(found, Transform) else None

    def _targets(
        self, batch: Any, hidden: mx.array, inputs: mx.array, session: _Session
    ) -> tuple[mx.array, mx.array | None]:
        """The model's own token after every position of the pass, and, for a sampled answer
        whose guesses were drawn from the head's distribution, whether each guess stays."""
        if batch.greedy_sampling:
            best = self._lm.speculative_argmax_from_hidden(hidden)
            if best is None:
                best = mx.argmax(self._lm.speculative_logits_from_hidden(hidden), axis=-1)
            return cast(mx.array, best.reshape(-1)), None
        logits = self._lm.speculative_logits_from_hidden(hidden)[0]
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        transform = self._transform(batch)
        if transform is None or session.distributions is None:
            sampled: mx.array = batch.sampler(logprobs)
            return sampled.reshape(-1), None
        tokens, stays = verify_guesses(
            transform.distribution(logprobs),
            session.distributions,
            inputs[0, 1:],
            self._keys(batch),
        )
        return tokens, stays

    def _is_long(self, batch: Any) -> bool:
        """Whether the context has reached the long-context threshold (never when none is set)."""
        if self._long_context is None:
            return False
        offset = batch.prompt_cache[self._lm.model.fa_idx].offset
        filled = int(mx.max(offset)) if isinstance(offset, mx.array) else int(offset)
        return filled >= self._long_context

    def _read_prompt(self, session: _Session) -> bool:
        """Let the head read the end of the prompt; False when it starts empty, as it would
        without this (no tail was kept, or the answer is too far along for it to join up)."""
        if not self.prefill_head:
            return False
        tail = head_prefill.TAILS.take(session.uid)
        if tail is None or tail.first is None or session.start > head_prefill.HEAD_PREFILL_MAX_GAP:
            return False
        self._head.prefill_from_target_hidden(tail.ids, tail.hidden, tail.first, None, greedy=True)
        return True

    @staticmethod
    def _budget(batch: Any) -> Budget | None:
        criteria = batch.thinking_budget_criteria
        found = criteria[0] if criteria else None
        return found if isinstance(found, Budget) else None

    def _within_budget(
        self, batch: Any, tokens: list[int], following: int | None
    ) -> tuple[list[int], int | None]:
        """The part of an accepted run that stays within the thinking budget, and the token the
        budget puts after it (None: the model's own choice stands).

        A run that crosses the limit is cut where the budget closes the block: the tokens the
        model guessed past that point were guesses about a reasoning that does not continue."""
        budget = self._budget(batch)
        if budget is None:
            return tokens, following
        for index, token in enumerate(tokens):
            forced = budget.observe(token)
            if forced is not None:
                return tokens[: index + 1], forced
        return tokens, following

    @staticmethod
    def _until_end(batch: Any, tokens: list[int]) -> tuple[list[int], str | None]:
        room = batch.max_tokens[0] - batch._num_tokens[0]
        for index, token in enumerate(tokens):
            if batch.stop_criteria(token):
                return tokens[: index + 1], "stop"
            if index + 1 >= room:
                return tokens[: index + 1], "length"
        return tokens, None

    def _guess(
        self,
        batch: Any,
        session: _Session,
        hidden: mx.array,
        accepted: int,
        following: int,
        *,
        fresh: bool,
    ) -> None:
        """Start the next guesses, so the GPU works on them while the tokens are sent."""
        wanted = min(
            self._policy_of(batch).guesses(),
            self._widest(),
            batch.max_tokens[0] - session.sent - 1,
        )
        if wanted < 1:
            return
        head = self._head
        transform = self._transform(batch)
        recorder = DraftRecorder(transform, self._keys(batch)) if transform is not None else None
        if fresh:
            head.reset(self._lm)
            if not self._read_prompt(session):
                offset = batch.prompt_cache[self._lm.model.fa_idx].offset
                filled = int(mx.max(offset)) if isinstance(offset, mx.array) else int(offset)
                head._next_position = filled - 1
        greedy = recorder is None
        if self._short is not None and batch.greedy_sampling:
            extra = self._short.extra_ids(self._recent.get(session.uid, ()), self._stops)
            head._lm_head_fn = self._short.logits(extra)
        head.accept_verified_tokens(
            hidden, session.proposals, accepted, [following], recorder, greedy=greedy
        )
        session.proposals = head.draft_block(
            following, None, None, wanted + 1, recorder, greedy=greedy
        )
        session.distributions = recorder.stacked(wanted) if recorder is not None else None
        pending = [session.proposals]
        if session.distributions is not None:
            pending.append(session.distributions)
        mx.async_eval(*pending)  # type: ignore[no-untyped-call]
        self._session = session

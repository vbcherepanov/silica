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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import mlx.core as mx

from silica_engine.draft.stats import DraftStats

HEAD_FOLDER: Final = "mtp"
CONFIG_FILE: Final = "config.json"
HEAD_MODEL_TYPES: Final = frozenset({"qwen4_exp_mtp"})
TARGET_MODEL_TYPES: Final = frozenset({"qwen4_moe", "qwen4_exp"})

MAX_GUESSES: Final = 4
# How often the guess at each depth is right, before this answer has shown its own numbers.
PRIOR_ACCEPTANCE: Final = (0.8, 0.7, 0.65, 0.6)
ACCEPTANCE_ALPHA: Final = 0.1
# The price of a pass with one guess and of each further guess, in plain steps, until measured
# (Qwen4-35B-A3B on an M2 Max).
PRIOR_FIRST_COST: Final = 1.35
PRIOR_EXTRA_COST: Final = 0.28
COST_ALPHA: Final = 0.2
PLAIN_ALPHA: Final = 0.1
PLAIN_WARMUP_STEPS: Final = 4
# A sample this many times the estimate had other work in between (a prefill, another batch).
OUTLIER: Final = 3.0
# Guessing has to beat plain steps by this factor, or measurement noise would decide.
MIN_SPEEDUP: Final = 1.03
MIN_PASSES: Final = 8
PAYING_PASSES: Final = 32
MIN_PAUSE_TOKENS: Final = 64
MAX_PAUSE_TOKENS: Final = 512
CLEAR_CACHE_PASSES: Final = 256


def find_head(model_dir: Path, model_type: str) -> Path | None:
    """The folder of the model's MTP head, when one lies next to its weights."""
    if model_type not in TARGET_MODEL_TYPES:
        return None
    folder = model_dir / HEAD_FOLDER
    try:
        config = json.loads((folder / CONFIG_FILE).read_text())
    except (OSError, ValueError):
        return None
    known = isinstance(config, dict) and config.get("model_type") in HEAD_MODEL_TYPES
    return folder if known else None


def load_head(folder: Path, model: Any) -> Any:
    """The head, ready to propose tokens for `model`."""
    from mlx_vlm.speculative.drafters import load_drafter  # noqa: PLC0415

    head, _ = load_drafter(str(folder))
    wanted = model.language_model.args
    if (head.args.hc_count, head.args.hidden_size) != (wanted.hc_count, wanted.hidden_size):
        raise ValueError(f"the MTP head in {folder} was made for another model")
    return head


class MtpPolicy:
    """Whether to guess, and how many tokens, from what both ways cost and yield right now.

    The cost estimates outlive a request: they belong to the machine, and it slows down as it
    heats up. The acceptance belongs to the text being written and starts over with each answer.
    """

    def __init__(self) -> None:
        self._plain_s = 0.0
        self._plain_samples = 0
        self._first_s = 0.0
        self._extra_s = 0.0
        self.begin()

    def begin(self) -> None:
        """A new answer starts."""
        self._acceptance = list(PRIOR_ACCEPTANCE)
        self._passes = 0
        self._pause = 0
        self._next_pause = MIN_PAUSE_TOKENS

    @property
    def acceptance(self) -> tuple[float, ...]:
        return tuple(self._acceptance)

    def record_plain(self, elapsed_s: float) -> None:
        self._pause = max(self._pause - 1, 0)
        if self._plain_samples < PLAIN_WARMUP_STEPS:
            self._plain_samples += 1
            self._plain_s = elapsed_s
            return
        if elapsed_s < OUTLIER * self._plain_s:
            self._plain_s += PLAIN_ALPHA * (elapsed_s - self._plain_s)

    def record_pass(self, *, guesses: int, accepted: int, elapsed_s: float | None) -> None:
        self._passes += 1
        for depth in range(min(accepted + 1, guesses)):
            hit = 1.0 if depth < accepted else 0.0
            self._acceptance[depth] += ACCEPTANCE_ALPHA * (hit - self._acceptance[depth])
        if accepted == guesses < MAX_GUESSES:
            # The next depth is not tried yet; text this predictable is worth a longer guess.
            reached = self._acceptance[guesses - 1]
            untried = max(reached - self._acceptance[guesses], 0.0)
            self._acceptance[guesses] += ACCEPTANCE_ALPHA * untried
        if elapsed_s is not None and elapsed_s < OUTLIER * self._cost(guesses):
            extra = guesses - 1
            error = COST_ALPHA * (elapsed_s - self._cost(guesses)) / (1 + extra * extra)
            self._first_s += error
            self._extra_s = max(self._extra_s + error * extra, 0.0)

    def _cost(self, guesses: int) -> float:
        return self._first_s + (guesses - 1) * self._extra_s

    def _speed(self, guesses: int) -> float:
        tokens = kept = 1.0
        for rate in self._acceptance[:guesses]:
            kept *= rate
            tokens += kept
        return tokens / self._cost(guesses)

    def guesses(self) -> int:
        """How many tokens to guess for the next pass; 0 asks for a plain step."""
        if self._plain_samples < PLAIN_WARMUP_STEPS or self._pause > 0:
            return 0
        if self._first_s == 0.0:
            self._first_s = PRIOR_FIRST_COST * self._plain_s
            self._extra_s = PRIOR_EXTRA_COST * self._plain_s
        best = max(range(1, MAX_GUESSES + 1), key=self._speed)
        if self._passes < MIN_PASSES or self._speed(best) * self._plain_s >= MIN_SPEEDUP:
            return best
        self._stop()
        return 0

    def _stop(self) -> None:
        if self._passes >= PAYING_PASSES:
            self._next_pause = MIN_PAUSE_TOKENS
        self._pause = self._next_pause
        self._next_pause = min(self._next_pause * 2, MAX_PAUSE_TOKENS)
        self._passes = 0
        # The text may have changed by then: the next try starts half way back to the prior.
        self._acceptance = [
            (seen + prior) / 2
            for seen, prior in zip(self._acceptance, PRIOR_ACCEPTANCE, strict=True)
        ]


@dataclass(slots=True)
class _Session:
    """The answer being guessed at: whose it is, how long it was, and the guesses that wait."""

    uid: int
    sent: int
    proposals: mx.array | None = None


@dataclass(slots=True)
class PassResult:
    tokens: list[int]
    reason: str | None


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
    def __init__(self, model: Any, head: Any, policy: MtpPolicy | None = None) -> None:
        self._lm = model.language_model
        self._head = head
        self._policy = policy or MtpPolicy()
        self._session: _Session | None = None
        self._answer: int | None = None
        self._clock = _Clock()
        self.stats = DraftStats()

    @staticmethod
    def applies(batch: Any) -> bool:
        """One row, past its first token, whose tokens nothing but the sampler decides."""
        return (
            len(batch.uids) == 1
            and batch._num_tokens[0] > 0
            and batch._next_tokens is not None
            and not any(batch.logits_processors)
            and not any(batch.thinking_budget_criteria)
        )

    def interrupted(self) -> None:
        """Other work ran since the last step: its time is not the step's."""
        self._clock.reset()

    def plain_step(self) -> None:
        """A plain step of a lone row ended."""
        elapsed = self._clock.lap("plain")
        if elapsed is not None:
            self._policy.record_plain(elapsed)

    def wants(self, batch: Any) -> bool:
        uid = int(batch.uids[0])
        if uid != self._answer:
            self._answer = uid
            self._session = None
            self._policy.begin()
        session = self._session
        if session is not None and session.sent == batch._num_tokens[0]:
            return True
        self._session = None
        return self._policy.guesses() > 0

    def run(self, batch: Any) -> PassResult:
        """One pass: the waiting token and the guesses after it go through the model together.

        Returns the tokens to send. The cache then holds exactly those, and the token the model
        chose after them waits in the batch, as after a plain step.
        """
        session = self._session or _Session(int(batch.uids[0]), batch._num_tokens[0])
        fresh = self._session is None
        # A pass that fails half way leaves nothing to continue from.
        self._session = None
        proposals = session.proposals
        waiting = batch._next_tokens
        inputs = waiting[:, None]
        if proposals is not None:
            inputs = mx.concatenate([inputs, proposals.astype(waiting.dtype)], axis=1)
        self._lm._rope_deltas = batch._rope_deltas
        self._lm._position_ids = None
        hidden, _, transaction = self._lm.speculative_verify_hidden(inputs, batch.prompt_cache)
        try:
            targets = self._targets(batch, hidden)
            mx.eval(targets, inputs)
            read = cast(list[int], inputs[0].tolist())
            chosen = cast(list[int], targets.tolist())
            guesses = len(read) - 1
            accepted = 0
            while accepted < guesses and read[accepted + 1] == chosen[accepted]:
                accepted += 1
            sent, reason = self._until_end(batch, read[: accepted + 1])
        except BaseException:
            transaction.abort()
            raise
        transaction.commit([len(sent)])
        following = chosen[len(sent) - 1]
        batch._current_tokens = None
        batch._next_tokens = mx.array([following], dtype=waiting.dtype)
        batch._num_tokens[0] += len(sent)
        elapsed = self._clock.lap("pass")
        if guesses:
            self.stats.passes += 1
            self.stats.drafted += guesses
            self.stats.accepted += accepted
            self._policy.record_pass(guesses=guesses, accepted=accepted, elapsed_s=elapsed)
            if self.stats.passes % CLEAR_CACHE_PASSES == 0:
                mx.clear_cache()
        if reason is None:
            session.sent = batch._num_tokens[0]
            self._guess(batch, session, hidden, len(sent) - 1, following, fresh=fresh)
        return PassResult(sent, reason)

    def _targets(self, batch: Any, hidden: mx.array) -> mx.array:
        """The model's own token after every position of the pass."""
        if batch.greedy_sampling:
            best = self._lm.speculative_argmax_from_hidden(hidden)
            if best is None:
                best = mx.argmax(self._lm.speculative_logits_from_hidden(hidden), axis=-1)
            return cast(mx.array, best.reshape(-1))
        logits = self._lm.speculative_logits_from_hidden(hidden)[0]
        sampled: mx.array = batch.sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        return sampled.reshape(-1)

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
        wanted = min(self._policy.guesses(), batch.max_tokens[0] - session.sent - 1)
        if wanted < 1:
            return
        head = self._head
        if fresh:
            head.reset(self._lm)
            offset = batch.prompt_cache[self._lm.model.fa_idx].offset
            filled = int(mx.max(offset)) if isinstance(offset, mx.array) else int(offset)
            head._next_position = filled - 1
        head.accept_verified_tokens(
            hidden, session.proposals, accepted, [following], None, greedy=True
        )
        session.proposals = head.draft_block(following, None, None, wanted + 1, None, greedy=True)
        mx.async_eval(session.proposals)  # type: ignore[no-untyped-call]
        self._session = session

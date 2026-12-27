"""Live transcription by re-transcription: passes, stable text, window and cost model."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from silica_engine.modalities import live_backends
from silica_engine.modalities.asr import AsrRequest, Transcription
from silica_engine.modalities.base import JobCancelled
from silica_engine.modalities.frames import Segment, Word
from silica_engine.modalities.live import LiveOptions
from silica_engine.modalities.live_backends import (
    MAX_WINDOW_S,
    MIN_PASS_INTERVAL_S,
    MIN_WINDOW_S,
    PASS_BUDGET_S,
    PASS_SHARE,
    RetranscribingBackend,
    RetranscribingSession,
)

RATE = 16000
BLOCK_S = 0.5  # seconds of audio that make one word of the fake recogniser
BLOCK = int(BLOCK_S * RATE)
WORD = int(0.4 * RATE)


def speech(words: list[str]) -> NDArray[np.float32]:
    """Audio of the words: word `i` is a run of the constant `(i + 1) / 1000` that fills 0.4 s
    of its 0.5 s block, then 0.1 s of silence."""
    blocks = []
    for index in range(len(words)):
        block = np.zeros(BLOCK, dtype=np.float32)
        block[:WORD] = (index + 1) / 1000.0
        blocks.append(block)
    return np.concatenate(blocks)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeRecogniser:
    """Reads the words out of the blocks of audio it is given; the last, unfinished block comes
    out as a fragment of its word, as a real model's last word often does."""

    def __init__(self, words: list[str], clock: Clock, cost_per_s: float = 0.0) -> None:
        self.features = SimpleNamespace(sample_rate=RATE, word_timestamps=True)
        self.words = words
        self.clock = clock
        self.cost_per_s = cost_per_s
        self.calls: list[tuple[float, bool]] = []
        self.wobble: Callable[[int, list[str]], list[str]] | None = None
        self.language = "en"

    def warm_up(self) -> None:
        pass

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Callable[[], None]
    ) -> Transcription:
        checkpoint()
        seconds = audio.size / RATE
        self.calls.append((seconds, request.word_timestamps))
        self.clock.now += self.cost_per_s * seconds
        heard: list[str] = []
        timed: list[Word] = []
        voiced = np.flatnonzero(np.diff(np.concatenate(([0], (audio != 0).astype(np.int8), [0]))))
        for begin, end in zip(voiced[::2], voiced[1::2], strict=True):
            word = self.words[round(float(audio[begin]) * 1000) - 1]
            if end == audio.size and end - begin < WORD:
                word = word[: max(1, len(word) // 2)]
            heard.append(word)
            timed.append(Word(begin / RATE, end / RATE, word))
        if self.wobble is not None:
            heard = self.wobble(len(self.calls), heard)
            timed = [Word(w.start, w.end, h) for w, h in zip(timed, heard, strict=False)]
        segments = (
            [Segment(0.0, seconds, " ".join(heard), timed)] if request.word_timestamps else []
        )
        return Transcription(" ".join(heard), self.language, segments)


def session(
    recogniser: FakeRecogniser,
    clock: Clock,
    sessions: Callable[[], int] = lambda: 1,
    language: str | None = None,
) -> RetranscribingSession:
    backend = RetranscribingBackend(recogniser, clock)  # type: ignore[arg-type]
    opened = backend.open_live(LiveOptions(language, 2000), lambda: None, sessions)
    assert isinstance(opened, RetranscribingSession)
    return opened


def drive(
    live: RetranscribingSession, audio: NDArray[np.float32], chunk: int = RATE // 10
) -> tuple[list[str], str]:
    """Feed the audio as a real-time client would, pass when one is due, then commit."""
    deltas: list[str] = []
    for start in range(0, audio.size, chunk):
        live.feed(audio[start : start + chunk])
        while live.has_work():
            deltas += live.step()
    live.finish()
    while not live.turn_done:
        deltas += live.step()
    return deltas, live.turn_text


SENTENCE = [
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "the",
    "lazy",
    "dog",
    "and",
    "runs",
    "far",
    "away",
    "today",
]


def test_deltas_extend_each_other_and_end_at_the_final_text() -> None:
    clock = Clock()
    deltas, text = drive(session(FakeRecogniser(SENTENCE, clock), clock), speech(SENTENCE))
    assert text == " ".join(SENTENCE)
    sent = "".join(deltas)
    assert text.startswith(sent)
    assert len(deltas) > 3
    assert not any(d.endswith(" ") for d in deltas)
    assert sent.split() == SENTENCE[: len(sent.split())]


def test_a_wobbling_tail_never_leaks_into_the_deltas() -> None:
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE, clock)
    # Every pass hears the last two words as something different from the pass before.
    recogniser.wobble = lambda call, heard: [*heard[:-2], *(f"noise{call}x{i}" for i in range(2))][
        : len(heard)
    ]
    deltas, text = drive(session(recogniser, clock), speech(SENTENCE))
    assert "noise" not in "".join(deltas)
    assert "".join(deltas).split() == SENTENCE[: len("".join(deltas).split())]
    assert len("".join(deltas).split()) > 5
    assert "noise" in text  # the final pass wobbled too; the turn text is what the model said


def test_a_pass_needs_three_agreeing_passes() -> None:
    clock = Clock()
    live = session(FakeRecogniser(SENTENCE, clock), clock)
    audio = speech(SENTENCE)
    pieces: list[list[str]] = []
    for second in range(1, 7):
        live.feed(audio[(second - 1) * RATE : second * RATE])
        while live.has_work():
            pieces.append(live.step())
    flat = [piece for step in pieces for piece in step]
    first_pass_with_delta = next(index for index, step in enumerate(pieces) if step)
    assert first_pass_with_delta >= 2
    assert flat


def test_the_final_pass_is_skipped_when_nothing_arrived_since_the_last_one() -> None:
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE[:4], clock)
    live = session(recogniser, clock)
    live.feed(speech(SENTENCE[:4]))
    assert live.has_work()
    live.step()
    calls = len(recogniser.calls)
    live.finish()
    live.step()
    assert len(recogniser.calls) == calls
    assert live.turn_done
    assert live.turn_text == "the quick brown fox"


def test_an_empty_turn_runs_no_pass() -> None:
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE, clock)
    live = session(recogniser, clock)
    live.finish()
    assert live.has_work()
    assert live.step() == []
    assert (live.turn_done, live.turn_text) == (True, "")
    assert recogniser.calls == []


def test_a_buffer_shorter_than_the_model_reads_is_padded() -> None:
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE, clock)
    live = session(recogniser, clock)
    live.feed(np.full(100, 0.001, dtype=np.float32))
    live.finish()
    live.step()
    assert recogniser.calls[0][0] == live_backends.MIN_MODEL_AUDIO_S


def test_a_turn_can_follow_a_turn() -> None:
    clock = Clock()
    live = session(FakeRecogniser(SENTENCE, clock), clock)
    _, first = drive(live, speech(SENTENCE[:4]))
    live.start_turn()
    assert not live.turn_done
    _, second = drive(live, speech(SENTENCE[:2]))
    assert (first, second) == ("the quick brown fox", "the quick")


def test_the_language_is_the_declared_one_or_what_the_model_reports() -> None:
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE, clock)
    recogniser.language = "de"
    detected = session(recogniser, clock)
    drive(detected, speech(SENTENCE[:3]))
    assert detected.language == "de"
    declared = session(recogniser, clock, language="en")
    assert declared.language == "en"


# --- interval and window follow the measured cost -----------------------------------------------


@pytest.mark.parametrize(("sessions", "interval_s"), [(1, 4.0), (2, 8.0)])
def test_passes_are_spaced_by_their_own_cost_and_the_number_of_sessions(
    sessions: int, interval_s: float
) -> None:
    """A pass that took 2 s may take half the engine (shared by the open sessions): the next one
    is due `2 / (0.5 / sessions)` seconds of audio later."""
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE, clock, cost_per_s=1.0)
    live = session(recogniser, clock, sessions=lambda: sessions)
    quiet = np.full(RATE, 0.001, dtype=np.float32)
    live.feed(np.tile(quiet, 2))
    assert live.has_work()  # the first pass waits for the minimum interval only
    live.step()
    live.feed(np.tile(quiet, int(interval_s) - 1))
    live.feed(quiet[: int(0.9 * RATE)])
    assert not live.has_work()
    live.feed(quiet[: int(0.2 * RATE)])
    assert live.has_work()


def test_a_cheap_pass_is_spaced_by_the_minimum_interval() -> None:
    clock = Clock()
    live = session(FakeRecogniser(SENTENCE, clock, cost_per_s=0.01), clock)
    live.feed(np.full(RATE, 0.001, dtype=np.float32))
    live.step()
    live.feed(np.full(int((MIN_PASS_INTERVAL_S - 0.05) * RATE), 0.001, dtype=np.float32))
    assert not live.has_work()
    live.feed(np.full(int(0.1 * RATE), 0.001, dtype=np.float32))
    assert live.has_work()


@pytest.mark.parametrize(
    ("cost_per_s", "expected"),
    [
        (0.001, MAX_WINDOW_S),
        (0.02, PASS_BUDGET_S / 0.02),
        (0.5, MIN_WINDOW_S),
    ],
)
def test_the_window_is_what_a_pass_can_read_in_its_budget(
    cost_per_s: float, expected: float
) -> None:
    clock = Clock()
    live = session(FakeRecogniser(SENTENCE, clock, cost_per_s), clock)
    live.feed(speech(SENTENCE[:4]))
    live.step()
    assert live._window_s() == pytest.approx(expected)


def test_the_window_is_the_longest_at_first() -> None:
    clock = Clock()
    assert session(FakeRecogniser(SENTENCE, clock), clock)._window_s() == MAX_WINDOW_S


def test_timestamps_are_only_asked_for_when_the_buffer_outgrows_the_window() -> None:
    clock = Clock()
    words = [f"w{i}" for i in range(80)]
    recogniser = FakeRecogniser(words, clock, cost_per_s=0.02)
    _, text = drive(session(recogniser, clock), speech(words))
    timed = [seconds for seconds, asked in recogniser.calls if asked]
    untimed = [seconds for seconds, asked in recogniser.calls if not asked]
    assert timed
    assert min(timed) > PASS_BUDGET_S / 0.02 - 1.0
    assert max(untimed) <= PASS_BUDGET_S / 0.02 + 1.0
    assert text == " ".join(words)


def test_a_long_turn_is_read_in_a_bounded_window_and_comes_out_whole() -> None:
    clock = Clock()
    words = [f"w{i}" for i in range(240)]  # two minutes
    recogniser = FakeRecogniser(words, clock, cost_per_s=0.02)
    deltas, text = drive(session(recogniser, clock), speech(words))
    window = PASS_BUDGET_S / 0.02
    assert max(seconds for seconds, _ in recogniser.calls) < window + 8.0
    assert text == " ".join(words)
    assert "".join(deltas).split() == words[: len("".join(deltas).split())]
    assert len("".join(deltas).split()) > 200


def test_a_window_that_cannot_be_cut_at_words_is_cut_at_its_head(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Silence has no words to cut at: the buffer keeps only the last window."""
    clock = Clock()
    recogniser = FakeRecogniser(SENTENCE, clock, cost_per_s=0.02)
    live = session(recogniser, clock)
    silence = np.zeros(RATE, dtype=np.float32)
    for _ in range(80):
        live.feed(silence)
        while live.has_work():
            assert live.step() == []
    assert live._chunk.size / RATE <= 2 * PASS_BUDGET_S / 0.02 + 1.0
    live.finish()
    live.step()
    assert live.turn_text == ""


def test_a_cancel_raised_in_a_pass_reaches_the_caller() -> None:
    clock = Clock()
    backend = RetranscribingBackend(FakeRecogniser(SENTENCE, clock), clock)  # type: ignore[arg-type]

    def cancelled() -> None:
        raise JobCancelled

    live = backend.open_live(LiveOptions(None, 2000), cancelled, lambda: 1)
    live.feed(speech(SENTENCE[:4]))
    with pytest.raises(JobCancelled):
        live.step()


def test_constants_have_the_documented_relations() -> None:
    assert 0 < PASS_SHARE < 1
    assert MIN_PASS_INTERVAL_S > 0
    assert MIN_WINDOW_S < MAX_WINDOW_S

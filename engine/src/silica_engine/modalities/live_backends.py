"""Live transcription backends: a streaming model driven incrementally (Nemotron), and any batch
backend driven by re-transcription of the growing turn."""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from silica_engine import log
from silica_engine.modalities.asr import TASK_TRANSCRIBE, AsrBackend, AsrRequest
from silica_engine.modalities.asr_backends import NemotronBackend
from silica_engine.modalities.frames import Word
from silica_engine.modalities.live import LiveBackend, LiveModelSession, LiveOptions
from silica_engine.modalities.live_features import (
    MODEL_QUEUE_SECONDS,
    RETRANSCRIBE_INFO,
    RETRANSCRIBE_WINDOW_SECONDS,
    LiveBackendInfo,
)
from silica_engine.modalities.live_text import join, normalize, stable_length

Checkpoint = Callable[[], None]
Clock = Callable[[], float]

# --- re-transcription -------------------------------------------------------------------------

# Audio that must have arrived since the last pass before the next one: a pass over less adds a
# word at most, and the passes of a session then cost more than the text is worth.
MIN_PASS_INTERVAL_S: Final = 0.5
# A prefix is sent once this many consecutive passes show it. Two passes already catch a word
# that flips back and forth between neighbouring passes, but a model that reads a short buffer
# badly (Parakeet drops and restores the first word of a sentence from pass to pass) agrees with
# itself for two passes and then changes its mind; three did not in the measurements.
STABLE_PASSES: Final = 3
# Share of the engine thread that all passes of all sessions may take; the rest stays for batch
# requests and for the other sessions' own work. A session spaces its passes so that, with `n`
# sessions open, each takes at most this share divided by `n` of real time.
PASS_SHARE: Final = 0.5
# Longest an engine-thread stall one pass may cause. It bounds the re-transcribed window: the
# window is the audio a pass can read within this time at the measured cost.
PASS_BUDGET_S: Final = 0.25
# The window is never shorter than this (a model needs context to read a sentence) and never
# longer than the 30 s window of whisper-class models.
MIN_WINDOW_S: Final = 10.0
MAX_WINDOW_S: Final = RETRANSCRIBE_WINDOW_SECONDS
# A window that could not be trimmed by words (no stable text) is cut at the head beyond this
# many windows.
HARD_WINDOW_FACTOR: Final = 2.0
# Weight of the newest pass in the running cost per second of audio.
COST_SMOOTHING: Final = 0.3
# Passes over less audio say little about the cost per second (fixed overheads dominate).
MIN_COST_AUDIO_S: Final = 1.0
# Models read poorly below this much audio: shorter buffers are padded with silence.
MIN_MODEL_AUDIO_S: Final = 0.25

_log = log.get("live")


@dataclass(frozen=True, slots=True)
class _Pass:
    """Result of one pass: the text of the whole turn so far, the text of this buffer alone, and
    the words of the buffer when they were asked for."""

    full: str
    text: str
    words: list[Word]


class RetranscribingSession:
    """A turn read by repeated passes of a batch backend over the growing audio buffer.

    A pass is due when `interval` seconds of audio have arrived since the last one. The text two
    consecutive passes agree on, up to a word end, is sent; the rest waits for the next pass or
    the end of the turn. When the buffer outgrows the window the audio of the words already sent
    is dropped from its head, so a pass never reads more than the window plus the unsent tail.
    """

    def __init__(
        self,
        backend: AsrBackend,
        options: LiveOptions,
        checkpoint: Checkpoint,
        sessions: Callable[[], int],
        clock: Clock,
    ) -> None:
        self._backend = backend
        self._rate = backend.features.sample_rate
        self._declared = options.language
        self._checkpoint = checkpoint
        self._sessions = sessions
        self._clock = clock
        self._words = backend.features.word_timestamps
        self._cost_per_s: float | None = None
        self._last_pass_s = 0.0
        self.language: str | None = self._declared
        self._reset()

    def _reset(self) -> None:
        self._chunk = np.zeros(0, dtype=np.float32)
        self._since_pass = 0
        self._committed = ""
        self._history: deque[str] = deque(maxlen=STABLE_PASSES)
        self._emitted = ""
        self._finishing = False
        self._done = False
        self._text = ""
        self.language = self._declared

    # --- LiveModelSession ----------------------------------------------------------------------

    def room_samples(self) -> int:
        return np.iinfo(np.int32).max

    def feed(self, samples: NDArray[np.float32]) -> None:
        self._chunk = np.concatenate((self._chunk, samples))
        self._since_pass += samples.size

    def finish(self) -> None:
        self._finishing = True

    def has_work(self) -> bool:
        if self._done:
            return False
        return self._finishing or self._since_pass >= self._interval_samples()

    @property
    def turn_done(self) -> bool:
        return self._done

    @property
    def turn_text(self) -> str:
        return self._text

    def start_turn(self) -> None:
        self._reset()

    def release(self) -> None:
        self._chunk = np.zeros(0, dtype=np.float32)

    def step(self) -> list[str]:
        if self._finishing:
            self._text = self._final_text()
            self._done = True
            return []
        result = self._pass()
        delta = self._release_stable(result.full)
        self._trim(result)
        return [delta] if delta else []

    # --- passes --------------------------------------------------------------------------------

    def _interval_samples(self) -> int:
        """Audio between passes: the minimum, or longer when passes are slow or shared."""
        share = PASS_SHARE / max(1, self._sessions())
        return int(max(MIN_PASS_INTERVAL_S, self._last_pass_s / share) * self._rate)

    def _window_s(self) -> float:
        if self._cost_per_s is None or self._cost_per_s <= 0:
            return MAX_WINDOW_S
        return min(MAX_WINDOW_S, max(MIN_WINDOW_S, PASS_BUDGET_S / self._cost_per_s))

    def _pass(self) -> _Pass:
        """Transcribe the buffer."""
        audio = self._chunk
        seconds = audio.size / self._rate
        floor = int(MIN_MODEL_AUDIO_S * self._rate)
        if audio.size < floor:
            audio = np.pad(audio, (0, floor - audio.size))
        timed = self._words and seconds > self._window_s()
        request = AsrRequest(
            language=self._declared,
            task=TASK_TRANSCRIBE,
            prompt=None,
            timestamps=timed,
            word_timestamps=timed,
        )
        started = self._clock()
        result = self._backend.transcribe(audio, request, self._checkpoint)
        elapsed = self._clock() - started
        self._since_pass = 0
        self._last_pass_s = elapsed
        if seconds >= MIN_COST_AUDIO_S:
            cost = elapsed / seconds
            self._cost_per_s = (
                cost
                if self._cost_per_s is None
                else COST_SMOOTHING * cost + (1 - COST_SMOOTHING) * self._cost_per_s
            )
        if result.language:
            self.language = result.language
        text = normalize(result.text)
        words = [w for segment in result.segments for w in (segment.words or [])]
        return _Pass(join(self._committed, text), text, words)

    def _release_stable(self, full: str) -> str:
        """The text of `full` that two passes agree on and that has not been sent yet."""
        history = self._history
        history.append(full)
        if len(history) < STABLE_PASSES or not full.startswith(self._emitted):
            return ""
        end = min(stable_length(older, full) for older in list(history)[:-1])
        if end <= len(self._emitted):
            return ""
        delta = full[len(self._emitted) : end]
        self._emitted = full[:end]
        return delta

    def _trim(self, result: _Pass) -> None:
        """Drop the head of the buffer that holds words already sent, once the window is full."""
        seconds = self._chunk.size / self._rate
        window = self._window_s()
        if seconds <= window:
            return
        if self._cut_at_sent_words(result):
            return
        if seconds > HARD_WINDOW_FACTOR * window:
            if result.text:
                _log.warning("live_window_cut", seconds=round(seconds, 1), window=window)
            keep = int(window * self._rate)
            self._chunk = self._chunk[-keep:]
            self._history.clear()

    def _cut_at_sent_words(self, result: _Pass) -> bool:
        """Cut the buffer after the last word whose text has been sent; the words' times say
        where. False when no such word can be found in this pass's text."""
        full, text, words = result.full, result.text, result.words
        start = len(full) - len(text)
        sent = len(self._emitted) - start
        if not words or sent <= 0 or not full.startswith(self._emitted):
            return False
        ends: list[int] = []
        position = 0
        for word in words:
            found = text.find(word.text, position)
            if found < 0:
                return False
            position = found + len(word.text)
            ends.append(position)
        last = max((i for i, end in enumerate(ends) if end <= sent), default=None)
        if last is None:
            return False
        cut_s = (
            (words[last].end + words[last + 1].start) / 2
            if last + 1 < len(words)
            else words[last].end
        )
        cut = int(cut_s * self._rate)
        if cut <= 0 or cut >= self._chunk.size:
            return False
        self._committed = full[: start + ends[last]]
        self._chunk = self._chunk[cut:]
        self._history.clear()
        return True

    def _final_text(self) -> str:
        if self._since_pass == 0 and self._history:
            return self._history[-1]
        if self._chunk.size == 0:
            return self._committed
        return self._pass().full


class RetranscribingBackend:
    """Live transcription for a model that cannot take audio incrementally."""

    info: LiveBackendInfo = RETRANSCRIBE_INFO

    def __init__(self, backend: AsrBackend, clock: Clock = time.perf_counter) -> None:
        self._backend = backend
        self._clock = clock

    def warm_up_live(self) -> None:
        """The batch backend's own warm-up covers every pass."""

    def open_live(
        self, options: LiveOptions, checkpoint: Checkpoint, sessions: Callable[[], int]
    ) -> LiveModelSession:
        return RetranscribingSession(self._backend, options, checkpoint, sessions, self._clock)


# --- Nemotron, incremental ---------------------------------------------------------------------

# Joint evaluations (blanks included) one `step` of the model's session may spend.
DECODE_BUDGET: Final = 4
WARM_UP_SECONDS: Final = 2.0
_WHITESPACE_RUN: Final = re.compile(r"\s{2,}")
_STREAM_ATTRIBUTES: Final = ("_queued", "_encoded", "_last_token")


class NemotronLiveSession:
    """One streaming session of the model. Its input queue is never allowed to overflow: the
    caller feeds `room_samples` at most and steps to make room."""

    def __init__(self, model: Any, session: Any, rate: int, declared: str | None) -> None:
        for name in _STREAM_ATTRIBUTES:
            if not hasattr(session, name):
                raise RuntimeError(
                    f"mlx-audio's Nemotron streaming session has no `{name}`; "
                    "live transcription is built for the pinned mlx-audio version"
                )
        self._model = model
        self._session = session
        self._limit = int(MODEL_QUEUE_SECONDS * rate)
        self._declared = declared
        self._finishing = False
        self._parts: list[str] = []
        self._held = ""
        self.language: str | None = declared

    def room_samples(self) -> int:
        return max(0, self._limit - int(self._session._queued))

    def feed(self, samples: NDArray[np.float32]) -> None:
        self._session.feed(samples)

    def finish(self) -> None:
        self._finishing = True
        self._session.close()

    def has_work(self) -> bool:
        if self._session.done:
            return False
        return int(self._session._queued) > 0 or len(self._session._encoded) > 0 or self._finishing

    def step(self) -> list[str]:
        pieces: list[str] = []
        for delta in self._session.step(max_decode_tokens=DECODE_BUDGET):
            text = _WHITESPACE_RUN.sub(" ", self._held + delta)
            kept = text.rstrip()
            self._held = text[len(kept) :]
            if kept:
                pieces.append(kept)
        self._parts.extend(pieces)
        if self._session.done:
            self._detect_language()
        return pieces

    def _detect_language(self) -> None:
        """The model ends a turn read in `auto` mode with a language tag; it is not part of the
        text, but it is the last token the decoder took."""
        from mlx_audio.stt.models.nemotron_asr import tokenizer  # noqa: PLC0415

        tag = tokenizer.detected_language([int(self._session._last_token)], self._model.vocabulary)
        if tag:
            self.language = tag.split("-")[0].lower()

    @property
    def turn_done(self) -> bool:
        return bool(self._session.done)

    @property
    def turn_text(self) -> str:
        return "".join(self._parts)

    def start_turn(self) -> None:
        self._session.reset()
        self._finishing = False
        self._parts = []
        self._held = ""
        self.language = self._declared

    def release(self) -> None:
        self._session.cancel()


class NemotronLiveBackend:
    """Live transcription with the model's cache-aware streaming session."""

    def __init__(self, backend: NemotronBackend, info: LiveBackendInfo) -> None:
        self._backend = backend
        self.info = info

    def _open(self, language: str | None, delay_ms: int) -> NemotronLiveSession:
        model = self._backend.model
        key = (
            self._backend.prompt_keys.get(language, self._backend.default_language)
            if language
            else None
        )
        session = model.create_streaming_session(language=key, transcription_delay_ms=delay_ms)
        return NemotronLiveSession(
            model, session, int(model.preprocessor_config.sample_rate), language
        )

    def warm_up_live(self) -> None:
        """Compile the streaming kernels once: the first session would otherwise spend its
        first seconds on it."""
        session = self._open(None, self.info.default_delay_ms)
        rate = int(self._backend.model.preprocessor_config.sample_rate)
        session.feed(np.zeros(int(WARM_UP_SECONDS * rate), dtype=np.float32))
        session.finish()
        while not session.turn_done:
            session.step()
        session.release()

    def open_live(
        self, options: LiveOptions, checkpoint: Checkpoint, sessions: Callable[[], int]
    ) -> LiveModelSession:
        return self._open(options.language, options.delay_ms)


def live_backend_for(backend: AsrBackend, info: LiveBackendInfo | None = None) -> LiveBackend:
    """The live driver of an ASR backend: the streaming one when the model offers it."""
    if isinstance(backend, NemotronBackend) and info is not None and info.incremental:
        return NemotronLiveBackend(backend, info)
    return RetranscribingBackend(backend)

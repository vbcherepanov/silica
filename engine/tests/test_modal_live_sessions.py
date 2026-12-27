"""Live transcription sessions against a fake model: ordering, errors, wake-up, scheduling."""

from __future__ import annotations

import argparse
import base64
import threading
import time
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import pytest
from numpy.typing import NDArray
from test_modal_audio import FakeAsr, make_features

from silica_engine import protocol
from silica_engine.errors import Overloaded, RequestRejected
from silica_engine.modalities import live as live_module
from silica_engine.modalities import options as modality_options
from silica_engine.modalities import runtime as runtime_module
from silica_engine.modalities.asr import AsrHandler
from silica_engine.modalities.errors import (
    InvalidRequest,
    UnknownSession,
    UnsupportedFeature,
    UnsupportedLanguage,
    UnsupportedModality,
    UnsupportedSampleRate,
)
from silica_engine.modalities.frames import (
    AudioUsage,
    Cancelled,
    ComputeTiming,
    Embed,
    Transcribe,
    TranscribeAppend,
    TranscribeClose,
    TranscribeCommit,
    TranscribeOpen,
    Transcript,
    TranscriptDelta,
    TranscriptEnd,
    TranscriptReady,
    TranscriptTurn,
)
from silica_engine.modalities.live import LiveModelSession, LiveOptions
from silica_engine.modalities.live_features import LiveBackendInfo
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.runtime import ModalityRuntime
from silica_engine.protocol import RequestError

RATE = 16000
UNIT = 1600  # samples that make one fake word: 0.1 s
WAIT_S = 5.0
Sink = list[msgspec.Struct]


class FakeModel:
    """Reads `UNIT` samples per step into one word; a turn ends once its audio is consumed."""

    def __init__(self, backend: FakeLive, label: str) -> None:
        self._backend = backend
        self._label = label
        self.pending = 0
        self._finishing = False
        self._done = False
        self._parts: list[str] = []
        self.language: str | None = "en"

    def room_samples(self) -> int:
        return self._backend.room

    def feed(self, samples: NDArray[np.float32]) -> None:
        self.pending += samples.size

    def finish(self) -> None:
        self._finishing = True

    def has_work(self) -> bool:
        if not self._backend.go.is_set() or self._done:
            return False
        return self.pending >= UNIT or self._finishing

    def step(self) -> list[str]:
        self._backend.log.append(("step", self._label))
        if self._backend.fail_on == self._label:
            raise RuntimeError("model broke")
        pieces: list[str] = []
        if self.pending >= UNIT:
            self.pending -= UNIT
            pieces.append("w" if not self._parts else " w")
            self._parts.extend(pieces)
        elif self._finishing:
            self.pending = 0
        if self._finishing and self.pending < UNIT:
            self._done = True
        return pieces

    @property
    def turn_done(self) -> bool:
        return self._done

    @property
    def turn_text(self) -> str:
        return self._backend.final_text(self._parts)

    def start_turn(self) -> None:
        self._finishing = False
        self._done = False
        self._parts = []
        self.pending = 0

    def release(self) -> None:
        self._backend.released.append(self._label)


class FakeLive:
    info = LiveBackendInfo(incremental=True, delays_ms=(320, 560), default_delay_ms=560)

    def __init__(self) -> None:
        self.log: list[tuple[str, str]] = []
        self.go = threading.Event()
        self.go.set()
        self.room = 1 << 30
        self.released: list[str] = []
        self.opened: list[LiveOptions] = []
        self.fail_on: str | None = None
        self.final_text: Callable[[list[str]], str] = "".join

    def warm_up_live(self) -> None:
        pass

    def open_live(
        self, options: LiveOptions, checkpoint: Callable[[], None], sessions: Callable[[], int]
    ) -> LiveModelSession:
        self.opened.append(options)
        return FakeModel(self, f"s{len(self.opened)}")


def pcm(samples: int) -> str:
    return base64.b64encode(np.full(samples, 1000, dtype="<i2").tobytes()).decode()


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        backend: FakeLive | None = None,
        asr: FakeAsr | None = None,
        patch: Callable[[ModalityRuntime], None] | None = None,
        **options: Any,
    ) -> None:
        media = tmp_path / "media"
        media.mkdir(mode=0o700, exist_ok=True)
        self.backend = backend or FakeLive()
        self.asr = asr or FakeAsr(make_features(languages=("en", "de")))
        self.handler = AsrHandler(
            backend=self.asr,
            media=MediaDir(media),
            options=ModalityOptions(**options),
            model_bytes=1,
            read_audio=lambda path, rate, limit: np.zeros(RATE, dtype=np.float32),
            formats=("wav",),
            live=self.backend,
        )
        self.frames: Sink = []
        self._cond = threading.Condition()
        self.runtime = ModalityRuntime(
            handler=self.handler, emit=self._emit, max_waiting=16, stats_interval_s=60.0
        )
        if patch is not None:
            patch(self.runtime)
        self.thread = threading.Thread(target=self.runtime.run, daemon=True)
        self.thread.start()
        self.media = media

    def _emit(self, frame: msgspec.Struct) -> None:
        with self._cond:
            self.frames.append(frame)
            self._cond.notify_all()

    def wait_for(self, predicate: Callable[[Sink], bool]) -> None:
        with self._cond:
            assert self._cond.wait_for(lambda: predicate(self.frames), WAIT_S), self.frames

    def of(self, kind: type, session: str | None = None) -> list[Any]:
        with self._cond:
            return [
                f
                for f in self.frames
                if isinstance(f, kind) and (session is None or getattr(f, "id", None) == session)
            ]

    def wait_end(self, session: str) -> None:
        self.wait_for(
            lambda frames: any(
                isinstance(f, TranscriptEnd | RequestError | Cancelled) and f.id == session
                for f in frames
            )
        )

    def open(self, session: str, **fields: Any) -> None:
        fields.setdefault("sample_rate", RATE)
        self.runtime.submit(TranscribeOpen(id=session, **fields))
        self.wait_for(
            lambda frames: any(
                isinstance(f, TranscriptReady | RequestError) and f.id == session for f in frames
            )
        )

    def append(self, session: str, seq: int, samples: int = UNIT) -> None:
        self.runtime.submit(TranscribeAppend(id=session, seq=seq, audio=pcm(samples)))

    def commit(self, session: str, turn: int) -> None:
        self.runtime.submit(TranscribeCommit(id=session, turn=turn))

    def close_session(self, session: str) -> None:
        self.runtime.submit(TranscribeClose(id=session))

    def stop(self) -> None:
        self.runtime.stop()
        self.thread.join(WAIT_S)
        assert not self.thread.is_alive()


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[Harness]:
    h = Harness(tmp_path)
    yield h
    h.stop()


def text_of(frames: list[Any]) -> str:
    return "".join(f.text for f in frames)


def test_a_session_in_order(harness: Harness) -> None:
    harness.open("a", language="en", delay_ms=320)
    (ready,) = harness.of(TranscriptReady)
    assert (ready.sample_rate, ready.delay_ms, ready.incremental) == (RATE, 320, True)
    assert ready.max_pending_seconds == 60.0
    assert harness.backend.opened == [LiveOptions(language="en", delay_ms=320)]
    for seq in range(3):
        harness.append("a", seq, 2 * UNIT)
    harness.commit("a", 0)
    harness.close_session("a")
    harness.wait_end("a")
    frames = [f for f in harness.frames if getattr(f, "id", None) == "a"]
    kinds = [type(f).__name__ for f in frames]
    assert kinds[0] == "TranscriptReady"
    assert kinds[-2:] == ["TranscriptTurn", "TranscriptEnd"]
    assert set(kinds[1:-2]) == {"TranscriptDelta"}
    (turn,) = harness.of(TranscriptTurn)
    assert (turn.turn, turn.text, turn.language, turn.revised) == (0, "w w w w w w", "en", False)
    assert turn.duration_s == 0.6
    assert turn.usage.audio_seconds == 0.6
    assert text_of(harness.of(TranscriptDelta)) == turn.text
    assert all(d.turn == 0 for d in harness.of(TranscriptDelta))
    (end,) = harness.of(TranscriptEnd)
    assert (end.turns, end.usage.audio_seconds, end.uncommitted_audio_seconds) == (1, 0.6, 0.0)
    assert end.timing.compute_ms >= 0
    assert harness.backend.released == ["s1"]
    assert harness.runtime.counters.audio_in_s == pytest.approx(0.6)


def test_defaults_and_auto_language(harness: Harness) -> None:
    harness.open("a", language="auto")
    harness.open("b", language="de-DE")
    assert harness.backend.opened == [
        LiveOptions(language=None, delay_ms=560),
        LiveOptions(language="de", delay_ms=560),
    ]


def test_several_commits_in_a_burst_are_answered_in_order(harness: Harness) -> None:
    harness.open("a")
    seq = 0
    for turn, words in enumerate((3, 1, 0, 2)):
        if words:
            harness.append("a", seq, words * UNIT)
            seq += 1
        harness.commit("a", turn)
    harness.close_session("a")
    harness.wait_end("a")
    turns = harness.of(TranscriptTurn)
    assert [(t.turn, t.text) for t in turns] == [(0, "w w w"), (1, "w"), (2, ""), (3, "w w")]
    for turn in turns:
        deltas = [d for d in harness.of(TranscriptDelta) if d.turn == turn.turn]
        assert text_of(deltas) == turn.text
    order = [f for f in harness.frames if isinstance(f, TranscriptDelta | TranscriptTurn)]
    assert [f.turn for f in order] == sorted(f.turn for f in order)
    (end,) = harness.of(TranscriptEnd)
    assert end.turns == 4


def test_an_empty_turn_still_gets_its_turn_event(harness: Harness) -> None:
    harness.open("a")
    harness.commit("a", 0)
    harness.close_session("a")
    harness.wait_end("a")
    (turn,) = harness.of(TranscriptTurn)
    assert (turn.turn, turn.text, turn.duration_s) == (0, "", 0.0)
    assert not harness.of(TranscriptDelta)


def test_close_without_audio_ends_the_session(harness: Harness) -> None:
    harness.open("a")
    harness.close_session("a")
    harness.wait_end("a")
    (end,) = harness.of(TranscriptEnd)
    assert end.turns == 0
    assert harness.handler.active() == 0


def test_close_finishes_every_committed_turn_and_reports_uncommitted_audio(
    harness: Harness,
) -> None:
    harness.open("a")
    harness.append("a", 0, 2 * UNIT)
    harness.commit("a", 0)
    harness.append("a", 1, 5 * UNIT)
    harness.close_session("a")
    harness.wait_end("a")
    (turn,) = harness.of(TranscriptTurn)
    assert turn.text == "w w"
    (end,) = harness.of(TranscriptEnd)
    assert end.turns == 1
    assert end.uncommitted_audio_seconds == 0.5


def test_audio_after_a_commit_belongs_to_the_next_turn(harness: Harness) -> None:
    harness.open("a")
    harness.append("a", 0, UNIT)
    harness.commit("a", 0)
    harness.append("a", 1, 2 * UNIT)
    harness.commit("a", 1)
    harness.close_session("a")
    harness.wait_end("a")
    assert [t.text for t in harness.of(TranscriptTurn)] == ["w", "w w"]


def test_a_turn_longer_than_the_model_room_is_fed_in_pieces(tmp_path: Path) -> None:
    backend = FakeLive()
    backend.room = 2 * UNIT
    h = Harness(tmp_path, backend)
    try:
        h.open("a")
        h.append("a", 0, 10 * UNIT)
        h.commit("a", 0)
        h.close_session("a")
        h.wait_end("a")
        assert h.of(TranscriptTurn)[0].text == " ".join("w" * 10)
    finally:
        h.stop()


def test_a_final_text_that_extends_the_deltas_is_sent_as_a_last_delta(tmp_path: Path) -> None:
    backend = FakeLive()
    backend.final_text = lambda parts: "".join(parts) + " end"
    h = Harness(tmp_path, backend)
    try:
        h.open("a")
        h.append("a", 0, 2 * UNIT)
        h.commit("a", 0)
        h.close_session("a")
        h.wait_end("a")
        (turn,) = h.of(TranscriptTurn)
        assert (turn.text, turn.revised) == ("w w end", False)
        assert text_of(h.of(TranscriptDelta)) == turn.text
    finally:
        h.stop()


def test_a_final_text_that_contradicts_the_deltas_is_marked_revised(tmp_path: Path) -> None:
    backend = FakeLive()
    backend.final_text = lambda parts: "something else"
    h = Harness(tmp_path, backend)
    try:
        h.open("a")
        h.append("a", 0, 2 * UNIT)
        h.commit("a", 0)
        h.close_session("a")
        h.wait_end("a")
        (turn,) = h.of(TranscriptTurn)
        assert (turn.text, turn.revised) == ("something else", True)
        assert text_of(h.of(TranscriptDelta)) == "w w"
    finally:
        h.stop()


# --- errors -----------------------------------------------------------------------------------


def first_error(h: Harness, session: str) -> RequestError:
    h.wait_for(lambda frames: any(isinstance(f, RequestError) and f.id == session for f in frames))
    return h.of(RequestError, session)[0]


def assert_session_gone(h: Harness, session: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while h.handler.active() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert h.handler.active() == 0
    with pytest.raises(UnknownSession):
        h.append(session, 99)


def test_a_sequence_gap_is_a_protocol_error_that_ends_the_session(harness: Harness) -> None:
    harness.open("a")
    harness.append("a", 0)
    harness.append("a", 2)
    error = first_error(harness, "a")
    assert (error.code, error.status) == ("live_protocol_error", 400)
    assert "expected 1" in error.message
    assert_session_gone(harness, "a")
    assert harness.backend.released == ["s1"]
    assert not harness.of(TranscriptEnd)
    assert harness.runtime.counters.errors == 1


def test_a_repeated_sequence_number_is_a_protocol_error(harness: Harness) -> None:
    harness.open("a")
    harness.append("a", 0)
    harness.append("a", 0)
    assert first_error(harness, "a").code == "live_protocol_error"


def test_input_after_the_error_is_ignored_and_the_error_comes_once(harness: Harness) -> None:
    harness.open("a")
    harness.append("a", 5)
    harness.append("a", 0)
    harness.commit("a", 0)
    first_error(harness, "a")
    assert_session_gone(harness, "a")
    assert len(harness.of(RequestError, "a")) == 1


def test_a_commit_out_of_order_is_a_protocol_error(harness: Harness) -> None:
    harness.open("a")
    harness.commit("a", 1)
    error = first_error(harness, "a")
    assert error.code == "live_protocol_error"
    assert "expected 0" in error.message


def test_input_after_close_is_a_protocol_error(harness: Harness) -> None:
    harness.open("a")
    harness.backend.go.clear()
    harness.append("a", 0)
    harness.close_session("a")
    harness.append("a", 1)
    error = first_error(harness, "a")
    assert error.code == "live_protocol_error"
    assert "after transcribe_close" in error.message


@pytest.mark.parametrize("audio", ["not base64!", base64.b64encode(b"\x00\x01\x02").decode()])
def test_audio_that_is_not_whole_pcm16_is_an_error(harness: Harness, audio: str) -> None:
    harness.open("a")
    harness.runtime.submit(TranscribeAppend(id="a", seq=0, audio=audio))
    assert first_error(harness, "a").code == "invalid_request"
    assert_session_gone(harness, "a")


def test_unprocessed_audio_beyond_the_bound_is_an_error_not_a_crash(tmp_path: Path) -> None:
    backend = FakeLive()
    backend.room = 0  # the model takes nothing: everything stays in the inbox
    h = Harness(tmp_path, backend, live_max_pending_seconds=1.0)
    try:
        h.open("a")
        assert h.of(TranscriptReady)[0].max_pending_seconds == 1.0
        h.append("a", 0, RATE)
        h.append("a", 1, 1)
        error = first_error(h, "a")
        assert (error.code, error.status) == ("live_backlog_exceeded", 429)
        assert "1 s" in error.message
        assert_session_gone(h, "a")
        h.open("b")
        assert h.handler.active() == 1
    finally:
        h.stop()


def test_a_pending_bound_counts_only_what_the_engine_has_not_taken(tmp_path: Path) -> None:
    h = Harness(tmp_path, live_max_pending_seconds=1.0)
    try:
        h.open("a")
        for seq in range(6):
            h.append("a", seq, RATE // 2)
            words = 5 * (seq + 1)
            h.wait_for(
                lambda _frames, n=words: len(text_of(h.of(TranscriptDelta, "a")).split()) >= n
            )
        h.commit("a", 0)
        h.close_session("a")
        h.wait_end("a")
        assert not h.of(RequestError)
    finally:
        h.stop()


def test_wrong_sample_rate_names_the_supported_one(harness: Harness) -> None:
    with pytest.raises(UnsupportedSampleRate) as raised:
        harness.runtime.submit(TranscribeOpen(id="a", sample_rate=8000))
    assert "16000" in raised.value.message
    assert raised.value.code == "unsupported_sample_rate"
    assert harness.handler.active() == 0


def test_unknown_session_ids(harness: Harness) -> None:
    for op in (
        TranscribeAppend(id="nope", seq=0, audio=pcm(UNIT)),
        TranscribeCommit(id="nope", turn=0),
        TranscribeClose(id="nope"),
    ):
        with pytest.raises(UnknownSession):
            harness.runtime.submit(op)


def test_open_validation(harness: Harness) -> None:
    with pytest.raises(UnsupportedFeature, match="320, 560"):
        harness.runtime.submit(TranscribeOpen(id="a", sample_rate=RATE, delay_ms=100))
    with pytest.raises(UnsupportedLanguage):
        harness.runtime.submit(TranscribeOpen(id="a", sample_rate=RATE, language="xx"))
    harness.open("a")
    with pytest.raises(InvalidRequest, match="already open"):
        harness.runtime.submit(TranscribeOpen(id="a", sample_rate=RATE))


def test_a_delay_is_refused_by_a_model_that_has_none_to_choose(tmp_path: Path) -> None:
    backend = FakeLive()
    backend.info = LiveBackendInfo(False, (), 1500)
    h = Harness(tmp_path, backend)
    try:
        with pytest.raises(UnsupportedFeature, match="no selectable delay"):
            h.runtime.submit(TranscribeOpen(id="a", sample_rate=RATE, delay_ms=500))
        h.open("a")
        assert h.of(TranscriptReady)[0].delay_ms == 1500
        assert h.of(TranscriptReady)[0].incremental is False
    finally:
        h.stop()


def test_sessions_are_limited_and_the_limit_is_released_on_end(tmp_path: Path) -> None:
    h = Harness(tmp_path, live_max_sessions=2)
    try:
        h.open("a")
        h.open("b")
        with pytest.raises(Overloaded, match="2 live sessions"):
            h.runtime.submit(TranscribeOpen(id="c", sample_rate=RATE))
        h.close_session("a")
        h.wait_end("a")
        deadline = time.monotonic() + WAIT_S
        while h.handler.active() > 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        h.open("c")
    finally:
        h.stop()


def test_a_model_without_live_support_refuses_the_ops(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir(mode=0o700)
    handler = AsrHandler(
        backend=FakeAsr(), media=MediaDir(media), options=ModalityOptions(), model_bytes=1
    )
    runtime = ModalityRuntime(
        handler=handler, emit=lambda f: None, max_waiting=4, stats_interval_s=1
    )
    for op in (
        TranscribeOpen(id="a", sample_rate=RATE),
        TranscribeAppend(id="a", seq=0, audio=""),
    ):
        with pytest.raises(UnsupportedFeature):
            runtime.submit(op)
    assert "transcribe_open" not in handler.describe().capabilities["operations"]
    with pytest.raises(UnsupportedModality):
        runtime.submit(Embed(id="e", input=["x"]))


# --- cancel, wake-up, scheduling ----------------------------------------------------------------


def test_cancel_in_the_middle_of_a_turn(harness: Harness) -> None:
    harness.open("a")
    harness.append("a", 0, 3 * UNIT)
    harness.wait_for(lambda frames: any(isinstance(f, TranscriptDelta) for f in frames))
    harness.runtime.cancel("a")
    harness.wait_end("a")
    assert [f.id for f in harness.of(Cancelled)] == ["a"]
    assert not harness.of(TranscriptTurn)
    assert_session_gone(harness, "a")
    assert harness.backend.released == ["s1"]
    assert harness.runtime.counters.cancelled == 1
    harness.open("a")  # the id is free again


def test_cancel_of_a_session_still_waiting_for_the_engine_thread(tmp_path: Path) -> None:
    gate, started = threading.Event(), threading.Event()
    asr = FakeAsr(make_features(languages=("en",)))
    real = asr.transcribe

    def blocking(*args: Any) -> Any:
        started.set()
        assert gate.wait(WAIT_S)
        return real(*args)

    asr.transcribe = blocking  # type: ignore[method-assign]
    h = Harness(tmp_path, asr=asr)
    try:
        h.runtime.submit(Transcribe(id="busy", path=str(_wav(h.media))))
        assert started.wait(WAIT_S)
        h.runtime.submit(TranscribeOpen(id="a", sample_rate=RATE))
        h.append("a", 0)
        h.runtime.cancel("a")
        gate.set()
        h.wait_for(lambda frames: any(isinstance(f, Cancelled) for f in frames))
        assert h.backend.opened == []
        with pytest.raises(UnknownSession):
            h.append("a", 1)
    finally:
        gate.set()
        h.stop()


def test_a_model_failure_ends_that_session_only(tmp_path: Path) -> None:
    backend = FakeLive()
    backend.fail_on = "s1"
    h = Harness(tmp_path, backend)
    try:
        h.open("a")
        h.open("b")
        h.append("a", 0)
        error = first_error(h, "a")
        assert (error.code, error.status) == ("internal", 500)
        assert "model broke" in error.message
        h.append("b", 0)
        h.commit("b", 0)
        h.close_session("b")
        h.wait_end("b")
        assert [t.text for t in h.of(TranscriptTurn, "b")] == ["w"]
        assert backend.released.count("s1") == 1
    finally:
        h.stop()


def test_an_idle_session_does_not_spin_and_audio_wakes_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a poll interval of 30 s only a wake-up can get the engine thread moving."""
    monkeypatch.setattr(runtime_module, "WORKER_POLL_S", 30.0)
    gets: list[float] = []

    def count_gets(runtime: ModalityRuntime) -> None:
        real = runtime._queue.get

        def get(timeout: float, accept: Any = None) -> Any:
            gets.append(timeout)
            return real(timeout, accept)

        runtime._queue.get = get  # type: ignore[method-assign]

    h = Harness(tmp_path, patch=count_gets)
    try:
        h.open("a")
        time.sleep(0.3)
        settled = len(gets)
        time.sleep(0.5)
        assert len(gets) == settled
        assert settled <= 4
        assert all(timeout == 30.0 for timeout in gets[-2:])
        assert ("step", "s1") not in h.backend.log
        h.append("a", 0, 2 * UNIT)
        h.commit("a", 0)
        h.wait_for(lambda frames: any(isinstance(f, TranscriptTurn) for f in frames))
        h.runtime.cancel("a")
        h.wait_for(lambda frames: any(isinstance(f, TranscriptEnd | Cancelled) for f in frames))
    finally:
        h.stop()


def test_cancel_wakes_an_idle_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_module, "WORKER_POLL_S", 30.0)
    h = Harness(tmp_path)
    try:
        h.open("a")
        h.runtime.cancel("a")
        h.wait_end("a")
        assert h.of(Cancelled)
    finally:
        h.stop()


def test_a_poke_that_arrives_before_the_wait_is_not_lost() -> None:
    queue = runtime_module.JobQueue()
    queue.poke()
    started = time.monotonic()
    assert queue.get(30.0) is None
    assert time.monotonic() - started < 1.0
    started = time.monotonic()
    assert queue.get(0.05) is None
    assert time.monotonic() - started >= 0.04


def _blocking_batch(asr: FakeAsr) -> tuple[threading.Event, threading.Event]:
    """Make the first `transcribe` hold the engine thread until the test lets it go."""
    hold, started = threading.Event(), threading.Event()
    real = asr.transcribe

    def transcribe(*args: Any) -> Any:
        if not started.is_set():
            started.set()
            assert hold.wait(WAIT_S)
        return real(*args)

    asr.transcribe = transcribe  # type: ignore[method-assign]
    return hold, started


def test_sessions_take_turns_one_slice_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_module, "SLICE_S", 0.0)
    asr = FakeAsr(make_features(languages=("en", "de")))
    hold, started = _blocking_batch(asr)
    h = Harness(tmp_path, asr=asr)
    try:
        h.runtime.submit(Transcribe(id="busy", path=str(_wav(h.media))))
        assert started.wait(WAIT_S)
        for name in ("a", "b"):
            h.runtime.submit(TranscribeOpen(id=name, sample_rate=RATE))
            h.append(name, 0, 6 * UNIT)
            h.commit(name, 0)
        hold.set()
        h.wait_for(lambda frames: len(h.of(TranscriptTurn)) == 2)
        steps = [label for kind, label in h.backend.log if kind == "step"]
        # The first session takes the turn of the second one's admission; from then on both
        # alternate until the first has taken its six steps.
        shared = steps[1:10]
        assert len(shared) == 9
        assert all(x != y for x, y in pairwise(shared)), steps
        assert sorted(set(steps)) == ["s1", "s2"]
    finally:
        hold.set()
        h.stop()


def _wav(media: Path) -> Path:
    path = media / "x.wav"
    path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64)
    return path


def test_batch_transcribe_and_live_steps_alternate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither side starves: between two batch jobs the session takes a step, and every batch
    job runs while the session still has work."""
    monkeypatch.setattr(live_module, "SLICE_S", 0.0)
    backend = FakeLive()
    asr = FakeAsr(make_features(languages=("en", "de")))
    hold, started = threading.Event(), threading.Event()
    real = asr.transcribe

    def transcribe(*args: Any) -> Any:
        backend.log.append(("batch", ""))
        if not started.is_set():
            started.set()
            assert hold.wait(WAIT_S)
        return real(*args)

    asr.transcribe = transcribe  # type: ignore[method-assign]
    h = Harness(tmp_path, backend, asr)
    try:
        path = str(_wav(h.media))
        h.runtime.submit(Transcribe(id="b0", path=path))
        assert started.wait(WAIT_S)
        h.runtime.submit(TranscribeOpen(id="a", sample_rate=RATE))
        for index in range(1, 6):
            h.runtime.submit(Transcribe(id=f"b{index}", path=path))
        h.append("a", 0, 12 * UNIT)
        h.commit("a", 0)
        h.close_session("a")
        hold.set()
        h.wait_end("a")
        h.wait_for(lambda frames: len(h.of(Transcript)) == 6)
        kinds = [kind for kind, _ in backend.log]
        batches = [i for i, kind in enumerate(kinds) if kind == "batch"]
        assert len(batches) == 6
        last_batch = batches[-1]
        assert kinds[:last_batch].count("step") >= 5
        for earlier, later in pairwise(batches[1:]):
            assert "step" in kinds[earlier:later]
        assert [t.text for t in h.of(TranscriptTurn)] == [" ".join("w" * 12)]
    finally:
        hold.set()
        h.stop()


def test_frames_round_trip() -> None:
    ops: list[msgspec.Struct] = [
        TranscribeOpen(id="a", sample_rate=RATE, language="en", delay_ms=560),
        TranscribeAppend(id="a", seq=3, audio=pcm(UNIT)),
        TranscribeCommit(id="a", turn=1),
        TranscribeClose(id="a"),
    ]
    for op in ops:
        decoded = protocol.decode_op(protocol.encode_frame(op)[4:])
        assert decoded == op
    events: list[msgspec.Struct] = [
        TranscriptReady(
            id="a", sample_rate=RATE, delay_ms=560, incremental=True, max_pending_seconds=60.0
        ),
        TranscriptDelta(id="a", turn=0, text=" hello"),
        TranscriptTurn(
            id="a",
            turn=0,
            text="hello",
            language=None,
            duration_s=1.0,
            usage=AudioUsage(audio_seconds=1.0),
        ),
        TranscriptEnd(
            id="a",
            turns=1,
            usage=AudioUsage(audio_seconds=1.0),
            timing=ComputeTiming(queue_ms=1.0, compute_ms=2.0),
        ),
    ]
    for event in events:
        assert protocol.decode_event(protocol.encode_frame(event)[4:]) == event


@pytest.mark.parametrize(
    "payload",
    [
        b'{"op":"transcribe_open","id":"a"}',
        b'{"op":"transcribe_append","id":"a","seq":-1,"audio":""}',
        b'{"op":"transcribe_append","id":"a","audio":""}',
        b'{"op":"transcribe_commit","id":"a","turn":"x"}',
    ],
)
def test_malformed_live_ops_are_rejected_by_the_codec(payload: bytes) -> None:
    with pytest.raises(protocol.ProtocolError):
        protocol.decode_op(payload)
    assert protocol.peek_id(payload) == "a"


def test_request_rejected_hierarchy() -> None:
    assert issubclass(UnknownSession, RequestRejected)


def _options(*argv: str) -> ModalityOptions:
    parser = argparse.ArgumentParser()
    modality_options.add_arguments(parser)
    return modality_options.from_args(parser.parse_args(list(argv)))


def test_live_options_default_to_derived_and_come_from_the_command_line() -> None:
    options = _options()
    assert (options.live_max_sessions, options.live_max_pending_seconds) == (None, None)
    options = _options("--live-max-sessions", "3", "--live-max-pending-seconds", "45")
    assert (options.live_max_sessions, options.live_max_pending_seconds) == (3, 45.0)


@pytest.mark.parametrize("fields", [{"live_max_sessions": 0}, {"live_max_pending_seconds": 0.0}])
def test_live_options_must_be_positive(fields: dict[str, Any]) -> None:
    with pytest.raises(modality_options.OptionsError):
        ModalityOptions(**fields)

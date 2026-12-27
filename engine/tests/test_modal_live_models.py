"""Live transcription against real speech models through a real engine process.

Skipped unless SILICA_TEST_MODAL=1, the model folder exists under SILICA_MODELS_ROOT and the
single-speaker clips exist under SILICA_BENCH_DATA (16 kHz mono WAV files, `p1_daniel.wav` and
`p2_daniel.wav`). The audio is sent in 100 ms frames; the numbers each test measures are printed
(`pytest -s`) so that the defaults documented in docs/performance-notes.md can be checked.
"""

from __future__ import annotations

import base64
import re
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from harness import bench_data_dir
from test_modal_live import Client, _need

from silica_engine import log, protocol
from silica_engine.modalities.frames import (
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

pytestmark = pytest.mark.modal

RATE = 16000
FRAME = RATE // 10
CLIPS = ("p1_daniel", "p2_daniel")
# Active speech starts when a 20 ms window of the clip first holds this much RMS.
ONSET_RMS = 0.01
ONSET_WINDOW = RATE // 50
NEMOTRON = "nemotron-3.5-asr-streaming-0.6b-mlx"
PARAKEET = "parakeet-tdt-0.6b-v3"
# Generous bounds: the machine is shared, the point is a regression, not a benchmark.
MAX_BURST_RTF = 0.7
MAX_FINAL_LATENCY_S = 2.0
WAIT_S = 60.0


def _clip(name: str) -> np.ndarray:
    path = bench_data_dir() / f"{name}.wav"
    if not path.is_file():
        pytest.skip(f"clip not found: {path} (set SILICA_BENCH_DATA)")
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)


def _onset_s(samples: np.ndarray) -> float:
    scaled = samples / 32768.0
    for start in range(0, scaled.size - ONSET_WINDOW, ONSET_WINDOW):
        if np.sqrt(np.mean(scaled[start : start + ONSET_WINDOW] ** 2)) > ONSET_RMS:
            return start / RATE
    return 0.0


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = _words(reference), _words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, hyp_word in enumerate(hyp, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (ref_word != hyp_word)),
            )
    return row[-1] / max(1, len(ref))


def _pcm(samples: np.ndarray) -> str:
    return base64.b64encode(samples.astype("<i2").tobytes()).decode()


class Wire:
    """An engine connection read by a thread, so that every event is stamped when it arrives
    and not when the test gets round to reading it."""

    def __init__(self, engine: Client) -> None:
        self.engine = engine
        self.events: dict[str, list[tuple[float, Any]]] = {}
        self.bye = threading.Event()
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        while True:
            try:
                event = self.engine.read()
            except (OSError, protocol.ConnectionClosed, protocol.ProtocolError):
                return
            if isinstance(event, protocol.Bye):
                self.bye.set()
                return
            request_id = getattr(event, "id", None)
            if request_id is None:
                continue
            with self._cond:
                self.events.setdefault(request_id, []).append((time.perf_counter(), event))
                self._cond.notify_all()

    def send(self, op: Any) -> None:
        self.engine.send(op)

    def wait(self, request_id: str, kind: type) -> Any:
        """The first event of `kind` for the request (an `error` fails the test)."""

        def found() -> bool:
            return any(
                isinstance(e, kind | protocol.RequestError)
                for _, e in self.events.get(request_id, [])
            )

        with self._cond:
            assert self._cond.wait_for(found, WAIT_S), self.events.get(request_id)
            for _, event in self.events[request_id]:
                assert not isinstance(event, protocol.RequestError), event
                if isinstance(event, kind):
                    return event
        raise AssertionError("unreachable")

    def of(self, request_id: str, kind: type) -> list[tuple[float, Any]]:
        with self._cond:
            return [(t, e) for t, e in self.events.get(request_id, []) if isinstance(e, kind)]

    def close(self) -> int:
        self.engine.send(protocol.Shutdown())
        assert self.bye.wait(WAIT_S)
        return self.engine.process.wait(timeout=WAIT_S)


class Session:
    """One live session driven over the wire."""

    def __init__(self, wire: Wire, name: str, **open_fields: Any) -> None:
        self.wire = wire
        self.id = name
        self.seq = 0
        wire.send(TranscribeOpen(id=name, sample_rate=RATE, **open_fields))
        self.started = time.perf_counter()
        self.ready = wire.wait(name, TranscriptReady)

    def feed(self, samples: np.ndarray, *, paced: bool = False) -> None:
        """Send the audio in 100 ms frames; paced, each frame leaves when it has been spoken."""
        start = time.perf_counter()
        for offset in range(0, samples.size, FRAME):
            if paced:
                wait = start + (offset + FRAME) / RATE - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            self.wire.send(
                TranscribeAppend(
                    id=self.id, seq=self.seq, audio=_pcm(samples[offset : offset + FRAME])
                )
            )
            self.seq += 1

    def finish(self, turn: int = 0) -> tuple[float, TranscriptTurn, TranscriptEnd]:
        committed = time.perf_counter()
        self.wire.send(TranscribeCommit(id=self.id, turn=turn))
        self.wire.send(TranscribeClose(id=self.id))
        end = self.wire.wait(self.id, TranscriptEnd)
        turns = [e for _, e in self.wire.of(self.id, TranscriptTurn)]
        return committed, turns[turn], end

    def deltas(self) -> list[tuple[float, TranscriptDelta]]:
        return self.wire.of(self.id, TranscriptDelta)

    def wait_for_delta(self) -> None:
        self.wire.wait(self.id, TranscriptDelta)

    def turn_arrival(self, turn: int = 0) -> float:
        return self.wire.of(self.id, TranscriptTurn)[turn][0]


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("media")
    path.chmod(0o700)
    return path


def _engine(folder: str, media: Path) -> Iterator[Wire]:
    engine = Client(_need(folder), media)
    wire = Wire(engine)
    try:
        yield wire
        assert wire.close() == 0
    finally:
        engine.close()


@pytest.fixture(scope="module")
def nemotron(media: Path) -> Iterator[Wire]:
    yield from _engine(NEMOTRON, media)


@pytest.fixture(scope="module")
def parakeet(media: Path) -> Iterator[Wire]:
    yield from _engine(PARAKEET, media)


def _batch(wire: Wire, name: str, media: Path) -> str:
    """What the batch operation says of the same clip."""
    path = media / f"{name}.wav"
    path.write_bytes((bench_data_dir() / f"{name}.wav").read_bytes())
    request_id = f"batch-{name}"
    wire.send(Transcribe(id=request_id, path=str(path), language="en"))
    frame = wire.wait(request_id, Transcript)
    return str(frame.text)


def _live_caps(wire: Wire) -> dict[str, Any]:
    capabilities = wire.engine.ready.model.capabilities
    assert capabilities is not None
    assert "transcribe_open" in capabilities["operations"]
    live: dict[str, Any] = capabilities["asr"]["live"]
    return live


def test_nemotron_announces_incremental_live_transcription(nemotron: Wire) -> None:
    live = _live_caps(nemotron)
    assert live["incremental"] is True
    assert live["sample_rate"] == RATE
    assert live["delays_ms"] == [80, 320, 560, 1120]
    assert live["default_delay_ms"] in live["delays_ms"]
    assert live["max_sessions"] >= 1
    assert live["max_pending_seconds"] >= 30


@pytest.mark.parametrize("delay_ms", [320, 560, 1120])
def test_nemotron_streams_text_before_the_commit_and_matches_the_batch_text(
    nemotron: Wire, media: Path, delay_ms: int
) -> None:
    clips = [_clip(name) for name in CLIPS]
    references = [_batch(nemotron, name, media) for name in CLIPS]
    warm = Session(nemotron, f"warm-{delay_ms}", language="en", delay_ms=delay_ms)
    warm.feed(clips[0])
    warm.finish()

    audio = np.concatenate(clips)
    burst = Session(nemotron, f"burst-{delay_ms}", language="en", delay_ms=delay_ms)
    assert burst.ready.delay_ms == delay_ms
    assert burst.ready.incremental is True
    burst.feed(audio)
    burst.wait_for_delta()
    assert burst.deltas(), "no text arrived before the commit"
    _, turn, end = burst.finish()
    wall = time.perf_counter() - burst.started
    rtf = wall / (audio.size / RATE)
    assert "".join(d.text for _, d in burst.deltas()) == turn.text
    assert turn.revised is False
    assert turn.language == "en"
    assert turn.duration_s == pytest.approx(audio.size / RATE, abs=0.01)
    assert end.turns == 1
    assert end.usage.audio_seconds == pytest.approx(audio.size / RATE, abs=0.01)
    error = wer(" ".join(references), turn.text)

    paced = Session(nemotron, f"paced-{delay_ms}", language="en", delay_ms=delay_ms)
    paced.feed(clips[0], paced=True)
    assert paced.deltas(), "no text arrived before the commit"
    paced_committed, _, _ = paced.finish()
    first = paced.deltas()[0][0] - paced.started - _onset_s(clips[0])
    final_latency = paced.turn_arrival() - paced_committed
    log.get("live_models").info(
        "nemotron_live_measured",
        delay_ms=delay_ms,
        burst_rtf=round(rtf, 3),
        wer_vs_batch=round(error, 3),
        first_delta_s=round(first, 2),
        commit_to_turn_s=round(final_latency, 2),
    )
    assert error <= 0.1, (references, turn.text)
    assert rtf <= MAX_BURST_RTF
    assert first <= delay_ms / 1000 + 2.0
    assert final_latency <= MAX_FINAL_LATENCY_S


def test_nemotron_burst_of_turns_and_a_second_session(nemotron: Wire) -> None:
    clips = [_clip(name) for name in CLIPS]
    first = Session(nemotron, "turns", language="en")
    second = Session(nemotron, "other", language="en")
    for index, clip in enumerate(clips):
        first.feed(clip)
        nemotron.send(TranscribeCommit(id="turns", turn=index))
    second.feed(clips[1])
    nemotron.send(TranscribeClose(id="turns"))
    other = second.finish()[1]
    first.wire.wait("turns", TranscriptEnd)
    turns = [e for _, e in first.wire.of("turns", TranscriptTurn)]
    assert [t.turn for t in turns] == [0, 1]
    assert _words(turns[1].text) == _words(other.text)
    assert all(t.text for t in turns)


def test_parakeet_announces_re_transcription(parakeet: Wire) -> None:
    live = _live_caps(parakeet)
    assert live["incremental"] is False
    assert live["delays_ms"] == []
    assert live["default_delay_ms"] > 0


def test_parakeet_streams_by_re_transcription_and_matches_the_batch_text(
    parakeet: Wire, media: Path
) -> None:
    clips = [_clip(name) for name in CLIPS]
    references = [_batch(parakeet, name, media) for name in CLIPS]
    rows = []
    for name, clip, reference in zip(CLIPS, clips, references, strict=True):
        burst = Session(parakeet, f"burst-{name}")
        assert burst.ready.incremental is False
        burst.feed(clip)
        _, turn, _ = burst.finish()
        rtf = (time.perf_counter() - burst.started) / (clip.size / RATE)
        assert turn.text.startswith("".join(d.text for _, d in burst.deltas())) or turn.revised
        assert wer(reference, turn.text) <= 0.1, (reference, turn.text)

        paced = Session(parakeet, f"paced-{name}")
        paced.feed(clip, paced=True)
        assert paced.deltas(), "no text arrived before the commit"
        committed, paced_turn, _ = paced.finish()
        first = paced.deltas()[0][0] - paced.started - _onset_s(clip)
        latency = paced.turn_arrival() - committed
        rows.append((rtf, first, latency, wer(reference, paced_turn.text), paced_turn.revised))
        assert latency <= MAX_FINAL_LATENCY_S
    for rtf, first, latency, error, revised in rows:
        log.get("live_models").info(
            "parakeet_live_measured",
            burst_rtf=round(rtf, 3),
            first_delta_s=round(first, 2),
            commit_to_turn_s=round(latency, 2),
            wer_vs_batch=round(error, 3),
            revised=revised,
        )
    assert max(r[0] for r in rows) <= MAX_BURST_RTF

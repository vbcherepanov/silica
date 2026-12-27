"""The Nemotron live session around a fake of mlx-audio's streaming session."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from silica_engine.modalities.asr_backends import NemotronBackend
from silica_engine.modalities.live import LiveOptions
from silica_engine.modalities.live_backends import (
    DECODE_BUDGET,
    NemotronLiveBackend,
    NemotronLiveSession,
    live_backend_for,
)
from silica_engine.modalities.live_features import (
    LiveBackendInfo,
    nemotron_info,
    streaming_delays,
)

RATE = 16000
VOCABULARY = ["<unk>", "▁hello", "▁world", "<en-US>", "<de-DE>"]


class FakeStream:
    """Consumes queued samples a chunk per `step`, saying the next scripted piece each time."""

    def __init__(self, script: list[list[str]], last_token: int = 0) -> None:
        self._queued = 0
        self._encoded: deque[int] = deque()
        self._last_token = last_token
        self._closed = False
        self.done = False
        self.script = deque(script)
        self.budgets: list[int] = []
        self.cancelled = 0
        self.resets = 0

    def feed(self, samples: np.ndarray) -> None:
        if self._queued + samples.size > 30 * RATE:
            raise BufferError("queue exceeds 30 seconds")
        self._queued += samples.size

    def close(self) -> None:
        self._closed = True

    def step(self, *, max_decode_tokens: int = 4) -> list[str]:
        self.budgets.append(max_decode_tokens)
        if self._queued:
            self._encoded.append(self._queued)
            self._queued = 0
        out = self.script.popleft() if self.script else []
        if self._closed and not self._queued:
            self._encoded.clear()
            self.done = True
        return out

    def reset(self) -> None:
        self.resets += 1
        self.done = False
        self._closed = False
        self._queued = 0
        self._encoded.clear()

    def cancel(self) -> None:
        self.cancelled += 1


def live(script: list[list[str]], declared: str | None = None, last_token: int = 0) -> Any:
    model = SimpleNamespace(vocabulary=VOCABULARY)
    return NemotronLiveSession(model, FakeStream(script, last_token), RATE, declared)


def test_room_is_what_is_left_of_the_models_queue() -> None:
    session = live([])
    assert session.room_samples() == 30 * RATE
    session.feed(np.zeros(RATE, dtype=np.float32))
    assert session.room_samples() == 29 * RATE
    session.step()
    assert session.room_samples() == 30 * RATE


def test_it_has_work_while_audio_is_queued_or_encoded_or_the_turn_is_ending() -> None:
    session = live([])
    assert not session.has_work()
    session.feed(np.zeros(RATE, dtype=np.float32))
    assert session.has_work()
    session._session._queued = 0
    assert not session.has_work()
    session._session._encoded.append(1)
    assert session.has_work()
    session._session._encoded.clear()
    session.finish()
    assert session.has_work()
    session.step()
    assert session.turn_done
    assert not session.has_work()


def test_steps_spend_the_decode_budget_and_return_pieces_without_trailing_blanks() -> None:
    session = live([[" hello", " "], [" ", " world "], ["!"]])
    assert session.step() == [" hello"]
    assert session.step() == [" world"]
    assert session.step() == [" !"]
    assert session._session.budgets[:2] == [DECODE_BUDGET, DECODE_BUDGET]


def test_held_whitespace_is_not_doubled_and_the_text_is_the_pieces() -> None:
    session = live([[" hello "], [" world"]])
    pieces = session.step() + session.step()
    assert pieces == [" hello", " world"]
    assert session.turn_text == " hello world"


def test_a_finished_turn_reports_its_language_from_the_tag_the_model_ended_on() -> None:
    pytest.importorskip("mlx_audio")
    session = live([[" hello"]], last_token=VOCABULARY.index("<de-DE>"))
    session.feed(np.zeros(RATE, dtype=np.float32))
    session.finish()
    session.step()
    assert session.turn_done
    assert session.language == "de"


def test_without_a_tag_the_language_stays_what_was_declared() -> None:
    pytest.importorskip("mlx_audio")
    session = live([[" hello"]], declared="en", last_token=VOCABULARY.index("▁hello"))
    session.finish()
    session.step()
    assert session.language == "en"
    assert live([[" hello"]]).language is None


def test_start_turn_resets_the_model_and_the_turn() -> None:
    session = live([[" hello"], [" world"]], declared="en")
    session.finish()
    session.step()
    assert session.turn_done
    session.start_turn()
    assert session._session.resets == 1
    assert (session.turn_text, session.turn_done, session.has_work()) == ("", False, False)
    assert session.language == "en"


def test_release_cancels_the_model_session() -> None:
    session = live([])
    session.release()
    assert session._session.cancelled == 1


def test_a_session_of_another_mlx_audio_layout_is_refused() -> None:
    model = SimpleNamespace(vocabulary=VOCABULARY)
    with pytest.raises(RuntimeError, match="_queued"):
        NemotronLiveSession(model, SimpleNamespace(_encoded=[], _last_token=0), RATE, None)


def test_the_backend_opens_a_session_with_the_prompt_key_and_the_delay() -> None:
    created: list[dict[str, Any]] = []

    class Model:
        vocabulary = VOCABULARY
        preprocessor_config = SimpleNamespace(sample_rate=RATE)

        def create_streaming_session(self, **kwargs: Any) -> FakeStream:
            created.append(kwargs)
            return FakeStream([])

    backend = NemotronBackend.__new__(NemotronBackend)
    backend._model = Model()  # type: ignore[assignment]
    backend._keys = {"en": "en-US", "de": "de-DE"}
    backend._default = "auto"
    info = LiveBackendInfo(True, (320, 560), 560)
    live_backend = live_backend_for(backend, info)
    assert isinstance(live_backend, NemotronLiveBackend)
    live_backend.open_live(LiveOptions("de", 320), lambda: None, lambda: 1)
    live_backend.open_live(LiveOptions(None, 560), lambda: None, lambda: 1)
    assert created == [
        {"language": "de-DE", "transcription_delay_ms": 320},
        {"language": None, "transcription_delay_ms": 560},
    ]
    live_backend.warm_up_live()
    assert created[-1] == {"language": None, "transcription_delay_ms": 560}


def test_delays_come_from_the_right_contexts_of_the_checkpoint() -> None:
    assert streaming_delays([[56, 3], [56, 0], [56, 6], [56, 13]]) == (80, 320, 560, 1120)
    info = nemotron_info(
        {"att_context_style": "chunked_limited", "att_context_size": [[56, 3], [56, 13]]}
    )
    assert info == LiveBackendInfo(True, (320, 1120), 1120)
    other = nemotron_info({"att_context_style": "chunked_limited_with_rc", "att_context_size": []})
    assert not other.incremental
    assert other.delays_ms == ()
    assert not nemotron_info({"att_context_style": "chunked_limited"}).incremental

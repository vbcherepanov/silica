"""Wire shapes of the modality frames, exactly as docs/wire-protocol.md shows them."""

from __future__ import annotations

import json
from typing import Any

import msgspec
import pytest

from silica_engine import protocol
from silica_engine.modalities.frames import (
    AudioChunk,
    AudioEnd,
    AudioStart,
    Cancelled,
    ComputeTiming,
    Embed,
    Embeddings,
    PromptUsage,
    Rerank,
    Scores,
    Segment,
    Speak,
    Transcribe,
    Transcript,
)
from silica_engine.server import RequestReader


def _decode(raw: dict[str, Any]) -> Any:
    return protocol.decode_op(json.dumps(raw).encode())


def test_embed_op_defaults_and_fields() -> None:
    assert _decode({"op": "embed", "id": "e1", "input": ["a", "b"]}) == Embed(
        id="e1", input=["a", "b"]
    )
    op = _decode(
        {
            "op": "embed",
            "id": "e1",
            "input": ["a"],
            "dimensions": 256,
            "instruction": "task",
            "truncate": True,
            "future_field": 1,
        }
    )
    assert (op.dimensions, op.instruction, op.truncate) == (256, "task", True)


def test_other_ops_decode() -> None:
    assert _decode({"op": "rerank", "id": "r", "query": "q", "documents": ["d"]}) == Rerank(
        id="r", query="q", documents=["d"]
    )
    assert _decode({"op": "transcribe", "id": "a", "path": "/m/x.wav"}) == Transcribe(
        id="a", path="/m/x.wav"
    )
    speak = _decode({"op": "speak", "id": "s", "text": "hi"})
    assert speak == Speak(id="s", text="hi", stream=False, format="wav")
    assert (speak.voice, speak.speed, speak.language) == (None, None, None)


def test_a_wrongly_typed_field_is_a_protocol_error_that_names_the_request() -> None:
    payload = b'{"op":"embed","id":"e9","input":"text"}'
    with pytest.raises(protocol.ProtocolError):
        protocol.decode_op(payload)
    assert protocol.peek_id(payload) == "e9"


def _wire(event: msgspec.Struct) -> dict[str, Any]:
    return json.loads(protocol.encode_frame(event)[4:])


def test_result_events_have_the_documented_names() -> None:
    timing = ComputeTiming(queue_ms=0.4, compute_ms=18.2)
    assert _wire(
        Embeddings(
            id="e1",
            count=2,
            dimensions=4,
            data="AAAA",
            usage=PromptUsage(prompt_tokens=23),
            timing=timing,
        )
    ) == {
        "ev": "embeddings",
        "id": "e1",
        "count": 2,
        "dimensions": 4,
        "data": "AAAA",
        "usage": {"prompt_tokens": 23},
        "timing": {"queue_ms": 0.4, "compute_ms": 18.2},
        "encoding": "float32le_base64",
    }
    assert (
        _wire(Scores(id="r", scores=[0.9], usage=PromptUsage(prompt_tokens=9), timing=timing))["ev"]
        == "scores"
    )
    transcript = _wire(
        Transcript(
            id="a",
            text="Hi.",
            language=None,
            duration_s=1.0,
            segments=[Segment(start=0.0, end=1.0, text="Hi.")],
            timing=timing,
        )
    )
    assert transcript["ev"] == "transcript"
    assert transcript["language"] is None
    assert transcript["segments"] == [{"start": 0.0, "end": 1.0, "text": "Hi.", "words": None}]
    assert _wire(Cancelled(id="x")) == {"ev": "cancelled", "id": "x"}


def test_audio_events_have_the_documented_names() -> None:
    assert _wire(AudioStart(id="s", path="/m/a.pcm", sample_rate=24000)) == {
        "ev": "audio_start",
        "id": "s",
        "path": "/m/a.pcm",
        "sample_rate": 24000,
        "channels": 1,
        "sample_format": "pcm_s16le",
    }
    assert _wire(AudioChunk(id="s", seq=0, offset=0, length=480, samples=240)) == {
        "ev": "audio_chunk",
        "id": "s",
        "seq": 0,
        "offset": 0,
        "length": 480,
        "samples": 240,
    }
    end = _wire(
        AudioEnd(
            id="s",
            path="/m/a.wav",
            format="wav",
            sample_rate=24000,
            samples=240,
            bytes=524,
            duration_s=0.01,
            chars=2,
            timing=ComputeTiming(queue_ms=0.0, compute_ms=3.0),
            rtf=0.3,
        )
    )
    assert set(end) == {
        "ev", "id", "path", "format", "sample_rate", "samples", "bytes", "duration_s", "chars",
        "timing", "rtf",
    }  # fmt: skip


def test_events_round_trip_through_the_decoder() -> None:
    event = Cancelled(id="x")
    assert protocol.decode_event(protocol.encode_frame(event)[4:]) == event


def test_ready_announces_kind_and_capabilities_and_old_engines_read_as_chat() -> None:
    info = protocol.ModelInfo(
        path="/m",
        max_model_len=8192,
        model_bytes=1,
        kv_bytes_per_token=0,
        vocab_size=0,
        has_chat_template=False,
        has_thinking=False,
        has_tool_calling=False,
        kind="embedding",
        capabilities={"operations": ["embed"]},
    )
    wire = _wire(
        protocol.Ready(
            engine_version="1",
            mlx_version="1",
            mlx_lm_version="1",
            model=info,
            limits=protocol.Limits(
                memory_limit_bytes=1, kv_budget_bytes=1, max_num_seqs=1, max_lanes=1
            ),
            load_ms=1.0,
        )
    )
    assert wire["model"]["kind"] == "embedding"
    assert wire["model"]["capabilities"] == {"operations": ["embed"]}
    legacy = {k: v for k, v in wire["model"].items() if k not in ("kind", "capabilities")}
    decoded = msgspec.convert(legacy, protocol.ModelInfo)
    assert (decoded.kind, decoded.capabilities) == ("chat", None)


def test_stats_modality_is_null_for_chat_and_an_object_otherwise() -> None:
    assert _wire(protocol.Stats())["modality"] is None
    assert _wire(protocol.Stats(modality={"kind": "tts"}))["modality"] == {"kind": "tts"}


def test_accepted_may_report_image_tokens() -> None:
    assert _wire(protocol.Accepted(id="g", prompt_tokens=5))["image_tokens"] is None
    assert _wire(protocol.Accepted(id="g", prompt_tokens=5, image_tokens=3))["image_tokens"] == 3


class _Outbox:
    def __init__(self) -> None:
        self.sent: list[msgspec.Struct] = []

    def send(self, message: msgspec.Struct) -> None:
        self.sent.append(message)


def test_a_chat_engine_refuses_modality_ops() -> None:
    outbox = _Outbox()
    reader = RequestReader(
        conn=None,  # type: ignore[arg-type]
        outbox=outbox,  # type: ignore[arg-type]
        scheduler=None,  # type: ignore[arg-type]
        prompts=None,  # type: ignore[arg-type]
        samplers=None,  # type: ignore[arg-type]
        max_waiting=1,
        max_tokens_alone=1,
    )
    for op in (
        Embed(id="1", input=["x"]),
        Rerank(id="2", query="q", documents=["d"]),
        Transcribe(id="3", path="/m/x.wav"),
        Speak(id="4", text="hi"),
    ):
        assert reader._dispatch(protocol.encode_frame(op)[4:]) is True
    assert [(e.id, e.code, e.status) for e in outbox.sent] == [  # type: ignore[attr-defined]
        (str(i), "unsupported_modality", 400) for i in range(1, 5)
    ]

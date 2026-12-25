from __future__ import annotations

import socket
import struct
import threading
from collections.abc import Iterator

import msgspec
import pytest

from silica_engine import protocol
from silica_engine.protocol import (
    Accepted,
    Bye,
    Cancel,
    ConnectionClosed,
    Delta,
    DeltaError,
    Detokenize,
    Fatal,
    Generate,
    Limits,
    ModelInfo,
    ProtocolError,
    Ready,
    RequestError,
    Result,
    Sampling,
    Shutdown,
    Stats,
    Step,
    Timing,
    Tokenize,
    TokenLogprob,
    ToolCall,
    TopLogprob,
    Usage,
    decode_event,
    decode_op,
    encode_frame,
    peek_id,
    read_frame,
)


def _payload(frame: bytes) -> bytes:
    (length,) = struct.unpack(">I", frame[:4])
    assert length == len(frame) - 4
    return frame[4:]


def _ready() -> Ready:
    return Ready(
        engine_version="0.1.0",
        mlx_version="0.30",
        mlx_lm_version="0.32",
        model=ModelInfo(
            path="/m",
            max_model_len=4096,
            model_bytes=10,
            kv_bytes_per_token=2,
            vocab_size=100,
            has_chat_template=True,
            has_thinking=False,
            has_tool_calling=True,
        ),
        limits=Limits(memory_limit_bytes=1, kv_budget_bytes=2, max_num_seqs=3, max_lanes=4),
        load_ms=12.5,
    )


OPS = [
    Generate(
        id="g1",
        kind="chat",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "f"}}],
        max_tokens=16,
        sampling=Sampling(temperature=0.5, top_k=4, logit_bias={"5": 1.5}, seed=7),
        stop=["END"],
        logprobs=True,
        top_logprobs=3,
        chat_template_kwargs={"enable_thinking": False},
        add_generation_prompt=False,
        continue_final_message=True,
        echo=True,
        priority=2,
    ),
    Generate(id="g2", kind="completion", prompt="once upon"),
    Generate(id="g3", kind="completion", prompt=[1, 2, 3]),
    Cancel(id="c1"),
    Tokenize(id="t1", text="hello", add_special_tokens=False),
    Tokenize(id="t2", messages=[{"role": "user", "content": "x"}], add_generation_prompt=False),
    Detokenize(id="d1", tokens=[1, 2, 3]),
    Shutdown(),
]

EVENTS = [
    _ready(),
    Accepted(id="a", prompt_tokens=9),
    RequestError(id="e", code="invalid_request", status=400, message="bad"),
    Step(
        d=[
            Delta(id="a", t="hi", n=1),
            Delta(
                id="b",
                c="reasoning",
                t="hm",
                n=2,
                lp=[TokenLogprob(t="hm", id=3, l=-0.5, top=[TopLogprob(t="hm", id=3, l=-0.5)])],
                fin="stop",
                usage=Usage(prompt_tokens=1, completion_tokens=2, cached_tokens=0),
                timing=Timing(queue_ms=1.0, prefill_ms=2.0, decode_ms=3.0),
                tool_calls=[ToolCall(name="f", arguments="{}")],
                err=DeltaError(code="internal", message="boom"),
            ),
        ]
    ),
    Result(id="r", tokens=[1, 2]),
    Result(id="r", count=2, max_model_len=10),
    Result(id="r", text="abc"),
    Stats(running=1, waiting=2, last_step_ms=1.5),
    Bye(),
    Fatal(message="dead"),
]


@pytest.mark.parametrize("op", OPS, ids=lambda o: type(o).__name__ + getattr(o, "id", ""))
def test_op_round_trip(op: protocol.Op) -> None:
    assert decode_op(_payload(encode_frame(op))) == op


@pytest.mark.parametrize("event", EVENTS, ids=lambda e: type(e).__name__)
def test_event_round_trip(event: protocol.Event) -> None:
    assert decode_event(_payload(encode_frame(event))) == event


def test_frame_carries_big_endian_length_prefix() -> None:
    frame = encode_frame(Cancel(id="x"))
    assert frame[:4] == struct.pack(">I", len(frame) - 4)
    assert msgspec.json.decode(frame[4:]) == {"op": "cancel", "id": "x"}


def test_tag_fields_on_the_wire() -> None:
    assert msgspec.json.decode(_payload(encode_frame(Bye()))) == {"ev": "bye"}
    assert msgspec.json.decode(_payload(encode_frame(Shutdown()))) == {"op": "shutdown"}


def test_defaults_are_omitted_where_declared() -> None:
    step = msgspec.json.decode(_payload(encode_frame(Step(d=[Delta(id="a", t="x", n=1)]))))
    assert step == {"ev": "step", "d": [{"id": "a", "t": "x", "n": 1}]}
    result = msgspec.json.decode(_payload(encode_frame(Result(id="r", count=2))))
    assert result == {"ev": "result", "id": "r", "count": 2}
    op = msgspec.json.decode(
        _payload(encode_frame(Generate(id="1", kind="chat", sampling=Sampling(seed=1))))
    )
    assert op["sampling"] == {"seed": 1}


@pytest.mark.parametrize(
    ("raw", "expected_type"),
    [
        (b'{"op":"generate","id":"1","kind":"chat"}', Generate),
        (b'{"op":"cancel","id":"1"}', Cancel),
        (b'{"op":"tokenize","id":"1","text":"a"}', Tokenize),
        (b'{"op":"detokenize","id":"1","tokens":[1]}', Detokenize),
        (b'{"op":"shutdown"}', Shutdown),
    ],
)
def test_tagged_union_selects_op_type(raw: bytes, expected_type: type) -> None:
    assert type(decode_op(raw)) is expected_type


@pytest.mark.parametrize(
    ("raw", "expected_type"),
    [
        (b'{"ev":"accepted","id":"1","prompt_tokens":3}', Accepted),
        (b'{"ev":"error","id":"1","code":"c","status":400,"message":"m"}', RequestError),
        (b'{"ev":"step","d":[]}', Step),
        (b'{"ev":"result","id":"1"}', Result),
        (b'{"ev":"stats"}', Stats),
        (b'{"ev":"bye"}', Bye),
        (b'{"ev":"fatal","message":"m"}', Fatal),
    ],
)
def test_tagged_union_selects_event_type(raw: bytes, expected_type: type) -> None:
    assert type(decode_event(raw)) is expected_type


@pytest.mark.parametrize("budget", [0, 1, 32768])
def test_thinking_budget_is_an_optional_count_of_tokens(budget: int) -> None:
    raw = b'{"op":"generate","id":"1","kind":"chat","thinking_budget":%d}' % budget
    op = decode_op(raw)
    assert isinstance(op, Generate)
    assert op.thinking_budget == budget
    again = decode_op(msgspec.json.encode(op))
    assert isinstance(again, Generate)
    assert again.thinking_budget == budget


@pytest.mark.parametrize("word", ["auto", "off"])
def test_thinking_budget_takes_the_words_auto_and_off(word: str) -> None:
    raw = b'{"op":"generate","id":"1","kind":"chat","thinking_budget":"%s"}' % word.encode()
    op = decode_op(raw)
    assert isinstance(op, Generate)
    assert op.thinking_budget == word
    again = decode_op(msgspec.json.encode(op))
    assert isinstance(again, Generate)
    assert again.thinking_budget == word


def test_usage_carries_the_reasoning_numbers() -> None:
    plain = msgspec.json.decode(
        msgspec.json.encode(Usage(prompt_tokens=1, completion_tokens=2, cached_tokens=0))
    )
    assert plain["reasoning_tokens"] == 0
    assert plain["thinking_budget"] is None
    assert plain["thinking_budget_auto"] is False
    assert plain["thinking_cut"] is False
    cut = Usage(
        prompt_tokens=1,
        completion_tokens=9,
        cached_tokens=0,
        reasoning_tokens=5,
        thinking_budget=4,
        thinking_budget_auto=True,
        thinking_cut=True,
    )
    assert msgspec.json.decode(msgspec.json.encode(cut), type=Usage) == cut


def test_generate_defaults() -> None:
    op = decode_op(b'{"op":"generate","id":"1","kind":"chat"}')
    assert isinstance(op, Generate)
    assert op.add_generation_prompt is True
    assert op.continue_final_message is False
    assert op.echo is False
    assert op.logprobs is False
    assert op.priority == 0
    assert op.messages is None
    assert op.sampling is None
    assert op.thinking_budget is None


@pytest.mark.parametrize(
    "raw",
    [
        b'{"op":"explode","id":"1"}',
        b'{"id":"1"}',
        b"not json",
        b"",
        b"[1, 2]",
        b'{"op":"cancel"}',
        b'{"op":"cancel","id":5}',
        b'{"op":"generate","id":"1","kind":"chat","max_tokens":"ten"}',
        b'{"op":"generate","id":"1","kind":"chat","thinking_budget":-1}',
        b'{"op":"generate","id":"1","kind":"chat","thinking_budget":"long"}',
        b'{"op":"generate","id":"1","kind":"chat","thinking_budget":1.5}',
        b'{"op":"generate","id":"1","kind":"chat","sampling":{"temperature":"hot"}}',
        b'{"op":"generate","id":"1","kind":"chat","prompt":{"a":1}}',
        b'{"op":"detokenize","id":"1","tokens":["a"]}',
        b'{"op":"generate","id":"1","kind":"chat"',
    ],
)
def test_invalid_op_raises_protocol_error(raw: bytes) -> None:
    with pytest.raises(ProtocolError, match="invalid op"):
        decode_op(raw)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"ev":"nope"}',
        b"garbage",
        b'{"ev":"accepted","id":"1","prompt_tokens":"x"}',
        b'{"ev":"fatal"}',
    ],
)
def test_invalid_event_raises_protocol_error(raw: bytes) -> None:
    with pytest.raises(ProtocolError, match="invalid event"):
        decode_event(raw)


def test_ops_are_not_valid_events_and_vice_versa() -> None:
    with pytest.raises(ProtocolError):
        decode_event(_payload(encode_frame(Cancel(id="x"))))
    with pytest.raises(ProtocolError):
        decode_op(_payload(encode_frame(Bye())))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b'{"op":"generate","id":"abc","max_tokens":"bad"}', "abc"),
        (b'{"op":"cancel","id":"x"}', "x"),
        (b'{"op":"cancel"}', None),
        (b'{"id":7}', None),
        (b"[]", None),
        (b'"str"', None),
        (b"not json", None),
        (b"", None),
    ],
)
def test_peek_id(raw: bytes, expected: str | None) -> None:
    assert peek_id(raw) == expected


def test_encode_frame_rejects_oversize_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocol, "MAX_FRAME_BYTES", 16)
    with pytest.raises(ProtocolError, match="exceeds"):
        encode_frame(Detokenize(id="x", tokens=list(range(100))))


# --- read_frame ---------------------------------------------------------------------------


@pytest.fixture
def pair() -> Iterator[tuple[socket.socket, socket.socket]]:
    left, right = socket.socketpair()
    left.settimeout(5)
    right.settimeout(5)
    try:
        yield left, right
    finally:
        left.close()
        right.close()


def test_read_frame_round_trip(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.sendall(encode_frame(Cancel(id="z")))
    assert decode_op(read_frame(reader)) == Cancel(id="z")


def test_read_frame_consecutive_frames(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.sendall(encode_frame(Cancel(id="1")) + encode_frame(Cancel(id="2")))
    assert decode_op(read_frame(reader)) == Cancel(id="1")
    assert decode_op(read_frame(reader)) == Cancel(id="2")


def test_read_frame_reassembles_partial_reads(
    pair: tuple[socket.socket, socket.socket],
) -> None:
    writer, reader = pair
    frame = encode_frame(Detokenize(id="big", tokens=list(range(500))))

    def dribble() -> None:
        for start in range(0, len(frame), 3):
            writer.sendall(frame[start : start + 3])

    thread = threading.Thread(target=dribble)
    thread.start()
    try:
        assert decode_op(read_frame(reader)) == Detokenize(id="big", tokens=list(range(500)))
    finally:
        thread.join()


def test_read_frame_empty_payload(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.sendall(struct.pack(">I", 0))
    assert read_frame(reader) == b""


def test_read_frame_rejects_oversize_length(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.sendall(struct.pack(">I", protocol.MAX_FRAME_BYTES + 1))
    with pytest.raises(ProtocolError, match="exceeds"):
        read_frame(reader)


def test_read_frame_accepts_length_at_the_cap(
    pair: tuple[socket.socket, socket.socket], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol, "MAX_FRAME_BYTES", 8)
    writer, reader = pair
    writer.sendall(struct.pack(">I", 8) + b"12345678")
    assert read_frame(reader) == b"12345678"


def test_read_frame_peer_closed_before_header(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.close()
    with pytest.raises(ConnectionClosed):
        read_frame(reader)


def test_read_frame_peer_closed_mid_header(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.sendall(b"\x00\x00")
    writer.close()
    with pytest.raises(ConnectionClosed):
        read_frame(reader)


def test_read_frame_peer_closed_mid_payload(pair: tuple[socket.socket, socket.socket]) -> None:
    writer, reader = pair
    writer.sendall(struct.pack(">I", 10) + b"abc")
    writer.close()
    with pytest.raises(ConnectionClosed):
        read_frame(reader)

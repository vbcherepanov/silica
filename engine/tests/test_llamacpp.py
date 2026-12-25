"""GGUF chat through llama.cpp: metadata, request translation, streaming, supervision."""

# ruff: noqa: PT018 - compound asserts keep the table-like checks on one line

from __future__ import annotations

import stat
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import structlog

from silica_engine.config import EngineConfig
from silica_engine.errors import (
    ContextLengthExceeded,
    InvalidRequest,
    Overloaded,
    RequestRejected,
    TemplateError,
)
from silica_engine.jail import JailError
from silica_engine.llamacpp import binary, entry, gguf, translate
from silica_engine.llamacpp.client import ServerError
from silica_engine.llamacpp.entry import GgufFolderError, plan_context, server_arguments
from silica_engine.llamacpp.service import LlamaService
from silica_engine.modalities import probe
from silica_engine.modalities.capabilities import chat_capabilities
from silica_engine.modalities.options import ModalityOptions
from silica_engine.protocol import (
    Accepted,
    Cancel,
    Delta,
    Detokenize,
    Generate,
    RequestError,
    Result,
    Sampling,
    Stats,
    Step,
    Tokenize,
)

STRING, UINT32, UINT64, ARRAY, FLOAT32 = 8, 4, 10, 9, 6


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _pair(key: str, kind: int, payload: bytes) -> bytes:
    return _string(key) + struct.pack("<I", kind) + payload


def write_gguf(path: Path, meta: dict[str, Any], vocab: int = 100) -> None:
    pairs = []
    for key, value in meta.items():
        if isinstance(value, str):
            pairs.append(_pair(key, STRING, _string(value)))
        elif isinstance(value, float):
            pairs.append(_pair(key, FLOAT32, struct.pack("<f", value)))
        elif isinstance(value, list):
            body = struct.pack("<IQ", UINT32, len(value)) + b"".join(
                struct.pack("<I", v) for v in value
            )
            pairs.append(_pair(key, ARRAY, body))
        else:
            pairs.append(_pair(key, UINT32, struct.pack("<I", value)))
    tokens = struct.pack("<IQ", STRING, vocab) + b"".join(_string(f"t{i}") for i in range(vocab))
    pairs.append(_pair("tokenizer.ggml.tokens", ARRAY, tokens))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + b"".join(pairs))


DENSE = {
    "general.architecture": "qwen3",
    "general.name": "Tiny",
    "qwen3.block_count": 4,
    "qwen3.context_length": 8192,
    "qwen3.embedding_length": 64,
    "qwen3.attention.head_count": 8,
    "qwen3.attention.head_count_kv": 2,
    "qwen3.attention.key_length": 16,
    "qwen3.attention.value_length": 16,
    "tokenizer.chat_template": "{% if tools %}x{% endif %}<think>",
    "general.sampling.top_k": 20,
}
HYBRID = {
    "general.architecture": "qwen35moe",
    "qwen35moe.block_count": 8,
    "qwen35moe.context_length": 4096,
    "qwen35moe.embedding_length": 64,
    "qwen35moe.attention.head_count": 8,
    "qwen35moe.attention.head_count_kv": 2,
    "qwen35moe.attention.key_length": 16,
    "qwen35moe.full_attention_interval": 4,
    "qwen35moe.ssm.inner_size": 32,
    "qwen35moe.ssm.state_size": 8,
    "qwen35moe.ssm.group_count": 2,
    "qwen35moe.ssm.conv_kernel": 4,
}


def test_dense_model_metadata(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    write_gguf(path, DENSE, vocab=300)
    info = gguf.read_info(path)
    assert (info.architecture, info.name, info.context_length) == ("qwen3", "Tiny", 8192)
    assert info.vocab_size == 300
    assert info.kv_bytes_per_token == 4 * 2 * (16 + 16) * 2
    assert info.state_bytes_per_seq == 0
    assert info.has_chat_template and info.has_thinking and info.has_tool_calling
    assert info.sampling == {"top_k": 20.0}


def test_hybrid_model_keeps_kv_only_for_attention_layers(tmp_path: Path) -> None:
    path = tmp_path / "h.gguf"
    write_gguf(path, HYBRID)
    info = gguf.read_info(path)
    assert info.kv_bytes_per_token == 2 * 2 * (16 + 16) * 2
    per_layer = (32 * 8 + 3 * (32 + 2 * 2 * 8)) * 4
    assert info.state_bytes_per_seq == 6 * per_layer


def test_not_a_gguf(tmp_path: Path) -> None:
    path = tmp_path / "x.gguf"
    path.write_bytes(b"nope")
    with pytest.raises(gguf.GgufError):
        gguf.read_info(path)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _string("k"))
    with pytest.raises(gguf.GgufError, match="ends"):
        gguf.read_info(path)


def test_weights_file_selection(tmp_path: Path) -> None:
    with pytest.raises(GgufFolderError, match=r"no \.gguf"):
        gguf.gguf_weights(tmp_path)
    (tmp_path / "mmproj-f16.gguf").write_bytes(b"x")
    (tmp_path / "model.gguf").write_bytes(b"x")
    assert gguf.gguf_weights(tmp_path).name == "model.gguf"
    (tmp_path / "other.gguf").write_bytes(b"x")
    with pytest.raises(GgufFolderError, match="keep one"):
        gguf.gguf_weights(tmp_path)
    (tmp_path / "big-00002-of-00002.gguf").write_bytes(b"x")
    (tmp_path / "big-00001-of-00002.gguf").write_bytes(b"x")
    assert gguf.gguf_weights(tmp_path).name == "big-00001-of-00002.gguf"


def config(tmp_path: Path, **changes: Any) -> EngineConfig:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "m.gguf").write_bytes(b"x")
    return EngineConfig(model=model, socket=tmp_path / "e.sock", **changes)


def test_context_plan_follows_the_documented_budget(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    write_gguf(path, DENSE)
    info = gguf.read_info(path)
    cfg = config(tmp_path, max_num_seqs=4, kv_budget_bytes=4 * 8192 * info.kv_bytes_per_token)
    plan = plan_context(info, cfg, memory_limit=1 << 40)
    assert plan.slots == 4
    assert plan.context_tokens == 4 * 8192
    assert plan.max_model_len == 8192
    tight = plan_context(info, config(tmp_path, max_num_seqs=2, max_model_len=2048), 1 << 40)
    assert tight.max_model_len == 2048
    assert tight.context_tokens % 256 == 0
    with pytest.raises(GgufFolderError, match="KV budget"):
        plan_context(info, config(tmp_path, kv_budget_bytes=info.kv_bytes_per_token), 1 << 40)


def test_server_arguments_batch_and_stay_on_a_unix_socket(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    write_gguf(path, DENSE)
    cfg = config(tmp_path, max_num_seqs=3)
    plan = plan_context(gguf.read_info(path), cfg, 1 << 40)
    args = server_arguments(Path("/bin/llama-server"), path, tmp_path / "s.sock", plan, cfg)
    flags = dict(zip(args[1::2], args[2::2], strict=False))
    assert flags["--parallel"] == "3"
    assert flags["--host"].endswith(".sock")
    assert "--kv-unified" in args and "--cont-batching" in args
    assert flags["--ctx-size"] == str(plan.context_tokens)


# --- translation ---------------------------------------------------------------------------------


def test_sampling_fields_only_carry_what_was_set() -> None:
    assert translate.sampling_fields(None) == {}
    fields = translate.sampling_fields(
        Sampling(temperature=0.0, top_k=5, repetition_penalty=1.1, logit_bias={"7": -100.0}, seed=3)
    )
    assert fields == {
        "temperature": 0.0,
        "top_k": 5,
        "repeat_penalty": 1.1,
        "seed": 3,
        "logit_bias": [[7, -100.0]],
    }


def test_chat_body_merges_template_arguments_and_logprobs() -> None:
    op = Generate(
        id="a",
        kind="chat",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function"}],
        stop=["END"],
        logprobs=True,
        top_logprobs=3,
        chat_template_kwargs={"enable_thinking": False},
    )
    body = translate.chat_body(op, 64, {"enable_thinking": True, "x": 1})
    assert body["stream"] is True and body["max_tokens"] == 64
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "x": 1}
    assert body["stop"] == ["END"] and body["tools"] == [{"type": "function"}]
    assert (body["logprobs"], body["top_logprobs"]) == (True, 3)
    assert body["stream_options"] == {"include_usage": True}


def test_the_thinking_budget_goes_to_llama_server_as_its_own_field() -> None:
    op = Generate(id="a", kind="chat", messages=[{"role": "user", "content": "hi"}])
    assert "thinking_budget_tokens" not in translate.chat_body(op, 8, {})
    assert translate.chat_body(op, 8, {}, budget=0)["thinking_budget_tokens"] == 0
    assert translate.chat_body(op, 8, {}, budget=512)["thinking_budget_tokens"] == 512


def chat_chunks() -> list[dict[str, Any]]:
    entry = {
        "token": "He",
        "id": 5,
        "logprob": -0.5,
        "top_logprobs": [{"token": "He", "id": 5, "logprob": -0.5}],
    }
    return [
        {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
        {"choices": [{"delta": {"content": "He"}, "logprobs": {"content": [entry]}}]},
        {"choices": [{"delta": {"content": "llo"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            "timings": {"cache_n": 8, "prompt_ms": 3.0, "predicted_ms": 9.0},
        },
    ]


def test_chat_stream_becomes_channels_logprobs_and_a_closing_delta() -> None:
    state = translate.StreamState("r", 10)
    deltas: list[Delta] = []
    for chunk in chat_chunks():
        deltas += state.feed(chunk)
    assert [(d.c, d.t) for d in deltas] == [
        ("reasoning", "hmm"),
        ("content", "He"),
        ("content", "llo"),
    ]
    assert deltas[1].lp is not None and deltas[1].lp[0].id == 5 and deltas[1].lp[0].top
    final = state.final(None, 5.0)
    assert final.fin == "stop" and final.n == 1
    assert final.usage is not None
    assert (
        final.usage.prompt_tokens,
        final.usage.completion_tokens,
        final.usage.cached_tokens,
    ) == (12, 4, 8)
    assert final.timing is not None and (final.timing.prefill_ms, final.timing.decode_ms) == (
        3.0,
        9.0,
    )


def test_tool_call_fragments_are_joined_and_never_leak_as_content() -> None:
    state = translate.StreamState("r", 1)
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"name": "get_", "arguments": ""}}]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "weather", "arguments": '{"c":'}}
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Riga"}'}}]}}
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    assert [d for chunk in chunks for d in state.feed(chunk)] == []
    final = state.final(None, 0.0)
    assert final.fin == "tool_calls"
    assert final.tool_calls is not None
    assert (final.tool_calls[0].name, final.tool_calls[0].arguments) == (
        "get_weather",
        '{"c":"Riga"}',
    )


def test_completion_chunks_and_finish_mapping() -> None:
    state = translate.StreamState("c", 3, chat=False)
    out = state.feed({"content": "ab", "stop": False, "tokens": [1]})
    out += state.feed(
        {
            "content": "",
            "stop": True,
            "stop_type": "limit",
            "tokens_predicted": 2,
            "tokens_evaluated": 3,
            "tokens_cached": 1,
        }
    )
    assert [d.t for d in out] == ["ab"]
    final = state.final(None, 0.0)
    assert (final.fin, final.n) == ("length", 1)
    assert final.usage is not None and final.usage.cached_tokens == 1


# --- service -------------------------------------------------------------------------------------


class FakeStream:
    def __init__(self, chunks: list[dict[str, Any]], gate: threading.Event | None = None) -> None:
        self._chunks = chunks
        self._gate = gate
        self.closed = threading.Event()

    def events(self) -> Iterator[dict[str, Any]]:
        for chunk in self._chunks:
            if self._gate is not None:
                self._gate.wait(5)
                if self.closed.is_set():
                    raise OSError("closed")
            yield chunk

    def abort(self) -> None:
        self.closed.set()
        if self._gate is not None:
            self._gate.set()

    def close(self) -> None:
        self.abort()


class FakeClient:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.streams: list[FakeStream] = []
        self.chunks = chat_chunks()
        self.gate: threading.Event | None = None
        self.prompt_tokens = 12
        self.fail_template = False
        self.on_post: Callable[[str], None] | None = None
        self.slot_wait: threading.Event | None = None
        self.entered = threading.Event()

    def post(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.posts.append((route, payload))
        if self.on_post is not None:
            self.on_post(route)
        if route == "/apply-template":
            if self.fail_template:
                raise ServerError(500, "bad template")
            return {"prompt": "<rendered>"}
        if route == "/tokenize":
            return {"tokens": list(range(self.prompt_tokens))}
        if route == "/detokenize":
            return {"content": "decoded"}
        raise AssertionError(route)

    def stream(
        self,
        route: str,
        payload: dict[str, Any],
        on_connect: Callable[[Any], None] | None = None,
    ) -> FakeStream:
        self.posts.append((route, payload))
        stream = FakeStream(self.chunks, self.gate)
        self.streams.append(stream)
        if on_connect is not None:
            on_connect(stream)
        if self.slot_wait is not None:
            self.entered.set()
            self.slot_wait.wait(5)
            if stream.closed.is_set():
                raise OSError("connection aborted while waiting for a slot")
        return stream


class Collector:
    def __init__(self) -> None:
        self.frames: list[Any] = []
        self.lock = threading.Lock()
        self.changed = threading.Condition(self.lock)

    def __call__(self, frame: msgspec.Struct) -> None:
        with self.changed:
            self.frames.append(frame)
            self.changed.notify_all()

    def wait_for(self, predicate: Any, timeout: float = 5.0) -> None:
        with self.changed:
            assert self.changed.wait_for(lambda: predicate(self.frames), timeout), self.frames

    def deltas(self) -> list[Delta]:
        return [d for f in self.frames if isinstance(f, Step) for d in f.d]


def service(client: FakeClient, **changes: Any) -> tuple[LlamaService, Collector]:
    sink = Collector()
    settings: dict[str, Any] = {
        "max_model_len": 100,
        "max_waiting": 1,
        "slots": 1,
        "template_kwargs": {},
    }
    settings.update(changes)
    return LlamaService(client=client, emit=sink, **settings), sink  # type: ignore[arg-type]


def finished(frames: list[Any]) -> bool:
    return any(isinstance(f, Step) and any(d.fin for d in f.d) for f in frames) or any(
        isinstance(f, RequestError) for f in frames
    )


def chat(**changes: Any) -> Generate:
    fields: dict[str, Any] = {
        "id": "g1",
        "kind": "chat",
        "messages": [{"role": "user", "content": "hi"}],
    }
    fields.update(changes)
    return Generate(**fields)


def test_generate_accepts_with_the_prompt_length_then_streams() -> None:
    client = FakeClient()
    svc, sink = service(client)
    svc.dispatch(chat(max_tokens=20))
    sink.wait_for(finished)
    assert isinstance(sink.frames[0], Accepted) and sink.frames[0].prompt_tokens == 12
    assert [d.fin for d in sink.deltas()][-1] == "stop"
    assert client.posts[0][0] == "/apply-template"
    assert client.posts[-1][0] == "/v1/chat/completions"
    assert client.posts[-1][1]["max_tokens"] == 20
    deadline = time.monotonic() + 5
    while svc.running() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert svc.counters.snapshot() == (0, 12, 4)


def test_the_server_default_budget_applies_unless_the_request_has_its_own() -> None:
    client = FakeClient()
    svc, sink = service(client, thinking_budget=300)
    svc.dispatch(chat(max_tokens=20))
    sink.wait_for(finished)
    assert client.posts[-1][1]["thinking_budget_tokens"] == 300
    other = FakeClient()
    svc2, sink2 = service(other, thinking_budget=300)
    svc2.dispatch(chat(max_tokens=20, thinking_budget=7))
    sink2.wait_for(finished)
    assert other.posts[-1][1]["thinking_budget_tokens"] == 7


THINKING_TEMPLATE = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"


def _final_usage(sink: Collector) -> Any:
    (usage,) = [d.usage for f in sink.frames if isinstance(f, Step) for d in f.d if d.usage]
    return usage


def test_the_automatic_budget_is_half_of_what_the_request_may_generate() -> None:
    client = FakeClient()
    svc, sink = service(client, thinking_budget="auto", chat_template=THINKING_TEMPLATE)
    svc.dispatch(chat(max_tokens=20))
    sink.wait_for(finished)
    assert client.posts[-1][1]["thinking_budget_tokens"] == 10
    usage = _final_usage(sink)
    assert (usage.thinking_budget, usage.thinking_budget_auto) == (10, True)
    # One piece of reasoning was streamed, far below the budget.
    assert usage.reasoning_tokens == 1
    assert usage.thinking_cut is False


def test_the_automatic_budget_without_max_tokens_uses_the_context_left() -> None:
    client = FakeClient()
    svc, sink = service(client, thinking_budget="auto", chat_template=THINKING_TEMPLATE)
    svc.dispatch(chat())
    sink.wait_for(finished)
    body = client.posts[-1][1]
    assert body["thinking_budget_tokens"] == body["max_tokens"] // 2


def test_the_automatic_budget_is_not_sent_where_the_request_cannot_reason() -> None:
    plain = FakeClient()
    svc, sink = service(plain, thinking_budget="auto")
    svc.dispatch(chat(max_tokens=20))
    sink.wait_for(finished)
    assert "thinking_budget_tokens" not in plain.posts[-1][1]
    assert _final_usage(sink).thinking_budget is None
    disabled = FakeClient()
    svc2, sink2 = service(disabled, thinking_budget="auto", chat_template=THINKING_TEMPLATE)
    svc2.dispatch(chat(max_tokens=20, chat_template_kwargs={"enable_thinking": False}))
    sink2.wait_for(finished)
    assert "thinking_budget_tokens" not in disabled.posts[-1][1]


def test_off_lifts_the_budget_and_a_request_number_wins_over_auto() -> None:
    client = FakeClient()
    svc, sink = service(client, thinking_budget="auto", chat_template=THINKING_TEMPLATE)
    svc.dispatch(chat(max_tokens=20, thinking_budget="off"))
    sink.wait_for(finished)
    assert "thinking_budget_tokens" not in client.posts[-1][1]
    other = FakeClient()
    svc2, sink2 = service(other, thinking_budget="auto", chat_template=THINKING_TEMPLATE)
    svc2.dispatch(chat(max_tokens=20, thinking_budget=1))
    sink2.wait_for(finished)
    assert other.posts[-1][1]["thinking_budget_tokens"] == 1
    usage = _final_usage(sink2)
    # The stream's reasoning filled the budget of one token: taken as ended by it.
    assert (usage.thinking_budget, usage.thinking_budget_auto, usage.thinking_cut) == (
        1,
        False,
        True,
    )


def test_a_finished_gguf_request_logs_its_reasoning_numbers() -> None:
    client = FakeClient()
    svc, sink = service(client, thinking_budget="auto", chat_template=THINKING_TEMPLATE)
    with structlog.testing.capture_logs() as logs:
        svc.dispatch(chat(max_tokens=20))
        sink.wait_for(finished)
        deadline = time.monotonic() + 5
        while svc.running() and time.monotonic() < deadline:
            time.sleep(0.01)
    (line,) = [entry for entry in logs if entry["event"] == "gguf_request_stats"]
    assert line["reasoning_tokens"] == 1
    assert line["thinking_budget"] == 10
    assert line["thinking_budget_auto"] is True
    assert line["thinking_cut"] is False


def test_context_overflow_and_bad_template_are_rejected_before_accepted() -> None:
    client = FakeClient()
    client.prompt_tokens = 99
    svc, sink = service(client)
    svc.dispatch(chat(max_tokens=5))
    sink.wait_for(finished)
    assert (
        isinstance(sink.frames[0], RequestError)
        and sink.frames[0].code == "context_length_exceeded"
    )
    client2 = FakeClient()
    client2.fail_template = True
    svc2, sink2 = service(client2)
    svc2.dispatch(chat())
    sink2.wait_for(finished)
    assert isinstance(sink2.frames[0], RequestError) and sink2.frames[0].code == "template_error"
    assert not any(isinstance(f, Accepted) for f in sink.frames + sink2.frames)


def test_cancel_closes_the_stream_and_ends_with_a_cancelled_delta() -> None:
    client = FakeClient()
    client.gate = threading.Event()
    svc, sink = service(client)
    svc.dispatch(chat())
    sink.wait_for(lambda frames: any(isinstance(f, Accepted) for f in frames))
    svc.dispatch(Cancel(id="g1"))
    sink.wait_for(finished)
    assert sink.deltas()[-1].fin == "cancelled"
    assert client.streams[0].closed.is_set()


def test_cancel_during_prepare_is_honoured_when_the_stream_registers() -> None:
    client = FakeClient()
    svc, sink = service(client)
    client.on_post = lambda route: svc.cancel("g1") if route == "/tokenize" else None
    svc.dispatch(chat())
    sink.wait_for(finished)
    assert isinstance(sink.frames[0], Accepted)
    assert sink.deltas()[-1].fin == "cancelled"
    assert not any(route == "/v1/chat/completions" for route, _ in client.posts)
    wait_idle(svc)
    assert svc._cancelled == set() and svc._inflight == set()


def test_cancel_while_waiting_for_a_slot_aborts_the_wait() -> None:
    client = FakeClient()
    client.slot_wait = threading.Event()
    svc, sink = service(client)
    svc.dispatch(chat())
    assert client.entered.wait(5)
    svc.dispatch(Cancel(id="g1"))
    client.slot_wait.set()
    sink.wait_for(finished)
    assert sink.deltas()[-1].fin == "cancelled"
    assert not any(isinstance(f, RequestError) for f in sink.frames)
    wait_idle(svc)
    assert svc._cancelled == set() and svc._streams == {}


def test_cancel_of_an_unknown_or_finished_request_leaves_no_record() -> None:
    client = FakeClient()
    svc, sink = service(client)
    svc.dispatch(Cancel(id="never-seen"))
    svc.dispatch(chat())
    sink.wait_for(finished)
    wait_idle(svc)
    svc.dispatch(Cancel(id="g1"))
    assert svc._cancelled == set()


def wait_idle(svc: LlamaService) -> None:
    deadline = time.monotonic() + 5
    while svc.running() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert svc.running() == 0


def test_overload_counts_running_requests_against_slots_and_waiting() -> None:
    client = FakeClient()
    client.gate = threading.Event()
    svc, sink = service(client, slots=1, max_waiting=1)
    svc.dispatch(chat(id="a"))
    svc.dispatch(chat(id="b"))
    svc.dispatch(chat(id="c"))
    sink.wait_for(lambda frames: any(isinstance(f, RequestError) for f in frames))
    error = next(f for f in sink.frames if isinstance(f, RequestError))
    assert (error.id, error.code, error.status) == ("c", "overloaded", 503)
    svc.stop()
    sink.wait_for(lambda frames: sum(1 for d in sink.deltas() if d.fin) == 2)


def test_tokenize_and_detokenize_use_the_server() -> None:
    client = FakeClient()
    svc, sink = service(client)
    svc.dispatch(Tokenize(id="t", text="hello", add_special_tokens=False))
    svc.dispatch(Tokenize(id="m", messages=[{"role": "user", "content": "x"}]))
    svc.dispatch(Detokenize(id="d", tokens=[1, 2]))
    first, second, third = sink.frames
    assert isinstance(first, Result) and first.count == 12 and first.max_model_len == 100
    assert client.posts[0] == (
        "/tokenize",
        {"content": "hello", "add_special": False, "parse_special": True},
    )
    assert isinstance(second, Result) and second.tokens
    assert client.posts[1][0] == "/apply-template"
    assert isinstance(third, Result) and third.text == "decoded"


def test_unsupported_request_shapes() -> None:
    svc, sink = service(FakeClient())
    svc.dispatch(chat(add_generation_prompt=False))
    svc.dispatch(chat(id="x", max_tokens=0))
    svc.dispatch(chat(id="y", top_logprobs=21))
    svc.dispatch(Generate(id="z", kind="completion"))
    codes = [f.code for f in sink.frames if isinstance(f, RequestError)]
    assert codes == ["unsupported_feature", "invalid_request", "invalid_request", "invalid_request"]


def test_completion_with_echo_streams_the_prompt_first() -> None:
    client = FakeClient()
    client.chunks = [
        {"content": "x", "stop": False},
        {
            "content": "",
            "stop": True,
            "stop_type": "eos",
            "tokens_predicted": 1,
            "tokens_evaluated": 12,
        },
    ]
    svc, sink = service(client)
    svc.dispatch(Generate(id="c", kind="completion", prompt="abc", echo=True, max_tokens=4))
    sink.wait_for(finished)
    assert [d.t for d in sink.deltas()][:2] == ["abc", "x"]
    assert client.posts[-1][1]["n_predict"] == 4


def test_request_errors_from_the_server_are_mapped() -> None:
    from silica_engine.llamacpp.service import _rejection  # noqa: PLC0415

    assert isinstance(
        _rejection(ServerError(400, "m", "exceed_context_size_error")), ContextLengthExceeded
    )
    assert isinstance(_rejection(ServerError(400, "m")), InvalidRequest)
    assert isinstance(_rejection(ServerError(503, "m")), Overloaded)
    assert type(_rejection(ServerError(500, "m"))) is RequestRejected
    assert issubclass(TemplateError, RequestRejected)


# --- binary, supervision, probe ------------------------------------------------------------------


def fake_server(path: Path, text: str = "version: 1.1.1 (build 12977)") -> Path:
    path.write_text(f"#!/bin/sh\necho '{text}'\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_binary_resolution_and_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = fake_server(tmp_path / "llama-server")
    assert binary.find_llama_server(exe) == exe
    assert binary.find_llama_server(tmp_path / "absent") is None
    monkeypatch.setenv(binary.ENV_VARIABLE, str(exe))
    assert binary.find_llama_server() == exe
    assert binary.server_version(exe) == "1.1.1 (build 12977)"
    assert binary.server_version(fake_server(tmp_path / "odd", "hello")) == ""


def test_guard_stops_the_child_when_the_parent_is_gone(tmp_path: Path) -> None:
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    guard = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "silica_engine.llamacpp.guard",
            "--parent",
            str(owner.pid),
            "--limit",
            "1GiB",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(1.5)
        assert guard.poll() is None
        owner.kill()
        owner.wait()
        assert guard.wait(timeout=20) is not None
    finally:
        for process in (owner, guard):
            if process.poll() is None:
                process.kill()


def gguf_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "gguf-model"
    folder.mkdir()
    write_gguf(folder / "m.gguf", DENSE, vocab=1000)
    return folder


def test_probe_gguf_chat_needs_the_server_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = gguf_folder(tmp_path)
    exe = fake_server(tmp_path / "llama-server")
    found = probe.probe_model(folder, ModalityOptions(llama_server=exe))
    assert found.supported and found.kind.value == "chat"
    assert found.capabilities == chat_capabilities("1.1.1 (build 12977)")
    assert found.capabilities["backend"] == "llama.cpp"
    assert found.scratch_bytes == probe.LLAMA_BASE_BYTES + 1000 * 512 * 8
    monkeypatch.setattr(binary, "find_llama_server", lambda explicit=None: None)
    monkeypatch.setattr(probe, "find_llama_server", lambda explicit=None: None)
    missing = probe.probe_model(folder, ModalityOptions())
    assert not missing.supported
    assert missing.reason.startswith("needs optional dependencies: llama-server")
    assert str(tmp_path) not in missing.reason


def test_probe_rejects_a_broken_gguf(tmp_path: Path) -> None:
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "m.gguf").write_bytes(b"not gguf")
    exe = fake_server(tmp_path / "llama-server")
    found = probe.probe_model(folder, ModalityOptions(llama_server=exe))
    assert not found.supported and "not a GGUF" in found.reason


class _Alive:
    def alive(self) -> bool:
        return True

    def tail(self) -> str:
        return ""

    def footprint_bytes(self) -> int:
        raise JailError("task_info failed with kern_return 5")


class _Wake:
    def __init__(self) -> None:
        self.stopped = threading.Event()

    def stop(self) -> None:
        self.stopped.set()


def _watcher(server: Any) -> tuple[entry.Watcher, _Wake, Collector]:
    sink = Collector()
    svc, _ = service(FakeClient())
    plan = SimpleNamespace(slots=1, context_tokens=10, kv_budget_bytes=1)
    cfg = SimpleNamespace(stats_interval_s=0.01, swap_limit_bytes=0)
    watcher = entry.Watcher(
        service=svc,
        server=server,
        outbox=SimpleNamespace(send=sink),
        plan=plan,
        cfg=cfg,
        kv_bytes_per_token=1,
    )  # type: ignore[arg-type]
    return watcher, _Wake(), sink


def test_watcher_survives_a_transient_failed_reading() -> None:
    server = _Alive()
    failures = {"left": entry.WATCHER_MAX_CONSECUTIVE_FAILURES - 1}
    original = server.footprint_bytes

    def flaky() -> int:
        if failures["left"] > 0:
            failures["left"] -= 1
            return original()
        return 1

    server.footprint_bytes = flaky  # type: ignore[method-assign]
    watcher, wake, sink = _watcher(server)
    watcher._process = SimpleNamespace(footprint_bytes=lambda: 0)  # type: ignore[assignment]
    done = threading.Event()
    thread = threading.Thread(target=watcher.run, args=(done, wake), daemon=True)
    thread.start()
    sink.wait_for(lambda frames: any(isinstance(f, Stats) for f in frames))
    done.set()
    thread.join(5)
    assert watcher.failure is None and not wake.stopped.is_set()


def test_watcher_fails_the_engine_after_persistent_failed_readings() -> None:
    watcher, wake, _ = _watcher(_Alive())
    watcher._process = SimpleNamespace(footprint_bytes=lambda: 0)  # type: ignore[assignment]
    done = threading.Event()
    thread = threading.Thread(target=watcher.run, args=(done, wake), daemon=True)
    thread.start()
    thread.join(5)
    done.set()
    assert wake.stopped.is_set()
    assert watcher.failure is not None and "watcher failed" in watcher.failure

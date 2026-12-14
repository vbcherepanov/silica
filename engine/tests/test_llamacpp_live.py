"""GGUF chat against the real Qwen3-8B GGUF through a real engine and llama-server.

Skipped unless SILICA_TEST_MODAL=1, the folder exists and llama-server is installed.
"""

# ruff: noqa: PT018 - compound asserts keep the table-like checks on one line

from __future__ import annotations

import argparse
import os
import threading
import time
from collections.abc import Iterator

import pytest
from harness import EngineProcess, models_root

from silica_engine import protocol
from silica_engine.llamacpp.binary import find_llama_server
from silica_engine.modalities import options as modality_options
from silica_engine.modalities import probe
from silica_engine.protocol import Cancel, Detokenize, Generate, Sampling, Tokenize

pytestmark = pytest.mark.modal

ROOT = models_root()
FOLDER = ROOT / "Qwen3-8B-GGUF"
ENABLED = os.environ.get("SILICA_TEST_MODAL") == "1"
GIB = 1024**3
LIMITS = (
    "--hard-limit-bytes",
    str(14 * GIB),
    "--memory-limit-bytes",
    str(12 * GIB),
    "--swap-limit-bytes",
    str(16 * GIB),
    "--max-num-seqs",
    "4",
    "--max-model-len",
    "4096",
)
GREEDY = Sampling(temperature=0.0)
USER = [{"role": "user", "content": "Count from one to five in words."}]


@pytest.fixture(scope="module")
def engine() -> Iterator[EngineProcess]:
    if not ENABLED or not FOLDER.is_dir() or find_llama_server() is None:
        pytest.skip("needs SILICA_TEST_MODAL=1, the Qwen3-8B-GGUF folder and llama-server")
    process = EngineProcess(FOLDER, *LIMITS)
    try:
        yield process
    finally:
        process.close()


def collect(engine: EngineProcess, request_id: str) -> list[protocol.Delta]:
    deltas: list[protocol.Delta] = []
    while True:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            engine.stats.append(event)
            continue
        if getattr(event, "id", None) == request_id and isinstance(event, protocol.RequestError):
            raise AssertionError(f"{event.code}: {event.message}")
        if isinstance(event, protocol.Step):
            mine = [d for d in event.d if d.id == request_id]
            deltas += mine
            if any(d.fin for d in mine):
                return deltas


def test_ready_matches_the_probe(engine: EngineProcess) -> None:
    info = engine.ready.model
    parser = argparse.ArgumentParser()
    modality_options.add_arguments(parser)
    found = probe.probe_model(FOLDER, modality_options.from_args(parser.parse_args([])))
    assert found.supported
    assert info.capabilities == found.capabilities
    assert info.capabilities is not None and info.capabilities["backend"] == "llama.cpp"
    assert info.has_chat_template and info.has_thinking and info.has_tool_calling
    assert info.kv_bytes_per_token == 147456
    assert engine.ready.limits.max_num_seqs == 4
    assert info.max_model_len == 4096


def test_streaming_answer_with_usage_and_reasoning_channel(engine: EngineProcess) -> None:
    engine.send(
        Generate(
            id="a",
            kind="chat",
            messages=USER,
            max_tokens=400,
            sampling=GREEDY,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    first = engine.read()
    assert isinstance(first, protocol.Accepted) and first.prompt_tokens > 10
    deltas = collect(engine, "a")
    text = "".join(d.t for d in deltas if d.c == "content").lower()
    assert "three" in text and "five" in text, text
    assert len([d for d in deltas if d.t]) > 3, "tokens must stream"
    last = deltas[-1]
    assert last.fin == "stop" and last.usage is not None and last.timing is not None
    assert last.usage.prompt_tokens == first.prompt_tokens
    assert last.usage.completion_tokens == sum(d.n for d in deltas)


def test_thinking_goes_to_the_reasoning_channel(engine: EngineProcess) -> None:
    engine.send(Generate(id="th", kind="chat", messages=USER, max_tokens=300, sampling=GREEDY))
    assert isinstance(engine.read(), protocol.Accepted)
    deltas = collect(engine, "th")
    assert any(d.c == "reasoning" and d.t for d in deltas)
    assert not any("<think>" in d.t for d in deltas if d.c == "content")


def test_length_stop_and_stop_strings(engine: EngineProcess) -> None:
    kwargs = {"enable_thinking": False}
    engine.send(
        Generate(
            id="l",
            kind="chat",
            messages=USER,
            max_tokens=3,
            sampling=GREEDY,
            chat_template_kwargs=kwargs,
        )
    )
    assert isinstance(engine.read(), protocol.Accepted)
    assert collect(engine, "l")[-1].fin == "length"
    engine.send(
        Generate(
            id="s",
            kind="chat",
            messages=USER,
            max_tokens=100,
            sampling=GREEDY,
            stop=["three"],
            chat_template_kwargs=kwargs,
        )
    )
    assert isinstance(engine.read(), protocol.Accepted)
    deltas = collect(engine, "s")
    assert "three" not in "".join(d.t for d in deltas)
    assert deltas[-1].fin == "stop"


def test_concurrent_requests_decode_in_parallel(engine: EngineProcess) -> None:
    """Four sequences share the server: all produce text before the first one finishes."""
    kwargs = {"enable_thinking": False}
    for index in range(4):
        engine.send(
            Generate(
                id=f"p{index}",
                kind="chat",
                messages=[{"role": "user", "content": f"Write a long story number {index}."}],
                max_tokens=60,
                sampling=Sampling(temperature=0.0, seed=index),
                chat_template_kwargs=kwargs,
            )
        )
    first_delta: dict[str, float] = {}
    finished: dict[str, float] = {}
    while len(finished) < 4:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            engine.stats.append(event)
        elif isinstance(event, protocol.Step):
            for delta in event.d:
                first_delta.setdefault(delta.id, time.monotonic())
                if delta.fin:
                    finished[delta.id] = time.monotonic()
    assert max(first_delta.values()) < min(finished.values())
    assert any(s.running >= 2 for s in engine.stats)


def test_cancel_frees_the_slot(engine: EngineProcess) -> None:
    story = [{"role": "user", "content": "Write a very long story about a lighthouse keeper."}]
    kwargs = {"enable_thinking": False}
    engine.send(
        Generate(id="c", kind="chat", messages=story, max_tokens=3000, chat_template_kwargs=kwargs)
    )
    assert isinstance(engine.read(), protocol.Accepted)
    while True:
        event = engine.read()
        if isinstance(event, protocol.Step) and any(d.t for d in event.d):
            break
    engine.send(Cancel(id="c"))
    final = collect(engine, "c")[-1]
    assert final.fin == "cancelled"
    assert final.usage is not None and 0 < final.usage.completion_tokens < 3000
    engine.send(
        Generate(
            id="after",
            kind="chat",
            messages=USER,
            max_tokens=5,
            sampling=GREEDY,
            chat_template_kwargs=kwargs,
        )
    )
    assert isinstance(engine.read(), protocol.Accepted)
    assert collect(engine, "after")[-1].fin == "length"


def test_tool_call(engine: EngineProcess) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    engine.send(
        Generate(
            id="tool",
            kind="chat",
            messages=[{"role": "user", "content": "What is the weather in Riga? Use the tool."}],
            tools=tools,
            max_tokens=300,
            sampling=GREEDY,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    assert isinstance(engine.read(), protocol.Accepted)
    deltas = collect(engine, "tool")
    last = deltas[-1]
    assert last.fin == "tool_calls" and last.tool_calls
    assert last.tool_calls[0].name == "get_weather" and "Riga" in last.tool_calls[0].arguments
    assert "<tool_call>" not in "".join(d.t for d in deltas)


def test_tokenize_and_detokenize_round_trip(engine: EngineProcess) -> None:
    engine.send(Tokenize(id="t", text="Hello, world", add_special_tokens=False))
    result = engine.read()
    while isinstance(result, protocol.Stats):
        result = engine.read()
    assert (
        isinstance(result, protocol.Result) and result.tokens and result.count == len(result.tokens)
    )
    engine.send(Detokenize(id="d", tokens=result.tokens))
    text = engine.read()
    while isinstance(text, protocol.Stats):
        text = engine.read()
    assert isinstance(text, protocol.Result) and text.text == "Hello, world"
    engine.send(Tokenize(id="m", messages=USER))
    chat = engine.read()
    while isinstance(chat, protocol.Stats):
        chat = engine.read()
    assert isinstance(chat, protocol.Result) and (chat.count or 0) > len(result.tokens)


def test_logprobs_carry_token_ids(engine: EngineProcess) -> None:
    engine.send(
        Generate(
            id="lp",
            kind="chat",
            messages=USER,
            max_tokens=4,
            sampling=GREEDY,
            logprobs=True,
            top_logprobs=2,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    assert isinstance(engine.read(), protocol.Accepted)
    items = [lp for d in collect(engine, "lp") for lp in d.lp or []]
    assert items and all(lp.id >= 0 and lp.l <= 0 for lp in items)
    assert all(lp.top and len(lp.top) <= 2 for lp in items)


def test_context_overflow_is_a_request_error(engine: EngineProcess) -> None:
    engine.send(Generate(id="big", kind="chat", messages=USER, max_tokens=5000))
    event = engine.read()
    while isinstance(event, protocol.Stats):
        event = engine.read()
    assert isinstance(event, protocol.RequestError) and event.code == "context_length_exceeded"


def test_stats_report_both_processes(engine: EngineProcess) -> None:
    deadline = time.monotonic() + 5
    stats = None
    while time.monotonic() < deadline and stats is None:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            stats = event
    assert stats is not None and stats.footprint_bytes > 4 * GIB
    assert stats.generation_tokens_total > 0


def test_shutdown_is_clean(engine: EngineProcess) -> None:
    stopper = threading.Timer(60, engine.process.kill)
    stopper.start()
    try:
        engine.send(protocol.Shutdown())
        while not isinstance(engine.read(), protocol.Bye):
            pass
        assert engine.process.wait(timeout=30) == 0
    finally:
        stopper.cancel()

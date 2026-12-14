"""End-to-end tests: a real engine process, a real model, the real wire protocol."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from harness import EngineProcess, small_model_dir

from silica_engine import protocol

MODEL = small_model_dir()
MEMORY_LIMIT = str(6 * 2**30)
LONG_PROMPT = "Summarise the following text in one sentence. " + " ".join(
    f"Fact {i}: the river number {i} flows north past town {i * 7}." for i in range(40)
)
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not MODEL.is_dir(), reason=f"model not found at {MODEL}"),
]


def greedy() -> protocol.Sampling:
    return protocol.Sampling(temperature=0.0)


@pytest.fixture(scope="module")
def engine() -> Iterator[EngineProcess]:
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT)
    try:
        yield process
    finally:
        process.close()


def test_ready_describes_model(engine: EngineProcess) -> None:
    ready = engine.ready
    assert ready.protocol == 1
    assert ready.model.path == str(MODEL)
    assert ready.model.max_model_len > 1024
    assert ready.model.kv_bytes_per_token > 0
    assert ready.model.model_bytes > 100 * 2**20
    assert ready.model.has_chat_template
    assert ready.limits.memory_limit_bytes == int(MEMORY_LIMIT)
    assert 0 < ready.limits.kv_budget_bytes < ready.limits.memory_limit_bytes


def test_chat_streams_text_with_usage_and_timing(engine: EngineProcess) -> None:
    engine.chat("basic", "Reply with the single word: hello", max_tokens=32, sampling=greedy())
    (out,) = engine.wait("basic")
    assert out.error is None
    assert out.accepted is not None
    assert out.accepted.prompt_tokens > 0
    assert "hello" in out.content.lower()
    assert out.fin == "stop"
    assert out.usage is not None
    assert out.usage.prompt_tokens == out.accepted.prompt_tokens
    assert out.usage.completion_tokens == out.tokens
    assert out.timing is not None
    assert out.timing.decode_ms > 0


def test_concurrent_requests_all_complete(engine: EngineProcess) -> None:
    ids = [f"batch-{i}" for i in range(12)]
    for index, request_id in enumerate(ids):
        engine.chat(request_id, f"Write one sentence about the number {index}.", max_tokens=48)
    outs = engine.wait(*ids)
    for out in outs:
        assert out.error is None
        assert out.fin in {"stop", "length"}
        assert out.content.strip()
        assert out.usage is not None
        assert out.usage.completion_tokens == out.tokens <= 48


def test_max_tokens_ends_with_length(engine: EngineProcess) -> None:
    engine.chat("length", "Write a long essay about rivers.", max_tokens=16, sampling=greedy())
    (out,) = engine.wait("length")
    assert out.fin == "length"
    assert out.tokens == 16


def test_cancel_stops_a_running_sequence(engine: EngineProcess) -> None:
    engine.chat("cancel-me", "Write a very long essay about the sea.", max_tokens=4000)
    while engine.outcomes.get("cancel-me") is None or engine.outcomes["cancel-me"].tokens < 5:
        engine.pump()
    engine.send(protocol.Cancel(id="cancel-me"))
    (out,) = engine.wait("cancel-me")
    assert out.fin == "cancelled"
    assert 5 <= out.tokens < 4000
    engine.chat("after-cancel", "Say hi.", max_tokens=8)
    (after,) = engine.wait("after-cancel")
    assert after.fin in {"stop", "length"}


def test_cancel_unknown_id_is_ignored(engine: EngineProcess) -> None:
    engine.send(protocol.Cancel(id="never-existed"))
    engine.chat("still-alive", "Say hi.", max_tokens=8)
    (out,) = engine.wait("still-alive")
    assert out.error is None


def test_stop_string_cuts_output(engine: EngineProcess) -> None:
    engine.chat(
        "stop",
        "Count from 1 to 20, separated by commas, digits only.",
        max_tokens=120,
        sampling=greedy(),
        stop=["7"],
    )
    (out,) = engine.wait("stop")
    assert out.fin == "stop"
    assert "7" not in out.content
    assert "6" in out.content


def test_thinking_goes_to_reasoning_channel(engine: EngineProcess) -> None:
    engine.chat(
        "think",
        "What is 17 + 26?",
        max_tokens=600,
        sampling=greedy(),
        chat_template_kwargs={"enable_thinking": True},
    )
    (out,) = engine.wait("think")
    assert out.reasoning.strip()
    assert "<think>" not in out.reasoning + out.content
    assert "</think>" not in out.reasoning + out.content
    if out.fin == "stop":
        assert "43" in out.content


def test_tool_call_is_parsed(engine: EngineProcess) -> None:
    engine.chat(
        "tool",
        "What is the weather in Paris right now? Use the tool.",
        max_tokens=200,
        sampling=greedy(),
        tools=[WEATHER_TOOL],
    )
    (out,) = engine.wait("tool")
    assert out.fin == "tool_calls"
    assert [call.name for call in out.tool_calls] == ["get_weather"]
    assert "Paris" in out.tool_calls[0].arguments
    assert "<tool_call>" not in out.content


def test_logprobs_cover_every_token(engine: EngineProcess) -> None:
    engine.chat(
        "lp", "Name three colours.", max_tokens=12, sampling=greedy(), logprobs=True, top_logprobs=3
    )
    (out,) = engine.wait("lp")
    assert out.fin == "length"
    assert len(out.logprobs) == 12
    for entry in out.logprobs:
        assert entry.l <= 0.0
        assert entry.top is not None
        assert len(entry.top) == 3
        assert entry.top[0].l >= entry.top[1].l >= entry.top[2].l
        # Greedy decoding picks the most likely token.
        assert entry.top[0].id == entry.id


def test_seed_makes_sampling_reproducible(engine: EngineProcess) -> None:
    def run(request_id: str, seed: int) -> str:
        engine.chat(
            request_id,
            "Invent a name for a spaceship and describe it.",
            max_tokens=40,
            sampling=protocol.Sampling(temperature=1.0, seed=seed),
        )
        (out,) = engine.wait(request_id)
        return out.content

    first = run("seed-a", 1234)
    assert run("seed-b", 1234) == first
    assert run("seed-c", 99) != first


def test_repeated_prompt_reuses_prefix_cache(engine: EngineProcess) -> None:
    engine.chat("cache-1", LONG_PROMPT, max_tokens=24, sampling=greedy())
    (first,) = engine.wait("cache-1")
    engine.chat("cache-2", LONG_PROMPT, max_tokens=24, sampling=greedy())
    (second,) = engine.wait("cache-2")
    assert first.usage is not None
    assert second.usage is not None
    assert first.usage.cached_tokens == 0
    assert second.usage.cached_tokens >= first.usage.prompt_tokens - 1
    assert second.content == first.content
    assert second.timing is not None
    assert first.timing is not None
    assert second.timing.prefill_ms < first.timing.prefill_ms


def test_shared_prefix_is_reused_by_a_different_question(engine: EngineProcess) -> None:
    engine.chat("share-1", LONG_PROMPT + " Then list two towns.", max_tokens=16)
    (first,) = engine.wait("share-1")
    engine.chat("share-2", LONG_PROMPT + " Then name the longest river.", max_tokens=16)
    (second,) = engine.wait("share-2")
    assert second.usage is not None
    assert second.usage.cached_tokens > 200
    assert first.error is None


def test_completion_with_echo(engine: EngineProcess) -> None:
    engine.send(
        protocol.Generate(
            id="echo",
            kind="completion",
            prompt="The capital of France is",
            max_tokens=6,
            sampling=greedy(),
            echo=True,
        )
    )
    (out,) = engine.wait("echo")
    assert out.content.startswith("The capital of France is")
    assert "Paris" in out.content


def test_completion_accepts_token_ids(engine: EngineProcess) -> None:
    tokens = engine.call(protocol.Tokenize(id="tok-1", text="The capital of France is"), "tok-1")
    assert isinstance(tokens, protocol.Result)
    assert tokens.tokens
    engine.send(
        protocol.Generate(
            id="ids", kind="completion", prompt=tokens.tokens, max_tokens=6, sampling=greedy()
        )
    )
    (out,) = engine.wait("ids")
    assert "Paris" in out.content


def test_tokenize_and_detokenize_round_trip(engine: EngineProcess) -> None:
    text = "Привет, мир! 🌍 Hello."
    tokenized = engine.call(
        protocol.Tokenize(id="rt-1", text=text, add_special_tokens=False), "rt-1"
    )
    assert isinstance(tokenized, protocol.Result)
    assert tokenized.tokens is not None
    assert tokenized.count == len(tokenized.tokens) > 0
    assert tokenized.max_model_len == engine.ready.model.max_model_len
    restored = engine.call(protocol.Detokenize(id="rt-2", tokens=tokenized.tokens), "rt-2")
    assert isinstance(restored, protocol.Result)
    assert restored.text == text


def test_unicode_output_is_never_broken(engine: EngineProcess) -> None:
    engine.chat("emoji", "Ответь по-русски одним предложением и добавь три эмодзи.", max_tokens=60)
    (out,) = engine.wait("emoji")
    assert "�" not in out.content


@pytest.mark.parametrize(
    ("fields", "code", "status"),
    [
        ({"max_tokens": 10_000_000}, "context_length_exceeded", 400),
        ({"max_tokens": 0}, "invalid_request", 400),
        ({"sampling": protocol.Sampling(temperature=-1.0)}, "invalid_request", 400),
        ({"sampling": protocol.Sampling(top_p=1.5)}, "invalid_request", 400),
        ({"top_logprobs": 50}, "invalid_request", 400),
        ({"sampling": protocol.Sampling(logit_bias={"99999999": 1.0})}, "invalid_request", 400),
    ],
)
def test_bad_requests_are_rejected(
    engine: EngineProcess, fields: dict[str, object], code: str, status: int
) -> None:
    request_id = f"bad-{code}-{sorted(fields)}-{fields}"
    engine.chat(request_id, "Hi", **fields)
    (out,) = engine.wait(request_id)
    assert out.error is not None
    assert out.error.code == code
    assert out.error.status == status
    assert out.accepted is None


def test_prompt_longer_than_context_is_rejected(engine: EngineProcess) -> None:
    too_long = [1] * (engine.ready.model.max_model_len + 1)
    engine.send(protocol.Generate(id="huge", kind="completion", prompt=too_long, max_tokens=1))
    (out,) = engine.wait("huge")
    assert out.error is not None
    assert out.error.code == "context_length_exceeded"


def test_malformed_op_with_id_gets_an_error_and_engine_survives(engine: EngineProcess) -> None:
    engine.send_raw(b'{"op":"generate","id":"broken","kind":"chat","max_tokens":"many"}')
    (out,) = engine.wait("broken")
    assert out.error is not None
    assert out.error.code == "invalid_request"
    engine.chat("after-broken", "Say hi.", max_tokens=8)
    (after,) = engine.wait("after-broken")
    assert after.error is None


def test_chat_without_messages_is_rejected(engine: EngineProcess) -> None:
    engine.send(protocol.Generate(id="empty", kind="chat", max_tokens=4))
    (out,) = engine.wait("empty")
    assert out.error is not None
    assert out.error.code == "invalid_request"


def test_stats_are_reported(engine: EngineProcess) -> None:
    stats = engine.wait_stats(lambda s: s.generation_tokens_total > 0 and s.running == 0)
    assert stats.kv_budget_bytes == engine.ready.limits.kv_budget_bytes
    assert stats.active_memory_bytes >= engine.ready.model.model_bytes
    assert stats.prompt_tokens_total > 0
    assert stats.steps_total > 0
    assert stats.prefix_hits_total >= 1
    assert stats.prefix_ram_entries >= 1


def test_engine_runs_under_a_kernel_ceiling_and_reports_its_use() -> None:
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT, "--swap-limit-bytes", "0")
    try:
        limits = process.ready.limits
        assert limits.memory_limit_bytes == int(MEMORY_LIMIT)
        assert limits.hard_limit_bytes == int(MEMORY_LIMIT) + 2**30
        assert limits.swap_limit_bytes == 0
        stats = process.wait_stats(lambda s: s.footprint_bytes > 0)
        assert process.ready.model.model_bytes < stats.footprint_bytes < limits.hard_limit_bytes
        assert stats.swapped_bytes >= 0
    finally:
        process.close()


def test_engine_that_cannot_fit_its_ceiling_is_killed_by_the_kernel() -> None:
    ceiling = 200 * 2**20
    with pytest.raises(RuntimeError, match="engine exited early") as failure:
        EngineProcess(
            MODEL, "--memory-limit-bytes", str(ceiling), "--hard-limit-bytes", str(ceiling)
        )
    assert "memory_plan_failed" not in str(failure.value)


def test_shutdown_is_clean() -> None:
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT)
    socket_path = process.socket_path
    assert process.shutdown() == 0
    assert not socket_path.exists()


def test_engine_exits_when_gateway_disconnects() -> None:
    process = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT)
    try:
        process.chat("orphan", "Write a long essay.", max_tokens=4000)
        process.conn.close()
        assert process.process.wait(timeout=30) == 0
    finally:
        process.close()


def test_prefix_cache_survives_restart(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    first = EngineProcess(
        MODEL,
        "--memory-limit-bytes",
        MEMORY_LIMIT,
        # A negative minimum keeps every entry: this tiny model reads state back slower than
        # it computes it, which is not what the restart test is about.
        "--cache-disk-min-saved-s=-1000",
        cache_dir=cache_dir,
    )
    try:
        first.chat("warm", LONG_PROMPT, max_tokens=16, sampling=greedy())
        (warm,) = first.wait("warm")
        assert warm.usage is not None
        assert warm.usage.cached_tokens == 0
        assert first.shutdown() == 0
    finally:
        first.close()
    assert list(cache_dir.rglob("*.safetensors"))

    second = EngineProcess(MODEL, "--memory-limit-bytes", MEMORY_LIMIT, cache_dir=cache_dir)
    try:
        second.chat("reuse", LONG_PROMPT, max_tokens=16, sampling=greedy())
        (reuse,) = second.wait("reuse")
        assert reuse.usage is not None
        assert reuse.usage.cached_tokens >= reuse.usage.prompt_tokens - 1
        assert reuse.content == warm.content
        stats = second.wait_stats(lambda s: s.disk_loads_total >= 1)
        assert stats.prefix_disk_entries >= 1
        assert second.shutdown() == 0
    finally:
        second.close()


def test_preemption_under_a_tiny_kv_budget(engine: EngineProcess) -> None:
    budget = engine.ready.model.kv_bytes_per_token * 2048
    small = EngineProcess(
        MODEL, "--memory-limit-bytes", MEMORY_LIMIT, "--kv-budget-bytes", str(budget)
    )
    try:
        ids = [f"squeeze-{i}" for i in range(4)]
        for index, request_id in enumerate(ids):
            small.send(
                protocol.Generate(
                    id=request_id,
                    kind="completion",
                    prompt=f"Chapter {index + 1}. A very long story follows.\n\n",
                    max_tokens=700,
                    sampling=protocol.Sampling(temperature=0.8, repetition_penalty=1.1),
                )
            )
        outs = small.wait(*ids)
        for out in outs:
            assert out.error is None
            assert out.fin in {"stop", "length"}
            assert out.usage is not None
            assert out.usage.completion_tokens == out.tokens
        assert sum(out.tokens for out in outs) > 2048
        stats = small.wait_stats(lambda s: s.running == 0)
        assert stats.preemptions_total >= 1
        assert stats.kv_budget_bytes == budget
        assert small.shutdown() == 0
    finally:
        small.close()


def test_sequence_too_large_for_kv_budget_is_rejected(engine: EngineProcess) -> None:
    budget = engine.ready.model.kv_bytes_per_token * 1024
    small = EngineProcess(
        MODEL, "--memory-limit-bytes", MEMORY_LIMIT, "--kv-budget-bytes", str(budget)
    )
    try:
        small.send(protocol.Generate(id="fat", kind="completion", prompt=[1] * 3000, max_tokens=4))
        (out,) = small.wait("fat")
        assert out.error is not None
        assert out.error.code == "insufficient_memory"
        assert out.error.status == 400
    finally:
        small.close()

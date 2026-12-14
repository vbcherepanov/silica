"""Requests that differ only in their last message share the state after the stable prefix."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
import tiny_generic
import tiny_qwen

from silica_engine import protocol
from silica_engine.config import EngineConfig
from silica_engine.memory import MemoryGovernor, MemoryPlan, Pressure
from silica_engine.prefix_cache import BLOCK_TOKENS, PrefixCache
from silica_engine.prompt import PromptBuilder, common_prefix_length
from silica_engine.protocol import Generate
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.scheduler import Scheduler, Submission

pytestmark = pytest.mark.model

GIB = 1024**3
STABLE_TOKENS = 3 * BLOCK_TOKENS
TAIL_TOKENS = 20
WAIT_S = 60.0
SYSTEM = {"role": "system", "content": "You answer in one short sentence."}
TOOLS = [
    {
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
]


def _builder(tokenizer: Any) -> PromptBuilder:
    return PromptBuilder(tokenizer, 4096, {"enable_thinking": False})


def _chat(*texts: str, tools: bool = False) -> Generate:
    messages = [SYSTEM] + [{"role": "user", "content": text} for text in texts]
    return Generate(id="x", kind="chat", messages=messages, tools=TOOLS if tools else None)


def test_requests_that_differ_in_the_last_message_share_the_stable_prefix(
    tokenizer: Any,
) -> None:
    builder = _builder(tokenizer)
    first = builder.build(_chat("What is the weather in Paris? Request 1", tools=True))
    second = builder.build(_chat("Tell me about Oslo in winter. Request 2", tools=True))
    assert first.stable_prefix == second.stable_prefix > 0
    assert first.tokens[: first.stable_prefix] == second.tokens[: second.stable_prefix]
    assert first.stable_prefix < len(first.tokens)


def test_the_stable_prefix_of_a_conversation_ends_before_its_last_turn(tokenizer: Any) -> None:
    builder = _builder(tokenizer)
    turns = builder.build(_chat("Name a river.", "Name another one."))
    longer = builder.build(_chat("Name a river.", "Name another one, please, a long one."))
    assert turns.stable_prefix == longer.stable_prefix
    assert turns.stable_prefix > len(builder.build(_chat("Name a river.")).tokens) - 8


def test_a_prompt_that_the_template_cannot_probe_has_no_stable_prefix(tokenizer: Any) -> None:
    builder = _builder(tokenizer)
    op = Generate(id="x", kind="chat", messages=[], continue_final_message=False)
    assert builder._stable_prefix(op, [1, 2, 3]) == 0
    final = _chat("Continue this")
    final.continue_final_message = True
    assert builder._stable_prefix(final, [1, 2, 3]) == 0


def test_common_prefix_length() -> None:
    assert common_prefix_length([1, 2, 3], [1, 2, 4]) == 2
    assert common_prefix_length([1, 2], [1, 2, 3]) == 2
    assert common_prefix_length([], [1]) == 0


# --- the scheduler -------------------------------------------------------------------------------


class Calm:
    def level(self) -> Pressure:
        return Pressure.NORMAL


class Rig:
    """A scheduler over a tiny recurrent model: its cache cannot be trimmed."""

    def __init__(self, model_path: Path, tokenizer: Any, model: Any) -> None:
        plan = MemoryPlan(
            memory_limit_bytes=8 * GIB,
            model_bytes=1,
            kv_budget_bytes=GIB,
            cache_ram_bytes=GIB,
            buffer_cache_bytes=1,
            clamped=False,
        )
        self.governor = MemoryGovernor(plan, Calm(), 1024)  # type: ignore[arg-type]
        self.cache = PrefixCache(
            ram_cap_bytes=GIB, min_tokens=BLOCK_TOKENS, disk_dir=None, disk_cap_bytes=0
        )
        self.events: list[Any] = []
        config = EngineConfig(model=model_path, socket=Path("unused.sock"), max_num_seqs=4)
        self.scheduler = Scheduler(
            model=model,
            tokenizer=tokenizer,
            config=config,
            governor=self.governor,
            cache=self.cache,
            samplers=SamplerFactory(SamplingDefaults(), len(tokenizer)),
            emit=self.events.append,
            prefill_tokens_per_s=1000.0,
        )
        self.thread = threading.Thread(target=self.scheduler.run)
        self.thread.start()

    def finished(self) -> set[str]:
        done: set[str] = set()
        for event in list(self.events):
            if isinstance(event, protocol.Step):
                done |= {d.id for d in event.d if d.fin is not None or d.err is not None}
        return done

    def ask(self, name: str, tokens: list[int], stable_prefix: int) -> None:
        self.scheduler.submit(
            Submission(
                id=name,
                tokens=tokens,
                max_tokens=4,
                initial_state="normal",
                parse_markers=False,
                echo_text=None,
                sampling=None,
                stop=[],
                tools=None,
                logprobs=False,
                top_logprobs=0,
                priority=0,
                arrived=time.monotonic(),
                stable_prefix=stable_prefix,
            )
        )
        deadline = time.monotonic() + WAIT_S
        while name not in self.finished() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert name in self.finished()

    def close(self) -> None:
        self.scheduler.stop()
        self.thread.join(timeout=30.0)


def _prompt(seed: int, tail: int) -> list[int]:
    shared = [3 + (i * 7) % 200 for i in range(STABLE_TOKENS)]
    return shared + [3 + (seed * 13 + i) % 200 for i in range(tail)]


@pytest.fixture
def rig(model_path: Path, tokenizer: Any) -> Any:
    model = tiny_qwen.build_model("qwen3_5", dtype=mx.float32)
    made = Rig(model_path, tokenizer, model)
    yield made
    made.close()


def test_the_state_after_the_stable_prefix_is_kept_and_reused(rig: Rig) -> None:
    rig.ask("a", _prompt(1, TAIL_TOKENS), STABLE_TOKENS)
    assert any(len(entry.tokens) == STABLE_TOKENS for entry in rig.cache._entries.values())
    before = rig.cache.counters.cached_tokens
    rig.ask("b", _prompt(2, TAIL_TOKENS + 5), STABLE_TOKENS)
    assert rig.cache.counters.cached_tokens - before == STABLE_TOKENS


def test_a_prompt_without_a_stable_prefix_is_not_split(rig: Rig) -> None:
    rig.ask("a", _prompt(1, TAIL_TOKENS), 0)
    assert all(len(entry.tokens) != STABLE_TOKENS for entry in rig.cache._entries.values())


def test_a_trimmable_model_keeps_no_extra_states(model_path: Path, tokenizer: Any) -> None:
    model = tiny_generic.build_model("llama", bits=None, dtype=mx.float32, layers=2)
    made = Rig(model_path, tokenizer, model)
    try:
        made.ask("a", _prompt(1, TAIL_TOKENS), STABLE_TOKENS)
        assert all(len(entry.tokens) != STABLE_TOKENS for entry in made.cache._entries.values())
    finally:
        made.close()

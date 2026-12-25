"""A tokenizer and a scheduler rig that need no model folder: a tiny synthetic recurrent model."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import mlx.core as mx
import tiny_generic
import tiny_qwen

from silica_engine import protocol
from silica_engine.config import EngineConfig
from silica_engine.memory import MemoryGovernor, MemoryPlan, Pressure
from silica_engine.prefix_cache import BLOCK_TOKENS, PrefixCache
from silica_engine.protocol import Sampling
from silica_engine.sampling import SamplerFactory, SamplingDefaults
from silica_engine.scheduler import Scheduler, Submission

GIB = 1024**3
VOCAB = 256
EOS = 0
WAIT_S = 60.0


class FakeDetokenizer:
    def __init__(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.last_segment = f"<{token}>"

    def finalize(self) -> None:
        self.last_segment = ""


THINK_START = 5
THINK_END = 6
NEWLINE_TOKEN = 7
TEMPLATE_WITH_NEWLINES = "{{ '<6>\\n\\n' }}"


class FakeTokenizer:
    """Every token is its own text, `<id>`; no tools. With `thinking`, token 5 opens a reasoning
    block and token 6 closes it."""

    eos_token_ids = frozenset({EOS})
    has_tool_calling = False
    structural_markers: tuple[str, ...] = ()
    response_transitions: ClassVar[dict[str, list[tuple[str, str]]]] = {}
    tool_parser = None

    def __init__(self, *, thinking: bool = False) -> None:
        self.detokenizer = FakeDetokenizer()
        self.has_thinking = thinking
        self.think_start = f"<{THINK_START}>" if thinking else None
        self.think_end = f"<{THINK_END}>" if thinking else None
        self.think_start_tokens = (THINK_START,) if thinking else ()
        self.think_end_tokens = (THINK_END,) if thinking else ()
        self.chat_template = TEMPLATE_WITH_NEWLINES if thinking else None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [NEWLINE_TOKEN for char in text if char == "\n"]

    def __len__(self) -> int:
        return VOCAB

    def decode(self, tokens: list[int]) -> str:
        return "".join(f"<{t}>" for t in tokens)


class Calm:
    def level(self) -> Pressure:
        return Pressure.NORMAL


def build_model(recurrent: bool = True) -> Any:
    if recurrent:
        return tiny_qwen.build_model("qwen3_5", dtype=mx.float32)
    return tiny_generic.build_model("llama", bits=None, dtype=mx.float32, layers=2)


class SchedulerRig:
    """A running scheduler over a tiny model and a RAM-only prefix cache."""

    def __init__(
        self,
        model: Any,
        tmp_path: Path,
        *,
        max_num_seqs: int = 4,
        thinking: bool = False,
        **settings: Any,
    ) -> None:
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
        model_dir = tmp_path / "model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "config.json").write_text("{}")
        config = EngineConfig(
            model=model_dir, socket=tmp_path / "s.sock", max_num_seqs=max_num_seqs, **settings
        )
        self.scheduler = Scheduler(
            model=model,
            tokenizer=FakeTokenizer(thinking=thinking),
            config=config,
            governor=self.governor,
            cache=self.cache,
            samplers=SamplerFactory(SamplingDefaults(), VOCAB),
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

    def submit(self, name: str, tokens: list[int], stable_prefix: int = 0, **extra: Any) -> None:
        fields: dict[str, Any] = {
            "max_tokens": 4,
            "initial_state": "normal",
            "parse_markers": False,
            "stable_prefix": stable_prefix,
            "sampling": Sampling(temperature=0.0),
            **extra,
        }
        self.scheduler.submit(
            Submission(
                id=name,
                tokens=tokens,
                echo_text=None,
                stop=[],
                tools=None,
                logprobs=False,
                top_logprobs=0,
                priority=0,
                arrived=time.monotonic(),
                **fields,
            )
        )

    def wait(self, *names: str) -> None:
        deadline = time.monotonic() + WAIT_S
        while not set(names) <= self.finished() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert set(names) <= self.finished()

    def ask(self, name: str, tokens: list[int], stable_prefix: int = 0, **extra: Any) -> None:
        self.submit(name, tokens, stable_prefix, **extra)
        self.wait(name)

    def deltas(self, name: str) -> list[protocol.Delta]:
        found: list[protocol.Delta] = []
        for event in list(self.events):
            if isinstance(event, protocol.Step):
                found.extend(d for d in event.d if d.id == name)
        return found

    def chunks(self, name: str) -> list[tuple[str, str]]:
        """The (channel, text) pieces a request streamed, without its closing frame."""
        return [(d.c, d.t) for d in self.deltas(name) if d.t]

    def completion_tokens(self, name: str) -> int:
        (last,) = [d for d in self.deltas(name) if d.usage is not None]
        assert last.usage is not None
        return last.usage.completion_tokens

    def usage(self, name: str) -> Any:
        """The usage of a request's closing frame."""
        (last,) = [d for d in self.deltas(name) if d.usage is not None]
        return last.usage

    def close(self) -> None:
        self.scheduler.stop()
        self.thread.join(timeout=30.0)

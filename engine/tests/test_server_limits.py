"""How the request reader treats max_tokens against the context and the KV budget (no model)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from silica_engine import protocol
from silica_engine.errors import InsufficientMemory
from silica_engine.server import RequestReader

PROMPT_TOKENS = 10
MAX_MODEL_LEN = 5000
KV_TOKENS_ALONE = 1510  # room for 1500 generated tokens after the prompt


class _Scheduler:
    stopping = False
    backlog = 0

    def __init__(self) -> None:
        self.submitted: list[Any] = []

    def submit(self, submission: Any) -> None:
        self.submitted.append(submission)


def _reader() -> tuple[RequestReader, _Scheduler, list[Any]]:
    scheduler = _Scheduler()
    sent: list[Any] = []
    prompts = SimpleNamespace(
        max_model_len=MAX_MODEL_LEN,
        build=lambda op: SimpleNamespace(
            tokens=list(range(PROMPT_TOKENS)),
            initial_state="normal",
            parse_markers=False,
            echo_text=None,
            thinking=False,
            stable_prefix=0,
        ),
    )
    reader = RequestReader(
        conn=None,  # type: ignore[arg-type]
        outbox=SimpleNamespace(send=sent.append),  # type: ignore[arg-type]
        scheduler=scheduler,  # type: ignore[arg-type]
        prompts=prompts,  # type: ignore[arg-type]
        samplers=SimpleNamespace(validate=lambda sampling: None),  # type: ignore[arg-type]
        max_waiting=8,
        max_tokens_alone=KV_TOKENS_ALONE,
    )
    return reader, scheduler, sent


def _op(**changes: Any) -> protocol.Generate:
    return protocol.Generate(
        id="g", kind="chat", messages=[{"role": "user", "content": "hi"}], **changes
    )


def test_an_explicit_max_tokens_that_cannot_fit_the_kv_budget_is_refused() -> None:
    reader, scheduler, sent = _reader()
    with pytest.raises(InsufficientMemory, match=r"max_tokens \(4000\)"):
        reader._generate(_op(max_tokens=4000))
    assert scheduler.submitted == []
    assert sent == []


def test_an_explicit_max_tokens_that_fits_is_kept() -> None:
    reader, scheduler, _ = _reader()
    reader._generate(_op(max_tokens=1500))
    assert scheduler.submitted[0].max_tokens == 1500


def test_the_default_max_tokens_is_clamped_to_the_kv_budget() -> None:
    reader, scheduler, _ = _reader()
    reader._generate(_op())
    assert scheduler.submitted[0].max_tokens == KV_TOKENS_ALONE - PROMPT_TOKENS

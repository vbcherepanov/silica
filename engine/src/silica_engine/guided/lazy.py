"""Structured output that is still being prepared when the engine says `ready`.

Building the llguidance tokenizer takes about half a second; a request that uses no constraint
never needs it. The engine advertises the feature as soon as it knows it will exist, and the
first constrained request waits for the build.
"""

from __future__ import annotations

import importlib.util
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from silica_engine.modalities.errors import UnsupportedFeature

if TYPE_CHECKING:
    from silica_engine.guided.factory import Compiled, GuideFactory
    from silica_engine.guided.guard import Guard
    from silica_engine.protocol import GrammarSpec, ResponseFormat

STRUCTURED_OUTPUT: Final = ("json_object", "json_schema", "grammar")


class Guides(Protocol):
    """What the reader and the scheduler need from structured output."""

    @property
    def capabilities(self) -> list[str]: ...

    def plan(
        self,
        *,
        response_format: ResponseFormat | None,
        grammar: GrammarSpec | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
    ) -> Compiled | None: ...

    def guard(self, compiled: Compiled, thinking: str) -> Guard: ...


def available(model_dir: Path) -> bool:
    """Whether a factory can be built for this model: the library is installed and the model has
    the tokenizer.json llguidance reads."""
    return (
        importlib.util.find_spec("llguidance") is not None
        and (model_dir / "tokenizer.json").is_file()
    )


class LazyGuides:
    """Guides that are built on first use, or earlier when `ensure` is called."""

    def __init__(self, build: Callable[[], GuideFactory | None]) -> None:
        self._build = build
        self._lock = threading.Lock()
        self._building: Future[GuideFactory | None] | None = None

    @property
    def capabilities(self) -> list[str]:
        return list(STRUCTURED_OUTPUT)

    def ensure(self) -> Future[GuideFactory | None]:
        """Start the build if it has not started; safe to call from any thread."""
        with self._lock:
            if self._building is None:
                self._building = Future()
                threading.Thread(target=self._run, name="guides", daemon=True).start()
            return self._building

    def _run(self) -> None:
        assert self._building is not None
        try:
            self._building.set_result(self._build())
        except Exception as exc:  # noqa: BLE001 - handed to whoever waits for the build
            self._building.set_exception(exc)

    def _factory(self) -> GuideFactory:
        factory = self.ensure().result()
        if factory is None:
            raise UnsupportedFeature(
                "structured output is not available for this model "
                "(response_format, grammar, forced tool_choice)"
            )
        return factory

    def plan(
        self,
        *,
        response_format: ResponseFormat | None,
        grammar: GrammarSpec | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
    ) -> Compiled | None:
        constrained = (
            grammar is not None
            or (response_format is not None and response_format.type != "text")
            or bool(tools)
            or tool_choice not in (None, "auto", "none")
        )
        if not constrained:
            return None
        return self._factory().plan(
            response_format=response_format,
            grammar=grammar,
            tools=tools,
            tool_choice=tool_choice,
        )

    def guard(self, compiled: Compiled, thinking: str) -> Guard:
        return self._factory().guard(compiled, thinking)

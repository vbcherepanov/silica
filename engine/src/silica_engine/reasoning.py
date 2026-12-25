"""Turn the request's `reasoning_effort` into the chat template arguments a model understands."""

from __future__ import annotations

import re
from typing import Any

EFFORT_NONE = "none"
# The levels a template can name, weakest first. A request value is moved to the nearest one.
EFFORT_SCALE: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")
EFFORT_VALUES: frozenset[str] = frozenset((EFFORT_NONE, *EFFORT_SCALE))

_OFF_LITERALS: tuple[str, ...] = ("off", "none")
_LITERAL = re.compile(r"""['"](off|none|minimal|low|medium|high|xhigh)['"]""")
_EFFORT_NAME = re.compile(r"\breasoning_effort\b")
_THINKING_NAME = re.compile(r"\benable_thinking\b")

KEY_EFFORT = "reasoning_effort"
KEY_THINKING = "enable_thinking"


def template_text(source: Any) -> str:
    """The text of a chat template as tokenizers hold it: a string, or named templates."""
    if isinstance(source, str):
        return source
    if isinstance(source, dict):
        chosen = source.get("default")
        if isinstance(chosen, str):
            return chosen
        return "\n".join(value for value in source.values() if isinstance(value, str))
    return ""


def _nearest(level: str, supported: list[str]) -> str:
    """The supported level closest to `level` on the scale; a tie goes to the stronger one."""
    want = EFFORT_SCALE.index(level)
    return min(
        supported,
        key=lambda name: (abs(EFFORT_SCALE.index(name) - want), -EFFORT_SCALE.index(name)),
    )


def apply_reasoning_effort(
    template: Any, kwargs: dict[str, Any], effort: str | None
) -> dict[str, Any]:
    """`kwargs` (server defaults overlaid by the request's) extended with what `effort` means to
    the model whose chat template source is `template`.

    Arguments the caller set explicitly always win. A template that has no thinking switch gets
    `kwargs` back as they are."""
    if effort is None:
        return kwargs
    if effort not in EFFORT_VALUES:
        raise ValueError(f"unknown reasoning effort {effort!r}")
    if KEY_EFFORT in kwargs or kwargs.get(KEY_THINKING) is False:
        return kwargs
    added = _switch(template_text(template), effort, explicit_thinking=KEY_THINKING in kwargs)
    return {**kwargs, **added} if added else kwargs


def _switch(source: str, effort: str, *, explicit_thinking: bool) -> dict[str, Any]:
    """The template argument that carries `effort` for the template `source`, if it has one."""
    named = set(_LITERAL.findall(source))
    uses_thinking = _THINKING_NAME.search(source) is not None
    if _EFFORT_NAME.search(source):
        chosen = _template_level(effort, named, uses_thinking)
        if chosen is not None:
            # Thinking switched on by the caller must not meet an `off` the template refuses.
            return {} if explicit_thinking and chosen in _OFF_LITERALS else {KEY_EFFORT: chosen}
    if uses_thinking and not explicit_thinking:
        return {KEY_THINKING: effort != EFFORT_NONE}
    return {}


def _template_level(effort: str, named: set[str], uses_thinking: bool) -> str | None:
    """The `reasoning_effort` value to pass, or None when the template offers no fitting one."""
    supported = [name for name in EFFORT_SCALE if name in named]
    if effort == EFFORT_NONE:
        for literal in _OFF_LITERALS:
            if literal in named:
                return literal
        if uses_thinking or not supported:
            return None
        return supported[0]
    if not supported:
        return None
    return _nearest(effort, supported)

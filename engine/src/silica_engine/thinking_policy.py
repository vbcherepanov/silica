"""Which reasoning budget a request gets: a number of tokens, none, or one derived from its length.

A model told to reason hard can spend its whole output on the reasoning block and never answer.
The automatic budget leaves room for the answer whatever the request's length is: it is a share
of the tokens the request may generate, so it needs no number chosen for a model or a machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Literal

AUTO: Final = "auto"
OFF: Final = "off"
WORDS: Final = (AUTO, OFF)

# A setting as the command line, a load frame and a request spell it.
BudgetWord = Literal["auto", "off"]
BudgetSetting = int | BudgetWord

DEFAULT_SETTING: Final[BudgetSetting] = AUTO
# The share of a request's output the reasoning may take under `auto`; the rest is the answer's.
AUTO_SHARE: Final = Fraction(1, 2)

# Template arguments that switch reasoning off, and the values that do it.
_KEY_THINKING: Final = "enable_thinking"
_KEY_EFFORT: Final = "reasoning_effort"
_EFFORT_OFF: Final = frozenset({"off", "none"})
_TEMPLATE_SIGNS: Final = ("<think>", _KEY_THINKING, _KEY_EFFORT)


@dataclass(frozen=True, slots=True)
class Resolved:
    """The budget of one request: `limit` tokens of reasoning (None: no limit), and whether the
    engine derived it."""

    limit: int | None = None
    automatic: bool = False


UNLIMITED: Final = Resolved()


def parse_setting(text: str) -> BudgetSetting:
    """`auto`, `off` or a whole number of tokens, as written on a command line. A negative number
    is the caller's to refuse, where it can name the setting."""
    value = text.strip().lower()
    if value == AUTO:
        return AUTO
    if value == OFF:
        return OFF
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"expected {AUTO!r}, {OFF!r} or a token count, got {text!r}") from exc


def automatic_limit(max_tokens: int) -> int:
    """The automatic budget of a request that may generate `max_tokens`."""
    return int(max(max_tokens, 0) * AUTO_SHARE)


def resolve(request: BudgetSetting | None, server: BudgetSetting, max_tokens: int) -> Resolved:
    """The budget in force: the request's own setting, else the server's. `max_tokens` is what the
    request may generate (its own limit, or the context left after the prompt)."""
    setting = server if request is None else request
    if setting == OFF:
        return UNLIMITED
    if setting == AUTO:
        return Resolved(limit=automatic_limit(max_tokens), automatic=True)
    return Resolved(limit=int(setting))


def template_can_reason(template: str, kwargs: dict[str, object]) -> bool:
    """Whether a chat template rendered with `kwargs` can open a reasoning block. For engines that
    never see the rendered prompt's state (llama-server renders it itself)."""
    if not any(sign in template for sign in _TEMPLATE_SIGNS):
        return False
    if kwargs.get(_KEY_THINKING) is False:
        return False
    return str(kwargs.get(_KEY_EFFORT, "")).lower() not in _EFFORT_OFF

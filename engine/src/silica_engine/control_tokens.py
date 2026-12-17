"""Keeping text that comes from outside apart from the control tokens of the chat template."""

from __future__ import annotations

import re
from typing import Any, Final

# Roles whose text is written by someone other than the operator or the model.
_OUTSIDE_ROLES: Final = frozenset({"user", "tool"})
# Formats people name in their prompts and expect the model to recognise; they open no turn.
_FORMAT_MARKERS: Final = ("<tool_response>", "</tool_response>")
# A Unicode noncharacter: marks where a control token was split, until the prompt is encoded.
_SPLIT: Final = "\ufdd0"


class ControlTokens:
    """Splits control tokens such as `<|im_end|>` found in the text of users and tools, so that
    the tokenizer reads them as ordinary characters and they cannot close a turn or open one."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        formats = {
            *_FORMAT_MARKERS,
            *(
                getattr(tokenizer, name, None)
                for name in ("think_start", "think_end", "tool_call_start", "tool_call_end")
            ),
        }
        added = getattr(tokenizer, "added_tokens_decoder", None) or {}
        control = {
            token.content
            for token in added.values()
            if token.special and len(token.content) > 1 and token.content not in formats
        }
        # Longest first: one control token may begin with another.
        ordered = sorted(control, key=lambda text: (-len(text), text))
        self._pattern = re.compile("|".join(map(re.escape, ordered))) if ordered else None

    def shield(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        """`messages` with every outside control token split, and whether there was any."""
        if self._pattern is None:
            return messages, False
        shielded = [
            {**message, "content": self._shield_content(message.get("content"))}
            if message.get("role") in _OUTSIDE_ROLES
            else message
            for message in messages
        ]
        found = any(new != old for new, old in zip(shielded, messages, strict=True))
        return (shielded, True) if found else (messages, False)

    def _shield_content(self, content: Any) -> Any:
        if isinstance(content, str):
            assert self._pattern is not None
            return self._pattern.sub(lambda m: f"{m[0][0]}{_SPLIT}{m[0][1:]}", content)
        if isinstance(content, list):
            return [
                {**part, "text": self._shield_content(part["text"])}
                if isinstance(part, dict) and isinstance(part.get("text"), str)
                else part
                for part in content
            ]
        return content

    def encode(self, prompt: str) -> list[int]:
        """Token ids of a prompt rendered from shielded messages."""
        return [
            int(token)
            for piece in prompt.split(_SPLIT)
            if piece
            for token in self._tokenizer.encode(piece, add_special_tokens=False)
        ]

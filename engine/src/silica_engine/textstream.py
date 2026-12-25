"""Per-sequence text pipeline: tokens -> text -> channels (content, reasoning, tool calls)."""

from __future__ import annotations

import json
from typing import Any, Final

from mlx_lm.generate import TextStateMachine

from silica_engine import log
from silica_engine.protocol import ToolCall

CHANNEL_CONTENT: Final = "content"
CHANNEL_REASONING: Final = "reasoning"
_STATE_NORMAL: Final = "normal"
_STATE_REASONING: Final = "reasoning"
_STATE_TOOL: Final = "tool"
REPLACEMENT_CHAR: Final = "\ufffd"

Chunk = tuple[str, str]

_log = log.get("textstream")


class StopMatcher:
    """Finds stop strings in a text stream, holding back text that may begin one."""

    def __init__(self, stops: list[str]) -> None:
        self._stops = [s for s in stops if s]
        self._hold = max((len(s) for s in self._stops), default=1) - 1
        self._buffer = ""

    def feed(self, text: str) -> tuple[str, bool]:
        """Returns the text safe to emit and whether a stop string was found."""
        if not self._stops:
            return text, False
        buffer = self._buffer + text
        cut = min((i for s in self._stops if (i := buffer.find(s)) != -1), default=-1)
        if cut != -1:
            self._buffer = ""
            return buffer[:cut], True
        keep = 0
        for size in range(min(self._hold, len(buffer)), 0, -1):
            tail = buffer[-size:]
            if any(s.startswith(tail) for s in self._stops):
                keep = size
                break
        self._buffer = buffer[len(buffer) - keep :]
        return buffer[: len(buffer) - keep], False

    def flush(self) -> str:
        text, self._buffer = self._buffer, ""
        return text


class TextPipeline:
    def __init__(
        self,
        tokenizer: Any,
        *,
        machine: TextStateMachine | None,
        initial_state: str,
        stop: list[str],
        tools: list[dict[str, Any]] | None,
    ) -> None:
        self._detokenizer = tokenizer.detokenizer
        self._tool_parser = tokenizer.tool_parser
        self._machine_state = machine.make_state(initial_state) if machine is not None else None
        self._previous = initial_state
        self._stop = StopMatcher(stop)
        self._tools = tools
        self._tool_text = ""
        self.tool_calls: list[ToolCall] = []
        self.stopped = False

    @property
    def reasoning(self) -> bool:
        """Whether the text so far leaves the stream inside its reasoning block."""
        return self._machine_state is not None and self._machine_state[0] == _STATE_REASONING

    def push(self, token: int) -> list[Chunk]:
        """Feed one generated token; returns the text that became emittable."""
        self._detokenizer.add_token(token)
        return self.push_text(self._detokenizer.last_segment)

    def push_text(self, text: str) -> list[Chunk]:
        """Feed text the caller detokenized itself (an engine that streams text, not tokens)."""
        return self._route(text, final=False)

    def finish(self) -> list[Chunk]:
        """Flush everything still held back. Call once, when generation ended by itself."""
        self._detokenizer.finalize()
        return self.finish_text(self._detokenizer.last_segment)

    def finish_text(self, text: str) -> list[Chunk]:
        """As `finish`, for a caller that detokenized the last piece itself."""
        # Generation can end inside a multi-byte character (max_tokens); the detokenizer then
        # decodes the dangling bytes as U+FFFD. Half a character is not text: drop it.
        chunks = self._route(text.rstrip(REPLACEMENT_CHAR), final=True)
        if self._tool_text:
            self._close_tool_call(chunks)
        if not self.stopped:
            tail = self._stop.flush()
            if tail:
                chunks.append((CHANNEL_CONTENT, tail))
        return chunks

    def _route(self, text: str, *, final: bool) -> list[Chunk]:
        if self._machine_state is None:
            segments: list[tuple[str | None, str]] = [(_STATE_NORMAL, text)]
        else:
            self._machine_state, segments = TextStateMachine.split(self._machine_state, text)
            if final:
                self._machine_state, flushed, state = TextStateMachine.flush(self._machine_state)
                segments.append((state, flushed))
        chunks: list[Chunk] = []
        for state, piece in segments:
            if self._previous == _STATE_TOOL and state != _STATE_TOOL:
                self._close_tool_call(chunks)
            if state == _STATE_TOOL:
                self._tool_text += piece
            elif state == _STATE_REASONING:
                if piece:
                    chunks.append((CHANNEL_REASONING, piece))
            elif state == _STATE_NORMAL:
                self._emit_content(piece, chunks)
            if state is not None:
                self._previous = state
        return chunks

    def _emit_content(self, piece: str, chunks: list[Chunk]) -> None:
        if self.stopped or not piece:
            return
        safe, hit = self._stop.feed(piece)
        if safe:
            chunks.append((CHANNEL_CONTENT, safe))
        if hit:
            self.stopped = True

    def _close_tool_call(self, chunks: list[Chunk]) -> None:
        text, self._tool_text = self._tool_text, ""
        if not text.strip():
            return
        try:
            parsed = self._tool_parser(text, self._tools)
            calls = parsed if isinstance(parsed, list) else [parsed]
            converted = [
                ToolCall(
                    name=str(call["name"]),
                    arguments=(
                        call["arguments"]
                        if isinstance(call["arguments"], str)
                        else json.dumps(call["arguments"], ensure_ascii=False)
                    ),
                )
                for call in calls
            ]
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            # Malformed model output: hand the raw text to the client instead of losing it.
            _log.warning("tool_call_unparseable", error=f"{type(exc).__name__}: {exc}")
            chunks.append((CHANNEL_CONTENT, text))
            return
        self.tool_calls.extend(converted)

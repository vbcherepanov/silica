"""Text rules of live transcription by re-transcription: which prefix of a growing hypothesis
is safe to send, and how text of different audio ranges is joined. Pure functions, no MLX."""

from __future__ import annotations

from typing import Final

# Scripts written without spaces between words: every character gap is a possible break.
_UNSPACED_RANGES: Final = (
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x1000, 0x109F),  # Myanmar
    (0x1780, 0x17FF),  # Khmer
    (0x2E80, 0x2FDF),  # CJK radicals
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF66, 0xFF9F),  # half-width Katakana
    (0x20000, 0x2FA1F),  # CJK extensions B to F, compatibility supplement
)
# Characters that continue a word although they are not letters or digits.
_WORD_JOINERS: Final = "'\u2019-_"
# Characters that attach to the word before them.
_CLOSING_PUNCTUATION: Final = ".,;:!?)]}%\u2026\u3001\u3002"


def is_unspaced(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _UNSPACED_RANGES)


def _in_word(char: str) -> bool:
    return (char.isalnum() or char in _WORD_JOINERS) and not is_unspaced(char)


def is_break(left: str, right: str) -> bool:
    """Whether a word can end between two adjacent characters."""
    return not (_in_word(left) and _in_word(right))


def normalize(text: str) -> str:
    """Whitespace collapsed to single spaces, trimmed."""
    return " ".join(text.split())


def join(head: str, tail: str) -> str:
    """Text of two consecutive audio ranges: a space between words, none before punctuation or
    next to an unspaced script."""
    if not head or not tail:
        return head or tail
    if is_unspaced(head[-1]) or is_unspaced(tail[0]) or tail[0] in _CLOSING_PUNCTUATION:
        return head + tail
    return f"{head} {tail}"


def stable_length(previous: str, current: str) -> int:
    """Length of the prefix of `current` that `previous` and `current` agree on and that ends
    where a word ends.

    The two texts are the hypotheses of two consecutive passes over a growing audio buffer. A
    prefix both of them show, followed by a word break in the texts that continue, will not be
    revised by a later pass of the same audio: it is safe to send. The last word of a text is
    never counted unless the other text shows it ended, because more audio may extend it.
    Returns 0 when nothing is stable yet.
    """
    limit = 0
    for old, new in zip(previous, current, strict=False):
        if old != new:
            break
        limit += 1
    for end in range(limit, 0, -1):
        if _ends_word(previous, current, end):
            return len(current[:end].rstrip())
    return 0


def _ends_word(previous: str, current: str, end: int) -> bool:
    """Whether both texts, equal up to `end`, have a word end there; the text that stops at
    `end` says nothing, the other one decides."""
    decided = False
    for text in (previous, current):
        if end >= len(text):
            continue
        if not is_break(text[end - 1], text[end]):
            return False
        decided = True
    return decided

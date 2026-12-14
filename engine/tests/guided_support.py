"""Helpers for the structured-output tests: random walks through a grammar."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
from llguidance import LLMatcher, LLTokenizer
from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

CLOSERS = frozenset({'"', "}", "]", '"}', '"]', "}}", "]}", "}]", "]]", '"}}', '"]}'})
WALK_CAP = 120
WALK_LIMIT = 3000
# More allowed tokens than this means the grammar is in free text.
FREE_TEXT_STATES = 1000


@dataclass(slots=True)
class Walk:
    tokens: list[int] = field(default_factory=list)
    text: str = ""
    finished: bool = False


def allowed_tokens(matcher: LLMatcher, vocab: int) -> np.ndarray:
    bits = allocate_token_bitmask(1, vocab)
    fill_next_token_bitmask(matcher, bits, 0)
    flags = np.unpackbits(bits.view(np.uint8), bitorder="little")[:vocab]
    return np.flatnonzero(flags)


_closers: dict[int, np.ndarray] = {}


def _closer_ids(tokenizer: LLTokenizer, vocab: int) -> np.ndarray:
    key = id(tokenizer)
    if key not in _closers:
        ids = [t for t in range(vocab) if tokenizer.decode_str([t]).strip() in CLOSERS]
        _closers[key] = np.array(ids, dtype=np.int64)
    return _closers[key]


def random_walk(
    tokenizer: LLTokenizer,
    matcher: LLMatcher,
    vocab: int,
    rng: random.Random,
    *,
    end_chance: float = 0.5,
    terminators: tuple[str, ...] = (),
) -> Walk:
    """Sample tokens uniformly among the ones the grammar allows until it accepts an end.

    Past `WALK_CAP` tokens the walk prefers tokens that close what is open, and tries to write
    one of `terminators`, the text that ends a free-form span a grammar would otherwise never
    be pushed out of by chance.
    """
    eos = np.array(tokenizer.eos_tokens, dtype=np.int64)
    closers = _closer_ids(tokenizer, vocab)
    walk = Walk()
    for step in range(WALK_LIMIT):
        allowed = allowed_tokens(matcher, vocab)
        is_end = np.isin(allowed, eos)
        ends, rest = allowed[is_end], allowed[~is_end]
        if len(ends) and (not len(rest) or step >= WALK_CAP or rng.random() < end_chance / 10):
            walk.finished = True
            break
        if not len(rest):
            break
        choice = rest
        if step >= WALK_CAP:
            closing = rest[np.isin(rest, closers)]
            choice = closing if len(closing) else rest
        if step >= WALK_CAP and terminators and len(rest) > FREE_TEXT_STATES:
            ending = tokenizer.tokenize_str(terminators[step % len(terminators)])
            before = matcher.try_consume_tokens(ending)
            walk.tokens += ending[:before]
            if before:
                continue
        token = int(choice[rng.randrange(len(choice))])
        if not matcher.consume_token(token):
            raise AssertionError(f"the mask allowed token {token} but the matcher refused it")
        walk.tokens.append(token)
    walk.text = tokenizer.decode_bytes(walk.tokens).decode("utf-8", errors="replace")
    return walk


def random_schema(rng: random.Random, depth: int = 0) -> dict[str, object]:  # noqa: PLR0911
    """A random JSON schema whose documents are all short enough for a random walk to finish."""
    kinds = ["string", "integer", "number", "boolean", "null", "enum", "pattern"]
    if depth < 3:
        kinds += ["array", "object", "object", "anyOf"]
    kind = rng.choice(kinds)
    if kind == "string":
        low = rng.randint(0, 2)
        return {"type": "string", "minLength": low, "maxLength": low + rng.randint(0, 5)}
    if kind == "pattern":
        return {"type": "string", "pattern": "^[a-z]{2,5}$"}
    if kind == "integer":
        low = rng.randint(-50, 50)
        return {"type": "integer", "minimum": low, "maximum": low + rng.randint(0, 200)}
    if kind == "number":
        return {"type": "number", "minimum": 0, "maximum": rng.choice([1, 10, 1000])}
    if kind == "boolean":
        return {"type": "boolean"}
    if kind == "null":
        return {"type": "null"}
    if kind == "enum":
        return {
            "enum": rng.sample(["red", "green", "blue", 1, 2, 3, True, None], rng.randint(1, 4))
        }
    if kind == "array":
        low = rng.randint(0, 2)
        return {
            "type": "array",
            "items": random_schema(rng, depth + 1),
            "minItems": low,
            "maxItems": low + rng.randint(0, 3),
        }
    if kind == "anyOf":
        return {"anyOf": [random_schema(rng, depth + 1) for _ in range(rng.randint(2, 3))]}
    names = rng.sample(
        ["id", "name", "tags", "owner", "size", "ok", "note", "kind"], rng.randint(1, 4)
    )
    properties = {name: random_schema(rng, depth + 1) for name in names}
    required = [n for n in names if rng.random() < 0.6]
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }

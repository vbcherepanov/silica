"""Putting a cache back after a verify pass rejected part of what it was fed.

A verify pass pushes the last token and K draft tokens through the model in one go, so every
cache has K+1 new positions of which only some are kept. How a cache gives the rest back
depends on its kind:

* key/value caches are trimmed by the number of rejected positions;
* recurrent caches (the GatedDeltaNet conv and state of the Qwen3.5 family) cannot be trimmed,
  because one state summarises the whole past. They are snapshotted before the pass; after a
  partial acceptance the snapshot is restored and the accepted tokens are replayed.

Arrays are immutable, so a snapshot is a copy of the list that holds them, not of the data.
"""

from __future__ import annotations

from typing import Any

from mlx_lm.models.cache import ArraysCache, RotatingKVCache

Snapshot = list[list[Any] | None]


def is_recurrent(entry: Any) -> bool:
    return isinstance(entry, ArraysCache)


def supported(cache: list[Any]) -> bool:
    """Every layer's cache is either trimmable or a recurrent state that can be snapshotted."""
    return all(is_recurrent(entry) or entry.is_trimmable() for entry in cache)


def has_recurrent(cache: list[Any]) -> bool:
    return any(is_recurrent(entry) for entry in cache)


def can_trim(cache: list[Any], positions: int = 0) -> bool:
    """Whether the key/value layers can take `positions` more positions and give them back.

    A sliding-window cache is only trimmable while nothing has been overwritten: once the new
    positions would pass the window, rejected drafts would stay inside it and real positions
    would be dropped.
    """
    for entry in cache:
        if is_recurrent(entry):
            continue
        if isinstance(entry, RotatingKVCache):
            if entry.offset + positions > entry.max_size:
                return False
        elif not entry.is_trimmable():
            return False
    return True


def snapshot(cache: list[Any]) -> Snapshot:
    return [list(entry.cache) if is_recurrent(entry) else None for entry in cache]


def restore(cache: list[Any], saved: Snapshot) -> None:
    for entry, state in zip(cache, saved, strict=True):
        if state is not None:
            entry.cache = list(state)


def record(cache: list[Any], on: bool) -> None:
    """Ask recurrent layers that can, to keep what is needed to rewind a multi-position pass.

    Layers that cannot simply ignore the flag; `rewind` then reports that it did not handle them.
    """
    for entry in cache:
        if is_recurrent(entry):
            entry.recording = on
            if on:
                entry.select = None


def release(cache: list[Any]) -> None:
    for entry in cache:
        if is_recurrent(entry):
            entry.select = None


def rewind(cache: list[Any], positions: int) -> bool:
    """Put every recurrent layer in the state it had after the first `positions` positions of
    the last recorded pass. False if some layer did not record, and nothing was changed."""
    entries = [entry for entry in cache if is_recurrent(entry)]
    if any(getattr(entry, "select", None) is None for entry in entries):
        return False
    for entry in entries:
        conv, recurrent = entry.select(positions)
        entry.cache[0], entry.cache[1] = conv, recurrent
    release(cache)
    return True


def trim(cache: list[Any], positions: int) -> None:
    """Give back the last `positions` positions of every key/value layer."""
    if positions <= 0:
        return
    for entry in cache:
        if not is_recurrent(entry):
            entry.trim(positions)

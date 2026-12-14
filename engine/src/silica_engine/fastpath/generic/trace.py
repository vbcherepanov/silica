"""Finds quantized projections that read the very same input array during a decode step."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import make_prompt_cache

TRACE_TOKEN: Final = 1


@dataclass(frozen=True, slots=True)
class Siblings:
    """Quantized linears that were all called with one input array, in call order."""

    paths: tuple[str, ...]
    modules: tuple[Any, ...]


@contextmanager
def _recorded(calls: list[tuple[Any, mx.array]]) -> Iterator[None]:
    original = nn.QuantizedLinear.__call__

    def recording(self: nn.QuantizedLinear, x: mx.array) -> mx.array:
        calls.append((self, x))
        return original(self, x)

    nn.QuantizedLinear.__call__ = recording
    try:
        yield
    finally:
        nn.QuantizedLinear.__call__ = original


def _decode_once(model: Any) -> list[tuple[Any, mx.array]]:
    calls: list[tuple[Any, mx.array]] = []
    with _recorded(calls):
        model(mx.array([[TRACE_TOKEN]]), cache=make_prompt_cache(model))
    return calls


def trace_siblings(model: Any) -> list[Siblings]:
    """Sets of exact `nn.QuantizedLinear` modules that always share their input.

    A module qualifies only if every call it made in the step used the same array as the others
    of its set, and it sits at exactly one place in the module tree. The step is built lazily
    and never evaluated.
    """
    calls = _decode_once(model)
    places: defaultdict[int, list[str]] = defaultdict(list)
    for path, module in model.named_modules():
        places[id(module)].append(path)
    by_input: dict[int, list[Any]] = {}
    keep_alive: list[mx.array] = []
    inputs_of: defaultdict[int, set[int]] = defaultdict(set)
    for module, x in calls:
        if type(module) is not nn.QuantizedLinear:
            continue
        members = by_input.setdefault(id(x), [])
        keep_alive.append(x)
        if all(member is not module for member in members):
            members.append(module)
        inputs_of[id(module)].add(id(x))
    groups: list[Siblings] = []
    seen: set[tuple[int, ...]] = set()
    for members in by_input.values():
        ids = tuple(id(member) for member in members)
        if len(members) < 2 or ids in seen:
            continue
        if any(len(inputs_of[i]) != 1 or len(places[i]) != 1 for i in ids):
            continue
        seen.add(ids)
        groups.append(Siblings(tuple(places[i][0] for i in ids), tuple(members)))
    return groups

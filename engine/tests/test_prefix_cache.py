from __future__ import annotations

import itertools
import sqlite3
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from silica_engine import prefix_cache
from silica_engine.disk_budget import DiskGuard, DiskUsage
from silica_engine.prefix_cache import (
    BLOCK_TOKENS,
    PrefixCache,
    chain_hashes,
    common_prefix,
    model_fingerprint,
)

HEADS = 2
HEAD_DIM = 4
LAYERS = 2
BIG = 1 << 40
WAIT_S = 10.0
# A prefill this slow makes every test entry worth keeping on disk.
SLOW_PREFILL_TOKENS_PER_S = 1.0


def _tokens(start: int, count: int) -> list[int]:
    return list(range(start, start + count))


def _array(values: list[int]) -> Any:
    return np.asarray(values, dtype=np.uint32)


def _state(count: int, layers: int = LAYERS) -> list[KVCache]:
    """KV state whose key at position i holds the value i, so slices can be verified."""
    positions = mx.arange(count).astype(mx.float16)
    keys = mx.broadcast_to(positions[None, None, :, None], (1, HEADS, count, HEAD_DIM))
    state: list[KVCache] = []
    for _ in range(layers):
        layer = KVCache()
        layer.update_and_fetch(keys, keys * 2)
        state.append(layer)
    mx.eval([c.state for c in state])
    return state


def _positions(cache: list[Any], length: int) -> list[float]:
    keys, values = cache[0].keys_and_values()
    assert keys.shape[2] == length
    assert values[0, 0, :, 0].tolist() == [2 * p for p in keys[0, 0, :, 0].tolist()]
    return [float(p) for p in keys[0, 0, :, 0].tolist()]


def _make(
    *,
    ram: int = BIG,
    min_tokens: int = BLOCK_TOKENS,
    disk: Path | None = None,
    disk_cap: int = BIG,
    prefill_rate: float = SLOW_PREFILL_TOKENS_PER_S,
) -> PrefixCache:
    cache = PrefixCache(
        ram_cap_bytes=ram,
        min_tokens=min_tokens,
        disk_dir=disk,
        disk_cap_bytes=disk_cap,
        spill_backlog_bytes=BIG,
    )
    cache.set_prefill_rate(prefill_rate)
    return cache


def _wait(cache: PrefixCache, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        cache.poll()
        if condition():
            return
        time.sleep(0.005)
    pytest.fail("condition not reached before the deadline")


def _wait_idle(cache: PrefixCache) -> None:
    _wait(cache, lambda: cache.spills_in_flight == 0)


def _state_bytes() -> int:
    probe = _make()
    probe.insert(_tokens(0, BLOCK_TOKENS), _state(BLOCK_TOKENS))
    return probe.ram_bytes


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strictly increasing wall clock, so LRU order never depends on timer resolution."""
    ticks = itertools.count(1_000)
    fake = types.SimpleNamespace(time=lambda: float(next(ticks)), monotonic=time.monotonic)
    monkeypatch.setattr(prefix_cache, "time", fake)


@pytest.fixture
def caches() -> Iterator[list[PrefixCache]]:
    opened: list[PrefixCache] = []
    yield opened
    for cache in opened:
        cache.close(0.0)


def _open(caches: list[PrefixCache], **kwargs: Any) -> PrefixCache:
    cache = _make(**kwargs)
    caches.append(cache)
    return cache


# --- chain_hashes / common_prefix ------------------------------------------------------------


def test_chain_hashes_has_one_entry_per_full_block() -> None:
    assert chain_hashes(_array([])) == []
    assert chain_hashes(_array(_tokens(0, BLOCK_TOKENS - 1))) == []
    assert len(chain_hashes(_array(_tokens(0, BLOCK_TOKENS)))) == 1
    assert len(chain_hashes(_array(_tokens(0, BLOCK_TOKENS * 3 + 5)))) == 3


def test_chain_hashes_are_deterministic() -> None:
    tokens = _array(_tokens(0, 100))
    assert chain_hashes(tokens) == chain_hashes(tokens.copy())


def test_chain_hashes_share_the_hash_of_a_common_prefix() -> None:
    a = _array(_tokens(0, 96))
    b = _array([*_tokens(0, 64), *_tokens(500, 32)])
    ha, hb = chain_hashes(a), chain_hashes(b)
    assert ha[:2] == hb[:2]
    assert ha[2] != hb[2]


def test_chain_hash_depends_on_everything_before_the_block() -> None:
    tail = _tokens(900, BLOCK_TOKENS)
    a = chain_hashes(_array([*_tokens(0, BLOCK_TOKENS), *tail]))
    b = chain_hashes(_array([*_tokens(100, BLOCK_TOKENS), *tail]))
    assert a[0] != b[0]
    assert a[1] != b[1]


def test_chain_hashes_ignore_the_partial_tail() -> None:
    base = _tokens(0, BLOCK_TOKENS)
    assert chain_hashes(_array(base)) == chain_hashes(_array([*base, 7, 8, 9]))


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([], [1, 2], 0),
        ([1, 2], [], 0),
        ([1, 2, 3], [1, 2, 3], 3),
        ([1, 2, 3], [1, 2, 3, 4, 5], 3),
        ([1, 2, 3, 4], [1, 2, 9, 4], 2),
        ([5], [6], 0),
    ],
)
def test_common_prefix(a: list[int], b: list[int], expected: int) -> None:
    assert common_prefix(_array(a), _array(b)) == expected
    assert common_prefix(_array(b), _array(a)) == expected


# --- model_fingerprint -----------------------------------------------------------------------


def _model_dir(path: Path, config: str = "{}", weights: bytes = b"abc") -> Path:
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(config)
    (path / "model.safetensors").write_bytes(weights)
    return path


def test_fingerprint_is_stable(tmp_path: Path) -> None:
    model = _model_dir(tmp_path / "m")
    assert model_fingerprint(model) == model_fingerprint(model)
    assert len(model_fingerprint(model)) == 16


def test_fingerprint_changes_with_config(tmp_path: Path) -> None:
    model = _model_dir(tmp_path / "m")
    before = model_fingerprint(model)
    (model / "config.json").write_text('{"layers": 2}')
    assert model_fingerprint(model) != before


def test_fingerprint_changes_with_weights(tmp_path: Path) -> None:
    model = _model_dir(tmp_path / "m")
    before = model_fingerprint(model)
    (model / "model.safetensors").write_bytes(b"abcdef")
    assert model_fingerprint(model) != before


def test_fingerprint_changes_with_added_weight_shard(tmp_path: Path) -> None:
    model = _model_dir(tmp_path / "m")
    before = model_fingerprint(model)
    (model / "model-2.safetensors").write_bytes(b"x")
    assert model_fingerprint(model) != before


def test_fingerprint_differs_between_directories(tmp_path: Path) -> None:
    one = _model_dir(tmp_path / "one")
    two = _model_dir(tmp_path / "two")
    assert model_fingerprint(one) != model_fingerprint(two)


def test_fingerprint_needs_config_json(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        model_fingerprint(empty)


# --- RAM tier --------------------------------------------------------------------------------


def test_new_cache_is_empty(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    assert cache.ram_bytes == 0
    assert cache.ram_entries == 0
    assert cache.disk_entries == 0
    assert cache.disk_bytes == 0
    assert cache.disk_enabled is False
    assert cache.lookup(_tokens(0, 100)) is None


def test_insert_then_lookup_extension(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    assert cache.ram_entries == 1
    assert cache.ram_bytes > 0
    hit = cache.lookup([*_tokens(0, 64), 9000, 9001])
    assert hit is not None
    assert hit.reused_tokens == 64
    assert hit.from_disk is False
    assert _positions(hit.cache, 64) == [float(p) for p in range(64)]


def test_lookup_of_identical_prompt_leaves_one_token_to_feed(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    hit = cache.lookup(_tokens(0, 64))
    assert hit is not None
    assert hit.reused_tokens == 63
    assert _positions(hit.cache, 63) == [float(p) for p in range(63)]


def test_lookup_trims_to_the_diverging_point(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 96), _state(96))
    query = [*_tokens(0, 40), 7000, 7001, 7002]
    hit = cache.lookup(query)
    assert hit is not None
    assert hit.reused_tokens == 40
    assert _positions(hit.cache, 40) == [float(p) for p in range(40)]


def test_lookup_diverging_before_the_first_block_misses(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 96), _state(96))
    assert cache.lookup([*_tokens(0, 20), 7000, *_tokens(21, 80)]) is None


def test_lookup_returns_an_independent_copy(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    first = cache.lookup(_tokens(0, 70))
    assert first is not None
    first.cache[0].trim(50)
    second = cache.lookup(_tokens(0, 70))
    assert second is not None
    assert second.cache[0].offset == 64


def test_longest_prefix_wins(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    shared = _tokens(0, BLOCK_TOKENS)
    short = [*shared, *_tokens(1000, 32)]
    long = [*shared, *_tokens(2000, 64)]
    cache.insert(short, _state(len(short)))
    cache.insert(long, _state(len(long)))
    hit = cache.lookup([*shared, *_tokens(2000, 40), 5])
    assert hit is not None
    assert hit.reused_tokens == BLOCK_TOKENS + 40
    hit = cache.lookup([*shared, *_tokens(1000, 10), 5])
    assert hit is not None
    assert hit.reused_tokens == BLOCK_TOKENS + 10


def test_entry_that_is_a_prefix_of_a_new_one_is_absorbed(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 40), _state(40))
    cache.insert(_tokens(0, 100), _state(100))
    assert cache.ram_entries == 1
    hit = cache.lookup([*_tokens(0, 100), 1])
    assert hit is not None
    assert hit.reused_tokens == 100


def test_inserting_a_shorter_prefix_keeps_both(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 100), _state(100))
    cache.insert(_tokens(0, 40), _state(40))
    assert cache.ram_entries == 2


def test_inserting_the_same_tokens_twice_keeps_one_entry(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    size = cache.ram_bytes
    cache.insert(_tokens(0, 64), _state(64))
    assert cache.ram_entries == 1
    assert cache.ram_bytes == size


@pytest.mark.parametrize("count", [0, 1, BLOCK_TOKENS - 1])
def test_entries_shorter_than_min_tokens_are_ignored(caches: list[PrefixCache], count: int) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, count), _state(max(count, 1)))
    assert cache.ram_entries == 0
    assert cache.ram_bytes == 0


def test_min_tokens_above_block_size_is_honoured(caches: list[PrefixCache]) -> None:
    cache = _open(caches, min_tokens=100)
    cache.insert(_tokens(0, 64), _state(64))
    assert cache.ram_entries == 0
    cache.insert(_tokens(0, 100), _state(100))
    assert cache.ram_entries == 1


def test_min_tokens_below_block_size_is_raised_to_it(caches: list[PrefixCache]) -> None:
    cache = _open(caches, min_tokens=1)
    cache.insert(_tokens(0, BLOCK_TOKENS - 1), _state(BLOCK_TOKENS - 1))
    assert cache.ram_entries == 0


def test_empty_state_is_ignored(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), [])
    assert cache.ram_entries == 0


def test_counters(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    assert cache.lookup(_tokens(500, 64)) is None
    assert cache.lookup([*_tokens(0, 64), 1]) is not None
    assert cache.lookup([*_tokens(0, 50), 7000]) is not None
    counters = cache.counters
    assert counters.queries == 3
    assert counters.hits == 2
    assert counters.cached_tokens == 64 + 50
    assert counters.spills == 0
    assert counters.disk_loads == 0
    assert counters.dropped == 0


def test_lookup_shorter_than_a_block_misses(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    assert cache.lookup(_tokens(0, BLOCK_TOKENS - 1)) is None
    assert cache.counters.queries == 1


def test_untrimmable_state_only_serves_full_extensions(caches: list[PrefixCache]) -> None:
    class Rigid(KVCache):
        def is_trimmable(self) -> bool:
            return False

    state = _state(64)
    rigid = []
    for layer in state:
        copy = Rigid()
        copy.state = layer.state
        rigid.append(copy)
    cache = _open(caches)
    cache.insert(_tokens(0, 64), rigid)
    assert cache.lookup(_tokens(0, 64)) is None
    assert cache.lookup([*_tokens(0, 50), 7000]) is None
    hit = cache.lookup([*_tokens(0, 64), 7000])
    assert hit is not None
    assert hit.reused_tokens == 64


def test_lru_eviction_under_ram_cap(caches: list[PrefixCache], clock: None) -> None:
    unit = _state_bytes()
    cache = _open(caches, ram=unit * 2)
    first, second, third = _tokens(0, 64), _tokens(1000, 64), _tokens(2000, 64)
    cache.insert(first, _state(64))
    cache.insert(second, _state(64))
    assert cache.ram_entries == 2
    cache.insert(third, _state(64))
    assert cache.ram_entries == 2
    assert cache.ram_bytes <= unit * 2
    assert cache.counters.dropped == 1
    assert cache.lookup([*first, 1]) is None
    assert cache.lookup([*second, 1]) is not None
    assert cache.lookup([*third, 1]) is not None


def test_lookup_refreshes_recency(caches: list[PrefixCache], clock: None) -> None:
    unit = _state_bytes()
    cache = _open(caches, ram=unit * 2)
    first, second, third = _tokens(0, 64), _tokens(1000, 64), _tokens(2000, 64)
    cache.insert(first, _state(64))
    cache.insert(second, _state(64))
    assert cache.lookup([*first, 1]) is not None
    cache.insert(third, _state(64))
    assert cache.lookup([*first, 1]) is not None
    assert cache.lookup([*second, 1]) is None


def test_set_ram_cap_evicts_down_to_the_new_cap(caches: list[PrefixCache], clock: None) -> None:
    unit = _state_bytes()
    cache = _open(caches)
    for index in range(3):
        cache.insert(_tokens(index * 1000, 64), _state(64))
    assert cache.ram_entries == 3
    cache.set_ram_cap(unit)
    assert cache.ram_entries == 1
    assert cache.ram_bytes <= unit
    cache.set_ram_cap(0)
    assert cache.ram_entries == 0
    assert cache.ram_bytes == 0
    cache.set_ram_cap(-5)
    assert cache.ram_entries == 0


def test_poll_and_persist_without_disk_are_noops(caches: list[PrefixCache]) -> None:
    cache = _open(caches)
    cache.insert(_tokens(0, 64), _state(64))
    cache.poll()
    assert cache.persist_one() is False
    assert cache.spills_in_flight == 0
    assert cache.disk_enabled is False


def test_zero_disk_cap_disables_the_disk_tier(tmp_path: Path, caches: list[PrefixCache]) -> None:
    cache = _open(caches, disk=tmp_path / "cache", disk_cap=0)
    assert cache.disk_enabled is False
    assert not (tmp_path / "cache").exists()


# --- disk tier -------------------------------------------------------------------------------


def _files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.safetensors"))


def test_persist_one_writes_and_keeps_the_entry_in_ram(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    assert cache.disk_enabled is True
    cache.insert(_tokens(0, 64), _state(64))
    assert cache.persist_one() is True
    _wait(cache, lambda: cache.disk_entries == 1)
    assert cache.disk_bytes > 0
    assert cache.ram_entries == 1
    assert cache.counters.spills == 1
    assert len(_files(tmp_path / "c")) == 1
    assert cache.persist_one() is False


def test_insert_with_persist_now(tmp_path: Path, caches: list[PrefixCache]) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    cache.insert(_tokens(0, 64), _state(64), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    assert cache.counters.spills == 1


def test_persist_one_prefers_the_most_recently_used(
    tmp_path: Path, caches: list[PrefixCache], clock: None
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    older, newer = _tokens(0, 64), _tokens(1000, 64)
    cache.insert(older, _state(64))
    cache.insert(newer, _state(64))
    assert cache.persist_one() is True
    _wait_idle(cache)
    reopened_dir = tmp_path / "c"
    cache.close(0.0)
    again = _open(caches, disk=reopened_dir)
    assert again.lookup([*newer, 1]) is not None
    assert again.lookup([*older, 1]) is None


def test_eviction_spills_to_disk_and_lookup_is_served_from_disk(
    tmp_path: Path, caches: list[PrefixCache], clock: None
) -> None:
    unit = _state_bytes()
    cache = _open(caches, ram=unit, disk=tmp_path / "c")
    first, second = _tokens(0, 64), _tokens(1000, 64)
    cache.insert(first, _state(64))
    cache.insert(second, _state(64))
    _wait(cache, lambda: cache.counters.spills == 1 and cache.ram_entries == 1)
    assert cache.disk_entries == 1
    assert cache.counters.dropped == 0
    assert cache.ram_bytes <= unit

    hit = cache.lookup([*first, 1])
    assert hit is not None
    assert hit.from_disk is True
    assert hit.reused_tokens == 64
    assert _positions(hit.cache, 64) == [float(p) for p in range(64)]
    assert cache.counters.disk_loads == 1
    assert cache.ram_bytes <= unit * 2


def test_disk_hit_is_trimmed_like_a_ram_hit(tmp_path: Path, caches: list[PrefixCache]) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    cache.insert(_tokens(0, 96), _state(96), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    cache.close(0.0)
    reopened = _open(caches, disk=tmp_path / "c")
    hit = reopened.lookup([*_tokens(0, 45), 7000])
    assert hit is not None
    assert hit.from_disk is True
    assert hit.reused_tokens == 45
    assert _positions(hit.cache, 45) == [float(p) for p in range(45)]


def test_second_lookup_after_disk_load_is_served_from_ram(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    cache.insert(_tokens(0, 64), _state(64), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    cache.close(0.0)
    reopened = _open(caches, disk=tmp_path / "c")
    first = reopened.lookup([*_tokens(0, 64), 1])
    second = reopened.lookup([*_tokens(0, 64), 1])
    assert first is not None
    assert second is not None
    assert first.from_disk is True
    assert second.from_disk is False
    assert reopened.counters.disk_loads == 1


def test_disk_cap_evicts_the_least_recently_used_file(
    tmp_path: Path, caches: list[PrefixCache], clock: None
) -> None:
    directory = tmp_path / "c"
    probe = _open(caches, disk=tmp_path / "probe")
    probe.insert(_tokens(0, 64), _state(64), persist_now=True)
    _wait(probe, lambda: probe.disk_entries == 1)
    one_file = probe.disk_bytes

    cache = _open(caches, disk=directory, disk_cap=int(one_file * 1.5))
    old, new = _tokens(0, 64), _tokens(1000, 64)
    cache.insert(old, _state(64), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    cache.insert(new, _state(64), persist_now=True)
    _wait(cache, lambda: cache.counters.spills == 2)
    assert cache.disk_entries == 1
    assert cache.disk_bytes <= int(one_file * 1.5)
    _wait(cache, lambda: len(_files(directory)) == 1)

    cache.close(0.0)
    reopened = _open(caches, disk=directory)
    assert reopened.disk_entries == 1
    assert reopened.lookup([*new, 1]) is not None
    assert reopened.lookup([*old, 1]) is None


def test_longer_entry_replaces_its_prefix_on_disk(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 40), _state(40), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    cache.insert(_tokens(0, 100), _state(100), persist_now=True)
    _wait(cache, lambda: cache.counters.spills == 2 and cache.disk_entries == 1)
    _wait(cache, lambda: len(_files(directory)) == 1)


def test_entries_survive_close_and_reopen(tmp_path: Path, caches: list[PrefixCache]) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    one, two = _tokens(0, 64), _tokens(1000, 96)
    cache.insert(one, _state(64))
    cache.insert(two, _state(96))
    cache.close(WAIT_S)
    assert cache.ram_entries == 0
    assert cache.ram_bytes == 0
    assert cache.disk_enabled is False
    assert len(_files(directory)) == 2

    reopened = _open(caches, disk=directory)
    assert reopened.disk_entries == 2
    assert reopened.disk_bytes > 0
    assert reopened.ram_entries == 0
    hit = reopened.lookup([*two, 5])
    assert hit is not None
    assert hit.from_disk is True
    assert hit.reused_tokens == 96
    assert _positions(hit.cache, 96) == [float(p) for p in range(96)]
    assert reopened.lookup([*one, 5]) is not None


def test_close_is_safe_without_disk_and_twice(caches: list[PrefixCache], tmp_path: Path) -> None:
    plain = _open(caches)
    plain.insert(_tokens(0, 64), _state(64))
    plain.close(0.0)
    assert plain.ram_entries == 0
    on_disk = _open(caches, disk=tmp_path / "c")
    on_disk.close(0.0)
    on_disk.close(0.0)


def test_close_with_zero_budget_still_stops_the_worker(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(0.0)
    assert cache.disk_enabled is False


def test_corrupted_file_is_dropped_without_raising(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(WAIT_S)
    (path,) = _files(directory)
    path.write_bytes(b"this is not a safetensors file")

    reopened = _open(caches, disk=directory)
    assert reopened.disk_entries == 1
    assert reopened.lookup([*_tokens(0, 64), 1]) is None
    assert reopened.disk_entries == 0
    assert reopened.disk_bytes == 0
    assert reopened.counters.hits == 0
    _wait(reopened, lambda: not _files(directory))


def test_truncated_file_is_dropped_without_raising(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(WAIT_S)
    (path,) = _files(directory)
    path.write_bytes(path.read_bytes()[:100])

    reopened = _open(caches, disk=directory)
    assert reopened.lookup([*_tokens(0, 64), 1]) is None
    assert reopened.disk_entries == 0


def test_file_deleted_while_running_is_handled(tmp_path: Path, caches: list[PrefixCache]) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(WAIT_S)
    reopened = _open(caches, disk=directory)
    for path in _files(directory):
        path.unlink()
    assert reopened.lookup([*_tokens(0, 64), 1]) is None
    assert reopened.disk_entries == 0


def test_index_row_without_file_is_pruned_at_startup(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(WAIT_S)
    for path in _files(directory):
        path.unlink()

    reopened = _open(caches, disk=directory)
    assert reopened.disk_entries == 0
    assert reopened.disk_bytes == 0
    assert reopened.lookup([*_tokens(0, 64), 1]) is None
    reopened.close(0.0)
    with sqlite3.connect(directory / "index.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)


def test_leftover_tmp_files_and_orphans_are_cleaned_at_startup(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(WAIT_S)
    (kept,) = _files(directory)
    leftover = directory / "deadbeef.tmp.safetensors"
    leftover.write_bytes(b"partial write")
    orphan = directory / "feedface.safetensors"
    orphan.write_bytes(b"not in the index")

    reopened = _open(caches, disk=directory)
    assert not leftover.exists()
    assert not orphan.exists()
    assert kept.exists()
    assert reopened.disk_entries == 1


def test_unknown_index_schema_is_wiped_and_recreated(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    directory.mkdir()
    with sqlite3.connect(directory / "index.sqlite") as db:
        db.execute("PRAGMA user_version = 99")
    stale = directory / "abc.safetensors"
    stale.write_bytes(b"entry of the old schema")

    cache = _open(caches, disk=directory)
    assert cache.disk_enabled
    assert cache.disk_entries == 0
    assert cache.disk_bytes == 0
    assert not stale.exists()
    with sqlite3.connect(directory / "index.sqlite") as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)


@pytest.mark.parametrize(
    "content", [b"this is not a sqlite database" * 100, b"SQLite format 3\x00"]
)
def test_a_corrupt_index_is_wiped_and_recreated(
    tmp_path: Path, caches: list[PrefixCache], content: bytes
) -> None:
    directory = tmp_path / "c"
    directory.mkdir()
    (directory / "index.sqlite").write_bytes(content)
    (directory / "abc.safetensors").write_bytes(b"orphan")

    cache = _open(caches, disk=directory)
    assert cache.disk_enabled
    assert cache.disk_entries == 0
    assert _files(directory) == []
    with sqlite3.connect(directory / "index.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)


def test_disk_directory_is_created(tmp_path: Path, caches: list[PrefixCache]) -> None:
    nested = tmp_path / "a" / "b" / "c"
    _open(caches, disk=nested)
    assert nested.is_dir()
    assert (nested / "index.sqlite").exists()


def test_lookup_recency_of_disk_entries_is_persisted_on_close(
    tmp_path: Path, caches: list[PrefixCache]
) -> None:
    directory = tmp_path / "c"
    cache = _open(caches, disk=directory)
    cache.insert(_tokens(0, 64), _state(64))
    cache.close(WAIT_S)

    def last_used() -> float:
        with sqlite3.connect(directory / "index.sqlite") as db:
            return float(db.execute("SELECT last_used FROM entries").fetchone()[0])

    before = last_used()
    reopened = _open(caches, disk=directory)
    assert reopened.lookup([*_tokens(0, 64), 1]) is not None
    reopened.close(WAIT_S)
    assert last_used() > before


def test_a_burst_of_entries_waits_for_the_disk_instead_of_being_dropped(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    count = 12
    cache = PrefixCache(
        ram_cap_bytes=unit,
        min_tokens=BLOCK_TOKENS,
        disk_dir=tmp_path,
        disk_cap_bytes=BIG,
        spill_backlog_bytes=unit * count,
    )
    cache.set_prefill_rate(SLOW_PREFILL_TOKENS_PER_S)
    caches.append(cache)
    for index in range(count):
        cache.insert(_tokens(index * 1000, 64), _state(64))
    _wait_idle(cache)
    assert cache.counters.dropped == 0
    assert cache.disk_entries + cache.ram_entries >= count
    for index in range(count):
        assert cache.lookup([*_tokens(index * 1000, 64), 1]) is not None


def _burst_cache(
    caches: list[PrefixCache], tmp_path: Path, *, backlog: int, defer: int
) -> PrefixCache:
    cache = PrefixCache(
        ram_cap_bytes=_state_bytes(),
        min_tokens=BLOCK_TOKENS,
        disk_dir=tmp_path,
        disk_cap_bytes=BIG,
        spill_backlog_bytes=backlog,
        defer_bytes=defer,
    )
    cache.set_prefill_rate(SLOW_PREFILL_TOKENS_PER_S)
    caches.append(cache)
    return cache


def test_a_burst_beyond_the_write_queue_is_deferred_not_dropped_when_memory_allows(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    count = 10
    cache = _burst_cache(caches, tmp_path, backlog=unit, defer=unit * count)
    for index in range(count):
        cache.insert(_tokens(index * 1000, 64), _state(64))
        assert cache.spilling_bytes <= unit
        assert cache.deferred_bytes <= unit * count
    assert cache.counters.deferred > 0
    _wait_idle(cache)
    assert cache.counters.dropped == 0
    assert cache.deferred_bytes == 0
    for index in range(count):
        assert cache.lookup([*_tokens(index * 1000, 64), 1]) is not None


def test_the_deferred_entries_are_bounded_by_their_budget(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    cache = _burst_cache(caches, tmp_path, backlog=unit, defer=2 * unit)
    for index in range(10):
        cache.insert(_tokens(index * 1000, 64), _state(64))
        assert cache.deferred_bytes <= 2 * unit
    assert cache.counters.deferred > 0
    assert cache.counters.dropped > 0


def test_memory_pressure_drops_the_deferred_entries(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    cache = _burst_cache(caches, tmp_path, backlog=unit, defer=unit * 10)
    for index in range(6):
        cache.insert(_tokens(index * 1000, 64), _state(64))
    assert cache.deferred_bytes > 0
    before = cache.counters.dropped
    cache.set_ram_cap(0)
    assert cache.deferred_bytes == 0
    assert cache.counters.dropped > before


def test_entries_beyond_the_spill_backlog_are_dropped_when_nothing_may_wait(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    cache = PrefixCache(
        ram_cap_bytes=unit,
        min_tokens=BLOCK_TOKENS,
        disk_dir=tmp_path,
        disk_cap_bytes=BIG,
        spill_backlog_bytes=unit,
        defer_bytes=0,
    )
    cache.set_prefill_rate(SLOW_PREFILL_TOKENS_PER_S)
    caches.append(cache)
    assert cache.can_take(64, unit)
    for index in range(6):
        cache.insert(_tokens(index * 1000, 64), _state(64))
        assert cache.ram_bytes <= unit + max(cache.spilling_bytes, unit)


def test_entries_too_cheap_to_recompute_never_reach_the_disk(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    cache = _make(
        ram=_state_bytes(), disk=tmp_path, prefill_rate=prefix_cache.BLOCK_TOKENS * 1000.0
    )
    caches.append(cache)
    for index in range(4):
        cache.insert(_tokens(index * 1000, 64), _state(64))
    _wait_idle(cache)
    assert cache.disk_entries == 0
    assert cache.counters.spills == 0
    assert cache.counters.dropped >= 3


def test_entries_worth_their_recompute_time_are_written_to_the_disk(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    cache = _make(ram=_state_bytes(), disk=tmp_path, prefill_rate=SLOW_PREFILL_TOKENS_PER_S)
    caches.append(cache)
    for index in range(4):
        cache.insert(_tokens(index * 1000, 64), _state(64))
    _wait_idle(cache)
    assert cache.disk_entries >= 3


def test_a_full_disk_drops_the_entry_that_saves_least_per_byte(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    cache = _make(
        ram=unit, disk=tmp_path, disk_cap=int(unit * 2.5), prefill_rate=SLOW_PREFILL_TOKENS_PER_S
    )
    caches.append(cache)
    # The oldest entry is the only one whose prefix is long: it costs the most to recompute
    # for the same bytes, so it outlives the newer short ones.
    lengths = [256, 64, 64, 64]
    for index, length in enumerate(lengths):
        cache.insert(_tokens(index * 1000, length), _state(64))
        _wait_idle(cache)
    assert cache.lookup([*_tokens(0, 256), 1]) is not None
    assert cache.lookup([*_tokens(1000, 64), 1]) is None


def test_recency_breaks_ties_between_equally_valuable_entries(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    unit = _state_bytes()
    cache = _make(
        ram=unit, disk=tmp_path, disk_cap=int(unit * 2.5), prefill_rate=SLOW_PREFILL_TOKENS_PER_S
    )
    caches.append(cache)
    for index in range(4):
        cache.insert(_tokens(index * 1000, 64), _state(64))
        _wait_idle(cache)
    assert cache.lookup([*_tokens(0, 64), 1]) is None
    assert cache.lookup([*_tokens(2000, 64), 1]) is not None


def test_release_ram_drops_only_entries_that_are_on_disk_and_not_kept(
    tmp_path: Path, caches: list[PrefixCache], clock: None
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    for index in range(3):
        cache.insert(_tokens(index * 1000, 64), _state(64), persist_now=True)
    cache.insert(_tokens(9000, 64), _state(64))
    _wait(cache, lambda: cache.disk_entries == 3)
    one = cache.ram_bytes // 4
    kept = cache.entry_ids([*_tokens(1000, 64), 1])
    assert len(kept) == 1
    assert cache.reclaimable_bytes() == 3 * one
    assert cache.release_ram(10 * one, kept) == 2 * one
    assert cache.ram_entries == 2
    assert cache.reclaimable_bytes() == one
    # The entry that was never written stays however much is asked for.
    assert cache.release_ram(10 * one, set()) == one
    assert cache.ram_entries == 1
    assert cache.release_ram(one, set()) == 0
    # A released entry is still served, from disk.
    hit = cache.lookup([*_tokens(0, 64), 1])
    assert hit is not None
    assert hit.from_disk is True


def test_read_ahead_touches_only_entries_that_are_on_disk_only(
    tmp_path: Path, caches: list[PrefixCache], clock: None
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    cache.insert(_tokens(0, 64), _state(64), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    query = [*_tokens(0, 64), 1]
    cache.read_ahead(query)
    assert cache._read_ahead_ids == set()
    cache.release_ram(1 << 30, set())
    cache.read_ahead(query)
    cache.read_ahead(query)
    assert len(cache._read_ahead_ids) == 1
    hit = cache.lookup(query)
    assert hit is not None
    assert hit.from_disk is True
    assert cache._read_ahead_ids == set()
    cache.read_ahead([7, 7, 7])
    assert cache._read_ahead_ids == set()


def test_read_ahead_is_bounded_cancellable_and_stopped_on_close(
    tmp_path: Path, clock: None
) -> None:
    cache = _make(disk=tmp_path / "c")
    queries = []
    for index in range(prefix_cache.READAHEAD_QUEUE + 4):
        tokens = _tokens(index * 1000, 64)
        cache.insert(tokens, _state(64), persist_now=True)
        queries.append([*tokens, 1])
    _wait(cache, lambda: cache.disk_entries == len(queries))
    cache.release_ram(1 << 40, set())
    readahead = cache._readahead
    assert readahead is not None
    # More requests than the queue holds: the surplus is dropped, not queued.
    for query in queries:
        cache.read_ahead(query)
    assert len(cache._read_ahead_ids) <= prefix_cache.READAHEAD_QUEUE + 1
    cache.cancel_read_ahead(queries[0])
    assert len(cache.entry_ids(queries[0]) & cache._read_ahead_ids) == 0
    cache.close(0.0)
    assert cache._read_ahead_ids == set()
    assert not readahead.is_alive()


def test_the_read_ahead_thread_stops_even_when_its_queue_is_full(tmp_path: Path) -> None:
    wanted = {f"id{index}" for index in range(prefix_cache.READAHEAD_QUEUE)}
    readahead = prefix_cache._ReadAhead(wanted)
    for index in range(prefix_cache.READAHEAD_QUEUE):
        readahead.jobs.put_nowait((f"id{index}", tmp_path / f"missing{index}"))
    assert readahead.jobs.full()
    readahead.stop()
    assert wanted == set()
    readahead.start()
    readahead.join(timeout=WAIT_S)
    assert not readahead.is_alive()


def test_forgetting_an_entry_drops_its_read_ahead_mark(
    tmp_path: Path, caches: list[PrefixCache], clock: None
) -> None:
    cache = _open(caches, disk=tmp_path / "c")
    cache.insert(_tokens(0, 64), _state(64), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    cache.release_ram(1 << 30, set())
    query = [*_tokens(0, 64), 1]
    cache.read_ahead(query)
    (entry_id,) = cache.entry_ids(query)
    assert entry_id in cache._read_ahead_ids
    cache._forget(cache._entries[entry_id])
    assert cache._read_ahead_ids == set()


def test_full_volume_skips_writes_and_counts_them(
    caches: list[PrefixCache], tmp_path: Path, clock: None
) -> None:
    usage = {"free": 10}
    guard = DiskGuard(
        tmp_path,
        reader=lambda _p: DiskUsage(total=1000, free=usage["free"]),
        ttl_s=0.0,
    )
    cache = PrefixCache(
        ram_cap_bytes=BIG,
        min_tokens=BLOCK_TOKENS,
        disk_dir=tmp_path,
        disk_cap_bytes=BIG,
        disk_guard=guard,
    )
    cache.set_prefill_rate(SLOW_PREFILL_TOKENS_PER_S)
    caches.append(cache)
    cache.insert(_tokens(0, 64), _state(64), persist_now=True)
    assert cache.counters.disk_full == 1
    assert cache.disk_entries == 0
    assert cache.can_take(64, BIG + 1) is False
    usage["free"] = 900
    cache.insert(_tokens(1000, 64), _state(64), persist_now=True)
    _wait(cache, lambda: cache.disk_entries == 1)
    assert cache.counters.disk_full == 1

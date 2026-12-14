from __future__ import annotations

import json
from pathlib import Path

import pytest

from silica_engine import prefetch
from silica_engine.config import EngineConfig

CHUNK = 4096


def _shards(folder: Path, sizes: list[int]) -> list[Path]:
    paths = []
    for index, size in enumerate(sizes):
        path = folder / f"model-{index:05d}.safetensors"
        path.write_bytes(b"x" * size)
        paths.append(path)
    return paths


def _config(tmp_path: Path, **overrides: object) -> EngineConfig:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    return EngineConfig(model=model, socket=tmp_path / "s", **overrides)  # type: ignore[arg-type]


def test_shards_come_in_the_order_mlx_lm_opens_them(tmp_path: Path) -> None:
    paths = _shards(tmp_path, [1, 1, 1])
    (tmp_path / "notes.txt").write_text("x")
    assert prefetch.shards_of(tmp_path) == paths


def test_every_shard_is_read_when_nothing_stops_it(tmp_path: Path) -> None:
    reader = prefetch.Prefetch(_shards(tmp_path, [CHUNK * 3 + 5, 7, 0]))
    reader.start()
    reader._thread.join()
    assert reader.stop() == CHUNK * 3 + 5 + 7


def test_the_budget_ends_the_read(tmp_path: Path) -> None:
    reader = prefetch.Prefetch(_shards(tmp_path, [prefetch.CHUNK_BYTES * 3]), max_bytes=1)
    reader.start()
    assert reader.stop() <= prefetch.CHUNK_BYTES


def test_stop_ends_a_running_read_and_is_repeatable(tmp_path: Path) -> None:
    reader = prefetch.Prefetch(_shards(tmp_path, [prefetch.CHUNK_BYTES * 2]))
    reader.start()
    first = reader.stop()
    assert reader.stop() == first


def test_a_missing_shard_ends_the_read_quietly(tmp_path: Path) -> None:
    reader = prefetch.Prefetch([tmp_path / "gone.safetensors"])
    reader.start()
    assert reader.stop() == 0


def test_a_chat_model_gets_a_reader(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    _shards(cfg.model, [10])
    reader = prefetch.start_for(cfg)
    assert reader is not None
    assert reader.stop() <= 10


def test_no_reader_without_weights_or_for_the_uncached_strategy(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    assert prefetch.start_for(cfg) is None
    _shards(cfg.model, [10])
    assert prefetch.start_for(_config(tmp_path, load_strategy="nocache")) is None


@pytest.mark.parametrize("kind", ["vision", "embedding"])
def test_other_kinds_load_their_own_way(tmp_path: Path, kind: str) -> None:
    from silica_engine.modalities.options import ModalityOptions  # noqa: PLC0415

    cfg = _config(tmp_path, modality=ModalityOptions(kind=kind))
    _shards(cfg.model, [10])
    assert prefetch.start_for(cfg) is None

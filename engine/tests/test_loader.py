from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from silica_engine import loader

STRATEGIES = ["evict", "nocache", "stock"]


def _tensors() -> dict[str, mx.array]:
    rng = np.random.default_rng(3)
    return {
        "f32": mx.array(rng.standard_normal((5, 7)).astype(np.float32)),
        "f16": mx.array(rng.standard_normal((3, 11)).astype(np.float16)),
        "bf16": mx.array(rng.standard_normal((9, 4)).astype(np.float32)).astype(mx.bfloat16),
        "u32": mx.array(rng.integers(0, 2**32, (6, 5), dtype=np.uint32)),
        "i8": mx.array(rng.integers(-128, 127, (13,), dtype=np.int8)),
        "bool": mx.array(rng.integers(0, 2, (4, 4)).astype(np.bool_)),
        "scalar": mx.array(2.5),
        "empty": mx.zeros((0, 3)),
        "big": mx.array(rng.standard_normal((300, 700)).astype(np.float32)),
    }


@pytest.fixture
def shard(tmp_path: Path) -> Path:
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), _tensors())
    return path


def _assert_equal(got: dict[str, mx.array], want: dict[str, mx.array]) -> None:
    assert got.keys() == want.keys()
    for name, expected in want.items():
        assert got[name].dtype == expected.dtype, name
        assert got[name].shape == expected.shape, name
        assert mx.array_equal(got[name], expected).item(), name


def test_reader_matches_mx_load(shard: Path) -> None:
    _assert_equal(loader.load_safetensors(shard), mx.load(str(shard)))


def test_reader_handles_unaligned_tensor_offsets(tmp_path: Path) -> None:
    tensors = {f"t{i}": mx.arange(i + 1, dtype=mx.float32) for i in range(40)}
    path = tmp_path / "odd.safetensors"
    mx.save_safetensors(str(path), tensors)
    _assert_equal(loader.load_safetensors(path), tensors)


def test_reader_does_not_reuse_buffers_between_tensors(tmp_path: Path) -> None:
    tensors = {f"t{i}": mx.full((4096,), float(i)) for i in range(9)}
    path = tmp_path / "many.safetensors"
    mx.save_safetensors(str(path), tensors)
    loaded = loader.load_safetensors(path)
    mx.eval(list(loaded.values()))
    _assert_equal(loaded, tensors)


def test_reader_rejects_garbage(tmp_path: Path) -> None:
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"not a safetensors file at all")
    with pytest.raises(loader.SafetensorsError):
        loader.load_safetensors(path)


def test_reader_rejects_truncated_data(shard: Path) -> None:
    shard.write_bytes(shard.read_bytes()[:-1024])
    with pytest.raises(loader.SafetensorsError):
        loader.load_safetensors(shard)


def test_reader_rejects_unsupported_dtype(tmp_path: Path) -> None:
    header = json.dumps({"x": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]}}).encode()
    path = tmp_path / "fp8.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    with pytest.raises(loader.SafetensorsError, match="unsupported dtype"):
        loader.load_safetensors(path)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_loads_identical_weights(shard: Path, strategy: str) -> None:
    with loader.loading(strategy):
        got = mx.load(str(shard))
    _assert_equal(got, mx.load(str(shard)))


@pytest.mark.parametrize("strategy", ["evict", "nocache"])
def test_skipped_tensors_are_left_out(shard: Path, strategy: str) -> None:
    with loader.loading(strategy, lambda name: name == "big"):
        got = mx.load(str(shard))
    want = _tensors()
    del want["big"]
    _assert_equal(got, want)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_restores_mx_load(strategy: str) -> None:
    original = mx.load
    with loader.loading(strategy):
        pass
    assert mx.load is original


def test_patch_is_removed_after_an_error() -> None:
    original = mx.load
    with pytest.raises(RuntimeError), loader.loading("nocache"):
        raise RuntimeError("boom")
    assert mx.load is original


def test_non_safetensors_files_use_the_stock_loader(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    mx.savez(str(path), a=mx.arange(4))
    with loader.loading("nocache"):
        got = mx.load(str(path))
    assert mx.array_equal(got["a"], mx.arange(4)).item()


def test_unsupported_dtype_falls_back_to_stock_loader(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), {"x": mx.arange(8, dtype=mx.float32)})
    original = loader.load_safetensors

    def refuse(_path: object, _skip: object) -> dict[str, mx.array]:
        raise loader.SafetensorsError("unsupported dtype")

    loader.load_safetensors = refuse  # type: ignore[assignment]
    try:
        with loader.loading("nocache"):
            got = mx.load(str(path))
    finally:
        loader.load_safetensors = original
    assert mx.array_equal(got["x"], mx.arange(8, dtype=mx.float32)).item()


def test_unknown_strategy_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown load strategy"):
        loader.loading("mmap")


def test_evict_keeps_file_contents(shard: Path) -> None:
    before = shard.read_bytes()
    assert loader.evict_file_cache(shard) is True
    assert shard.read_bytes() == before


def test_evict_handles_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.safetensors"
    path.write_bytes(b"")
    assert loader.evict_file_cache(path) is True


def test_evict_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        loader.evict_file_cache(tmp_path / "absent.safetensors")

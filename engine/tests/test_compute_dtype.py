from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest
from mlx import nn

from silica_engine import compute_dtype
from silica_engine.config import ConfigError, EngineConfig
from silica_engine.warm_cache import WarmCache


class Tiny(nn.Module):
    def __init__(self, dtype: mx.Dtype) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.norm = nn.RMSNorm(8)
        self.set_dtype(dtype)


@pytest.fixture(autouse=True)
def fresh_probe() -> None:
    compute_dtype.float16_wins.cache_clear()


def _probe(
    monkeypatch: pytest.MonkeyPatch, bfloat16_ms: float, float16_ms: float
) -> list[mx.Dtype]:
    asked: list[mx.Dtype] = []

    def matmul_ms(dtype: mx.Dtype) -> float:
        asked.append(dtype)
        return bfloat16_ms if dtype == mx.bfloat16 else float16_ms

    monkeypatch.setattr(compute_dtype, "_matmul_ms", matmul_ms)
    return asked


def test_float16_is_chosen_when_it_wins_by_the_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    _probe(monkeypatch, 2.0, 1.4)
    assert compute_dtype.float16_wins()
    assert compute_dtype.resolve(compute_dtype.AUTO) == compute_dtype.FLOAT16


def test_noise_is_not_a_win(monkeypatch: pytest.MonkeyPatch) -> None:
    _probe(monkeypatch, 2.0, 1.95)
    assert compute_dtype.resolve(compute_dtype.AUTO) == compute_dtype.NATIVE
    assert compute_dtype.cache_tag(compute_dtype.AUTO) == ""


def test_the_probe_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _probe(monkeypatch, 2.0, 1.0)
    for _ in range(3):
        compute_dtype.resolve(compute_dtype.AUTO)
    assert asked == [mx.bfloat16, mx.float16]


def test_explicit_modes_never_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _probe(monkeypatch, 2.0, 1.0)
    assert compute_dtype.resolve(compute_dtype.FLOAT16) == compute_dtype.FLOAT16
    assert compute_dtype.resolve(compute_dtype.NATIVE) == compute_dtype.NATIVE
    assert asked == []


def test_a_bfloat16_model_is_converted() -> None:
    model = Tiny(mx.bfloat16)
    assert compute_dtype.apply(model, compute_dtype.FLOAT16, "text") == compute_dtype.FLOAT16
    assert compute_dtype.native_dtype(model) == mx.float16
    assert model.linear(mx.ones((2, 8), dtype=mx.float16)).dtype == mx.float16


def test_native_and_float16_models_are_left_alone() -> None:
    model = Tiny(mx.bfloat16)
    assert compute_dtype.apply(model, compute_dtype.NATIVE, "text") == compute_dtype.NATIVE
    assert compute_dtype.native_dtype(model) == mx.bfloat16
    half = Tiny(mx.float16)
    assert compute_dtype.apply(half, compute_dtype.FLOAT16, "text") == compute_dtype.NATIVE


def test_quantised_weights_keep_their_dtype() -> None:
    layer = nn.QuantizedLinear(64, 64, group_size=64, bits=4)
    layer.set_dtype(mx.bfloat16)
    model = nn.Sequential(layer)
    compute_dtype.apply(model, compute_dtype.FLOAT16, "text")
    assert layer.weight.dtype == mx.uint32
    assert layer.scales.dtype == mx.float16


def test_the_cache_tag_separates_dtypes() -> None:
    assert compute_dtype.cache_tag(compute_dtype.FLOAT16) == compute_dtype.CACHE_TAG_FLOAT16
    assert compute_dtype.cache_tag(compute_dtype.NATIVE) == ""


def test_the_warm_cache_of_another_dtype_lives_elsewhere(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    root = tmp_path / "cache"
    native = WarmCache(root, model)
    half = WarmCache(root, model, variant=compute_dtype.CACHE_TAG_FLOAT16)
    assert native._dir != half._dir
    assert half._dir is not None
    assert half._dir.name.endswith(compute_dtype.CACHE_TAG_FLOAT16)


def test_the_engine_config_validates_the_dtype(tmp_path: Path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text("{}")
    assert EngineConfig(model=model, socket=tmp_path / "s").compute_dtype == "auto"
    EngineConfig(model=model, socket=tmp_path / "s", compute_dtype="native")
    with pytest.raises(ConfigError, match="compute_dtype"):
        EngineConfig(model=model, socket=tmp_path / "s", compute_dtype="fp8")


def test_auto_and_explicit_float16_share_cache_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    _probe(monkeypatch, 2.0, 1.0)
    assert compute_dtype.cache_tag(compute_dtype.AUTO) == compute_dtype.cache_tag(
        compute_dtype.FLOAT16
    )
    compute_dtype.float16_wins.cache_clear()
    _probe(monkeypatch, 1.0, 1.0)
    assert compute_dtype.cache_tag(compute_dtype.AUTO) == compute_dtype.cache_tag(
        compute_dtype.NATIVE
    )


def test_the_real_probe_runs_and_answers() -> None:
    assert compute_dtype.resolve(compute_dtype.AUTO) in {
        compute_dtype.FLOAT16,
        compute_dtype.NATIVE,
    }
    assert compute_dtype._matmul_ms(mx.float16) > 0

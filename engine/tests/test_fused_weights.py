from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten
from tiny_qwen import build_model, clone_weights

from silica_engine import app, fastpath
from silica_engine.config import EngineConfig
from silica_engine.warm_cache import WarmCache

SETTINGS = "generic=False,fused_moe=False"
BUDGET = 1024**3
TOKENS = 6


def _logits(model: Any) -> mx.array:
    out = model(mx.arange(TOKENS).reshape(1, TOKENS))
    mx.eval(out)
    return out


FUSED_BUDGET_BYTES = 2**30


def _cfg(tmp_path: Path, **overrides: Any) -> EngineConfig:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    return EngineConfig(model=model, socket=tmp_path / "s", compute_dtype="native", **overrides)


def _warm(tmp_path: Path, name: str = "a") -> WarmCache:
    model = tmp_path / f"model-{name}"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    return WarmCache(tmp_path / "cache", model)


def _params(value: float = 1.0) -> dict[str, mx.array]:
    return {"w": mx.full((4, 4), value), "b": mx.zeros((4,))}


def test_saved_weights_come_back_only_for_the_same_settings(tmp_path: Path) -> None:
    warm = _warm(tmp_path)
    assert warm.fused_weights(SETTINGS) is None
    assert warm.write_fused_weights(SETTINGS, _params(), {"moe": 2}, BUDGET)
    saved = warm.fused_weights(SETTINGS)
    assert saved is not None
    assert saved.applied == {"moe": 2}
    assert bool(mx.array_equal(mx.load(str(saved.path))["w"], _params()["w"]).item())
    assert warm.fused_weights("generic=True,fused_moe=False") is None


def test_a_truncated_file_is_not_used(tmp_path: Path) -> None:
    warm = _warm(tmp_path)
    warm.write_fused_weights(SETTINGS, _params(), {"moe": 1}, BUDGET)
    saved = warm.fused_weights(SETTINGS)
    assert saved is not None
    saved.path.write_bytes(saved.path.read_bytes()[:-8])
    assert warm.fused_weights(SETTINGS) is None


def test_nothing_is_written_over_the_budget_or_without_a_cache(tmp_path: Path) -> None:
    warm = _warm(tmp_path)
    assert not warm.write_fused_weights(SETTINGS, _params(), {}, 8)
    assert not warm.write_fused_weights(SETTINGS, _params(), {}, 0)
    assert warm.fused_weights(SETTINGS) is None
    off = WarmCache(None, tmp_path)
    assert not off.write_fused_weights(SETTINGS, _params(), {}, BUDGET)
    assert off.fused_weights(SETTINGS) is None


def test_the_disk_margin_is_respected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil  # noqa: PLC0415

    warm = _warm(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(10, 5, 5))
    assert not warm.write_fused_weights(SETTINGS, _params(), {}, BUDGET)
    assert warm.fused_weights(SETTINGS) is None


def test_old_files_of_other_models_make_room(tmp_path: Path) -> None:
    first, second = _warm(tmp_path, "a"), _warm(tmp_path, "b")
    size = sum(value.nbytes for value in _params().values())
    assert first.write_fused_weights(SETTINGS, _params(), {}, BUDGET)
    assert second.write_fused_weights(SETTINGS, _params(2.0), {}, size)
    assert first.fused_weights(SETTINGS) is None
    assert second.fused_weights(SETTINGS) is not None


def test_forget_removes_both_files(tmp_path: Path) -> None:
    warm = _warm(tmp_path)
    warm.write_fused_weights(SETTINGS, _params(), {}, BUDGET)
    warm.forget_fused_weights()
    assert warm.fused_weights(SETTINGS) is None


def test_materialize_needs_verified_weights() -> None:
    with pytest.raises(ValueError, match="verified"):
        fastpath.accelerate(build_model("qwen3_5_moe"), materialize=False)
    with pytest.raises(ValueError, match="generic"):
        fastpath.accelerate(
            build_model("qwen3_5_moe"), verified=True, generic=True, materialize=False
        )


def _saved_from_a_checked_model(tmp_path: Path) -> tuple[Any, WarmCache, Any]:
    reference = build_model("qwen3_5_moe")
    stock = build_model("qwen3_5_moe", seed=1)
    clone_weights(reference, stock)
    cfg = _cfg(tmp_path, fused_cache_bytes=FUSED_BUDGET_BYTES)
    warm = WarmCache(tmp_path / "cache", cfg.model)
    report = app._accelerate(reference, cfg, warm)
    assert report.changed
    return stock, warm, cfg


def test_restored_weights_give_the_same_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stock, warm, cfg = _saved_from_a_checked_model(tmp_path)
    saved = warm.fused_weights(app._fast_settings(cfg))
    assert saved is not None
    monkeypatch.setattr(app, "mlx_lm_load_model", lambda *_: (stock, {"model_type": "x"}))
    restored = app._restore_rewritten(cfg, warm, saved)
    assert restored is not None
    model, config, report, _ = restored
    assert config == {"model_type": "x"}
    assert report.applied == saved.applied
    expected = build_model("qwen3_5_moe")
    fastpath.accelerate(expected)
    assert bool(mx.array_equal(_logits(model), _logits(expected)).item())


def test_a_saved_file_that_does_not_fit_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, warm, cfg = _saved_from_a_checked_model(tmp_path)
    saved = warm.fused_weights(app._fast_settings(cfg))
    assert saved is not None
    other = build_model("qwen3_5_moe", experts=32)
    monkeypatch.setattr(app, "mlx_lm_load_model", lambda *_: (other, {}))
    assert app._restore_rewritten(cfg, warm, saved) is None
    assert warm.fused_weights(app._fast_settings(cfg)) is None


def test_a_model_without_a_rewrite_is_not_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, warm, cfg = _saved_from_a_checked_model(tmp_path)
    saved = warm.fused_weights(app._fast_settings(cfg))
    assert saved is not None
    dense = build_model("qwen3_5")
    monkeypatch.setattr(app, "mlx_lm_load_model", lambda *_: (dense, {}))
    assert app._restore_rewritten(cfg, warm, saved) is None


def test_the_save_covers_every_parameter(tmp_path: Path) -> None:
    _, warm, cfg = _saved_from_a_checked_model(tmp_path)
    saved = warm.fused_weights(app._fast_settings(cfg))
    assert saved is not None
    names = set(mx.load(str(saved.path)))
    reference = build_model("qwen3_5_moe")
    fastpath.accelerate(reference)
    assert names == {name for name, _ in tree_flatten(reference.parameters())}


def test_the_budget_option_is_validated(tmp_path: Path) -> None:
    from silica_engine.config import ConfigError  # noqa: PLC0415

    assert _cfg(tmp_path).fused_cache_bytes == 0
    assert (
        _cfg(tmp_path, fused_cache_bytes=FUSED_BUDGET_BYTES).fused_cache_bytes == FUSED_BUDGET_BYTES
    )
    assert _cfg(tmp_path, fused_cache_bytes=0).fused_cache_bytes == 0
    with pytest.raises(ConfigError, match="fused_cache_bytes"):
        _cfg(tmp_path, fused_cache_bytes=-1)


def test_deferred_merging_leaves_weights_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    from silica_engine.fastpath import linear  # noqa: PLC0415

    evaluated: list[int] = []
    monkeypatch.setattr(linear.mx, "eval", lambda *arrays: evaluated.append(len(arrays)))
    with linear.deferred():
        linear.settle(mx.zeros((2,)))
    assert evaluated == []
    linear.settle(mx.zeros((2,)))
    assert evaluated == [1]


def test_a_deferred_rewrite_computes_nothing_until_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_model("qwen3_5_moe")
    calls: list[int] = []
    real_eval = mx.eval

    def counting(*arrays: Any) -> None:
        calls.append(len(arrays))
        real_eval(*arrays)

    monkeypatch.setattr(mx, "eval", counting)
    fastpath.accelerate(model, verified=True, materialize=False)
    assert not [c for c in calls if c]

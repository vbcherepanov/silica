from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from tiny_qwen import build_model

from silica_engine import fastpath
from silica_engine.app import _accelerate
from silica_engine.config import EngineConfig
from silica_engine.fastpath.qwen3_5 import accelerator
from silica_engine.fastpath.report import Report
from silica_engine.warm_cache import WarmCache

SETTINGS = "generic=False,fused_moe=False"


@pytest.fixture
def probe_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    fusions = []
    for fusion in accelerator.FUSIONS:

        def probe(a: Any, b: Any, probe: Any = fusion.probe, name: str = fusion.name) -> float:
            calls.append(name)
            return float(probe(a, b))

        fusions.append(
            accelerator.Fusion(
                fusion.name, fusion.attribute, fusion.stock_type, fusion.build, probe
            )
        )
    monkeypatch.setattr(accelerator, "FUSIONS", tuple(fusions))
    original = accelerator.probes.decoder_layer

    def decoder_layer(stock: Any, fused: Any) -> float:
        calls.append("decoder_layer")
        return float(original(stock, fused))

    monkeypatch.setattr(accelerator.probes, "decoder_layer", decoder_layer)
    return calls


def _config(tmp_path: Path) -> EngineConfig:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    return EngineConfig(model=model, socket=tmp_path / "s")


def test_the_self_checks_run_unless_the_caller_has_seen_them_pass(probe_calls: list[str]) -> None:
    report = fastpath.accelerate(build_model("qwen3_5_moe"))
    assert report.changed
    assert {"gated_delta_net", "moe", "attention", "decoder_layer"} <= set(probe_calls)
    probe_calls.clear()
    verified = fastpath.accelerate(build_model("qwen3_5_moe"), verified=True)
    assert probe_calls == []
    assert verified.applied == report.applied


def test_a_verified_model_gives_the_same_logits(probe_calls: list[str]) -> None:
    checked, trusted = build_model("qwen3_5_moe"), build_model("qwen3_5_moe")
    fastpath.accelerate(checked)
    fastpath.accelerate(trusted, verified=True)
    ids = mx.arange(6).reshape(1, 6)
    assert bool(mx.array_equal(checked(ids), trusted(ids)).item())


def test_a_report_is_self_checked_only_if_something_changed_and_nothing_failed() -> None:
    assert Report("m", applied={"moe": 1}).self_checked
    assert not Report("m").self_checked
    assert not Report("m", applied={"moe": 1}, kept_stock={"moe:self_check": 1}).self_checked
    assert Report("m", applied={"moe": 1}, kept_stock={"moe:unsupported_weights": 1}).self_checked


def test_the_warm_cache_remembers_a_pass_per_settings_and_environment(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cache = WarmCache(tmp_path / "cache", cfg.model)
    assert not cache.fastpath_verified(SETTINGS)
    cache.write_fastpath_verified(SETTINGS)
    assert cache.fastpath_verified(SETTINGS)
    assert not cache.fastpath_verified("generic=True,fused_moe=False")
    assert WarmCache(tmp_path / "cache", cfg.model).fastpath_verified(SETTINGS)
    assert not WarmCache(tmp_path / "cache", cfg.model, variant="-fp16").fastpath_verified(SETTINGS)
    assert not WarmCache(None, cfg.model).fastpath_verified(SETTINGS)


def test_the_second_load_skips_the_self_checks(tmp_path: Path, probe_calls: list[str]) -> None:
    cfg = _config(tmp_path)
    warm = WarmCache(tmp_path / "cache", cfg.model)
    assert _accelerate(build_model("qwen3_5_moe"), cfg, warm).changed
    assert probe_calls
    probe_calls.clear()
    assert _accelerate(build_model("qwen3_5_moe"), cfg, warm).changed
    assert probe_calls == []


def test_a_model_nothing_changes_in_is_not_marked_verified(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    warm = WarmCache(tmp_path / "cache", cfg.model)
    _accelerate(object(), cfg, warm)
    assert not warm.fastpath_verified(SETTINGS)

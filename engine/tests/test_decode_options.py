"""The options of the decode forward pass: flags, load keys, and what the loader does with them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tiny_qwen4
from structlog.testing import capture_logs

from silica_engine import fastpath
from silica_engine.config import ConfigError, config_from_load, parse_args
from silica_engine.fastpath.qwen4 import decode
from silica_engine.modalities import decode_options, loaders
from silica_engine.modalities.options import ModalityOptions, OptionsError

pytest.importorskip("mlx_vlm")


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


@pytest.fixture(autouse=True)
def _stock_forward() -> Any:
    decode.install_forward_hooks()
    decode.set_fused_decode(False)
    decode.set_fused_hyper(False)
    decode.set_eval_stride(1)
    yield
    decode.set_fused_decode(False)
    decode.set_fused_hyper(False)
    decode.set_eval_stride(1)


def _argv(model_dir: Path, tmp_path: Path, *extra: str) -> list[str]:
    return ["--model", str(model_dir), "--socket", str(tmp_path / "e.sock"), *extra]


def test_the_defaults(model_dir: Path, tmp_path: Path) -> None:
    options = parse_args(_argv(model_dir, tmp_path)).modality
    assert options.fast_path_decode is decode_options.DEFAULT_FAST_PATH_DECODE is True
    assert options.decode_eval_stride is None
    assert ModalityOptions() == options.__class__()
    assert decode_options.AUTO_EVAL_STRIDE == 1


def test_the_flags(model_dir: Path, tmp_path: Path) -> None:
    off = parse_args(_argv(model_dir, tmp_path, "--no-fast-path-decode")).modality
    assert off.fast_path_decode is False
    on = parse_args(
        _argv(model_dir, tmp_path, "--fast-path-decode", "--decode-eval-stride", "4")
    ).modality
    assert on.fast_path_decode is True
    assert on.decode_eval_stride == 4
    auto = parse_args(_argv(model_dir, tmp_path, "--decode-eval-stride", "auto")).modality
    assert auto.decode_eval_stride is None


def test_a_stride_below_one_is_refused(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(OptionsError, match="decode_eval_stride"):
        ModalityOptions(decode_eval_stride=0)
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--decode-eval-stride", "many"))


def test_the_load_frame_carries_them(model_dir: Path, tmp_path: Path) -> None:
    config = config_from_load(
        {"model": str(model_dir), "fast_path_decode": False, "decode_eval_stride": 8},
        socket=tmp_path / "e.sock",
        parent_pid=None,
        log_level="info",
    )
    assert config.modality.fast_path_decode is False
    assert config.modality.decode_eval_stride == 8
    with pytest.raises(ConfigError, match="decode_eval_stride"):
        config_from_load(
            {"model": str(model_dir), "decode_eval_stride": 0},
            socket=tmp_path / "e.sock",
            parent_pid=None,
            log_level="info",
        )


def _cfg(**changed: Any) -> Any:
    fast_path = changed.pop("fast_path", True)
    return SimpleNamespace(fast_path=fast_path, modality=ModalityOptions(**changed))


def _fast_model() -> Any:
    model = tiny_qwen4.build(quantized=True)
    assert fastpath.accelerate(model).applied
    return model


class _Tokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(char) % 200 for char in text]


def test_the_hyper_switch_is_its_own_option(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).modality.fast_path_hyper is True
    off = parse_args(_argv(model_dir, tmp_path, "--no-fast-path-hyper")).modality
    assert off.fast_path_hyper is False
    assert off.fast_path_decode is True
    config = config_from_load(
        {"model": str(model_dir), "fast_path_hyper": False},
        socket=tmp_path / "e.sock",
        parent_pid=None,
        log_level="info",
    )
    assert config.modality.fast_path_hyper is False
    assert config.modality.fast_path_decode is True


def test_the_loader_passes_the_switches_and_real_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(decode, "configure", lambda model, **kw: seen.update(kw))
    loaders._decode_forward(_cfg(fast_path_hyper=False), object(), _Tokenizer())
    assert seen["fused"] is True
    assert seen["hyper"] is False
    assert len(seen["check_prompts"]) == len(decode.HYPER_CHECK_TEXTS)
    loaders._decode_forward(_cfg(fast_path=False), object(), _Tokenizer())
    assert seen["fused"] is False
    assert seen["hyper"] is False


def test_the_loader_switches_the_merged_forward_and_the_stride_on() -> None:
    model = _fast_model()
    loaders._decode_forward(_cfg(decode_eval_stride=4), model, _Tokenizer())
    assert decode.fused_decode_enabled()
    assert decode.eval_stride() == 4


def test_auto_is_a_stride_of_one() -> None:
    model = _fast_model()
    decode.set_eval_stride(8)
    loaders._decode_forward(_cfg(), model, _Tokenizer())
    assert decode.eval_stride() == 1


def test_the_switch_turns_the_merged_forward_off() -> None:
    model = _fast_model()
    loaders._decode_forward(_cfg(fast_path_decode=False), model, _Tokenizer())
    assert not decode.fused_decode_enabled()


def test_the_merged_forward_needs_the_prompt_fast_path() -> None:
    model = _fast_model()
    loaders._decode_forward(_cfg(fast_path=False), model, _Tokenizer())
    assert not decode.fused_decode_enabled()


def test_a_model_the_fast_path_left_stock_stays_stock() -> None:
    model = tiny_qwen4.build(quantized=True)
    with capture_logs() as logs:
        loaders._decode_forward(_cfg(), model, _Tokenizer())
    assert not decode.fused_decode_enabled()
    assert any(entry["event"] == "fused_decode_skipped" for entry in logs)

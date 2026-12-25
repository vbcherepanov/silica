"""The engine options that tune MTP decoding: flags, load keys, and what the loader does."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_ngram_table import backend as backend  # noqa: PLC0414 - a fixture
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.config import ConfigError, config_from_load, parse_args
from silica_engine.modalities import loaders, mtp_options, qwen4_decode
from silica_engine.modalities.options import ModalityOptions, OptionsError
from silica_engine.modalities.vision_backend import MlxVlmBackend


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


def _argv(model_dir: Path, tmp_path: Path, *extra: str) -> list[str]:
    return ["--model", str(model_dir), "--socket", str(tmp_path / "e.sock"), *extra]


def test_the_defaults(model_dir: Path, tmp_path: Path) -> None:
    options = parse_args(_argv(model_dir, tmp_path)).modality
    assert options.mtp_sampling == mtp_options.SAMPLING_SPECULATIVE
    assert options.mtp_wide_verify is True
    assert options.qsa_prealloc_index is True
    assert options.mtp_head_prefill is True
    assert options.mtp_cost_recovery is True
    assert options.mtp_draft_vocab == mtp_options.DRAFT_VOCAB_FULL
    assert ModalityOptions() == options.__class__()


def test_the_flags(model_dir: Path, tmp_path: Path) -> None:
    options = parse_args(
        _argv(
            model_dir,
            tmp_path,
            "--mtp-sampling",
            "match",
            "--no-mtp-wide-verify",
            "--no-qsa-prealloc-index",
            "--no-mtp-head-prefill",
            "--no-mtp-cost-recovery",
            "--mtp-draft-vocab",
            "short",
        )
    ).modality
    assert options.mtp_sampling == mtp_options.SAMPLING_MATCH
    assert options.mtp_wide_verify is False
    assert options.qsa_prealloc_index is False
    assert options.mtp_head_prefill is False
    assert options.mtp_cost_recovery is False
    assert options.mtp_draft_vocab == mtp_options.DRAFT_VOCAB_SHORT


def test_an_unknown_sampling_mode_is_refused(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--mtp-sampling", "greedy"))
    with pytest.raises(OptionsError, match="mtp_sampling"):
        ModalityOptions(mtp_sampling="greedy")
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--mtp-draft-vocab", "tiny"))
    with pytest.raises(OptionsError, match="mtp_draft_vocab"):
        ModalityOptions(mtp_draft_vocab="tiny")


def test_the_load_frame_carries_them(model_dir: Path, tmp_path: Path) -> None:
    config = config_from_load(
        {
            "model": str(model_dir),
            "mtp_sampling": "match",
            "mtp_wide_verify": False,
            "qsa_prealloc_index": False,
            "mtp_head_prefill": False,
            "mtp_cost_recovery": False,
            "mtp_draft_vocab": "short",
        },
        socket=tmp_path / "e.sock",
        parent_pid=None,
        log_level="info",
    )
    assert config.modality.mtp_sampling == "match"
    assert config.modality.mtp_wide_verify is False
    assert config.modality.qsa_prealloc_index is False
    assert config.modality.mtp_head_prefill is False
    assert config.modality.mtp_cost_recovery is False
    assert config.modality.mtp_draft_vocab == "short"
    with pytest.raises(ConfigError, match="mtp-sampling"):
        config_from_load(
            {"model": str(model_dir), "mtp_sampling": "other"},
            socket=tmp_path / "e.sock",
            parent_pid=None,
            log_level="info",
        )


def _config(**changed: Any) -> Any:
    return SimpleNamespace(modality=ModalityOptions(**changed))


@pytest.fixture
def patches_off() -> Any:
    qwen4_decode.enable_wide_verify(SimpleNamespace(), False)
    qwen4_decode.set_index_buffer(False)
    yield
    qwen4_decode.enable_wide_verify(SimpleNamespace(), False)
    qwen4_decode.set_index_buffer(False)


def test_the_loader_applies_the_defaults(backend: MlxVlmBackend, patches_off: None) -> None:
    start = loaders._decode_patches(_config(), backend._model, guessing=True)
    assert start == qwen4_decode.sparse_start_tokens(backend._model)
    assert qwen4_decode.wide_verify_enabled()
    assert qwen4_decode.index_buffer_enabled()


def test_the_loader_applies_the_switches(backend: MlxVlmBackend, patches_off: None) -> None:
    config = _config(mtp_wide_verify=False, qsa_prealloc_index=False)
    assert loaders._decode_patches(config, backend._model, guessing=True) is not None
    assert not qwen4_decode.wide_verify_enabled()
    assert not qwen4_decode.index_buffer_enabled()


def test_a_model_without_a_head_keeps_mlx_vlms_verify(
    backend: MlxVlmBackend, patches_off: None
) -> None:
    loaders._decode_patches(_config(), backend._model, guessing=False)
    assert not qwen4_decode.wide_verify_enabled()
    assert qwen4_decode.index_buffer_enabled()


def test_other_models_are_left_alone(patches_off: None) -> None:
    assert loaders._decode_patches(_config(), SimpleNamespace(), guessing=True) is None
    assert not qwen4_decode.wide_verify_enabled()
    assert not qwen4_decode.index_buffer_enabled()

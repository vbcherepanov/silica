from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from silica_engine.config import EngineConfig
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.lm_pool import HALF_TWIN_MAX_BYTES
from silica_engine.modalities.loaders import (
    _pooling_token,
    _spare_bytes,
    build_handler,
    readme_languages,
)


def test_pooling_token_comes_from_the_model_config_not_the_chat_eos() -> None:
    tokenizer = SimpleNamespace(eos_token_id=151645)
    assert _pooling_token({"eos_token_id": 151643}, tokenizer) == 151643
    assert _pooling_token({"eos_token_id": [151643, 151645]}, tokenizer) == 151643
    assert _pooling_token({}, tokenizer) == 151645


def test_pooling_token_must_exist() -> None:
    with pytest.raises(ValueError, match="no end-of-text token"):
        _pooling_token({}, SimpleNamespace(eos_token_id=None))


def test_languages_come_from_the_model_card(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(
        "---\nlibrary_name: mlx\nlanguage:\n- en\n- DE\n- fr\ntags:\n- mlx\n---\n# Title\n- not\n"
    )
    assert readme_languages(tmp_path) == ("en", "de", "fr")


def test_languages_inline_and_missing(tmp_path: Path) -> None:
    assert readme_languages(tmp_path) == ()
    (tmp_path / "README.md").write_text("---\nlanguage: sr\n---\n")
    assert readme_languages(tmp_path) == ("sr",)
    (tmp_path / "README.md").write_text("no front matter\nlanguage:\n- en\n")
    assert readme_languages(tmp_path) == ()


def test_chat_models_do_not_go_through_the_modality_loader(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    cfg = EngineConfig(model=tmp_path, socket=tmp_path / "s")
    with pytest.raises(ValueError, match="scheduler"):
        build_handler(cfg, Kind.CHAT)


def test_spare_memory_is_what_the_limit_leaves_after_weights_and_working_space() -> None:
    mib = 1 << 20
    unlimited = SimpleNamespace(memory_limit_bytes=None)
    assert _spare_bytes(unlimited, 400 * mib) == HALF_TWIN_MAX_BYTES  # type: ignore[arg-type]
    tight = SimpleNamespace(memory_limit_bytes=1423 * mib)
    assert _spare_bytes(tight, 359 * mib) == (1423 - 359 - 512 - 64) * mib  # type: ignore[arg-type]
    full = SimpleNamespace(memory_limit_bytes=800 * mib)
    assert _spare_bytes(full, 700 * mib) == 0  # type: ignore[arg-type]
    roomy = SimpleNamespace(memory_limit_bytes=64 << 30)
    assert _spare_bytes(roomy, 400 * mib) == HALF_TWIN_MAX_BYTES  # type: ignore[arg-type]

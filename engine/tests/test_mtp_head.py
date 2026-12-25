"""Where the MTP head is found, and how much memory it counts for."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from silica_engine.config import DRAFT_LOOKUP, DRAFT_OFF
from silica_engine.modalities import loaders, mtp, mtp_head
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.mtp_head import HeadSource
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.probe import probe_model

TARGET = "qwen4_moe"
HEAD_TENSORS = {"fc.weight": (4, 8), "layers.0.norm.weight": (16,)}
HEAD_BYTES = sum(int(np.prod(shape)) * 4 for shape in HEAD_TENSORS.values())
MAIN_TENSORS = {"language_model.model.layers.0.w": (8, 8)}
PREFIXES = ["mtp.", "model.mtp.", "language_model.mtp."]


def _tensors(shapes: dict[str, tuple[int, ...]], prefix: str = "") -> dict[str, np.ndarray]:
    return {prefix + name: np.ones(shape, dtype=np.float32) for name, shape in shapes.items()}


def write_split(model: Path) -> None:
    folder = model / mtp_head.HEAD_FOLDER
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen4_exp_mtp"}))
    save_file(_tensors(HEAD_TENSORS), str(folder / "model.safetensors"))


def write_checkpoint(model: Path, prefix: str, *, index: bool = True, apart: bool = True) -> None:
    """A checkpoint with the head in `mtp.safetensors` (or in the main file when not `apart`)."""
    head = _tensors(HEAD_TENSORS, prefix)
    main = _tensors(MAIN_TENSORS)
    weight_map = dict.fromkeys(main, "model.safetensors")
    if apart:
        save_file(main, str(model / "model.safetensors"))
        save_file(head, str(model / "mtp.safetensors"))
        weight_map |= dict.fromkeys(head, "mtp.safetensors")
    else:
        save_file({**main, **head}, str(model / "model.safetensors"))
        weight_map |= dict.fromkeys(head, "model.safetensors")
    if index:
        (model / mtp_head.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))


# --- discovery ------------------------------------------------------------------------------------


def test_nothing_is_found_in_a_model_without_a_head(tmp_path: Path) -> None:
    save_file(_tensors(MAIN_TENSORS), str(tmp_path / "model.safetensors"))
    assert mtp_head.find_head(tmp_path, TARGET) is None
    assert not mtp_head.has_embedded_head(tmp_path)


def test_a_split_head_next_to_the_weights_is_found(tmp_path: Path) -> None:
    write_split(tmp_path)
    assert mtp_head.find_head(tmp_path, TARGET) == HeadSource(
        tmp_path / mtp_head.HEAD_FOLDER, embedded=False
    )


def test_other_model_types_get_no_head(tmp_path: Path) -> None:
    write_split(tmp_path)
    write_checkpoint(tmp_path, "mtp.")
    assert mtp_head.find_head(tmp_path, "qwen3_vl") is None


@pytest.mark.parametrize("prefix", PREFIXES)
@pytest.mark.parametrize("apart", [True, False], ids=["own-file", "shared-file"])
def test_a_head_inside_the_checkpoint_is_found_by_its_index(
    tmp_path: Path, prefix: str, apart: bool
) -> None:
    write_checkpoint(tmp_path, prefix, apart=apart)
    assert mtp_head.find_head(tmp_path, TARGET) == HeadSource(tmp_path, embedded=True)
    assert mtp_head.embedded_head_bytes(tmp_path) == HEAD_BYTES


@pytest.mark.parametrize("prefix", PREFIXES)
def test_a_head_inside_a_single_file_checkpoint_is_found_without_an_index(
    tmp_path: Path, prefix: str
) -> None:
    write_checkpoint(tmp_path, prefix, index=False, apart=False)
    assert mtp_head.find_head(tmp_path, TARGET) == HeadSource(tmp_path, embedded=True)
    assert mtp_head.embedded_head_bytes(tmp_path) == HEAD_BYTES


def test_tensors_that_only_contain_mtp_in_their_name_are_not_a_head(tmp_path: Path) -> None:
    tensors = _tensors({"language_model.model.layers.0.mtp_gate.weight": (2,), "x.mtp.w": (2,)})
    save_file(tensors, str(tmp_path / "model.safetensors"))
    assert mtp_head.find_head(tmp_path, TARGET) is None


def test_the_split_head_wins_when_both_layouts_exist(tmp_path: Path) -> None:
    write_checkpoint(tmp_path, "mtp.")
    write_split(tmp_path)
    assert mtp_head.find_head(tmp_path, TARGET) == HeadSource(
        tmp_path / mtp_head.HEAD_FOLDER, embedded=False
    )


@pytest.mark.parametrize("config", ["{}", "[]", "not json", '{"model_type": "other"}'])
def test_a_folder_that_is_not_a_known_head_is_ignored(tmp_path: Path, config: str) -> None:
    write_checkpoint(tmp_path, "mtp.")
    folder = tmp_path / mtp_head.HEAD_FOLDER
    folder.mkdir()
    (folder / "config.json").write_text(config)
    assert mtp_head.find_head(tmp_path, TARGET) == HeadSource(tmp_path, embedded=True)


def test_a_broken_checkpoint_has_no_head(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"\x01")
    assert mtp_head.find_head(tmp_path, TARGET) is None
    (tmp_path / "model.safetensors").write_bytes(b"\xff" * 8 + b"{}")
    assert mtp_head.find_head(tmp_path, TARGET) is None


# --- the probe ------------------------------------------------------------------------------------


def _vision_model(folder: Path) -> None:
    text = {
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_attention_heads": 4,
        "head_dim": 2,
    }
    config = {"model_type": TARGET, "text_config": text, "vision_config": {"hidden_size": 8}}
    (folder / "config.json").write_text(json.dumps(config))


def _weights(folder: Path) -> int:
    result = probe_model(folder, ModalityOptions())
    assert (result.kind, result.supported, result.reason) == (Kind.VISION, True, "")
    return result.weights_bytes


def _files(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*.safetensors"))


def test_a_head_inside_the_checkpoint_is_counted_once(tmp_path: Path) -> None:
    _vision_model(tmp_path)
    write_checkpoint(tmp_path, "mtp.")
    assert _weights(tmp_path) == _files(tmp_path)


def test_a_split_head_is_counted_once(tmp_path: Path) -> None:
    _vision_model(tmp_path)
    save_file(_tensors(MAIN_TENSORS), str(tmp_path / "model.safetensors"))
    write_split(tmp_path)
    assert _weights(tmp_path) == _files(tmp_path)


def test_a_head_present_in_both_layouts_is_counted_once(tmp_path: Path) -> None:
    _vision_model(tmp_path)
    write_checkpoint(tmp_path, "mtp.")
    alone = _files(tmp_path)
    write_split(tmp_path)
    split = _files(tmp_path) - alone
    assert _weights(tmp_path) == alone + split - HEAD_BYTES
    assert mtp_head.unused_head_bytes(tmp_path, TARGET) == HEAD_BYTES


def test_a_head_that_cannot_be_measured_is_not_subtracted(tmp_path: Path) -> None:
    write_split(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"\xff" * 8 + b"{}")
    assert mtp_head.unused_head_bytes(tmp_path, TARGET) == 0
    assert mtp_head.unused_head_bytes(tmp_path, "qwen3_vl") == 0


# --- loading is optional --------------------------------------------------------------------------


class _Log:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def get(self, _component: str) -> _Log:
        return self

    def warning(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields))


def _config(model: Path, draft: str) -> Any:
    return SimpleNamespace(model=model, draft=draft)


@pytest.mark.parametrize(
    "error", [OSError("gone"), ValueError("bad"), KeyError("k"), RuntimeError("r")]
)
def test_a_head_that_cannot_be_built_is_skipped_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    write_checkpoint(tmp_path, "mtp.")
    recorder = _Log()
    monkeypatch.setattr(loaders, "log", recorder)

    def fail(_source: HeadSource, _model: Any) -> Any:
        raise error

    monkeypatch.setattr(mtp, "load_head", fail)
    assert loaders._mtp_head(_config(tmp_path, DRAFT_LOOKUP), object(), TARGET) is None
    [(event, fields)] = recorder.events
    assert event == "mtp_head_skipped"
    assert fields["layout"] == "embedded"
    assert fields["reason"] == str(error)


def test_draft_off_does_not_touch_the_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_checkpoint(tmp_path, "mtp.")

    def forbidden(*_: Any) -> Any:
        raise AssertionError("the head must not be loaded")

    monkeypatch.setattr(mtp, "load_head", forbidden)
    assert loaders._mtp_head(_config(tmp_path, DRAFT_OFF), object(), TARGET) is None


def test_a_model_without_a_head_runs_without_one(tmp_path: Path) -> None:
    save_file(_tensors(MAIN_TENSORS), str(tmp_path / "model.safetensors"))
    assert loaders._mtp_head(_config(tmp_path, DRAFT_LOOKUP), object(), TARGET) is None

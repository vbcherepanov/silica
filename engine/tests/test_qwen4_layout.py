"""Qwen4 checkpoints made by mlx-lm load as the ones made by mlx-vlm do.

The mlx-lm files here are synthetic (see `qwen4_layouts`): they follow mlx-vlm 0.8.5's reading of
that layout, not a real conversion.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import qwen4_layouts
from qwen4_layouts import PLE_LAYER, TABLE_MODULE, Pair
from safetensors.numpy import save_file
from test_mtp import Always, Oracle, _with_head
from test_ngram_table import ANSWER_TOKENS, _generate, _prompt, _wait_for_cache
from test_qwen4_prefill import RowSpy, _random_prompt

from silica_engine import fastpath, loader
from silica_engine.fastpath.check import SELF_CHECK_RTOL, relative_error
from silica_engine.modalities import mtp_head, ngram_table, qwen4_layout
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.probe import probe_model
from silica_engine.modalities.qwen4_layout import Layout
from silica_engine.modalities.vision_backend import MlxVlmBackend

pytest.importorskip("mlx_vlm")

PREFIX = f"language_model.{TABLE_MODULE}.ngram_embedding"
PROMPT = [5, 9, 5, 9, 17, 200, 3, 0, 44, 5, 9, 5, 130, 77, 0, 0, 31]
GREEDY_STEPS = 8
FILE = "model-0.safetensors"
STRATEGIES = ("evict", "nocache", "stock")


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Pair:
    """Only the n-gram table is quantised, as in the other tiny Qwen4 checkpoints."""
    return qwen4_layouts.make_pair(tmp_path_factory.mktemp("plain"), everything=False)


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> Pair:
    """Every layer quantised, the gates and hyper connections at 8 bits through the config."""
    return qwen4_layouts.make_pair(tmp_path_factory.mktemp("full"), everything=True)


def _config(folder: Path) -> dict[str, Any]:
    config = json.loads((folder / "config.json").read_text())
    assert isinstance(config, dict)
    return config


def _load(
    folder: Path, *, mapped: bool, strategy: str = "stock"
) -> tuple[Any, ngram_table.MappedTable | None]:
    """The model as the engine loads it: the n-gram table mapped or resident, the layout read."""
    from mlx_vlm import utils  # noqa: PLC0415

    config = _config(folder)
    info = ngram_table.find(folder, config) if mapped else None
    assert not mapped or info is not None
    layout = qwen4_layout.detect_checkpoint(folder, config)
    with (
        loader.loading(strategy, ngram_table.is_table_tensor if mapped else None),
        ngram_table.mapped_loading(info) as table,
        qwen4_layout.loading(layout),
    ):
        model = utils.load_model(folder)
    return model, table


def _logits(model: Any) -> mx.array:
    cache = model.language_model.make_cache()
    first = model.language_model(mx.array([PROMPT]), cache=cache).logits
    second = model.language_model(mx.array([[9]]), cache=cache).logits
    return mx.concatenate([first, second], axis=1)


def _greedy(model: Any) -> list[int]:
    cache = model.language_model.make_cache()
    logits = model.language_model(mx.array([PROMPT]), cache=cache).logits
    tokens: list[int] = []
    for _ in range(GREEDY_STEPS):
        token = int(mx.argmax(logits[0, -1]).item())
        tokens.append(token)
        logits = model.language_model(mx.array([[token]]), cache=cache).logits
    return tokens


def _skeleton(pair: Pair) -> Any:
    from mlx_vlm.models import qwen4_moe  # noqa: PLC0415

    config = json.loads(json.dumps(pair.config))
    return qwen4_moe.Model(qwen4_moe.ModelConfig.from_dict(config))


def _lm_tensors(pair: Pair) -> dict[str, mx.array]:
    tensors: dict[str, mx.array] = {}
    for file in sorted(pair.lm.glob("*.safetensors")):
        tensors.update(mx.load(str(file)))
    return tensors


# --- detection ----------------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["plain", "full"])
def test_each_layout_is_detected_from_the_index(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    pair: Pair = request.getfixturevalue(fixture)
    assert qwen4_layout.detect_checkpoint(pair.vlm, pair.config) is Layout.MLX_VLM
    assert qwen4_layout.detect_checkpoint(pair.lm, _config(pair.lm)) is Layout.MLX_LM


def test_the_layout_is_detected_from_the_file_headers_without_an_index(
    plain: Pair, tmp_path: Path
) -> None:
    for name, expected in (("vlm", Layout.MLX_VLM), ("lm", Layout.MLX_LM)):
        folder = tmp_path / name
        shutil.copytree(plain.vlm if name == "vlm" else plain.lm, folder)
        indexed = qwen4_layout.checkpoint_names(folder)
        (folder / ngram_table.INDEX_FILE).unlink()
        assert sorted(qwen4_layout.checkpoint_names(folder)) == sorted(indexed)
        assert qwen4_layout.detect_checkpoint(folder, _config(folder)) is expected


def test_names_of_other_layouts_are_left_to_mlx_vlm() -> None:
    lm = ["model.layers.0.q_norm.weight", "lm_head.weight"]
    assert qwen4_layout.detect(lm) is Layout.MLX_LM
    assert qwen4_layout.detect([*lm, "language_model.model.layers.0.w"]) is Layout.MLX_VLM
    assert qwen4_layout.detect([*lm, "model.language_model.layers.0.w"]) is Layout.MLX_VLM
    assert (
        qwen4_layout.detect([*lm, "model.layers.0.x.block_inject_weight.weight"]) is Layout.MLX_VLM
    )
    assert qwen4_layout.detect([*lm, "model.layers.0.mlp.experts.0.w"]) is Layout.MLX_VLM
    assert qwen4_layout.detect([*lm, "a.ngram_embedding.shard_0.weight"]) is Layout.MLX_VLM
    assert qwen4_layout.detect([]) is Layout.MLX_VLM


def test_other_models_are_not_inspected(plain: Pair) -> None:
    assert qwen4_layout.detect_checkpoint(plain.lm, {"model_type": "qwen3_5_moe"}) is Layout.MLX_VLM
    assert qwen4_layout.detect_checkpoint(plain.lm, {}) is Layout.MLX_VLM


def test_a_folder_that_cannot_be_read_is_left_to_mlx_vlm(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"\x01")
    config = {"model_type": "qwen4_moe"}
    assert qwen4_layout.detect_checkpoint(tmp_path, config) is Layout.MLX_VLM


# --- the weights --------------------------------------------------------------------------------


def test_the_adapter_gives_back_the_tensors_of_the_mlx_vlm_layout(full: Pair) -> None:
    source = _lm_tensors(full)
    converted = qwen4_layout.convert(_skeleton(full), source)
    assert source == {}
    table = f"{PREFIX}.shards."
    expected = {k: v for k, v in full.tensors.items() if not k.startswith(table)}
    got = {k: v for k, v in converted.items() if not k.startswith(table)}
    assert got.keys() == expected.keys()
    folded = [key for key in got if key.endswith(qwen4_layouts.FOLDED_NORM_SUFFIXES)]
    joined = [key for key in got if f".{qwen4_layout.JOINED_INJECT}." in key]
    assert folded
    assert joined
    for key, value in got.items():
        assert value.shape == expected[key].shape, key
        if key in folded:
            # mlx-vlm 0.8.5 gives the folded norms back in float32; 1 + w was exact in bfloat16.
            assert value.dtype == mx.float32, key
            assert mx.array_equal(value, expected[key].astype(mx.float32)).item(), key
        else:
            assert value.dtype == expected[key].dtype, key
            assert mx.array_equal(value, expected[key]).item(), key


def test_the_adapter_cuts_the_n_gram_table_back_into_the_heads_it_came_from(full: Pair) -> None:
    converted = qwen4_layout.convert(_skeleton(full), _lm_tensors(full))
    table = f"{PREFIX}.shards."
    for part in qwen4_layout.QUANTIZED_PARTS:
        heads = [converted[f"{table}{head}.{part}"] for head in range(len(full.head_sizes))]
        assert [head.shape[0] for head in heads] == list(full.head_sizes)
        shards = [full.tensors[f"{table}{index}.{part}"] for index in range(4)]
        stored = mx.concatenate(shards)[: full.rows]
        assert mx.array_equal(mx.concatenate(heads), stored).item()


def test_the_adapter_evaluates_what_it_computes_one_tensor_at_a_time(
    full: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = mx.eval

    def counting(*arrays: Any) -> None:
        calls.append(len(arrays))
        real(*arrays)

    model, source = _skeleton(full), _lm_tensors(full)
    monkeypatch.setattr(mx, "eval", counting)
    converted = qwen4_layout.convert(model, source)
    norms = sum(key.endswith(qwen4_layouts.FOLDED_NORM_SUFFIXES) for key in converted)
    cuts = sum(f".{qwen4_layout.JOINED_INJECT}." in key for key in converted)
    assert sorted(calls) == [1] * norms + [2] * cuts


def test_vision_tensors_follow_the_model_and_the_tied_head_loses_its_scales() -> None:
    weights = {
        "model.vision_tower.a": mx.zeros(1),
        "vision_tower.b": mx.zeros(2),
        "model.visual.c": mx.zeros(3),
        "model.layers.0.q_norm.weight": mx.full((2,), 3.0, dtype=mx.bfloat16),
        "lm_head.weight": mx.zeros(4),
        "lm_head.scales": mx.zeros(5),
        "lm_head.biases": mx.zeros(6),
    }
    config = SimpleNamespace(tie_word_embeddings=True)
    with_vision = SimpleNamespace(config=config, vision_tower=object())
    got = qwen4_layout.convert(with_vision, dict(weights))
    assert sorted(got) == [
        "language_model.lm_head.weight",
        "language_model.model.layers.0.q_norm.weight",
        "model.visual.c",
        "vision_tower.a",
        "vision_tower.b",
    ]
    norm = got["language_model.model.layers.0.q_norm.weight"]
    assert norm.dtype == mx.float32
    assert norm.tolist() == [2.0, 2.0]
    without = qwen4_layout.convert(SimpleNamespace(config=config), dict(weights))
    assert sorted(without) == [
        "language_model.lm_head.weight",
        "language_model.model.layers.0.q_norm.weight",
    ]
    untied = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=False))
    assert "language_model.lm_head.scales" in qwen4_layout.convert(untied, dict(weights))


def test_a_joined_tensor_of_the_wrong_height_is_refused(full: Pair) -> None:
    source = _lm_tensors(full)
    key = next(k for k in source if k.endswith(f".{qwen4_layout.JOINED_DOWN}.weight"))
    source[key] = source[key][:-1]
    with pytest.raises(ValueError, match="joined block_inject_weight"):
        qwen4_layout.convert(_skeleton(full), source)


# --- loading ------------------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_model_from_the_mlx_lm_layout_equals_one_from_the_mlx_vlm_layout(
    plain: Pair, strategy: str
) -> None:
    from mlx_vlm.models.qwen4_exp import qwen4_exp  # noqa: PLC0415

    before = dict(vars(qwen4_exp.Model))
    from_vlm, vlm_table = _load(plain.vlm, mapped=True, strategy=strategy)
    from_lm, lm_table = _load(plain.lm, mapped=True, strategy=strategy)
    assert vlm_table is not None
    assert lm_table is not None
    held = from_lm.language_model.model.layers[PLE_LAYER].ple.ple_embedding.ngram_embedding
    assert held is lm_table
    assert lm_table.row_count > lm_table.stored_rows == plain.rows
    assert mx.array_equal(_logits(from_lm), _logits(from_vlm)).item()
    assert _greedy(from_lm) == _greedy(from_vlm)
    assert vars(qwen4_exp.Model) == before


@pytest.mark.parametrize("mapped", [True, False])
def test_every_layer_quantised_by_the_config_of_mlx_lm_loads_the_same(
    full: Pair, mapped: bool
) -> None:
    from_vlm, _ = _load(full.vlm, mapped=mapped)
    from_lm, _ = _load(full.lm, mapped=mapped)
    assert mx.array_equal(_logits(from_lm), _logits(from_vlm)).item()
    assert _greedy(from_lm) == _greedy(from_vlm)
    layer = from_lm.language_model.model.layers[0]
    for hyper in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
        assert hyper.input_mix_weight_down.bits == qwen4_layouts.WIDE_BITS
        # The config names only the joined tensor; the half cut from it takes its settings.
        assert hyper.block_inject_weight.bits == qwen4_layouts.WIDE_BITS
    assert layer.mlp.gate.bits == qwen4_layouts.WIDE_BITS
    assert layer.mlp.shared_expert.up_proj.bits == qwen4_layouts.BITS


def test_a_resident_table_is_sized_by_head_like_the_files(full: Pair) -> None:
    model, _ = _load(full.lm, mapped=False)
    embedding = model.language_model.model.layers[PLE_LAYER].ple.ple_embedding.ngram_embedding
    assert embedding.shard_sizes == full.head_sizes
    assert embedding.shard_offsets[-1] == full.rows
    assert model._per_head_ngram_tables is True
    resident, _ = _load(full.vlm, mapped=False)
    ids = mx.array([[0, 1, full.rows - 1, 40, 41, 300 % full.rows]])
    assert mx.array_equal(
        embedding(ids),
        resident.language_model.model.layers[PLE_LAYER].ple.ple_embedding.ngram_embedding(ids),
    ).item()


def test_the_layout_hint_does_not_change_a_model_in_the_other_layout(plain: Pair) -> None:
    from mlx_vlm import utils  # noqa: PLC0415

    expected, _ = _load(plain.vlm, mapped=False)
    with qwen4_layout.loading(Layout.MLX_LM):
        hinted = utils.load_model(plain.vlm)
    assert mx.array_equal(_logits(hinted), _logits(expected)).item()


def test_a_table_whose_heads_do_not_fit_the_configuration_is_refused(
    plain: Pair, tmp_path: Path
) -> None:
    """One row moved from the first head to the second: the same total, other head sizes."""
    tensors = _lm_tensors(plain)
    for part in qwen4_layout.QUANTIZED_PARTS:
        first = f"{TABLE_MODULE}.ngram_embedding.0.{part}"
        second = f"{TABLE_MODULE}.ngram_embedding.1.{part}"
        moved = tensors[first][-1:]
        tensors[first] = tensors[first][:-1]
        tensors[second] = mx.concatenate([tensors[second], moved])
    folder = tmp_path / "moved"
    shutil.copytree(plain.lm, folder)
    for file in folder.glob("*.safetensors"):
        file.unlink()
    mx.save_safetensors(str(folder / "model.safetensors"), tensors)
    (folder / ngram_table.INDEX_FILE).write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    model, table = _load(folder, mapped=True)
    assert table is not None
    with pytest.raises(ngram_table.NgramTableError, match="needs"):
        ngram_table.verify_heads(table, model.language_model)
    table.close()
    with pytest.raises(ValueError, match="do not match the configured head sizes"):
        _load(folder, mapped=False)


def test_the_heads_of_a_matching_table_pass_the_check(plain: Pair) -> None:
    model, table = _load(plain.lm, mapped=True)
    assert table is not None
    ngram_table.verify_heads(table, model.language_model)
    assert table.head_sizes == plain.head_sizes


# --- the n-gram table -----------------------------------------------------------------------------


def _decoded(pair: Pair, head: int) -> mx.array:
    name = f"{TABLE_MODULE}.ngram_embedding.{head}"
    parts = [pair.heads[f"{name}.{part}"] for part in qwen4_layout.QUANTIZED_PARTS]
    return mx.dequantize(*parts, group_size=qwen4_layouts.GROUP_SIZE, bits=qwen4_layouts.BITS)


def _offsets(pair: Pair) -> list[int]:
    return [0, *np.cumsum(pair.head_sizes).tolist()]


def _per_head_rows(pair: Pair, ids: np.ndarray[Any, Any]) -> mx.array:
    """The rows of `ids` by head and row within the head, read from the per-head tensors."""
    offsets = _offsets(pair)
    decoded = [_decoded(pair, head) for head in range(len(pair.head_sizes))]
    head = np.searchsorted(offsets, ids, side="right") - 1
    rows = [decoded[h][int(i) - offsets[h]] for h, i in zip(head.ravel(), ids.ravel(), strict=True)]
    return mx.stack(rows).reshape(*ids.shape, -1)


def _edge_ids(pair: Pair) -> np.ndarray[Any, Any]:
    offsets = _offsets(pair)
    return np.array(
        sorted({i for o in offsets[:-1] for i in (o, o + 1)} | {o - 1 for o in offsets[1:]})
    )


def _tables(pair: Pair) -> tuple[ngram_table.TableInfo, ngram_table.TableInfo]:
    vlm = ngram_table.find(pair.vlm, _config(pair.vlm))
    lm = ngram_table.find(pair.lm, _config(pair.lm))
    assert vlm is not None
    assert lm is not None
    return vlm, lm


def test_the_two_layouts_are_told_apart_and_sized(plain: Pair) -> None:
    vlm, lm = _tables(plain)
    assert (vlm.per_head, lm.per_head) == (False, True)
    assert len(lm.shards) == len(plain.head_sizes)
    assert [shard["weight"].shape[0] for shard in lm.shards] == list(plain.head_sizes)
    assert (lm.bits, lm.group_size) == (vlm.bits, vlm.group_size)
    assert lm.nbytes == sum(value.nbytes for value in plain.heads.values())
    resident = sum(v.nbytes for k, v in plain.heads.items() if k.endswith((".scales", ".biases")))
    assert lm.resident_nbytes == resident
    assert 0 < lm.resident_nbytes < lm.nbytes < vlm.nbytes


@pytest.mark.parametrize("resident", [True, False])
def test_rows_of_per_head_tensors_equal_rows_of_equal_shards(plain: Pair, resident: bool) -> None:
    vlm_info, lm_info = _tables(plain)
    vlm = ngram_table.MappedTable(vlm_info, resident_scales=resident)
    lm = ngram_table.MappedTable(lm_info, resident_scales=resident)
    assert lm.row_width == vlm.row_width
    assert lm.resident_bytes == (lm_info.resident_nbytes if resident else 0)
    rng = np.random.default_rng(7)
    for ids in (
        rng.integers(0, plain.rows, (3, 200, 8)),
        _edge_ids(plain)[None],
        np.arange(plain.rows)[::-1].copy()[None],
        rng.integers(0, plain.rows, (2, 0)),
    ):
        got = lm.lookup(ids)
        assert mx.array_equal(got, vlm.lookup(ids)).item()
        if ids.size:
            assert mx.array_equal(got, _per_head_rows(plain, ids).astype(got.dtype)).item()


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("hint", ["same", "other", "none"])
def test_read_ahead_over_per_head_tensors_never_changes_the_answer(
    plain: Pair, resident: bool, hint: str
) -> None:
    _, info = _tables(plain)
    table = ngram_table.MappedTable(info, resident_scales=resident)
    ids = np.random.default_rng(4).integers(0, plain.rows, (2, 40, 8))
    ids[0, :3, 0] = _edge_ids(plain)[-3:]
    if hint == "same":
        table.prefetch(ids)
        _wait_for_cache(table, len(np.unique(ids)))
    elif hint == "other":
        table.prefetch(np.array([-5, plain.rows, plain.rows + 9, *_edge_ids(plain)]))
        _wait_for_cache(table, len(_edge_ids(plain)))
    got = table.lookup(ids, ahead=True)
    assert mx.array_equal(got, _per_head_rows(plain, ids).astype(got.dtype)).item()
    if hint == "same":
        assert table.stats().cache_hits == len(np.unique(ids))
    if hint == "none":
        assert table.stats().cache_hits == 0


def test_the_padding_is_only_declared(plain: Pair) -> None:
    _, info = _tables(plain)
    table = ngram_table.MappedTable(info)
    assert table.row_count == table.stored_rows == plain.rows
    table.pad_rows(qwen4_layouts.GROUP_SIZE)
    assert table.stored_rows == plain.rows
    assert table.row_count % qwen4_layouts.GROUP_SIZE == 0
    assert 0 <= table.row_count - plain.rows < qwen4_layouts.GROUP_SIZE
    with pytest.raises(IndexError):
        table.lookup(np.array([plain.rows]))
    table.prefetch(np.array([plain.rows, plain.rows + 1]))
    assert table.stats().readahead_rows == 0
    with pytest.raises(ValueError, match="padding"):
        table.pad_rows(0)


# --- the row ids --------------------------------------------------------------------------------


@pytest.mark.parametrize("chunks", [[41], [1, 40], [7, 7, 7, 20], [5, 1, 1, 1, 33]])
def test_row_ids_in_numpy_are_global_and_equal_the_models_on_per_head_tables(
    plain: Pair, chunks: list[int]
) -> None:
    from_vlm, _ = _load(plain.vlm, mapped=True)
    model, table = _load(plain.lm, mapped=True)
    assert table is not None
    embedding = model.language_model.model.layers[PLE_LAYER].ple.ple_embedding
    params = ngram_table.hash_params(embedding)
    reference = from_vlm.language_model.model.layers[PLE_LAYER].ple.ple_embedding
    assert params == ngram_table.hash_params(reference)
    assert params.head_sizes == plain.head_sizes
    assert params.head_offsets == tuple(_offsets(plain)[:-1])
    spy = RowSpy(embedding.ngram_embedding)
    embedding.ngram_embedding = spy
    prompt = _random_prompt(sum(chunks), 5)
    cache = model.language_model.make_cache()
    history = ngram_table.initial_context(params, None)
    start = 0
    for length in chunks:
        piece = prompt[start : start + length]
        model.language_model(mx.array([piece]), cache=cache)
        window = np.concatenate([history[-params.context_len :], piece])
        expected = ngram_table.row_ids(window, params, length)
        seen = spy.seen[-1][0]
        assert np.array_equal(seen, expected)
        sizes, offsets = np.array(params.head_sizes), np.array(params.head_offsets)
        assert np.all(seen >= offsets)
        assert np.all(seen < offsets + sizes)
        assert np.array_equal(
            np.asarray(table.lookup(seen).astype(mx.float32)),
            np.asarray(_per_head_rows(plain, seen).astype(mx.float32)),
        )
        history = np.concatenate([history, piece])
        start += length


# --- the memory probe ---------------------------------------------------------------------------


def _files(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.glob("*.safetensors"))


@pytest.mark.parametrize("setting", ["auto", "true", "false"])
def test_the_probe_counts_a_per_head_table_as_it_counts_shards(plain: Pair, setting: str) -> None:
    _, info = _tables(plain)
    result = probe_model(plain.lm, ModalityOptions(ngram_resident_scales=setting))
    assert (result.kind, result.supported, result.reason) == (Kind.VISION, True, "")
    assert result.weights_bytes == _files(plain.lm) - info.mapped_nbytes
    assert result.ngram_scales_bytes == info.resident_nbytes
    vlm = probe_model(plain.vlm, ModalityOptions(ngram_resident_scales=setting))
    assert vlm.supported


def _with_index(pair: Pair, folder: Path, edit: Any) -> Path:
    shutil.copytree(pair.lm, folder)
    index = folder / ngram_table.INDEX_FILE
    weight_map = json.loads(index.read_text())["weight_map"]
    index.write_text(json.dumps({"weight_map": edit(weight_map)}))
    return folder


def test_the_probe_refuses_a_table_of_an_unknown_layout_and_names_the_known_ones(
    plain: Pair, tmp_path: Path
) -> None:
    def mixed(weight_map: dict[str, str]) -> dict[str, str]:
        return {**weight_map, f"{PREFIX.removeprefix('language_model.')}.shards.0.weight": FILE}

    def gap(weight_map: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in weight_map.items() if "ngram_embedding.1." not in k}

    for number, edit in enumerate((mixed, gap)):
        folder = _with_index(plain, tmp_path / str(number), edit)
        result = probe_model(folder, ModalityOptions())
        assert not result.supported
        assert "mlx-vlm" in result.reason
        assert "mlx-lm" in result.reason
        with pytest.raises(ngram_table.NgramTableError, match="supported"):
            ngram_table.find(folder, _config(folder))


def test_a_per_head_table_that_is_not_quantised_is_left_to_mlx_vlm(
    plain: Pair, tmp_path: Path
) -> None:
    def dense(weight_map: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in weight_map.items() if not k.endswith((".scales", ".biases"))}

    folder = _with_index(plain, tmp_path / "dense", dense)
    assert ngram_table.find(folder, _config(folder)) is None
    assert probe_model(folder, ModalityOptions()).supported


def test_a_table_of_two_layers_is_left_to_mlx_vlm(plain: Pair, tmp_path: Path) -> None:
    def twice(weight_map: dict[str, str]) -> dict[str, str]:
        other = {k.replace(f"layers.{PLE_LAYER}.", "layers.3."): v for k, v in weight_map.items()}
        return {**weight_map, **{k: v for k, v in other.items() if "ngram_embedding" in k}}

    folder = _with_index(plain, tmp_path / "twice", twice)
    assert ngram_table.find(folder, _config(folder)) is None


# --- what is built on the model -----------------------------------------------------------------


def test_the_fast_path_of_a_model_from_the_mlx_lm_layout_changes_nothing_but_speed(
    full: Pair,
) -> None:
    stock, _ = _load(full.lm, mapped=False)
    fast, _ = _load(full.lm, mapped=False)
    report = fastpath.accelerate(fast)
    assert report.accelerator is not None
    assert not report.kept_stock
    assert report.self_checked
    expected, got = _logits(stock), _logits(fast)
    mx.eval(expected, got)
    assert relative_error([expected], [got]) < SELF_CHECK_RTOL
    assert _greedy(fast) == _greedy(stock)
    from_vlm, _ = _load(full.vlm, mapped=False)
    assert relative_error([_logits(from_vlm)], [got]) < SELF_CHECK_RTOL


def _backend(folder: Path) -> MlxVlmBackend:
    from mlx_vlm.utils import StoppingCriteria  # noqa: PLC0415

    model, table = _load(folder, mapped=True)
    model.set_dtype(mx.float32)
    assert table is not None
    table.dtype = mx.float32
    tokenizer = SimpleNamespace(stopping_criteria=StoppingCriteria([]))
    return MlxVlmBackend(model, SimpleNamespace(tokenizer=tokenizer))


@pytest.mark.parametrize("misses", [set(), {3, 4, 11}])
def test_guessing_on_a_model_from_the_mlx_lm_layout_changes_nothing_but_speed(
    plain: Pair, misses: set[int]
) -> None:
    prompt = _prompt(70, 1)
    expected = _generate(_backend(plain.vlm), [prompt], 1)[0][0]
    backend = _backend(plain.lm)
    assert _generate(backend, [prompt], 1)[0][0] == expected
    head = Oracle(expected, misses)
    head.sent = 2
    decoder = _with_head(backend, head, Always(3))
    assert _generate(backend, [prompt], 1)[0][0] == expected
    assert decoder.stats.passes > 0
    assert decoder.stats.drafted > 0
    if not misses:
        assert decoder.stats.accepted == decoder.stats.drafted
    assert len(expected) == ANSWER_TOKENS


@pytest.mark.parametrize("prefix", ["mtp.", "model.mtp.", "language_model.mtp."])
def test_a_head_inside_an_mlx_lm_checkpoint_is_found_under_every_prefix(
    tmp_path: Path, prefix: str
) -> None:
    main = {"model.layers.0.q_norm.weight": np.ones(4, dtype=np.float32)}
    head = {f"{prefix}fc.weight": np.ones((4, 8), dtype=np.float32)}
    save_file(main, str(tmp_path / "model.safetensors"))
    save_file(head, str(tmp_path / "mtp.safetensors"))
    index = {**dict.fromkeys(main, "model.safetensors"), **dict.fromkeys(head, "mtp.safetensors")}
    (tmp_path / mtp_head.INDEX_FILE).write_text(json.dumps({"weight_map": index}))
    layout = qwen4_layout.detect(qwen4_layout.checkpoint_names(tmp_path))
    # A name under `language_model.` belongs to the other layout, as in mlx-vlm 0.8.5.
    assert layout is (Layout.MLX_VLM if prefix.startswith("language_model.") else Layout.MLX_LM)
    assert mtp_head.find_head(tmp_path, "qwen4_moe") == mtp_head.HeadSource(tmp_path, embedded=True)
    assert mtp_head.embedded_head_bytes(tmp_path) == 4 * 8 * 4

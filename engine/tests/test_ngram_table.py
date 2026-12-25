"""The Qwen4 n-gram table read from the checkpoint files gives what the resident one gives."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from silica_engine import loader
from silica_engine.modalities import ngram_table
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.probe import kv_bytes_per_token, probe_model
from silica_engine.modalities.vision_backend import MlxVlmBackend

PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
ROWS = (40, 40, 37)
WIDTH = 128
ANSWER_TOKENS = 24
QUANTIZATION = {"group_size": 64, "bits": 4, "mode": "affine"}
CONFIG: dict[str, Any] = {"model_type": "qwen4_moe", "quantization": QUANTIZATION}


def _write(folder: Path, names: list[str] | None = None, group_size: int = 64) -> mx.array:
    """A folder with a quantised table over two files; returns the rows it decodes to."""
    names = names or [f"{PREFIX}.shards.{i}" for i in range(len(ROWS))]
    weight_map: dict[str, str] = {}
    files: dict[str, dict[str, mx.array]] = {}
    decoded = []
    for index, (name, rows) in enumerate(zip(names, ROWS, strict=True)):
        dense = mx.random.normal((rows, WIDTH), key=mx.random.key(index)).astype(mx.bfloat16)
        parts = mx.quantize(dense, group_size=group_size, bits=4)
        decoded.append(mx.dequantize(*parts, group_size=group_size, bits=4))
        file = f"model-{index % 2}.safetensors"
        for part, value in zip(("weight", "scales", "biases"), parts, strict=True):
            files.setdefault(file, {})[f"{name}.{part}"] = value
            weight_map[f"{name}.{part}"] = file
    files["model-0.safetensors"]["other.weight"] = mx.zeros((3,))
    weight_map["other.weight"] = "model-0.safetensors"
    for file, tensors in files.items():
        mx.save_safetensors(str(folder / file), tensors)
    (folder / ngram_table.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))
    return mx.concatenate(decoded)


def test_lookups_equal_the_resident_table(tmp_path: Path) -> None:
    rows = _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    table = ngram_table.MappedTable(info)
    assert (table.row_count, table.row_width) == (sum(ROWS), WIDTH)
    ids = np.random.default_rng(0).integers(0, sum(ROWS), (2, 300, 4))  # every shard, repeats
    got = table(mx.array(ids))
    assert got.dtype == mx.bfloat16
    assert mx.array_equal(got, rows[mx.array(ids)]).item()
    edges = mx.array([[0, 39, 40, 79, 80, 116]])
    assert mx.array_equal(table(edges), rows[edges]).item()


def test_many_rows_are_read_in_parallel_and_kept_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ngram_table, "TASK_BYTES", 1)
    rows = _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    ids = mx.random.permutation(sum(ROWS), key=mx.random.key(1))[None]
    assert mx.array_equal(ngram_table.MappedTable(info)(ids), rows[ids]).item()


def _tables(tmp_path: Path) -> tuple[mx.array, ngram_table.TableInfo]:
    rows = _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    return rows, info


def _wait_for_cache(table: ngram_table.MappedTable, rows: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with table._cache_lock:
            if sum(len(entry.rows) for entry in table._cache) >= rows:
                return
        time.sleep(0.01)
    raise AssertionError("read-ahead did not finish")


def test_resident_scales_equal_the_mapped_ones(tmp_path: Path) -> None:
    _, info = _tables(tmp_path)
    resident = ngram_table.MappedTable(info)
    mapped = ngram_table.MappedTable(info, resident_scales=False)
    for part in ngram_table.RESIDENT_PARTS:
        stacked = np.concatenate([shard[part] for shard in mapped._shards])
        assert np.array_equal(resident._resident[part], stacked)
    assert mapped.resident_bytes == 0
    assert resident.resident_bytes == info.resident_nbytes
    assert info.resident_nbytes == sum(ROWS) * 2 * 2 * (WIDTH // 64)


def test_resident_and_mapped_lookups_are_identical_bytes(tmp_path: Path) -> None:
    _, info = _tables(tmp_path)
    resident = ngram_table.MappedTable(info)
    mapped = ngram_table.MappedTable(info, resident_scales=False)
    rng = np.random.default_rng(3)
    for ids in (
        rng.integers(0, sum(ROWS), (3, 50, 4)),
        np.array([[5, 5, 5, 116, 0, 116, 40, 39, 80, 79]]),
        np.arange(sum(ROWS))[::-1].copy()[None],
    ):
        a = np.asarray(resident(mx.array(ids)).astype(mx.float32))
        b = np.asarray(mapped(mx.array(ids)).astype(mx.float32))
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("hint", ["same", "other", "none", "overflow"])
def test_read_ahead_never_changes_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hint: str
) -> None:
    rows, info = _tables(tmp_path)
    if hint == "overflow":
        monkeypatch.setattr(ngram_table, "READAHEAD_BYTES", 300)
        monkeypatch.setattr(ngram_table, "READAHEAD_TASK_BYTES", 64)
    table = ngram_table.MappedTable(info)
    ids = np.random.default_rng(4).integers(0, sum(ROWS), (2, 40, 4))
    if hint == "same":
        table.prefetch(ids)
        _wait_for_cache(table, len(np.unique(ids)))
    elif hint == "other":
        table.prefetch(np.arange(10, 30))
        table.prefetch(np.array([-5, sum(ROWS) + 9]))
        _wait_for_cache(table, 20)
    elif hint == "overflow":
        table.prefetch(np.arange(sum(ROWS)))
        time.sleep(0.2)
        assert table._cache_bytes <= 300 + 64 * 2
    got = table.lookup(ids, ahead=True)
    assert mx.array_equal(got, rows[mx.array(ids)]).item()
    if hint == "same":
        assert table.stats().cache_hits == len(np.unique(ids))
    if hint == "none":
        assert table.stats().cache_hits == 0


def test_partly_cached_lookup_mixes_cache_and_files(tmp_path: Path) -> None:
    rows, info = _tables(tmp_path)
    table = ngram_table.MappedTable(info)
    table.prefetch(np.array([1, 2, 41, 90]))
    _wait_for_cache(table, 4)
    ids = mx.array([[0, 2, 41, 42, 90, 116, 1]])
    assert mx.array_equal(table.lookup(np.asarray(ids), ahead=True), rows[ids]).item()
    assert table.stats().cache_hits == 4


def test_a_lookup_nobody_read_ahead_for_skips_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decode step's rows are never read ahead: it must not pay for searching what the last
    prompt left in the cache, and gets the same rows from the files."""
    rows, info = _tables(tmp_path)
    table = ngram_table.MappedTable(info)
    ids = np.random.default_rng(9).integers(0, sum(ROWS), (1, 3, 4))
    table.prefetch(ids)
    _wait_for_cache(table, len(np.unique(ids)))

    def searched(*_: object) -> None:
        raise AssertionError("the read-ahead cache was searched")

    monkeypatch.setattr(table, "_cached", searched)
    assert mx.array_equal(table(mx.array(ids)), rows[mx.array(ids)]).item()
    assert mx.array_equal(table.lookup(ids), rows[mx.array(ids)]).item()
    assert table.stats().cache_hits == 0


def test_stats_count_lookups_and_log_at_close(tmp_path: Path) -> None:
    from structlog.testing import capture_logs  # noqa: PLC0415

    _, info = _tables(tmp_path)
    table = ngram_table.MappedTable(info)
    assert table.stats() == ngram_table.TableStats(0, 0, 0, 0, 0, 0.0)
    table(mx.array([[1, 1, 2], [3, 3, 3]]))
    table(mx.array([7]))
    stats = table.stats()
    assert (stats.calls, stats.rows_requested, stats.rows_unique) == (2, 7, 4)
    assert stats.lookup_seconds > 0
    with capture_logs() as logs:
        table.close()
        table.close()
    assert [entry["event"] for entry in logs] == ["ngram_table_stats"]
    assert logs[0]["calls"] == 2


def test_stats_are_logged_every_nth_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from structlog.testing import capture_logs  # noqa: PLC0415

    monkeypatch.setattr(ngram_table, "LOG_EVERY_CALLS", 2)
    _, info = _tables(tmp_path)
    table = ngram_table.MappedTable(info)
    with capture_logs() as logs:
        for _ in range(5):
            table(mx.array([1]))
    assert len(logs) == 2


def test_threads_may_read_rows_and_read_ahead_together(tmp_path: Path) -> None:
    """MLX streams belong to one thread, so the threads exercise the reading and the counters."""
    _, info = _tables(tmp_path)
    table = ngram_table.MappedTable(info)
    expected = {
        part: np.concatenate([shard[part] for shard in table._shards]) for part in ngram_table.PARTS
    }
    failures: list[str] = []

    def work(seed: int) -> None:
        rng = np.random.default_rng(seed)
        for _ in range(20):
            rows = np.unique(rng.integers(0, sum(ROWS), 30))
            table.prefetch(rng.integers(0, sum(ROWS), 40))
            raw, _ = table._fetch(rows, ahead=True)
            if any(not np.array_equal(raw[part], expected[part][rows]) for part in raw):
                failures.append(f"seed {seed}")
            table._counters.lookup(30, len(rows), 0, 0.0)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == []
    assert table.stats().calls == 120


def test_lookup_follows_the_model_dtype(tmp_path: Path) -> None:
    _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    table = ngram_table.MappedTable(info)
    table.dtype = mx.float16
    assert table(mx.array([[1, 2]])).dtype == mx.float16
    assert table(mx.zeros((1, 0, 4), dtype=mx.int64)).shape == (1, 0, 4, WIDTH)


@pytest.mark.parametrize("row", [-1, sum(ROWS)])
def test_rows_outside_the_table_are_refused(tmp_path: Path, row: int) -> None:
    _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    with pytest.raises(IndexError):
        ngram_table.MappedTable(info)(mx.array([row]))


def test_size_counts_only_the_table(tmp_path: Path) -> None:
    _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    groups = WIDTH // 64
    assert info.nbytes == sum(ROWS) * (WIDTH // 2 + 2 * 2 * groups)


def test_other_models_and_layouts_are_left_to_mlx_vlm(tmp_path: Path) -> None:
    _write(tmp_path)
    assert ngram_table.find(tmp_path, {**CONFIG, "model_type": "qwen3_5_moe"}) is None
    assert ngram_table.find(tmp_path, {"model_type": "qwen4_moe"}) is None
    nvfp4 = {"model_type": "qwen4_moe", "quantization": {**QUANTIZATION, "mode": "nvfp4"}}
    assert ngram_table.find(tmp_path, nvfp4) is None
    wrong_group = {"model_type": "qwen4_moe", "quantization": {**QUANTIZATION, "group_size": 32}}
    assert ngram_table.find(tmp_path, wrong_group) is None
    index = tmp_path / ngram_table.INDEX_FILE
    weight_map = json.loads(index.read_text())["weight_map"]
    weight_map[f"{PREFIX}.weight_scale"] = "model-0.safetensors"
    index.write_text(json.dumps({"weight_map": weight_map}))
    assert ngram_table.find(tmp_path, CONFIG) is None
    index.unlink()
    assert ngram_table.find(tmp_path, CONFIG) is None


def test_per_shard_quantisation_wins_over_the_common_one(tmp_path: Path) -> None:
    rows = _write(tmp_path, group_size=32)
    own = {"group_size": 32, "bits": 4, "mode": "affine"}
    per_shard = {f"{PREFIX}.shards.{i}": own for i in range(len(ROWS))}
    info = ngram_table.find(
        tmp_path, {"model_type": "qwen4_moe", "quantization": {**QUANTIZATION, **per_shard}}
    )
    assert info is not None
    assert mx.array_equal(ngram_table.MappedTable(info)(mx.arange(sum(ROWS))), rows).item()


def test_probe_counts_only_the_resident_part_of_the_table(tmp_path: Path) -> None:
    _write(tmp_path)
    text = {"num_attention_heads": 2, "hidden_size": 8, "num_hidden_layers": 2}
    config = {**CONFIG, "text_config": text, "vision_config": {"hidden_size": 8}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    info = ngram_table.find(tmp_path, config)
    assert info is not None
    files = sum(path.stat().st_size for path in tmp_path.glob("*.safetensors"))
    result = probe_model(tmp_path, ModalityOptions())
    assert (result.kind, result.supported, result.reason) == (Kind.VISION, True, "")
    assert 0 < info.resident_nbytes < info.nbytes
    assert result.weights_bytes == files - info.nbytes + info.resident_nbytes


def test_probe_counts_the_scales_resident_and_reports_them_apart(tmp_path: Path) -> None:
    _write(tmp_path)
    text = {"num_attention_heads": 2, "hidden_size": 8, "num_hidden_layers": 2}
    config = {**CONFIG, "text_config": text, "vision_config": {"hidden_size": 8}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    info = ngram_table.find(tmp_path, config)
    assert info is not None
    files = sum(path.stat().st_size for path in tmp_path.glob("*.safetensors"))
    for setting in ("auto", "true", "false"):
        result = probe_model(tmp_path, ModalityOptions(ngram_resident_scales=setting))
        assert result.weights_bytes == files - info.mapped_nbytes
        assert result.ngram_scales_bytes == info.resident_nbytes > 0
        assert result.to_json()["ngram_scales_bytes"] == info.resident_nbytes


def test_scales_read_from_the_files_give_the_same_rows(tmp_path: Path) -> None:
    rows = _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    held = ngram_table.MappedTable(info, resident_scales=True)
    mapped = ngram_table.MappedTable(info, resident_scales=False)
    assert held.resident_bytes > 0
    assert mapped.resident_bytes == 0
    ids = mx.arange(sum(ROWS))
    assert mx.array_equal(held(ids), mapped(ids)).item()
    assert mx.array_equal(held(ids), rows).item()


def test_probe_accepts_the_mlx_lm_layout(tmp_path: Path) -> None:
    _write(tmp_path, [f"model.layers.1{ngram_table.MARKER}{i}" for i in range(len(ROWS))])
    (tmp_path / "config.json").write_text(
        json.dumps({**CONFIG, "vision_config": {"hidden_size": 8}})
    )
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    assert info.per_head


# --- a tiny Qwen4 through mlx-vlm ---------------------------------------------------------------

TINY_TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "vocab_size": 256,
    "full_attention_interval": 4,
    "hc_count": 2,
    "hc_lowrank": 64,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [2],
    "ple_embed_dim": 512,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 4,
    "ngram_vocab_size_base": 100,
    "make_ngram_vocab_size_divisible_by": 64,
    "split_ngram_parts": 4,
    "eos_token_id": 0,
    "output_gate_type": "sigmoid",
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
    },
}
TINY_VISION = {
    "model_type": "qwen4_moe_vision",
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 64,
    "out_hidden_size": 64,
    "num_heads": 2,
    "patch_size": 16,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [],
}


@pytest.fixture
def tiny(tmp_path: Path) -> Path:
    pytest.importorskip("mlx_vlm")
    from mlx import nn  # noqa: PLC0415
    from mlx.utils import tree_flatten  # noqa: PLC0415
    from mlx_vlm.models import qwen4_moe  # noqa: PLC0415

    config: dict[str, Any] = {
        "model_type": "qwen4_moe",
        "text_config": TINY_TEXT,
        "vision_config": TINY_VISION,
        "tie_word_embeddings": False,
        "eos_token_id": 0,
    }
    mx.random.seed(0)
    model = qwen4_moe.Model(qwen4_moe.ModelConfig.from_dict(json.loads(json.dumps(config))))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, class_predicate=lambda path, _: ngram_table.MARKER in f".{path}.")
    tensors = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / ngram_table.INDEX_FILE).write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    config["quantization"] = QUANTIZATION
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def _logits(model: Any) -> mx.array:
    cache = model.language_model.make_cache()
    prompt = mx.array([[5, 9, 5, 9, 17, 200, 3, 0, 44, 5, 9, 5]])
    first = model.language_model(prompt, cache=cache).logits
    second = model.language_model(mx.array([[9]]), cache=cache).logits
    return mx.concatenate([first, second], axis=1)


@pytest.mark.parametrize("strategy", ["evict", "nocache", "stock"])
def test_model_with_the_mapped_table_equals_the_resident_one(tiny: Path, strategy: str) -> None:
    from mlx_vlm import utils  # noqa: PLC0415
    from mlx_vlm.models.qwen4_exp import ple_storage  # noqa: PLC0415

    before = (utils.load_config, ple_storage.QuantizedMMapNGramEmbedding)
    resident = utils.load_model(tiny)
    info = ngram_table.find(tiny, json.loads((tiny / "config.json").read_text()))
    assert info is not None
    with (
        loader.loading(strategy, ngram_table.is_table_tensor),
        ngram_table.mapped_loading(info) as table,
    ):
        mapped = utils.load_model(tiny)
    held = mapped.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    assert held is table
    assert mx.array_equal(_logits(mapped), _logits(resident)).item()
    assert (utils.load_config, ple_storage.QuantizedMMapNGramEmbedding) == before


def _generate(
    backend: MlxVlmBackend, prompts: list[list[int]], capacity: int
) -> tuple[list[list[int]], list[int]]:
    """The greedy answers to `prompts` and the prompt tokens each took from the prefix cache."""
    runner = backend.runner(
        lambda logits: mx.argmax(logits, axis=-1), greedy=True, capacity=capacity
    )
    uids = []
    for ids in prompts:
        embedded = backend.embed_ids(ids)
        uids.append(
            runner.insert(
                embedded.ids, max_tokens=ANSWER_TOKENS, kwargs=embedded.kwargs, processors=[]
            )
        )
    answers: dict[int, list[int]] = {uid: [] for uid in uids}
    cached: dict[int, int] = {}
    running = set(uids)
    while running:
        for response in runner.decode_step():
            answers[response.uid].append(response.token)
            if response.finish_reason is not None:
                running.discard(response.uid)
        cached.update(runner.prefill_step())
    runner.close()
    return [answers[uid] for uid in uids], [cached[uid] for uid in uids]


@pytest.fixture
def backend(tiny: Path) -> MlxVlmBackend:
    from mlx_vlm import utils  # noqa: PLC0415
    from mlx_vlm.utils import StoppingCriteria  # noqa: PLC0415

    info = ngram_table.find(tiny, json.loads((tiny / "config.json").read_text()))
    with ngram_table.mapped_loading(info) as table:
        model = utils.load_model(tiny)
    # Full precision: rows of another length in the batch then cannot change a rounding.
    model.set_dtype(mx.float32)
    assert table is not None
    table.dtype = mx.float32
    tokenizer = SimpleNamespace(stopping_criteria=StoppingCriteria([]))
    return MlxVlmBackend(model, SimpleNamespace(tokenizer=tokenizer))


def _prompt(length: int, seed: int) -> list[int]:
    return [int(t) for t in np.random.default_rng(seed).integers(1, 256, length)]


def test_rows_of_a_batch_answer_as_they_do_alone(backend: MlxVlmBackend) -> None:
    prompts = [_prompt(length, length) for length in (70, 9, 33, 48)]
    alone = [_generate(backend, [prompt], 1)[0][0] for prompt in prompts]
    assert _generate(backend, prompts, 4)[0] == alone


def test_the_next_turn_reuses_the_prompt_and_the_reply(backend: MlxVlmBackend) -> None:
    first, second = _prompt(70, 1), _prompt(41, 2)
    cold = _generate(backend, [first, second], 2)[0]
    turns = [
        [*prompt, *answer, *_prompt(6, 3)]
        for prompt, answer in zip((first, second), cold, strict=True)
    ]
    expected = [_generate(backend, [turn], 1)[0][0] for turn in turns]

    backend.configure_prefix_cache(64 << 20, 1024)
    assert _generate(backend, [first, second], 2) == (cold, [0, 0])
    answers, cached = _generate(backend, turns, 2)
    assert answers == expected
    assert cached == [len(first) + ANSWER_TOKENS, len(second) + ANSWER_TOKENS]


def test_kv_memory_counts_only_the_layers_that_keep_it() -> None:
    dense = {
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_hidden_layers": 4,
        "hidden_size": 32,
    }
    assert kv_bytes_per_token(dense) == 4 * 2 * 2 * 8 * 2
    hybrid = {**dense, "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
    assert kv_bytes_per_token(hybrid) == 2 * 2 * 8 * 2
    sparse = {**hybrid, "indexer_compress_ratio": 4, "indexer_head_dim": 16}
    assert kv_bytes_per_token(sparse) == (2 * 2 * 8 + 16 + 4) * 2

"""The Qwen4 n-gram table read from the checkpoint files gives what the resident one gives."""

from __future__ import annotations

import json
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
    monkeypatch.setattr(ngram_table, "ROWS_PER_TASK", 3)
    rows = _write(tmp_path)
    info = ngram_table.find(tmp_path, CONFIG)
    assert info is not None
    ids = mx.random.permutation(sum(ROWS), key=mx.random.key(1))[None]
    assert mx.array_equal(ngram_table.MappedTable(info)(ids), rows[ids]).item()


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


def test_probe_leaves_the_table_out_of_the_weights(tmp_path: Path) -> None:
    _write(tmp_path)
    text = {"num_attention_heads": 2, "hidden_size": 8, "num_hidden_layers": 2}
    config = {**CONFIG, "text_config": text, "vision_config": {"hidden_size": 8}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    info = ngram_table.find(tmp_path, config)
    assert info is not None
    files = sum(path.stat().st_size for path in tmp_path.glob("*.safetensors"))
    result = probe_model(tmp_path, ModalityOptions())
    assert (result.kind, result.supported, result.reason) == (Kind.VISION, True, "")
    assert result.weights_bytes == files - info.nbytes


def test_probe_refuses_the_mlx_lm_layout_with_a_reason(tmp_path: Path) -> None:
    _write(tmp_path, [f"model.layers.1{ngram_table.MARKER}{i}" for i in range(len(ROWS))])
    (tmp_path / "config.json").write_text(json.dumps({**CONFIG, "vision_config": {}}))
    result = probe_model(tmp_path, ModalityOptions())
    assert not result.supported
    assert "mlx-vlm" in result.reason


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

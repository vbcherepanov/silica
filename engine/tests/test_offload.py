"""Routed experts served from disk: the layout scan, the slot store, the paged blocks of both
model families, the plan and the self-check. Everything runs on tiny synthetic checkpoints."""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import tiny_qwen
import tiny_qwen4
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from silica_engine import fastpath, loader, sizing
from silica_engine.modalities import probe
from silica_engine.modalities.options import ModalityOptions
from silica_engine.offload import blocks, check, layout, setup
from silica_engine.offload import plan as planning
from silica_engine.offload import store as store_module
from silica_engine.offload.store import ExpertStore, OffloadError, measure_sync, raw_bytes

pytest.importorskip("mlx_vlm")

MIB = 1 << 20
TEXT_TYPE = "qwen3_5_moe"
DECODE_STEPS = 24
CHUNK = 40
ANSWER_STEPS = 6


# -- fixtures --------------------------------------------------------------------------------


def _text_config() -> dict[str, Any]:
    return {
        "model_type": TEXT_TYPE,
        "text_config": tiny_qwen.text_config(TEXT_TYPE, tiny_qwen.LAYERS),
        "quantization": {"group_size": tiny_qwen.GROUP_SIZE, "bits": tiny_qwen.BITS},
    }


@pytest.fixture(scope="module")
def text_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny quantized mlx-lm MoE checkpoint on disk, bfloat16 as the real ones are."""
    folder = tmp_path_factory.mktemp("text")
    model = tiny_qwen.build_model(TEXT_TYPE, dtype=mx.bfloat16)
    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (folder / "config.json").write_text(json.dumps(_text_config()))
    return folder


@pytest.fixture(scope="module")
def vision_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny quantized Qwen4 of mlx-vlm on disk, split over two shards."""
    folder = tmp_path_factory.mktemp("vision")
    model = tiny_qwen4.build(quantized=True, dtype=mx.bfloat16)
    tensors = sorted(tree_flatten(model.parameters()))
    for shard in range(2):
        mx.save_safetensors(str(folder / f"model-{shard}.safetensors"), dict(tensors[shard::2]))
    (folder / "config.json").write_text(json.dumps(tiny_qwen4.config()))
    return folder


def _text_layout(folder: Path) -> layout.ExpertLayout:
    found = layout.find(folder, _text_config())
    assert found is not None
    return found


def _budget(found: layout.ExpertLayout, slots: int) -> int:
    """A cache of `slots` per layer and the whole layer a prompt pass takes."""
    return (found.layers * slots + found.experts) * found.expert_bytes


def _in_memory_text(folder: Path, *, fast: bool = True) -> Any:
    model, _ = load_model(folder, lazy=False)
    if fast:
        fastpath.accelerate(model)
    return model


def _paged_text(
    folder: Path, slots: int, *, fast: bool = True, fused: bool = False, **store: Any
) -> tuple[Any, ExpertStore]:
    found = _text_layout(folder)
    model, _ = load_model(folder, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    held = ExpertStore(routed, factories, cache_bytes=_budget(found, slots), **store)
    blocks.install_text(model, routed, held, fused_kernels=fused)
    mx.eval(model.parameters())
    if fast:
        fastpath.accelerate(model, fused_moe=fused)
    return model, held


def _vision_models(folder: Path) -> tuple[Any, Any]:
    def build() -> Any:
        model = tiny_qwen4.build(quantized=True, dtype=mx.bfloat16)
        weights: dict[str, mx.array] = {}
        for shard in sorted(folder.glob("*.safetensors")):
            weights.update(mx.load(str(shard)))
        model.load_weights(list(weights.items()))
        return model

    return build(), build()


def _paged_vision(
    folder: Path, slots: int, *, fast: bool, even: bool = False
) -> tuple[Any, Any, ExpertStore]:
    found = layout.find(folder, tiny_qwen4.config())
    assert found is not None
    stock, model = _vision_models(folder)
    mx.eval(stock.parameters())
    routed, factories = blocks.vision_factories(model, found)
    fixed = planning.Plan(found.layers, found.experts, (), slots, 0.0) if even else None
    held = ExpertStore(routed, factories, cache_bytes=_budget(found, slots), fixed_plan=fixed)
    blocks.install_vision(model, routed, held, factories)
    mx.eval(model.parameters())
    if fast:
        fastpath.accelerate(stock)
        fastpath.accelerate(model)
    return stock, model, held


def _tokens(rows: int, length: int, seed: int = 3) -> mx.array:
    return mx.random.randint(0, tiny_qwen.VOCAB, (rows, length), key=mx.random.key(seed))


def _greedy_run(model: Any, prompt: mx.array, steps: int) -> tuple[list[mx.array], list[int]]:
    """Logits of a prompt pass and of `steps` greedy tokens after it, and those tokens."""
    cache = make_prompt_cache(model)
    logits = [model(prompt, cache=cache)]
    tokens: list[int] = []
    for _ in range(steps):
        following = mx.argmax(logits[-1][:, -1:], axis=-1)
        tokens.extend(following.reshape(-1).tolist())
        logits.append(model(following, cache=cache))
    mx.eval(logits)
    return logits, tokens


def _same(expected: list[mx.array], got: list[mx.array]) -> bool:
    return all(bool(mx.array_equal(a, b).item()) for a, b in zip(expected, got, strict=True))


def _vision_read(model: Any, rows: int) -> list[mx.array]:
    language = model.language_model
    cache = language.make_cache()
    prompt = mx.array(
        [[(7 * row + 3 * i) % 250 + 1 for i in range(2 * CHUNK)] for row in range(rows)]
    )
    logits = [
        language(prompt[:, :CHUNK], cache=cache).logits,
        language(prompt[:, CHUNK:], cache=cache).logits,
    ]
    for step in range(ANSWER_STEPS):
        logits.append(
            language(mx.array([[7 + step + row] for row in range(rows)]), cache=cache).logits
        )
    mx.eval(logits)
    return logits


# -- the layout ------------------------------------------------------------------------------


def test_the_layout_module_needs_no_mlx() -> None:
    code = "import sys; import silica_engine.offload.layout; sys.exit('mlx' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.parametrize("family", ["text", "vision"])
def test_the_scan_finds_every_extent_and_its_bytes_are_the_tensors_own(
    family: str, text_dir: Path, vision_dir: Path
) -> None:
    folder, config = (
        (text_dir, _text_config()) if family == "text" else (vision_dir, tiny_qwen4.config())
    )
    found = layout.find(folder, config)
    assert found is not None
    text = config["text_config"]
    assert (found.layers, found.experts) == (text["num_hidden_layers"], text["num_experts"])
    assert found.experts_per_token == text["num_experts_per_tok"]
    assert found.parts == ("weight", "scales", "biases")
    assert all(len(row) == 9 for row in found.extents)
    assert found.expert_bytes == sum(extent.row_bytes for extent in found.extents[0])
    assert found.experts_bytes == found.expert_bytes * found.experts * found.layers
    tensors: dict[str, mx.array] = {}
    for shard in folder.glob("*.safetensors"):
        tensors.update(mx.load(str(shard)))
    assert found.resident_bytes == sum(v.nbytes for v in tensors.values()) - found.experts_bytes
    for index, row in enumerate(found.extents):
        for extent in row:
            name = f"{found.prefix}.{index}.mlp.switch_mlp.{extent.projection}.{extent.part}"
            assert found.is_expert_tensor(name)
            whole = mx.contiguous(tensors[name])
            mx.eval(whole)
            expected = raw_bytes(whole).reshape(found.experts, -1)
            data = extent.file.read_bytes()
            for expert in (0, found.experts // 2, found.experts - 1):
                start = extent.row_offset(expert)
                assert data[start : start + extent.row_bytes] == expected[expert].tobytes()
    assert not found.is_expert_tensor(f"{found.prefix}.0.mlp.gate.weight")


def test_a_model_without_stacked_experts_has_no_layout(text_dir: Path, tmp_path: Path) -> None:
    assert layout.find(text_dir, {"model_type": "qwen3_5"}) is None
    assert layout.find(tmp_path, _text_config()) is None
    more = _text_config()
    more["text_config"]["num_experts"] = tiny_qwen.NUM_EXPERTS + 1
    assert layout.find(text_dir, more) is None


def test_a_truncated_shard_has_no_layout(text_dir: Path, tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes((text_dir / "model.safetensors").read_bytes()[:64])
    assert layout.find(tmp_path, _text_config()) is None


SECOND_PREFIX = "mtp.layers"


def _with_second_stack(source: Path, target: Path, layers: int) -> Path:
    """`source` plus a shard holding a second stack of routed experts under another prefix,
    its tensors copied from the first layers of the main one."""
    shutil.copy(source / "model.safetensors", target / "model.safetensors")
    shutil.copy(source / "config.json", target / "config.json")
    main = mx.load(str(source / "model.safetensors"))
    prefix = _text_layout(source).prefix
    stack = {
        f"{SECOND_PREFIX}.{index}.mlp.switch_mlp.{key}": main[
            f"{prefix}.{index + 1}.mlp.switch_mlp.{key}"
        ]
        for index in range(layers)
        for key in (
            f"{projection}.{part}"
            for projection in layout.PROJECTIONS
            for part in ("weight", "scales", "biases")
        )
    }
    mx.save_safetensors(str(target / "mtp.safetensors"), stack)
    return target


def test_the_longest_stack_is_the_layout_and_a_second_one_stays_out_of_it(
    text_dir: Path, tmp_path: Path
) -> None:
    both = _with_second_stack(text_dir, tmp_path, 1)
    found = layout.find(both, _text_config())
    plain = _text_layout(text_dir)
    assert found is not None
    assert (found.prefix, found.layers) == (plain.prefix, plain.layers)
    assert found.experts_bytes == plain.experts_bytes
    second = found.experts_bytes // found.layers
    assert found.resident_bytes == plain.resident_bytes + second
    for projection in layout.PROJECTIONS:
        for part in found.parts:
            assert found.is_expert_tensor(f"{found.prefix}.0.mlp.switch_mlp.{projection}.{part}")
            assert not found.is_expert_tensor(
                f"{SECOND_PREFIX}.0.mlp.switch_mlp.{projection}.{part}"
            )


def test_two_stacks_of_the_same_length_are_ambiguous(text_dir: Path, tmp_path: Path) -> None:
    both = _with_second_stack(text_dir, tmp_path, tiny_qwen.LAYERS - 1)
    assert _text_layout(text_dir).layers == tiny_qwen.LAYERS
    extra = mx.load(str(both / "mtp.safetensors"))
    last = tiny_qwen.LAYERS - 1
    extra.update(
        {
            f"{SECOND_PREFIX}.{last}.mlp.switch_mlp.{key}": extra[
                f"{SECOND_PREFIX}.0.mlp.switch_mlp.{key}"
            ]
            for key in (
                f"{projection}.{part}"
                for projection in layout.PROJECTIONS
                for part in ("weight", "scales", "biases")
            )
        }
    )
    mx.save_safetensors(str(both / "mtp.safetensors"), extra)
    assert layout.find(both, _text_config()) is None


class _HeadLayer(nn.Module):
    def __init__(self, block: Any) -> None:
        super().__init__()
        self.mlp = block


class _Head(nn.Module):
    """A stand-in for a draft head that keeps its own routed experts."""

    def __init__(self, block: Any) -> None:
        super().__init__()
        self.layers = [_HeadLayer(block)]


def test_a_second_stack_stays_a_resident_module_while_the_main_one_is_paged(
    text_dir: Path, tmp_path: Path
) -> None:
    both = _with_second_stack(text_dir, tmp_path, 1)
    found = layout.find(both, _text_config())
    assert found is not None
    model, _ = load_model(text_dir, lazy=True)
    head = _Head(copy.deepcopy(model.model.layers[0].mlp))
    model.mtp = head
    stored = mx.load(str(both / "mtp.safetensors"))
    head.load_weights(
        [(name.removeprefix("mtp."), value) for name, value in stored.items()], strict=False
    )
    routed, factories = blocks.text_factories(model, found)
    assert check.verify(routed, factories) is True
    held = ExpertStore(routed, factories, cache_bytes=_budget(found, tiny_qwen.TOP_K))
    blocks.install_text(model, routed, held, fused_kernels=False)
    mx.eval(model.parameters())
    assert all(blocks.is_paged(layer.mlp) for layer in model.model.layers)
    assert not blocks.is_paged(head.layers[0].mlp)
    switch = head.layers[0].mlp.switch_mlp
    for projection in layout.PROJECTIONS:
        resident = getattr(switch, projection).weight
        assert mx.array_equal(
            resident, stored[f"{SECOND_PREFIX}.0.mlp.switch_mlp.{projection}.weight"]
        ).item()
    held.close()


def test_the_probe_reports_the_main_stack_of_a_checkpoint_with_a_second_one(
    text_dir: Path, tmp_path: Path
) -> None:
    both = _with_second_stack(text_dir, tmp_path, 1)
    found = probe.probe_model(both, ModalityOptions()).to_json()["offload"]
    plain = _text_layout(text_dir)
    assert found == {
        "experts_bytes": plain.experts_bytes,
        "expert_bytes": plain.expert_bytes,
        "layers": plain.layers,
        "experts": plain.experts,
        "experts_per_token": plain.experts_per_token,
    }


# -- the plan --------------------------------------------------------------------------------

COSTS = planning.Costs(sync_s=2e-4, read_s=6e-4)


def _choose(
    cache_slots: int, miss: planning.MissRate | None = None, **changes: Any
) -> planning.Plan:
    inputs: dict[str, Any] = {
        "layers": 40,
        "experts": 256,
        "top_k": 8,
        "expert_bytes": MIB,
        "cache_bytes": cache_slots * MIB,
        "min_slots": 8,
        "costs": COSTS,
        "miss_rate": miss or (lambda _layer, slots: planning.prior_miss_rate(slots, 256)),
    }
    return planning.choose(**{**inputs, **changes})


def test_the_prior_curve_is_exact_at_its_ends_and_falls_in_between() -> None:
    rates = [planning.prior_miss_rate(slots, 256) for slots in (0, 64, 128, 192, 256, 300)]
    assert rates[0] == 1.0
    assert rates[4] == rates[5] == 0.0
    assert rates == sorted(rates, reverse=True)
    assert rates[1] == pytest.approx(0.22)
    assert rates[2] == pytest.approx(0.07)


def test_a_small_budget_is_spread_evenly() -> None:
    plan = _choose(40 * 100)
    assert plan.full == ()
    assert plan.slots == 100


def test_a_budget_near_the_whole_model_keeps_most_layers_whole() -> None:
    plan = _choose(40 * 256 - 4 * 200)
    assert len(plan.full) >= 30
    assert plan.slot_count() <= 40 * 256 - 4 * 200
    assert plan.slots >= 8
    even = (40 * 256 - 4 * 200) // 40
    spread = 40 * (COSTS.sync_s + 8 * planning.prior_miss_rate(even, 256) * COSTS.read_s)
    assert plan.predicted_s < spread


def test_a_budget_for_every_expert_keeps_every_layer_whole() -> None:
    plan = _choose(40 * 256)
    assert plan.full == tuple(range(40))
    assert plan.predicted_s == 0.0
    assert plan.capacity(7) == 256


def test_the_layers_a_table_serves_worst_are_the_ones_kept_whole() -> None:
    def miss(layer: int, slots: int) -> float:
        return 0.5 if layer in {3, 17} else planning.prior_miss_rate(slots, 256)

    plan = _choose(2 * 256 + 38 * 120, miss)
    assert {3, 17} <= set(plan.full)


def test_the_choice_is_the_same_every_time_and_ties_go_to_the_lower_layer() -> None:
    flat: planning.MissRate = lambda _layer, _slots: 0.0  # noqa: E731
    first = _choose(3 * 256 + 37 * 16, flat)
    assert first == _choose(3 * 256 + 37 * 16, flat)
    assert first.full == tuple(range(len(first.full)))
    assert (len(first.full), first.slots) == (4, 9)


def test_a_budget_below_one_step_is_refused_naming_what_a_step_needs() -> None:
    with pytest.raises(planning.PlanError, match=r"one step needs 16 in each of 40 layers"):
        _choose(40 * 16 - 1, min_slots=16)


def test_a_plan_is_replaced_only_for_a_clear_gain() -> None:
    assert planning.worth_replacing(1.0, 0.9)
    assert not planning.worth_replacing(1.0, 0.96)
    assert not planning.worth_replacing(0.0, 0.0)


# -- the store -------------------------------------------------------------------------------


SLOTS = 8


@pytest.fixture
def store(text_dir: Path) -> Any:
    """A store with the same table of `SLOTS` in every layer, whatever its costs measure."""
    found = _text_layout(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    even = planning.Plan(found.layers, found.experts, (), SLOTS, 0.0)
    held = ExpertStore(
        routed,
        factories,
        cache_bytes=_budget(found, SLOTS),
        readers=4,
        fixed_plan=even,
        warm=False,
    )
    yield held
    held.close()


@pytest.fixture
def planned(text_dir: Path) -> Any:
    """A store that plans for itself, at the smallest budget: one step's experts per layer."""
    found = _text_layout(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    held = ExpertStore(routed, factories, cache_bytes=_budget(found, tiny_qwen.TOP_K))
    yield held
    held.close()


def _holds(store: ExpertStore, layer: int, experts: list[int], slots: np.ndarray) -> bool:
    return _holds_rows(store, store.table(layer), layer, experts, slots)


def _holds_rows(
    store: ExpertStore, table: Any, layer: int, experts: list[int], slots: np.ndarray | None = None
) -> bool:
    found = store.layout
    slots = np.asarray(experts) if slots is None else slots
    for view, extent in zip(table.views, found.extents[layer], strict=True):
        data = extent.file.read_bytes()
        for expert, slot in zip(experts, slots.tolist(), strict=True):
            start = extent.row_offset(expert)
            if view[slot].tobytes() != data[start : start + extent.row_bytes]:
                return False
    return True


def test_a_slot_holds_the_bytes_of_the_expert_it_was_asked_for(store: ExpertStore) -> None:
    slots = store.acquire(1, np.array([5, 2, 11, 7]))
    assert sorted(set(slots.tolist())) == sorted(slots.tolist())
    assert _holds(store, 1, [5, 2, 11, 7], slots)
    again = store.acquire(1, np.array([[7, 5], [2, 11]]))
    assert again.shape == (2, 2)
    assert again.ravel().tolist() == [slots[3], slots[0], slots[1], slots[2]]
    totals = store.stats()
    assert (totals.hits, totals.misses, totals.evictions) == (4, 4, 0)
    assert totals.bytes_read == 4 * store.layout.expert_bytes


def test_the_least_recently_used_experts_make_room(store: ExpertStore) -> None:
    store.acquire(0, np.arange(0, 4))
    store.acquire(0, np.arange(4, 8))
    store.acquire(0, np.arange(0, 4))
    slots = store.acquire(0, np.arange(8, 12))
    assert _holds(store, 0, [8, 9, 10, 11], slots)
    assert store.stats().evictions == 4
    before = store.stats().misses
    store.acquire(0, np.arange(0, 4))
    assert store.stats().misses == before
    store.acquire(0, np.arange(4, 8))
    assert store.stats().misses == before + 4


def test_experts_of_the_same_step_are_never_evicted_for_each_other(store: ExpertStore) -> None:
    store.acquire(2, np.arange(0, 8))
    wanted = [0, 1, 2, 3, 12, 13, 14, 15]
    slots = store.acquire(2, np.array(wanted))
    assert len(set(slots.tolist())) == 8
    assert _holds(store, 2, wanted, slots)


def test_more_experts_than_slots_is_an_error_of_acquire_and_a_whole_layer_of_resolve(
    store: ExpertStore,
) -> None:
    with pytest.raises(OffloadError, match="9 experts asked of layer 0, whose table holds 8"):
        store.acquire(0, np.arange(9))
    table, slots = store.resolve(0, mx.arange(9).reshape(1, 9).astype(mx.uint32))
    assert table.identity
    assert table.capacity == store.layout.experts
    assert slots.reshape(-1).tolist() == list(range(9))
    assert store.stats().stream_layers == 1
    assert store.stats().bytes_read == 9 * store.layout.expert_bytes
    assert _holds_rows(store, table, 0, list(range(9)))
    assert table is store.stream_layer(0)
    assert store.stats().stream_layers == 2
    assert store.stream_layer(0) is table
    assert store.stats().stream_layers == 2
    assert _holds_rows(store, table, 0, list(range(store.layout.experts)))
    assert store.stream_layer(1) is table
    assert store.stats().stream_layers == 3


def test_the_shared_row_follows_the_last_slot(store: ExpertStore) -> None:
    table, slots = store.resolve(0, mx.array([[1, 2, 3, 4]], dtype=mx.uint32), shared=True)
    assert slots.shape == (1, 5)
    assert slots[0, -1].item() == table.capacity == 8


def test_resizing_keeps_the_recently_used_experts_and_the_bytes(planned: ExpertStore) -> None:
    found = planned.layout
    assert [planned.table(layer).capacity for layer in range(found.layers)] == [4] * found.layers
    planned.resize(found.experts_bytes - found.expert_bytes)
    # Each table of this layout also keeps the row of the expert every token goes through.
    assert planned.nbytes <= found.experts_bytes + found.layers * found.expert_bytes
    grown = [planned.table(layer).capacity for layer in range(found.layers)]
    assert min(grown) > 4
    paged = grown.index(min(grown))
    planned.acquire(paged, np.arange(0, 4))
    planned.acquire(paged, np.arange(4, 8))
    assert planned.resize(_budget(found, 4)) == _budget(found, 4)
    assert planned.table(paged).capacity == 4
    before = planned.stats().misses
    slots = planned.acquire(paged, np.arange(4, 8))
    assert planned.stats().misses == before
    assert _holds(planned, paged, [4, 5, 6, 7], slots)
    planned.resize(found.experts_bytes)
    assert all(planned.table(layer).identity for layer in range(found.layers))
    assert planned.acquire(paged, np.arange(4, 8)).tolist() == [4, 5, 6, 7]
    assert _holds(planned, paged, [4, 5, 6, 7], np.arange(4, 8))


def test_a_budget_is_never_below_one_step_and_shedding_gives_memory_back(
    text_dir: Path,
) -> None:
    found = _text_layout(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    held = ExpertStore(routed, factories, cache_bytes=_budget(found, 10))
    try:
        floor = sizing.expert_cache_floor(
            expert_bytes=found.expert_bytes,
            layers=found.layers,
            experts=found.experts,
            experts_per_token=found.experts_per_token,
            rows_per_step=1,
        )
        assert held.floor_bytes() == floor == _budget(found, tiny_qwen.TOP_K)
        before = held.nbytes
        assert held.shed() > 0
        assert held.nbytes < before
        assert held.cache_bytes == sizing.Share(3, 4).of(_budget(found, 10))
        assert held.resize(0) == floor
        assert held.row_capacity() == 1
        assert _holds(held, 0, [1, 2, 3, 4], held.acquire(0, np.array([1, 2, 3, 4])))
    finally:
        held.close()


def test_a_budget_for_everything_holds_every_layer_whole_and_never_reads_again(
    text_dir: Path,
) -> None:
    found = _text_layout(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    held = ExpertStore(routed, factories, cache_bytes=found.experts_bytes)
    try:
        assert held.plan.full == tuple(range(found.layers))
        assert all(held.table(layer).identity for layer in range(found.layers))
        assert held.nbytes >= found.experts_bytes
        read = held.stats().bytes_read
        assert read == found.experts_bytes
        slots = held.acquire(0, np.array([9, 3]))
        assert slots.tolist() == [9, 3]
        assert held.stats().bytes_read == read
    finally:
        held.close()


def test_the_store_measures_its_own_costs_and_reports_what_it_holds(store: ExpertStore) -> None:
    assert measure_sync(8, 64, 16, 4) >= 0.0
    found = store.layout
    report = store.report(123)
    assert (report.mode, report.resident_bytes) == ("on", 123)
    assert report.cache_bytes == _budget(found, SLOTS)
    assert (report.slots_per_layer, report.full_layers, report.paged_layers) == (SLOTS, 0, 4)
    assert report.read_bytes_per_s > 0
    assert not report.self_check
    store.set_self_check(True)
    assert store.report(123).self_check


def test_a_layer_is_judged_by_its_own_history_once_it_has_one(store: ExpertStore) -> None:
    found = store.layout
    # The same experts every step, for as long as the store waits before it trusts a layer's
    # own history: a table of four then never misses, and the prior says otherwise.
    hot = mx.array([[0, 1, 2, 3]], dtype=mx.uint32)
    assert store._miss_rate(0, 4) == planning.prior_miss_rate(4, found.experts) > 0.2
    for _ in range(found.experts):
        for layer in range(found.layers):
            store.resolve(layer, hot)
    assert store._miss_rate(0, 4) == pytest.approx(0.0, abs=0.07)
    frame = store.frame()
    assert frame.tokens == store.stats().tokens == found.experts
    assert frame.step_s > 0
    assert frame.sync_s > 0
    assert (frame.misses, frame.slots_per_layer) == (4 * found.layers, SLOTS)
    assert store.stats().hit_rate > 0.9


def test_a_plan_the_measurements_favour_replaces_the_running_one(planned: ExpertStore) -> None:
    found = planned.layout
    planned.resize(_budget(found, 9))
    hot = mx.array([[0, 1, 2, 3]], dtype=mx.uint32)
    cold = [mx.array([[4 + step % 12, 1, 2, 3]], dtype=mx.uint32) for step in range(12)]
    # Layer 2 keeps asking for another expert; the others never miss.
    for step in range(4 * found.experts):
        for layer in range(found.layers):
            planned.resolve(layer, cold[step % 12] if layer == 2 else hot)
    table = planned.table(2)
    assert planned.stats().replans >= 1 or table.identity
    assert _holds(planned, 2, [1, 2, 3], planned.acquire(2, np.array([1, 2, 3])))


def test_a_store_needs_a_factory_for_every_layer(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    with pytest.raises(OffloadError, match="0 paged blocks for a checkpoint of 4 MoE layers"):
        ExpertStore(found, [], cache_bytes=_budget(found, 8))


def test_a_cache_too_small_for_a_step_is_refused(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    with pytest.raises(OffloadError, match="one step needs 4 in each of 4 layers"):
        ExpertStore(routed, factories, cache_bytes=_budget(found, 3))


# -- the text model --------------------------------------------------------------------------


@pytest.mark.parametrize("fused", [False, True])
def test_a_paged_text_model_decodes_bit_for_bit_at_one_step_of_slots(
    text_dir: Path, fused: bool
) -> None:
    stock = _in_memory_text(text_dir, fast=False)
    reference, _ = load_model(text_dir, lazy=False)
    fastpath.accelerate(reference, fused_moe=fused)
    paged, held = _paged_text(text_dir, tiny_qwen.TOP_K, fused=fused)
    prompt = _tokens(1, 9)
    expected, tokens = _greedy_run(reference, prompt, DECODE_STEPS)
    got, paged_tokens = _greedy_run(paged, prompt, DECODE_STEPS)
    assert paged_tokens == tokens
    assert _same(expected, got)
    assert fastpath.check.relative_error(_greedy_run(stock, prompt, DECODE_STEPS)[0], got) < 2e-2
    totals = held.stats()
    assert totals.evictions > 0
    assert totals.stream_rows > 0
    held.close()


def test_rows_with_different_experts_share_a_step(text_dir: Path) -> None:
    reference = _in_memory_text(text_dir)
    paged, held = _paged_text(text_dir, 3 * tiny_qwen.TOP_K)
    prompt = _tokens(3, 5, seed=11)
    expected, tokens = _greedy_run(reference, prompt, 8)
    got, paged_tokens = _greedy_run(paged, prompt, 8)
    assert paged_tokens == tokens
    assert _same(expected, got)
    assert held.row_capacity() >= 1
    held.close()


def test_a_pass_of_several_positions_and_a_prompt_above_the_slots(text_dir: Path) -> None:
    reference = _in_memory_text(text_dir)
    paged, held = _paged_text(text_dir, tiny_qwen.TOP_K + 2)
    pieces = [_tokens(1, 33, seed=5), _tokens(1, 3, seed=6), _tokens(1, 1, seed=7), _tokens(2, 40)]
    for piece in pieces[:3]:
        assert piece.shape[0] == 1
    ref_cache, cache = make_prompt_cache(reference), make_prompt_cache(paged)
    expected = [reference(piece, cache=ref_cache) for piece in pieces[:3]]
    got = [paged(piece, cache=cache) for piece in pieces[:3]]
    expected.append(reference(pieces[3]))
    got.append(paged(pieces[3]))
    mx.eval(expected, got)
    assert _same(expected, got)
    assert held.stats().stream_layers >= 2 * tiny_qwen.LAYERS
    held.close()


def test_a_sorted_pass_is_computed_over_a_table_of_the_whole_layer(text_dir: Path) -> None:
    """A pass long enough to be sorted by expert never runs over a table smaller than the layer,
    though its experts would fit: what the layer's table already holds is copied, not read."""
    found = _text_layout(text_dir)
    slots = found.experts - 1
    reference = _in_memory_text(text_dir)
    even = planning.Plan(found.layers, found.experts, (), slots, 0.0)
    paged, held = _paged_text(text_dir, slots, fixed_plan=even)
    for seed in range(6):
        mx.eval(paged(_tokens(1, 3, seed=seed)))
    assert held.stats().hits > 0
    for seed in range(4):
        prompt = _tokens(1, 24, seed=seed)
        before = held.stats()
        expected, got = reference(prompt), paged(prompt)
        mx.eval(expected, got)
        assert bool(mx.array_equal(expected, got).item())
        after = held.stats()
        assert after.stream_layers - before.stream_layers == found.layers
        assert after.bytes_read - before.bytes_read < found.experts_bytes
    held.close()


def test_a_whole_model_in_the_cache_takes_the_path_without_lookups(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    reference = _in_memory_text(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    held = ExpertStore(routed, factories, cache_bytes=found.experts_bytes)
    blocks.install_text(model, routed, held, fused_kernels=False)
    mx.eval(model.parameters())
    fastpath.accelerate(model)
    prompt = _tokens(1, 9)
    expected, tokens = _greedy_run(reference, prompt, DECODE_STEPS)
    got, paged_tokens = _greedy_run(model, prompt, DECODE_STEPS)
    assert paged_tokens == tokens
    assert _same(expected, got)
    totals = held.stats()
    assert (totals.hits, totals.misses, totals.sync_s, totals.stream_rows) == (0, 0, 0.0, 0)
    held.close()


def test_answers_survive_a_resize_and_a_shed_between_steps(text_dir: Path) -> None:
    reference = _in_memory_text(text_dir)
    paged, held = _paged_text(text_dir, 2 * tiny_qwen.TOP_K)
    prompt = _tokens(1, 9)
    expected, _ = _greedy_run(reference, prompt, DECODE_STEPS)
    cache = make_prompt_cache(paged)
    got = [paged(prompt, cache=cache)]
    found = held.layout
    for step in range(DECODE_STEPS):
        if step == 6:
            held.resize(_budget(found, tiny_qwen.TOP_K))
        if step == 12:
            held.resize(found.experts_bytes)
        if step == 18:
            held.shed()
        following = mx.argmax(got[-1][:, -1:], axis=-1)
        got.append(paged(following, cache=cache))
        mx.eval(got[-1])
    assert _same(expected, got)
    held.close()


def test_the_tables_are_not_parameters_and_are_counted_apart(text_dir: Path) -> None:
    reference = _in_memory_text(text_dir)
    paged, held = _paged_text(text_dir, tiny_qwen.TOP_K)
    names = [name for name, _ in tree_flatten(paged.parameters())]
    assert not any("switch_mlp" in name for name in names)
    assert blocks.table_bytes(paged) == held.nbytes > 0
    assert blocks.store_of(paged) is held
    assert blocks.store_of(reference) is None
    assert blocks.table_bytes(reference) == 0
    held.close()


@pytest.mark.parametrize("strategy", ["evict", "nocache", "stock"])
def test_every_load_strategy_hands_the_expert_tensors_over_unread(
    text_dir: Path, strategy: str
) -> None:
    found = _text_layout(text_dir)
    reference = _in_memory_text(text_dir)
    with loader.loading(strategy, defer=found.is_expert_tensor):
        model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    held = ExpertStore(routed, factories, cache_bytes=_budget(found, tiny_qwen.TOP_K))
    blocks.install_text(model, routed, held, fused_kernels=False)
    mx.eval(model.parameters())
    fastpath.accelerate(model)
    prompt = _tokens(1, 6)
    assert _same(_greedy_run(reference, prompt, 4)[0], _greedy_run(model, prompt, 4)[0])
    held.close()


def test_a_model_computing_in_another_dtype_still_reads_the_files_own(text_dir: Path) -> None:
    reference = _in_memory_text(text_dir, fast=False)
    paged, held = _paged_text(text_dir, tiny_qwen.TOP_K)
    reference.set_dtype(mx.float16)
    paged.set_dtype(mx.float16)
    prompt = _tokens(1, 9)
    expected, _ = _greedy_run(reference, prompt, 6)
    got, _ = _greedy_run(paged, prompt, 6)
    assert fastpath.check.relative_error(expected, got) < 5e-2
    held.close()


# -- the vision model ------------------------------------------------------------------------


def test_this_mlx_vlm_hands_a_bare_module_the_whole_call() -> None:
    assert blocks.vlm_hook_missing() is None


def test_a_missing_hook_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(blocks, "VLM_SWITCH_HOOK", "_gone")
    reason = blocks.vlm_hook_missing()
    assert reason is not None
    assert "_gone is missing" in reason


def test_a_hook_that_reads_the_projections_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib  # noqa: PLC0415

    forward = getattr(importlib.import_module(blocks.VLM_LANGUAGE_MODULE), blocks.VLM_FORWARD_CLASS)

    def reads(self: Any, switch_mlp: Any, x: Any, indices: Any) -> Any:
        return switch_mlp.up_proj(x, indices)

    monkeypatch.setattr(forward, blocks.VLM_SWITCH_HOOK, reads)
    reason = blocks.vlm_hook_missing()
    assert reason is not None
    assert "does not fall back" in reason


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("rows", [1, 2])
def test_a_paged_qwen4_reads_and_answers_bit_for_bit(
    vision_dir: Path, fast: bool, rows: int
) -> None:
    stock, paged, held = _paged_vision(
        vision_dir, 2 * tiny_qwen4.TEXT["num_experts_per_tok"], fast=fast
    )
    expected = _vision_read(stock, rows)
    got = _vision_read(paged, rows)
    assert _same(expected, got)
    totals = held.stats()
    assert totals.evictions > 0
    assert totals.stream_layers > 0
    names = [name for name, _ in tree_flatten(paged.parameters())]
    assert not any("switch_mlp" in name for name in names)
    assert blocks.store_of(paged) is held
    held.close()


def test_a_sorted_qwen4_pass_is_computed_over_a_table_of_the_whole_layer(
    vision_dir: Path,
) -> None:
    found = layout.find(vision_dir, tiny_qwen4.config())
    assert found is not None
    stock, paged, held = _paged_vision(vision_dir, found.experts - 1, fast=True, even=True)
    for seed in range(4):
        prompt = mx.random.randint(1, 250, (1, 24), key=mx.random.key(seed))
        before = held.stats().stream_layers
        expected = stock.language_model(prompt).logits
        got = paged.language_model(prompt).logits
        mx.eval(expected, got)
        assert bool(mx.array_equal(expected, got).item())
        assert held.stats().stream_layers - before == found.layers
    held.close()


def test_a_whole_pass_takes_cached_experts_from_the_table_and_the_rest_from_disk(
    store: ExpertStore,
) -> None:
    found = store.layout
    slots = store.acquire(1, np.array([3, 5, 7]))
    read = store.stats().bytes_read
    table, out = store.resolve(1, mx.array([[3, 5, 7, 9]], dtype=mx.uint32), whole=True)
    assert table.identity
    assert out.reshape(-1).tolist() == [3, 5, 7, 9]
    assert store.stats().bytes_read - read == found.expert_bytes
    assert _holds_rows(store, table, 1, [3, 5, 7, 9])
    assert _holds(store, 1, [3, 5, 7], slots)
    # The expert the pass brought stays in the layer's own table, without another read.
    read = store.stats().bytes_read
    assert _holds(store, 1, [9, 3], store.acquire(1, np.array([9, 3])))
    assert store.stats().bytes_read == read


def test_a_pass_wider_than_a_table_leaves_its_last_experts_in_it(store: ExpertStore) -> None:
    routes = np.arange(12, dtype=np.uint32).reshape(1, 3, 4)
    table, _ = store.resolve(0, mx.array(routes))
    assert table.identity
    read = store.stats().bytes_read
    latest = list(range(4, 12))
    assert _holds(store, 0, latest, store.acquire(0, np.array(latest)))
    assert store.stats().bytes_read == read
    store.acquire(0, np.array([0]))
    assert store.stats().bytes_read == read + store.layout.expert_bytes


def test_the_verify_of_mlx_vlm_reaches_the_paged_experts(vision_dir: Path) -> None:
    import importlib  # noqa: PLC0415

    stock, paged, held = _paged_vision(
        vision_dir, 4 * tiny_qwen4.TEXT["num_experts_per_tok"], fast=True
    )
    forward = getattr(importlib.import_module(blocks.VLM_LANGUAGE_MODULE), blocks.VLM_FORWARD_CLASS)
    x = mx.random.normal((1, 3, tiny_qwen4.TEXT["hidden_size"]), key=mx.random.key(4)).astype(
        mx.bfloat16
    )
    outputs = []
    for model in (stock, paged):
        block = model.language_model.model.layers[1].mlp
        verifier = object.__new__(forward)
        outputs.append(forward._feed_forward(verifier, block, x))
    mx.eval(outputs)
    assert bool(mx.array_equal(outputs[0], outputs[1]).item())
    held.close()


# -- the self-check --------------------------------------------------------------------------


def _factories(folder: Path) -> tuple[layout.ExpertLayout, list[Any]]:
    model, _ = load_model(folder, lazy=True)
    return blocks.text_factories(model, _text_layout(folder))


def test_the_self_check_passes_bit_for_bit_on_both_layouts(
    text_dir: Path, vision_dir: Path
) -> None:
    assert check.verify(*_factories(text_dir)) is True
    found = layout.find(vision_dir, tiny_qwen4.config())
    assert found is not None
    _, model = _vision_models(vision_dir)
    assert check.verify(*blocks.vision_factories(model, found)) is True


def test_an_offset_that_is_off_fails_against_what_mlx_reads(text_dir: Path) -> None:
    found, factories = _factories(text_dir)
    first = found.extents[0][0]
    shifted = dataclasses.replace(first, offset=first.offset + 4)
    wrong = dataclasses.replace(
        found, extents=((shifted, *found.extents[0][1:]), *found.extents[1:])
    )
    with pytest.raises(OffloadError, match="expert store self-check failed: layer 0"):
        check.verify(wrong, factories)


def test_a_slot_with_other_bytes_fails_naming_the_slot(
    text_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, factories = _factories(text_dir)
    load = ExpertStore._load

    def corrupt(self: ExpertStore, layer: int, table: Any, task: tuple[int, int, int]) -> None:
        load(self, layer, table, task)
        if layer == 2 and task[2] == 0:
            table.views[0][task[1], 0] ^= 0xFF

    monkeypatch.setattr(ExpertStore, "_load", corrupt)
    with pytest.raises(OffloadError, match=r"layer 2 slot \d+ does not hold the bytes of expert"):
        check.verify(found, factories)


def test_a_write_the_kernels_do_not_see_fails_the_numbers(
    text_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, factories = _factories(text_dir)
    monkeypatch.setattr(check, "_check_slots", lambda *_args: None)
    load = ExpertStore._load

    def stale(self: ExpertStore, layer: int, table: Any, task: tuple[int, int, int]) -> None:
        if not (layer == 1 and self.stats().evictions > 0):
            load(self, layer, table, task)

    monkeypatch.setattr(ExpertStore, "_load", stale)
    with pytest.raises(OffloadError, match="layer 1 computes a relative error"):
        check.verify(found, factories)


# -- deciding --------------------------------------------------------------------------------


def test_a_decision_resolves_the_configuration(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    plan = sizing.OffloadPlan(enabled=True, auto=True, cache_bytes=77, kv_bytes=55)
    decision = setup.Decision(plan, found, rows_per_step=2)
    cfg = setup.EngineConfig(model=text_dir, socket=text_dir / "s", max_num_seqs=8)
    resolved = decision.apply(cfg)
    assert (resolved.offload, resolved.offload_cache_bytes) == ("on", 77)
    assert (resolved.kv_budget_bytes, resolved.max_num_seqs) == (55, 2)
    assert setup.wanted(resolved)
    assert setup.cache_tag(resolved) == "-offload"
    asked = dataclasses.replace(cfg, kv_budget_bytes=11)
    assert decision.apply(asked).kv_budget_bytes == 11
    off = setup.Decision(sizing.OffloadPlan(enabled=False, auto=True), found)
    assert off.apply(cfg).offload == "off"
    assert setup.cache_tag(off.apply(cfg)) == ""
    report = off.report()
    assert report is not None
    assert (report.mode, report.auto) == ("off", True)
    assert setup.Decision(sizing.OffloadPlan(enabled=False, auto=True)).report() is None


def test_offload_asked_for_without_a_limit_or_without_experts_is_an_error(
    text_dir: Path, tmp_path: Path
) -> None:
    cfg = setup.EngineConfig(model=text_dir, socket=tmp_path / "s", offload="on")
    with pytest.raises(sizing.OffloadError, match="no hard limit"):
        setup.decide(cfg, _text_config(), runtime_bytes=0)
    with pytest.raises(sizing.OffloadError, match="no experts that can stay on disk"):
        setup.decide(cfg, {"model_type": "qwen3_5"}, runtime_bytes=0)
    quiet = dataclasses.replace(cfg, offload="auto")
    assert not setup.decide(quiet, _text_config(), runtime_bytes=0).enabled
    off = setup.decide(dataclasses.replace(cfg, offload="off"), _text_config(), runtime_bytes=0)
    assert not off.enabled
    assert off.layout is not None


def test_a_limit_the_model_does_not_fit_under_turns_offload_on(
    text_dir: Path, tmp_path: Path
) -> None:
    found = _text_layout(text_dir)
    weights = found.resident_bytes + found.experts_bytes
    hard = found.resident_bytes + found.experts_bytes // 2 + 4 * MIB
    cfg = setup.EngineConfig(
        model=text_dir,
        socket=tmp_path / "s",
        hard_limit_bytes=hard,
        memory_limit_bytes=hard,
        max_num_seqs=2,
    )
    decision = setup.decide(cfg, _text_config(), runtime_bytes=0)
    if not decision.enabled:
        pytest.skip(f"a model of {weights} bytes fits the smallest KV under {hard} here")
    assert decision.plan.auto
    assert decision.plan.floor_bytes <= decision.plan.cache_bytes <= found.experts_bytes
    assert 1 <= decision.rows_per_step <= 2
    assert decision.apply(cfg).max_num_seqs == decision.rows_per_step
    model, _ = load_model(text_dir, lazy=True)
    installed = setup.install(model, decision, vision=False)
    assert installed.blocks == found.layers
    report = installed.store.report(1)
    assert report.self_check
    assert report.auto
    installed.store.close()


def test_install_refuses_a_model_nothing_was_decided_for(text_dir: Path) -> None:
    model, _ = load_model(text_dir, lazy=True)
    off = setup.Decision(sizing.OffloadPlan(enabled=False, auto=True), _text_layout(text_dir))
    with pytest.raises(sizing.OffloadError, match="not decided"):
        setup.install(model, off, vision=False)


def test_the_cost_of_a_miss_is_the_slope_of_step_time_over_misses() -> None:
    fit = store_module._MissCost()
    assert fit.slope() is None
    for misses in (0, 2, 4, 2, 0, 6):
        fit.add(misses, 0.010 + 0.003 * misses)
    assert fit.slope() == pytest.approx(0.003)
    flat = store_module._MissCost()
    flat.add(3, 0.01)
    flat.add(3, 0.02)
    assert flat.slope() is None
    falling = store_module._MissCost()
    falling.add(0, 0.02)
    falling.add(4, 0.01)
    assert falling.slope() == 0.0


# --- warming, use across runs, taking a shed budget back ------------------------------------


def _store(text_dir: Path, slots: int, **options: Any) -> ExpertStore:
    found = _text_layout(text_dir)
    model, _ = load_model(text_dir, lazy=True)
    routed, factories = blocks.text_factories(model, found)
    return ExpertStore(routed, factories, cache_bytes=_budget(found, slots), **options)


def _paged_layer(held: ExpertStore) -> int:
    return next(layer for layer in range(held.layout.layers) if not held.table(layer).identity)


def test_a_new_store_is_warm_with_the_lowest_experts_and_misses_nothing_on_them(
    text_dir: Path,
) -> None:
    held = _store(text_dir, tiny_qwen.TOP_K)
    try:
        layer = _paged_layer(held)
        capacity = held.table(layer).capacity
        first = list(range(capacity))
        read_before = held.stats().bytes_read
        assert read_before > 0
        slots = held.acquire(layer, np.array(first))
        assert _holds(held, layer, first, slots)
        after = held.stats()
        assert (after.misses, after.bytes_read) == (0, read_before)
    finally:
        held.close()


def test_a_cold_store_reads_nothing_before_it_is_asked(text_dir: Path) -> None:
    held = _store(text_dir, tiny_qwen.TOP_K, warm=False)
    try:
        layer = _paged_layer(held)
        assert held.stats().bytes_read == 0
        held.acquire(layer, np.array([0, 1]))
        assert held.stats().misses == 2
    finally:
        held.close()


def test_the_next_load_warms_with_the_experts_the_last_run_used(
    text_dir: Path, tmp_path: Path
) -> None:
    usage = tmp_path / "cache" / "offload-usage.json"
    first = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    layer = _paged_layer(first)
    capacity = first.table(layer).capacity
    experts = first.layout.experts
    favourites = list(range(experts - capacity, experts))
    try:
        for _ in range(3):
            first.acquire(layer, np.array(favourites))
    finally:
        first.close()
    assert usage.is_file()
    second = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    try:
        slots = second.acquire(layer, np.array(favourites))
        assert _holds(second, layer, favourites, slots)
        assert second.stats().misses == 0
    finally:
        second.close()


def test_the_least_used_of_the_warmed_experts_makes_room_first(
    text_dir: Path, tmp_path: Path
) -> None:
    usage = tmp_path / "offload-usage.json"
    first = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    layer = _paged_layer(first)
    capacity = first.table(layer).capacity
    try:
        # Expert 0 once, the others of the table more often.
        first.acquire(layer, np.arange(capacity))
        for _ in range(4):
            first.acquire(layer, np.arange(1, capacity))
    finally:
        first.close()
    second = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    try:
        newcomer = capacity
        second.acquire(layer, np.array([newcomer]))
        kept = second.acquire(layer, np.arange(1, capacity))
        assert _holds(second, layer, list(range(1, capacity)), kept)
        assert second.stats().misses == 1
    finally:
        second.close()


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        json.dumps({"version": 1, "counts": [[1, 2], [3, 4]]}),
        json.dumps({"version": 99, "counts": []}),
        json.dumps({"counts": 5}),
    ],
)
def test_a_usage_file_of_another_shape_is_ignored(
    text_dir: Path, tmp_path: Path, body: str
) -> None:
    usage = tmp_path / "offload-usage.json"
    usage.write_text(body)
    held = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    try:
        layer = _paged_layer(held)
        first = list(range(held.table(layer).capacity))
        assert _holds(held, layer, first, held.acquire(layer, np.array(first)))
        assert held.stats().misses == 0
    finally:
        held.close()


def test_earlier_use_counts_for_less_than_the_last_run(text_dir: Path, tmp_path: Path) -> None:
    usage = tmp_path / "offload-usage.json"
    first = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    layer = _paged_layer(first)
    try:
        for _ in range(4):
            first.acquire(layer, np.array([0]))
    finally:
        first.close()
    saved = json.loads(usage.read_text())["counts"][layer][0]
    second = _store(text_dir, tiny_qwen.TOP_K, usage_path=usage)
    second.close()
    assert json.loads(usage.read_text())["counts"][layer][0] == saved // 2 == 2


def _serve(held: ExpertStore, tokens: int) -> None:
    """Routes of `tokens` single-row steps through every paged layer, as a decode makes them."""
    top_k = held.layout.experts_per_token
    inds = mx.arange(top_k, dtype=mx.uint32).reshape(1, 1, top_k)
    paged = [layer for layer in range(held.layout.layers) if not held.table(layer).identity]
    for _ in range(tokens):
        for layer in paged:
            held.resolve(layer, inds)


def test_a_shed_budget_comes_back_in_steps_once_tokens_were_served(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    granted = _budget(found, 3 * tiny_qwen.TOP_K)
    held = _store(text_dir, 3 * tiny_qwen.TOP_K)
    try:
        held.shed()
        shed = held.cache_bytes
        assert shed == sizing.Share(3, 4).of(granted)
        assert held.regrow() == shed, "nothing comes back before the wait is served"
        _serve(held, found.experts)
        assert held.regrow() == granted
        assert held.regrow() == granted
    finally:
        held.close()


def test_a_step_back_that_did_not_last_makes_the_next_one_wait_longer(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    held = _store(text_dir, 3 * tiny_qwen.TOP_K)
    try:
        held.shed()
        _serve(held, found.experts)
        regrown = held.regrow()
        held.shed()
        shed = held.cache_bytes
        assert shed < regrown
        _serve(held, found.experts)
        assert held.regrow() == shed, "the wait doubled"
        _serve(held, found.experts)
        assert held.regrow() > shed
    finally:
        held.close()


def test_a_budget_set_by_hand_is_the_one_a_shed_comes_back_to(text_dir: Path) -> None:
    found = _text_layout(text_dir)
    held = _store(text_dir, 3 * tiny_qwen.TOP_K)
    try:
        smaller = held.resize(_budget(found, 2 * tiny_qwen.TOP_K))
        held.shed()
        _serve(held, found.experts)
        assert held.regrow() == smaller
    finally:
        held.close()


def test_answers_survive_a_shed_and_the_way_back(text_dir: Path) -> None:
    prompt = _tokens(1, 6)
    steps = 2 * tiny_qwen.NUM_EXPERTS
    expected, _ = _greedy_run(_in_memory_text(text_dir), prompt, steps)
    model, held = _paged_text(text_dir, 3 * tiny_qwen.TOP_K)
    try:
        cache = make_prompt_cache(model)
        got = [model(prompt, cache=cache)]
        for step in range(steps):
            mx.eval(got[-1])
            if step == 1:
                held.shed()
            held.regrow()
            following = mx.argmax(got[-1][:, -1:], axis=-1)
            got.append(model(following, cache=cache))
        mx.eval(got)
        assert held.cache_bytes == _budget(_text_layout(text_dir), 3 * tiny_qwen.TOP_K)
        assert _same(expected, got)
    finally:
        held.close()

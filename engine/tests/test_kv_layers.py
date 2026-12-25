"""The layers of a prompt cache that hold keys and values: what a lane's rebuild is sized by."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
import tiny_qwen4
from mlx_lm.models import cache as lm_cache

from silica_engine import sizing
from silica_engine.memory import KV_ALLOC_STEP_TOKENS, kv_layer_count, split_cache_bytes
from silica_engine.modalities import loaders

GIB = 1 << 30
# Qwen4-35B-A3B: every fourth of its 40 layers attends, the others are recurrent.
QWEN4_LAYERS = 40
QWEN4_INTERVAL = 4


def test_recurrent_layers_of_a_text_cache_are_not_counted() -> None:
    cache = [
        lm_cache.KVCache(),
        lm_cache.ArraysCache(size=2),
        lm_cache.RotatingKVCache(max_size=8),
        lm_cache.ArraysCache(size=2),
        lm_cache.KVCache(),
    ]
    assert kv_layer_count(cache) == 3
    assert kv_layer_count([]) == 0


def test_the_count_is_of_the_layers_the_bytes_per_token_come_from() -> None:
    """A layer the count leaves out adds nothing to the bytes a token costs."""
    grown = lm_cache.KVCache()
    grown.update_and_fetch(
        mx.zeros((1, 2, KV_ALLOC_STEP_TOKENS, 8)), mx.zeros((1, 2, KV_ALLOC_STEP_TOKENS, 8))
    )
    recurrent = lm_cache.ArraysCache(size=2)
    recurrent[0] = mx.zeros((1, 64))
    per_token, per_sequence = split_cache_bytes([grown, recurrent], KV_ALLOC_STEP_TOKENS)
    assert per_token == grown.nbytes // KV_ALLOC_STEP_TOKENS
    assert per_sequence == recurrent.nbytes > 0
    assert kv_layer_count([grown, recurrent]) == 1


def test_a_hybrid_vision_model_reports_its_attention_layers() -> None:
    pytest.importorskip("mlx_vlm")
    layers = 8
    model = tiny_qwen4.build(quantized=False, num_hidden_layers=layers)
    cache = model.language_model.make_cache()
    assert len(cache) == layers
    assert loaders._kv_layers(model) == layers // tiny_qwen4.TEXT["full_attention_interval"]
    assert loaders._kv_layers(model) == kv_layer_count(cache)


def test_a_model_of_plain_layers_reports_all_of_them() -> None:
    pytest.importorskip("mlx_vlm")
    plain = SimpleNamespace(language_model=SimpleNamespace(layers=[object()] * 6))
    assert loaders._kv_layers(plain) == 6


def test_a_model_without_a_prompt_cache_reports_no_layers() -> None:
    pytest.importorskip("mlx_vlm")
    assert loaders._kv_layers(SimpleNamespace()) == 0


def test_fewer_layers_leave_more_room_for_rebuilding_one() -> None:
    """Counting the recurrent layers of Qwen4 would grant KV its rebuild has no room for."""
    hard, baseline, reserve = 44 * GIB, 26 * GIB, 5 * GIB
    every = sizing.kv_under_hard(hard, baseline, reserve, QWEN4_LAYERS)
    holding = sizing.kv_under_hard(hard, baseline, reserve, QWEN4_LAYERS // QWEN4_INTERVAL)
    room = hard - baseline - reserve
    assert holding < every < room
    assert holding == room * 10 // (10 + sizing.STREAM_LAYER_COPIES)

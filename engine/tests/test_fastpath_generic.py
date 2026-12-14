from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest
from mlx import nn
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache
from tiny_generic import ARCHITECTURES, VOCAB, build_model, pair, parameter_bytes

from silica_engine.fastpath import accelerate as _accelerate
from silica_engine.fastpath.generic import projections
from silica_engine.fastpath.generic.projections import MERGED_MAX_ROWS, ProjectionView


def accelerate(model: Any) -> Any:
    return _accelerate(model, generic=True)


PROMPT = [3, 5, 7, 9, 11, 13, 15]
DECODE_STEPS = 3
RTOL = 2e-2
ALREADY_MERGED = {"phi3"}


def _quantized(inputs: int, outputs: int, bits: int = 4) -> nn.QuantizedLinear:
    linear = nn.Linear(inputs, outputs, bias=False)
    return nn.QuantizedLinear.from_linear(linear, group_size=64, bits=bits)


def _close(a: mx.array, b: mx.array, rtol: float = RTOL) -> bool:
    scale = float(mx.abs(a.astype(mx.float32)).max()) + 1e-6
    return float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()) / scale <= rtol


def _run(model: Any, rows: int) -> list[mx.array]:
    cache = make_prompt_cache(model)
    tokens = mx.array([PROMPT] * rows)
    out = [model(tokens, cache=cache)]
    for step in range(DECODE_STEPS):
        out.append(model(mx.array([[20 + step]] * rows), cache=cache))
    mx.eval(out)
    return out


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_logits_match_the_stock_model(name: str, bits: int) -> None:
    stock, other = pair(name, bits=bits)
    report = accelerate(other)
    assert report.changed is (name not in ALREADY_MERGED)
    assert report.kept_stock == {}
    for rows in (1, 3):
        for ref, got in zip(_run(stock, rows), _run(other, rows), strict=True):
            assert _close(ref, got)


@pytest.mark.parametrize("name", ["llama", "qwen3", "gemma3_text", "mixtral"])
def test_decode_of_one_sequence_is_bit_for_bit_the_stock_result(name: str) -> None:
    stock, other = pair(name)
    accelerate(other)
    for ref, got in zip(_run(stock, 1), _run(other, 1), strict=True):
        assert bool(mx.array_equal(ref, got).item())


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_unquantized_model_is_left_untouched(name: str) -> None:
    model = build_model(name, bits=None)
    before = [type(module) for _, module in model.named_modules()]
    report = accelerate(model)
    assert report.accelerator is None
    assert not report.changed
    assert [type(module) for _, module in model.named_modules()] == before


@pytest.mark.parametrize("name", ["llama", "mixtral"])
def test_parameter_bytes_are_unchanged(name: str) -> None:
    model = build_model(name)
    before = parameter_bytes(model)
    accelerate(model)
    assert parameter_bytes(model) == before


def test_second_pass_changes_nothing() -> None:
    model = build_model("llama")
    assert accelerate(model).changed
    assert not accelerate(model).changed


def test_batch_generator_with_prompts_of_different_lengths() -> None:
    stock, other = pair("llama")
    accelerate(other)
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]

    def generate(model: Any) -> dict[int, list[int]]:
        generator = BatchGenerator(model, max_tokens=8)
        uids = generator.insert(prompts)
        tokens: dict[int, list[int]] = {uid: [] for uid in uids}
        while any(len(seen) < 8 for seen in tokens.values()):
            _, responses = generator.next()
            for response in responses:
                tokens[response.uid].append(int(response.token))
        return tokens

    assert generate(stock) == generate(other)


class _Siblings(nn.Module):
    def __init__(self, bits: int = 4, other_bits: int | None = None) -> None:
        super().__init__()
        self.a = _quantized(128, 64, bits)
        self.b = _quantized(128, 32, other_bits or bits)
        self.c = _quantized(128, 96, bits)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.concatenate([self.a(x), self.b(x), self.c(x)], axis=-1)


class _Wrapper(nn.Module):
    """A model-shaped object for the tracer: one token in, siblings and a tied pair inside."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.embed = nn.Embedding(VOCAB, 128)

    def make_cache(self) -> list[Any]:
        return []

    def __call__(self, tokens: mx.array, cache: Any = None) -> mx.array:
        return self.inner(self.embed(tokens))


def test_views_serve_a_member_called_alone_and_with_other_inputs() -> None:
    inner = _Siblings()
    reference = [inner.a, inner.b, inner.c]
    model = _Wrapper(inner)
    report = accelerate(model)
    assert report.applied["projection_groups"] == 1
    assert all(isinstance(getattr(inner, key), ProjectionView) for key in "abc")
    first = mx.random.normal((1, 1, 128))
    second = mx.random.normal((1, 1, 128))
    for x in (first, second, first, mx.random.normal((2, 9, 128)), second):
        for view, original in zip((inner.a, inner.b, inner.c), reference, strict=True):
            assert _close(original(x), view(x), rtol=1e-6)
    only_b = mx.random.normal((4, 1, 128))
    assert _close(reference[1](only_b), inner.b(only_b), rtol=1e-6)


def test_no_stale_result_when_the_same_values_arrive_in_a_new_array() -> None:
    inner = _Siblings()
    reference = inner.a
    accelerate(_Wrapper(inner))
    x = mx.random.normal((1, 1, 128))
    inner.a(x)
    y = x * 2
    assert _close(reference(y), inner.a(y), rtol=1e-6)


def test_projections_above_the_row_limit_use_their_own_rows() -> None:
    inner = _Siblings()
    reference = inner.c
    accelerate(_Wrapper(inner))
    x = mx.random.normal((MERGED_MAX_ROWS + 5, 1, 128))
    assert _close(reference(x), inner.c(x), rtol=1e-6)


def test_different_quantization_is_not_merged() -> None:
    inner = _Siblings(bits=4, other_bits=8)
    report = accelerate(_Wrapper(inner))
    assert not report.changed
    assert report.kept_stock["projections:unsupported_weights"] == 1
    assert all(type(getattr(inner, key)) is nn.QuantizedLinear for key in "abc")


def test_module_used_with_two_inputs_is_not_merged() -> None:
    class Twice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = _quantized(128, 64)
            self.b = _quantized(128, 64)

        def __call__(self, x: mx.array) -> mx.array:
            return self.a(x) + self.b(x) + self.a(x * 2)

    inner = Twice()
    assert not accelerate(_Wrapper(inner)).changed


def test_tied_module_is_not_merged() -> None:
    class Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = _quantized(128, 64)
            self.b = _quantized(128, 64)
            self.alias = self.a

        def __call__(self, x: mx.array) -> mx.array:
            return self.a(x) + self.b(x)

    assert not accelerate(_Wrapper(Tied())).changed


def test_group_that_fails_the_self_check_stays_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(projections, "_self_check", lambda *args: 1.0)
    inner = _Siblings()
    report = accelerate(_Wrapper(inner))
    assert not report.changed
    assert report.kept_stock["projections:self_check"] == 1
    assert type(inner.a) is nn.QuantizedLinear


def test_model_that_cannot_be_traced_stays_stock() -> None:
    class Broken(nn.Module):
        def make_cache(self) -> list[Any]:
            return []

        def __call__(self, tokens: mx.array, cache: Any = None) -> mx.array:
            raise ValueError("no")

    report = accelerate(Broken())
    assert not report.changed
    assert report.kept_stock["projections:trace_failed"] == 1


def test_generic_merging_is_off_unless_asked_for() -> None:
    model = build_model("llama")
    assert not _accelerate(model).changed
    assert _accelerate(model, generic=True).changed

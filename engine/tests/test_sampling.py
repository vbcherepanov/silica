from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest

from silica_engine.errors import InvalidRequest
from silica_engine.protocol import Sampling
from silica_engine.sampling import (
    MAX_LOGIT_BIAS,
    OPENAI_DEFAULT_TEMPERATURE,
    SAMPLER_CACHE_SIZE,
    SamplerFactory,
    SamplingDefaults,
    top_candidates,
)

VOCAB = 1000


@pytest.fixture
def factory() -> SamplerFactory:
    return SamplerFactory(SamplingDefaults(), VOCAB)


def _draws(sampler: object, count: int = 24, vocab: int = VOCAB) -> list[int]:
    logprobs = mx.zeros((1, vocab))
    return [int(sampler(logprobs).item()) for _ in range(count)]  # type: ignore[operator]


# --- SamplingDefaults ------------------------------------------------------------------------


def test_defaults_without_generation_config(tmp_path: Path) -> None:
    assert SamplingDefaults.from_model(tmp_path) == SamplingDefaults()
    assert SamplingDefaults().temperature == OPENAI_DEFAULT_TEMPERATURE


def test_defaults_read_generation_config(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(
        json.dumps(
            {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
            }
        )
    )
    assert SamplingDefaults.from_model(tmp_path) == SamplingDefaults(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0.05, repetition_penalty=1.1
    )


def test_defaults_partial_generation_config(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(json.dumps({"top_k": 5}))
    defaults = SamplingDefaults.from_model(tmp_path)
    assert defaults.top_k == 5
    assert defaults.temperature == OPENAI_DEFAULT_TEMPERATURE
    assert defaults.repetition_penalty is None


def test_do_sample_false_means_greedy(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"do_sample": False, "temperature": 0.7})
    )
    assert SamplingDefaults.from_model(tmp_path).temperature == 0.0


def test_zero_repetition_penalty_is_treated_as_unset(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(json.dumps({"repetition_penalty": 0}))
    assert SamplingDefaults.from_model(tmp_path).repetition_penalty is None


def test_corrupt_generation_config_falls_back_to_defaults(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text("{not json")
    assert SamplingDefaults.from_model(tmp_path) == SamplingDefaults()


# --- validate --------------------------------------------------------------------------------


def test_validate_accepts_none_and_empty(factory: SamplerFactory) -> None:
    factory.validate(None)
    factory.validate(Sampling())


def test_validate_accepts_boundary_values(factory: SamplerFactory) -> None:
    factory.validate(
        Sampling(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=1.0,
            repetition_penalty=0.1,
            logit_bias={"0": -MAX_LOGIT_BIAS, str(VOCAB - 1): MAX_LOGIT_BIAS},
            seed=0,
        )
    )


@pytest.mark.parametrize(
    ("sampling", "message"),
    [
        (Sampling(temperature=-0.1), "temperature"),
        (Sampling(top_p=0.0), "top_p"),
        (Sampling(top_p=-0.5), "top_p"),
        (Sampling(top_p=1.01), "top_p"),
        (Sampling(top_k=-1), "top_k"),
        (Sampling(min_p=-0.01), "min_p"),
        (Sampling(min_p=1.01), "min_p"),
        (Sampling(repetition_penalty=0.0), "repetition_penalty"),
        (Sampling(repetition_penalty=-1.0), "repetition_penalty"),
        (Sampling(logit_bias={"abc": 1.0}), "not a token id"),
        (Sampling(logit_bias={"-1": 1.0}), "outside the vocabulary"),
        (Sampling(logit_bias={str(VOCAB): 1.0}), "outside the vocabulary"),
        (Sampling(logit_bias={"1": MAX_LOGIT_BIAS + 0.1}), "logit_bias values"),
        (Sampling(logit_bias={"1": -MAX_LOGIT_BIAS - 0.1}), "logit_bias values"),
    ],
)
def test_validate_rejects(factory: SamplerFactory, sampling: Sampling, message: str) -> None:
    with pytest.raises(InvalidRequest, match=message):
        factory.validate(sampling)


@pytest.mark.parametrize("seed", [-1, 2**64, 2**70])
def test_validate_rejects_seed_mlx_cannot_use(factory: SamplerFactory, seed: int) -> None:
    # A seed that passes validate() must not make sampler() fail later on the engine thread.
    with pytest.raises(InvalidRequest, match="seed"):
        factory.validate(Sampling(seed=seed, temperature=1.0))


def test_validate_checks_resolved_values_against_defaults() -> None:
    factory = SamplerFactory(SamplingDefaults(top_p=0.0), VOCAB)
    with pytest.raises(InvalidRequest, match="top_p"):
        factory.validate(Sampling())
    factory.validate(Sampling(top_p=0.5))


def test_sampler_rejects_invalid_parameters_too(factory: SamplerFactory) -> None:
    with pytest.raises(InvalidRequest):
        factory.sampler(Sampling(temperature=-1.0))


# --- sampler ---------------------------------------------------------------------------------


def test_equal_parameters_share_one_sampler(factory: SamplerFactory) -> None:
    assert factory.sampler(None) is factory.sampler(Sampling())
    explicit = Sampling(temperature=OPENAI_DEFAULT_TEMPERATURE, top_p=1.0, top_k=0, min_p=0.0)
    assert factory.sampler(explicit) is factory.sampler(None)


def test_different_parameters_get_different_samplers(factory: SamplerFactory) -> None:
    base = factory.sampler(None)
    assert factory.sampler(Sampling(temperature=0.3)) is not base
    assert factory.sampler(Sampling(top_p=0.9)) is not base
    assert factory.sampler(Sampling(top_k=5)) is not base
    assert factory.sampler(Sampling(min_p=0.1)) is not base


def test_penalties_and_bias_do_not_split_the_sampler_cache(factory: SamplerFactory) -> None:
    base = factory.sampler(None)
    assert factory.sampler(Sampling(repetition_penalty=1.2, logit_bias={"3": 1.0})) is base


def test_unseeded_sampler_with_seed_zero_temperature_is_shared(factory: SamplerFactory) -> None:
    assert factory.sampler(Sampling(temperature=0.0, seed=5)) is factory.sampler(
        Sampling(temperature=0.0)
    )


def test_greedy_at_temperature_zero(factory: SamplerFactory) -> None:
    sampler = factory.sampler(Sampling(temperature=0.0))
    logprobs = mx.array([[0.1, 2.0, -1.0, 0.5], [3.0, 0.0, 0.0, 0.0]])
    assert sampler(logprobs).tolist() == [1, 0]


def test_seeded_sampler_is_reproducible(factory: SamplerFactory) -> None:
    first = _draws(factory.sampler(Sampling(temperature=1.0, seed=1234)))
    second = _draws(factory.sampler(Sampling(temperature=1.0, seed=1234)))
    assert first == second


def test_different_seeds_differ(factory: SamplerFactory) -> None:
    first = _draws(factory.sampler(Sampling(temperature=1.0, seed=1)))
    second = _draws(factory.sampler(Sampling(temperature=1.0, seed=2)))
    assert first != second


def test_seeded_sampler_advances_its_stream(factory: SamplerFactory) -> None:
    draws = _draws(factory.sampler(Sampling(temperature=1.0, seed=9)))
    assert len(set(draws)) > 1


def test_seeded_samplers_are_independent_objects(factory: SamplerFactory) -> None:
    a = factory.sampler(Sampling(temperature=1.0, seed=1))
    b = factory.sampler(Sampling(temperature=1.0, seed=1))
    assert a is not b
    assert a is not factory.sampler(None)


def test_seeded_sampler_ignores_global_random_state(factory: SamplerFactory) -> None:
    mx.random.seed(1)
    first = _draws(factory.sampler(Sampling(temperature=1.0, seed=77)))
    mx.random.seed(2)
    second = _draws(factory.sampler(Sampling(temperature=1.0, seed=77)))
    assert first == second


def test_seeded_sampler_honours_top_k(factory: SamplerFactory) -> None:
    sampler = factory.sampler(Sampling(temperature=1.0, top_k=1, seed=3))
    logprobs = mx.array([[0.0, 0.0, 5.0, 0.0]])
    assert {int(sampler(logprobs).item()) for _ in range(20)} == {2}


def test_seeded_sampler_samples_each_row_of_a_batch(factory: SamplerFactory) -> None:
    sampler = factory.sampler(Sampling(temperature=1.0, top_k=1, seed=3))
    logprobs = mx.array([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    assert sampler(logprobs).tolist() == [0, 2]


def test_shared_cache_evicts_least_recently_used() -> None:
    factory = SamplerFactory(SamplingDefaults(), VOCAB)
    first = factory.sampler(Sampling(temperature=0.01))
    for index in range(SAMPLER_CACHE_SIZE):
        factory.sampler(Sampling(temperature=0.5 + index / 1000))
    assert factory.sampler(Sampling(temperature=0.01)) is not first


# --- logits processors -----------------------------------------------------------------------


def test_no_processors_by_default(factory: SamplerFactory) -> None:
    assert factory.logits_processors(None) == []
    assert factory.logits_processors(Sampling(temperature=0.5, seed=1)) == []


def test_processor_per_requested_feature(factory: SamplerFactory) -> None:
    assert len(factory.logits_processors(Sampling(logit_bias={"1": 2.0}))) == 1
    assert len(factory.logits_processors(Sampling(repetition_penalty=1.3))) == 1
    assert len(factory.logits_processors(Sampling(presence_penalty=0.5))) == 1
    assert len(factory.logits_processors(Sampling(frequency_penalty=0.5))) == 1
    everything = Sampling(
        logit_bias={"1": 2.0},
        repetition_penalty=1.3,
        presence_penalty=0.5,
        frequency_penalty=0.5,
    )
    assert len(factory.logits_processors(everything)) == 4


def test_zero_penalties_add_no_processor(factory: SamplerFactory) -> None:
    assert factory.logits_processors(Sampling(presence_penalty=0.0, frequency_penalty=0.0)) == []


def test_logit_bias_processor_shifts_the_chosen_tokens(factory: SamplerFactory) -> None:
    (processor,) = factory.logits_processors(Sampling(logit_bias={"1": 5.0, "3": -2.0}))
    out = processor(mx.array([7, 8]), mx.zeros((1, 5)))
    assert out.tolist() == [[0.0, 5.0, 0.0, -2.0, 0.0]]


def test_repetition_penalty_lowers_seen_tokens(factory: SamplerFactory) -> None:
    (processor,) = factory.logits_processors(Sampling(repetition_penalty=2.0))
    out = processor(mx.array([1]), mx.array([[1.0, 4.0, 1.0]]))
    assert out.tolist() == [[1.0, 2.0, 1.0]]


def test_presence_penalty_lowers_seen_tokens(factory: SamplerFactory) -> None:
    (processor,) = factory.logits_processors(Sampling(presence_penalty=0.5))
    out = processor(mx.array([2, 2]), mx.zeros((1, 4)))
    assert out.tolist() == [[0.0, 0.0, -0.5, 0.0]]


def test_frequency_penalty_scales_with_count(factory: SamplerFactory) -> None:
    (processor,) = factory.logits_processors(Sampling(frequency_penalty=0.5))
    out = processor(mx.array([2, 2, 1]), mx.zeros((1, 4)))
    assert out.tolist() == [[0.0, -0.5, -1.0, 0.0]]


def test_model_default_repetition_penalty_applies_when_request_is_silent() -> None:
    factory = SamplerFactory(SamplingDefaults(repetition_penalty=1.1), VOCAB)
    assert len(factory.logits_processors(None)) == 1
    assert len(factory.logits_processors(Sampling(repetition_penalty=1.5))) == 1


def test_logits_processors_reject_bad_bias(factory: SamplerFactory) -> None:
    with pytest.raises(InvalidRequest):
        factory.logits_processors(Sampling(logit_bias={str(VOCAB + 5): 1.0}))


def _logprobs(rows: int, vocab: int, seed: int = 0) -> mx.array:
    raw = mx.random.normal((rows, vocab), key=mx.random.key(seed)) * 3
    return raw - mx.logsumexp(raw, axis=-1, keepdims=True)


@pytest.mark.parametrize(
    ("vocab", "top_k"),
    [(8192, 1), (8192, 7), (8192, 8), (8192, 15), (8192, 16), (8192, 4000), (1000, 20), (70, 5)],
)
def test_top_candidates_match_a_full_sort(vocab: int, top_k: int) -> None:
    logprobs = _logprobs(3, vocab)
    values, ids = top_candidates(logprobs, top_k)
    order = mx.argsort(-logprobs, axis=-1)[..., :top_k]
    assert ids.tolist() == order.tolist()
    assert values.tolist() == mx.take_along_axis(logprobs, order, axis=-1).tolist()


def test_top_candidates_handle_masked_tokens() -> None:
    logprobs = mx.full((1, 8192), -mx.inf)
    logprobs[0, 5000] = -0.1
    logprobs[0, 17] = -2.5
    values, ids = top_candidates(logprobs, 4)
    assert ids.tolist()[0][:2] == [5000, 17]
    assert values.tolist()[0][2:] == [-float("inf")] * 2


def _tokens_drawn(sampler: object, logprobs: mx.array, n: int) -> set[int]:
    assert callable(sampler)
    return {int(sampler(logprobs).item()) for _ in range(n)}


def test_top_k_never_leaves_the_k_best(factory: SamplerFactory) -> None:
    logprobs = _logprobs(1, VOCAB, seed=3)
    allowed = set(mx.argsort(-logprobs, axis=-1)[0, :5].tolist())
    sampler = factory.sampler(Sampling(temperature=5.0, top_k=5))
    seen = _tokens_drawn(sampler, logprobs, 200)
    assert seen <= allowed
    assert len(seen) > 1


def test_top_p_keeps_the_smallest_set_reaching_the_mass(factory: SamplerFactory) -> None:
    probs = mx.array([[0.5, 0.3, 0.15, 0.05] + [0.0] * (VOCAB - 4)])
    sampler = factory.sampler(Sampling(temperature=1.0, top_p=0.75))
    assert _tokens_drawn(sampler, mx.log(probs), 300) == {0, 1}


def test_top_p_always_keeps_the_best_token(factory: SamplerFactory) -> None:
    probs = mx.array([[0.9, 0.1] + [0.0] * (VOCAB - 2)])
    sampler = factory.sampler(Sampling(temperature=1.0, top_p=0.01))
    assert _tokens_drawn(sampler, mx.log(probs), 50) == {0}


def test_top_p_is_measured_after_temperature(factory: SamplerFactory) -> None:
    probs = mx.array([[0.6, 0.3, 0.1] + [0.0] * (VOCAB - 3)])
    # Temperature 3 flattens the row to about 0.42 / 0.33 / 0.25, so 0.7 of the mass needs two
    # tokens and the third is cut; without the temperature the first two already hold 0.9.
    hot = factory.sampler(Sampling(temperature=3.0, top_p=0.7))
    assert _tokens_drawn(hot, mx.log(probs), 300) == {0, 1}
    wide = factory.sampler(Sampling(temperature=3.0, top_p=0.8))
    assert _tokens_drawn(wide, mx.log(probs), 400) == {0, 1, 2}


def test_min_p_drops_tokens_far_below_the_best(factory: SamplerFactory) -> None:
    probs = mx.array([[0.6, 0.3, 0.05, 0.05] + [0.0] * (VOCAB - 4)])
    sampler = factory.sampler(Sampling(temperature=1.0, min_p=0.2))
    assert _tokens_drawn(sampler, mx.log(probs), 300) == {0, 1}


def test_top_k_and_top_p_combine(factory: SamplerFactory) -> None:
    probs = mx.array([[0.4, 0.3, 0.2, 0.1] + [0.0] * (VOCAB - 4)])
    sampler = factory.sampler(Sampling(temperature=1.0, top_k=3, top_p=0.5))
    assert _tokens_drawn(sampler, mx.log(probs), 300) == {0, 1}


def test_sampler_returns_one_token_id_per_row(factory: SamplerFactory) -> None:
    logprobs = _logprobs(4, VOCAB, seed=5)
    for sampling in (
        Sampling(temperature=0.8),
        Sampling(temperature=0.8, top_k=10),
        Sampling(temperature=0.8, top_p=0.9),
        Sampling(temperature=0.8, top_k=10, top_p=0.9, min_p=0.05),
        Sampling(temperature=0.0, top_k=10),
    ):
        picked = factory.sampler(sampling)(logprobs)
        assert picked.shape == (4,)
        assert picked.dtype == mx.uint32
        assert all(0 <= token < VOCAB for token in picked.tolist())


def test_sampling_follows_the_distribution(factory: SamplerFactory) -> None:
    probs = mx.array([[0.7, 0.2, 0.1] + [0.0] * (VOCAB - 3)])
    sampler = factory.sampler(Sampling(temperature=1.0, top_k=3, seed=11))
    rows = mx.repeat(mx.log(probs), 4000, axis=0)
    picked = sampler(rows).tolist()
    assert abs(picked.count(0) / 4000 - 0.7) < 0.05
    assert abs(picked.count(1) / 4000 - 0.2) < 0.05


def test_a_neutral_repetition_penalty_installs_no_processor(factory: SamplerFactory) -> None:
    assert factory.logits_processors(Sampling(repetition_penalty=1.0)) == []
    assert len(factory.logits_processors(Sampling(repetition_penalty=1.2))) == 1
    shipped = SamplerFactory(SamplingDefaults(repetition_penalty=1.0), vocab_size=VOCAB)
    assert shipped.logits_processors(None) == []
    assert len(shipped.logits_processors(Sampling(repetition_penalty=1.3))) == 1

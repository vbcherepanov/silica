"""`ngram_resident_scales` takes auto, true or false; auto follows the memory plan."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from test_ngram_table import tiny as tiny  # noqa: PLC0414 - a fixture

from silica_engine.modalities import options
from silica_engine.modalities.loaders import held_model_bytes
from silica_engine.modalities.resident_scales import resolve_resident_scales

SCALES = 100
WEIGHTS = 1_000
KV = 400
SCRATCH = 100
FITS = WEIGHTS + KV + SCRATCH


def _resolve(setting: str, limit: int | None) -> Any:
    return resolve_resident_scales(
        setting,
        scales_bytes=SCALES,
        weights_bytes=WEIGHTS,
        kv_budget_bytes=KV,
        scratch_bytes=SCRATCH,
        limit_bytes=limit,
    )


def test_auto_keeps_the_scales_when_weights_kv_and_scratch_fit() -> None:
    decision = _resolve("auto", FITS)
    assert decision.resident
    assert (decision.scales_bytes, decision.limit_bytes) == (SCALES, FITS)


def test_auto_drops_the_scales_when_the_plan_would_have_to_shrink_the_kv() -> None:
    decision = _resolve("auto", FITS - 1)
    assert not decision.resident
    assert "over the limit by 1" in decision.reason


def test_auto_without_a_limit_keeps_the_scales() -> None:
    decision = _resolve("auto", None)
    assert decision.resident
    assert decision.limit_bytes is None


@pytest.mark.parametrize("limit", [1, FITS, 10 * FITS])
def test_an_explicit_value_wins_over_the_plan(limit: int) -> None:
    assert _resolve("true", limit).resident
    assert not _resolve("false", limit).resident


def test_an_unknown_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="maybe"):
        _resolve("maybe", FITS)


def _parse(*flags: str) -> options.ModalityOptions:
    parser = argparse.ArgumentParser()
    options.add_arguments(parser)
    return options.from_args(parser.parse_args(list(flags)))


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ((), "auto"),
        (("--ngram-resident-scales",), "true"),
        (("--ngram-resident-scales=true",), "true"),
        (("--ngram-resident-scales=false",), "false"),
        (("--ngram-resident-scales", "auto"), "auto"),
        (("--ngram-resident-scales=AUTO",), "auto"),
        (("--no-ngram-resident-scales",), "false"),
    ],
)
def test_the_flag_takes_auto_true_and_false(flags: tuple[str, ...], expected: str) -> None:
    assert _parse(*flags).ngram_resident_scales == expected


def test_a_bad_spelling_of_the_flag_is_refused() -> None:
    with pytest.raises(SystemExit):
        _parse("--ngram-resident-scales=sometimes")
    with pytest.raises(options.OptionsError, match="ngram_resident_scales"):
        options.ModalityOptions(ngram_resident_scales="sometimes")


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ((), True),
        (("--mtp-seeded",), True),
        (("--mtp-seeded=false",), False),
        (("--mtp-seeded=true",), True),
        (("--no-mtp-seeded",), False),
    ],
)
def test_mtp_seeded_is_a_boolean_that_defaults_to_on(
    flags: tuple[str, ...], expected: bool
) -> None:
    assert _parse(*flags).mtp_seeded is expected


def test_mtp_seeded_does_not_take_auto() -> None:
    with pytest.raises(SystemExit):
        _parse("--mtp-seeded=auto")


@pytest.mark.parametrize(
    ("value", "flag"),
    [
        (True, ["--ngram-resident-scales"]),
        (False, ["--no-ngram-resident-scales"]),
        ("auto", ["--ngram-resident-scales", "auto"]),
    ],
)
def test_a_load_frame_carries_the_setting(tmp_path: Any, value: Any, flag: list[str]) -> None:
    from silica_engine import config  # noqa: PLC0415

    (tmp_path / "config.json").write_text("{}")
    loaded = config.config_from_load(
        {"model": str(tmp_path), "ngram_resident_scales": value, "mtp_seeded": False},
        socket=tmp_path / "s.sock",
        parent_pid=None,
        log_level="info",
    )
    assert loaded.modality.ngram_resident_scales == _parse(*flag).ngram_resident_scales
    assert loaded.modality.mtp_seeded is False


class _Params:
    def __init__(self, size: int) -> None:
        self._array = mx.zeros((size,), dtype=mx.uint8)

    def parameters(self) -> dict[str, mx.array]:
        return {"w": self._array}


def test_the_resident_scales_count_as_model_bytes() -> None:
    scales = np.zeros(300, dtype=np.uint8)
    mapped = SimpleNamespace(resident_bytes=scales.nbytes)
    assert held_model_bytes(_Params(1000), _Params(50), mapped) == 1350  # type: ignore[arg-type]
    assert held_model_bytes(_Params(1000), None, mapped) == 1300  # type: ignore[arg-type]
    assert held_model_bytes(_Params(1000), None, None) == 1000


def _cfg(tiny: Any, setting: str, limit: int | None) -> Any:
    from silica_engine import config  # noqa: PLC0415

    media = tiny / "media"
    media.mkdir(mode=0o700, exist_ok=True)
    return config.config_from_load(
        {
            "model": str(tiny),
            "media_dir": str(media),
            "ngram_resident_scales": setting,
            "memory_limit_bytes": limit,
        },
        socket=tiny / "s.sock",
        parent_pid=None,
        log_level="info",
    )


def test_the_loader_resolves_auto_against_the_limit(tiny: Any) -> None:
    import json  # noqa: PLC0415

    from silica_engine import memory  # noqa: PLC0415
    from silica_engine.modalities import loaders, ngram_table  # noqa: PLC0415

    config = json.loads((tiny / "config.json").read_text())
    table = ngram_table.find(tiny, config)
    assert table is not None
    held = loaders.weights_bytes(tiny) - table.mapped_nbytes
    kv_bytes, length = 1024, 512
    roomy = held + memory.KV_BUDGET_FLOOR_BYTES + memory.SCRATCH_RESERVE_MIN_BYTES
    for limit, expected in ((roomy * 4, True), (held + 1, False)):
        cfg = _cfg(tiny, "auto", limit)
        assert loaders._resident_scales(cfg, config, table, kv_bytes, length) is expected
    assert loaders._resident_scales(_cfg(tiny, "true", held + 1), config, table, kv_bytes, length)
    assert not loaders._resident_scales(_cfg(tiny, "false", roomy * 4), config, table, 0, length)

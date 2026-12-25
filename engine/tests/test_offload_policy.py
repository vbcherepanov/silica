"""Expert offload policy: the shared cache arithmetic, the mode an engine resolves on its own,
the options, the wire objects and the probe."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import msgspec
import pytest

from silica_engine import config, protocol, sizing
from silica_engine.cli import main
from silica_engine.config import ConfigError, EngineConfig, parse_args
from silica_engine.modalities import probe
from silica_engine.protocol import decode_event, encode_frame

VECTORS = Path(__file__).resolve().parents[2] / "docs" / "sizing-vectors.json"
MIB = 1 << 20
GIB = 1 << 30


def _table() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(VECTORS.read_text())
    return loaded


def _rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = _table()["offload_vectors"]
    return rows


@dataclass(frozen=True)
class Shape:
    experts_bytes: int
    expert_bytes: int
    layers: int
    experts: int
    experts_per_token: int
    resident_bytes: int


# A model of 20 layers of 64 experts of 1 MiB, 4 per token, next to 1 GiB of other weights.
SHAPE = Shape(20 * 64 * MIB, MIB, 20, 64, 4, GIB)
WEIGHTS = SHAPE.resident_bytes + SHAPE.experts_bytes
RUNTIME = 256 * MIB
MIN_KV = 64 * MIB


def _plan(**changes: Any) -> sizing.OffloadPlan:
    inputs: dict[str, Any] = {
        "mode": "auto",
        "requested_cache_bytes": None,
        "shape": SHAPE,
        "hard": 3 * GIB,
        "weights": WEIGHTS,
        "runtime": RUNTIME,
        "kv_layers": 20,
        "kv": 2 * GIB,
        "kv_explicit": False,
        "min_kv": MIN_KV,
        "rows_per_step": 1,
    }
    return sizing.plan_offload(**{**inputs, **changes})


# --- the shared arithmetic -----------------------------------------------------------------


@pytest.mark.parametrize("row", _rows(), ids=lambda row: str(row["name"]))
def test_the_expert_cache_matches_the_shared_vectors(row: dict[str, Any]) -> None:
    cache = sizing.expert_cache_bytes(
        hard=row["hard"],
        resident=row["resident"],
        baseline=row["baseline"],
        runtime=row["runtime"],
        kv_layers=row["kv_layers"],
        kv=row["kv"],
        experts_bytes=row["experts_bytes"],
        working_floor=row["working_floor"],
    )
    floor = sizing.expert_cache_floor(
        expert_bytes=row["expert_bytes"],
        layers=row["layers"],
        experts=row["experts"],
        experts_per_token=row["experts_per_token"],
        rows_per_step=row["rows_per_step"],
    )
    slots = sizing.expert_slots(
        cache, expert_bytes=row["expert_bytes"], layers=row["layers"], experts=row["experts"]
    )
    kv = sizing.offload_kv(
        room=row["kv_room"], derived=row["kv_derived"], minimum=row["kv_minimum"]
    )
    rows = sizing.expert_rows(
        cache,
        wanted=row["rows_per_step"],
        expert_bytes=row["expert_bytes"],
        layers=row["layers"],
        experts=row["experts"],
        experts_per_token=row["experts_per_token"],
    )
    assert (cache, floor, slots, kv, rows) == (
        row["cache_bytes"],
        row["cache_floor"],
        row["slots_per_layer"],
        row["offload_kv"],
        row["rows"],
    )


@pytest.mark.parametrize("row", _rows(), ids=lambda row: str(row["name"]))
def test_an_engine_with_the_cache_still_grants_the_kv_budget(row: dict[str, Any]) -> None:
    cache = row["cache_bytes"]
    if cache == 0:
        return

    def granted(extra: int) -> int:
        return sizing.granted_kv(
            hard=row["hard"],
            weights=row["resident"] + cache + extra,
            baseline=row["baseline"] + cache + extra,
            runtime=row["runtime"],
            kv_layers=row["kv_layers"],
            working_floor=row["working_floor"],
        )

    assert granted(0) >= row["kv"]
    if cache < row["experts_bytes"]:
        # The cache is the largest one: a whole expert more leaves less than the budget.
        assert granted(row["expert_bytes"]) < row["kv"]


def test_the_vector_file_states_the_offload_fractions() -> None:
    fractions = _table()["offload_fractions"]
    for name, share in (
        ("kv_share", sizing.OFFLOAD_KV_SHARE),
        ("baseline_prior", sizing.BASELINE_PRIOR),
    ):
        assert fractions[name] == {
            "numerator": share.numerator,
            "denominator": share.denominator,
        }


def test_the_offload_vectors_cover_a_full_cache_an_empty_one_and_a_capped_step() -> None:
    rows = _rows()
    assert any(row["cache_bytes"] == row["experts_bytes"] for row in rows)
    assert any(row["cache_bytes"] == 0 for row in rows)
    assert any(row["cache_bytes"] < row["cache_floor"] for row in rows)
    assert any(row["experts_per_token"] * row["rows_per_step"] > row["experts"] for row in rows)
    assert any(row["kv_layers"] == 0 for row in rows)
    assert any(row["working_floor"] > 0 for row in rows)


def test_the_floor_is_one_step_of_every_layer_and_one_whole_layer() -> None:
    floor = sizing.expert_cache_floor(
        expert_bytes=MIB, layers=20, experts=64, experts_per_token=4, rows_per_step=2
    )
    assert floor == (20 * 4 * 2 + 64) * MIB


# --- the mode an engine resolves without a gateway -----------------------------------------


def test_auto_leaves_a_model_that_fits_in_memory() -> None:
    plan = _plan(hard=8 * GIB)
    assert plan == sizing.OffloadPlan(enabled=False, auto=True)


def test_auto_pages_a_model_that_does_not_fit_at_its_smallest_kv() -> None:
    plan = _plan()
    assert plan.enabled
    assert plan.auto
    assert plan.floor_bytes == (20 * 4 + 64) * MIB
    assert plan.floor_bytes <= plan.cache_bytes < SHAPE.experts_bytes
    # A derived budget takes at most its share of the room; the cache takes the rest.
    assert MIN_KV <= plan.kv_bytes < 2 * GIB
    granted = sizing.granted_kv(
        hard=3 * GIB,
        weights=SHAPE.resident_bytes + plan.cache_bytes,
        baseline=sizing.expected_baseline(SHAPE.resident_bytes, RUNTIME) + plan.cache_bytes,
        runtime=RUNTIME,
        kv_layers=20,
    )
    assert granted >= plan.kv_bytes


def test_the_sequences_of_one_step_are_lowered_to_what_the_cache_holds() -> None:
    plan = _plan(rows_per_step=32)
    assert 1 <= plan.rows < 32
    held = sizing.expert_cache_floor(
        expert_bytes=SHAPE.expert_bytes,
        layers=SHAPE.layers,
        experts=SHAPE.experts,
        experts_per_token=SHAPE.experts_per_token,
        rows_per_step=plan.rows,
    )
    assert held <= plan.cache_bytes
    assert _plan(rows_per_step=32, mode="on", hard=8 * GIB).rows == 32


def test_auto_without_a_layout_is_off_and_on_without_one_is_an_error() -> None:
    assert _plan(shape=None) == sizing.OffloadPlan(enabled=False, auto=True)
    with pytest.raises(sizing.OffloadError, match="no experts"):
        _plan(shape=None, mode="on")


def test_off_is_off_whatever_the_limit() -> None:
    assert _plan(mode="off") == sizing.OffloadPlan(enabled=False, auto=False)


def test_on_pages_a_model_that_would_fit() -> None:
    plan = _plan(mode="on", hard=8 * GIB)
    assert plan.enabled
    assert not plan.auto
    assert plan.cache_bytes == SHAPE.experts_bytes
    # With every expert held the derived budget is not cut to its share of the room.
    assert plan.kv_bytes == 2 * GIB


def test_an_explicit_cache_is_kept_between_the_floor_and_what_fits() -> None:
    fits = _plan().cache_bytes
    floor = _plan().floor_bytes
    assert _plan(requested_cache_bytes=floor + MIB).cache_bytes == floor + MIB
    assert _plan(requested_cache_bytes=MIB).cache_bytes == floor
    assert _plan(requested_cache_bytes=64 * GIB).cache_bytes == fits


def test_a_limit_below_the_floor_is_refused_naming_the_floor() -> None:
    with pytest.raises(sizing.OffloadError, match=str((20 * 4 + 64) * MIB)):
        _plan(hard=1536 * MIB)


def test_an_explicit_kv_budget_is_not_lowered_for_the_cache() -> None:
    assert _plan(kv=GIB, kv_explicit=True).kv_bytes == GIB
    with pytest.raises(sizing.OffloadError):
        _plan(kv=2 * GIB, kv_explicit=True)


# --- options -------------------------------------------------------------------------------


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


def _argv(model_dir: Path, *extra: str) -> list[str]:
    return ["--model", str(model_dir), "--socket", str(model_dir / "e.sock"), *extra]


def _load(model_dir: Path, **values: object) -> EngineConfig:
    return config.config_from_load(
        {"model": str(model_dir), **values},
        socket=Path("s.sock"),
        parent_pid=None,
        log_level="info",
    )


def test_offload_is_automatic_and_its_cache_derived_by_default(model_dir: Path) -> None:
    cfg = parse_args(_argv(model_dir))
    assert (cfg.offload, cfg.offload_cache_bytes) == ("auto", None)


@pytest.mark.parametrize("mode", sizing.OFFLOAD_MODES)
def test_the_offload_flag_takes_every_mode(model_dir: Path, mode: str) -> None:
    assert parse_args(_argv(model_dir, "--offload", mode)).offload == mode


def test_the_load_frame_carries_the_mode_and_the_cache(model_dir: Path) -> None:
    cfg = _load(model_dir, offload="on", offload_cache_bytes=3 * GIB)
    assert (cfg.offload, cfg.offload_cache_bytes) == ("on", 3 * GIB)
    assert _load(model_dir, offload="off").offload == "off"


@pytest.mark.parametrize(
    ("values", "needle"),
    [
        ({"offload": "sometimes"}, "offload"),
        ({"offload_cache_bytes": 0}, "offload_cache_bytes"),
        ({"offload_cache_bytes": -1}, "offload_cache_bytes"),
        ({"offload": "on", "sizing": "fixed"}, "sizing auto"),
        ({"offload": "on", "kind": "embedding"}, "chat and vision"),
    ],
)
def test_bad_offload_options_are_config_errors(
    model_dir: Path, values: dict[str, object], needle: str
) -> None:
    with pytest.raises(ConfigError, match=needle):
        _load(model_dir, **values)


def test_offload_off_and_auto_are_accepted_for_every_kind(model_dir: Path) -> None:
    assert _load(model_dir, offload="off", kind="embedding").offload == "off"
    assert _load(model_dir, kind="embedding").offload == "auto"


# --- wire objects --------------------------------------------------------------------------


def _payload(frame: bytes) -> bytes:
    return frame[4:]


def test_ready_carries_the_offload_report() -> None:
    report = protocol.OffloadReport(
        mode="on",
        auto=True,
        cache_bytes=8 * GIB,
        slots_per_layer=112,
        resident_bytes=2 * GIB,
        read_bytes_per_s=3.1e9,
        self_check=True,
        full_layers=4,
        paged_layers=36,
    )
    memory = protocol.MemoryReport(sizing="auto", baseline_bytes=11 * GIB, offload=report)
    raw = json.loads(msgspec_json(memory))
    assert raw["offload"] == {
        "mode": "on",
        "auto": True,
        "cache_bytes": 8 * GIB,
        "slots_per_layer": 112,
        "resident_bytes": 2 * GIB,
        "read_bytes_per_s": 3.1e9,
        "self_check": True,
        "full_layers": 4,
        "paged_layers": 36,
    }


def msgspec_json(value: Any) -> bytes:
    return msgspec.json.encode(value)


def test_a_memory_report_without_experts_has_no_offload() -> None:
    assert json.loads(msgspec_json(protocol.MemoryReport(sizing="auto")))["offload"] is None


def test_stats_round_trip_with_the_offload_totals() -> None:
    totals = protocol.OffloadStats(
        hits=900,
        misses=100,
        evictions=80,
        bytes_read=100 * MIB,
        read_s=0.25,
        sync_s=1.5,
        tokens=120,
        step_s=4.0,
        prefetch_reads=10,
        prefetch_used=6,
        cache_bytes=8 * GIB,
        slots_per_layer=112,
    )
    event = protocol.Stats(running=1, offload=totals)
    frame = _payload(encode_frame(event))
    assert decode_event(frame) == event
    assert set(json.loads(frame)["offload"]) == {
        "hits",
        "misses",
        "evictions",
        "bytes_read",
        "read_s",
        "sync_s",
        "tokens",
        "step_s",
        "prefetch_reads",
        "prefetch_used",
        "cache_bytes",
        "slots_per_layer",
    }
    assert decode_event(_payload(encode_frame(protocol.Stats()))).offload is None  # type: ignore[union-attr]


# --- probe ---------------------------------------------------------------------------------

PROBE_LAYERS = 3
PROBE_EXPERTS = 8
PROBE_TOP_K = 2
PROBE_ROW = 16  # float16 elements of one expert in one projection
PROBE_OTHER = 40


def _moe_folder(folder: Path, kind_config: dict[str, Any]) -> None:
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 8,
                "num_experts": PROBE_EXPERTS,
                "num_experts_per_tok": PROBE_TOP_K,
                **kind_config,
            }
        )
    )
    header: dict[str, Any] = {}
    offset = 0

    def tensor(name: str, shape: list[int]) -> None:
        nonlocal offset
        size = 2
        for dim in shape:
            size *= dim
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size

    for layer in range(PROBE_LAYERS):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            tensor(
                f"model.layers.{layer}.mlp.switch_mlp.{projection}.weight",
                [PROBE_EXPERTS, PROBE_ROW],
            )
    tensor("model.embed_tokens.weight", [PROBE_OTHER // 2])
    raw = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def _probe(capsys: pytest.CaptureFixture[str], folder: Path) -> dict[str, Any]:
    assert main(["--probe", str(folder)]) == 0
    out: dict[str, Any] = json.loads(capsys.readouterr().out)
    return out


def test_the_probe_lists_the_offload_feature(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 8}))
    (folder / "model.safetensors").write_bytes(b"\0" * 8)
    out = _probe(capsys, folder)
    assert probe.FEATURE_OFFLOAD in out["features"]
    assert "offload" not in out


def test_the_probe_describes_the_experts_from_the_file_headers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "toy-moe"
    _moe_folder(folder, {})
    out = _probe(capsys, folder)
    expert = 3 * PROBE_ROW * 2
    assert out["kind"] == "chat"
    assert out["offload"] == {
        "experts_bytes": PROBE_LAYERS * PROBE_EXPERTS * expert,
        "expert_bytes": expert,
        "layers": PROBE_LAYERS,
        "experts": PROBE_EXPERTS,
        "experts_per_token": PROBE_TOP_K,
    }
    assert out["offload"]["experts_bytes"] <= out["weights_bytes"]


def test_a_kind_that_cannot_page_gets_no_offload_object(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "toy-moe-embedding"
    _moe_folder(folder, {"intermediate_size": 16})
    assert main(["--probe", str(folder), "--kind", "embedding"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kind"] == "embedding"
    assert "offload" not in out

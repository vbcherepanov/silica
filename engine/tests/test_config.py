from __future__ import annotations

from pathlib import Path

import pytest

from silica_engine import config
from silica_engine.config import ConfigError, EngineConfig, parse_args


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


def _argv(model_dir: Path, tmp_path: Path, *extra: str) -> list[str]:
    return ["--model", str(model_dir), "--socket", str(tmp_path / "e.sock"), *extra]


def test_defaults(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(_argv(model_dir, tmp_path))
    assert cfg.model == model_dir.resolve()
    assert cfg.socket == tmp_path / "e.sock"
    assert cfg.parent_pid is None
    assert cfg.memory_limit_bytes is None
    assert cfg.hard_limit_bytes is None
    assert cfg.swap_limit_bytes == config.DEFAULT_SWAP_LIMIT_BYTES
    assert cfg.kv_budget_bytes is None
    assert cfg.max_num_seqs == config.DEFAULT_MAX_NUM_SEQS
    assert cfg.max_model_len is None
    assert cfg.max_lanes == config.DEFAULT_MAX_LANES
    assert cfg.prefill_batch_size == config.DEFAULT_PREFILL_BATCH_SIZE
    assert cfg.max_decode_stall_ms == config.DEFAULT_MAX_DECODE_STALL_MS
    assert cfg.max_prefill_chunk_ms == config.DEFAULT_MAX_PREFILL_CHUNK_MS
    assert cfg.decode_reserve_tokens == config.DEFAULT_DECODE_RESERVE_TOKENS
    assert cfg.lane_waste_fraction == config.DEFAULT_LANE_WASTE_FRACTION
    assert cfg.cache_dir is None
    assert cfg.cache_disk_bytes is None
    assert cfg.cache_ram_bytes is None
    assert cfg.cache_min_tokens == config.DEFAULT_CACHE_MIN_TOKENS
    assert cfg.max_waiting == config.DEFAULT_MAX_WAITING
    assert cfg.chat_template_kwargs == {}
    assert cfg.log_level == "info"
    assert cfg.disk_cache_enabled is False


def test_every_flag(model_dir: Path, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cfg = parse_args(
        _argv(
            model_dir,
            tmp_path,
            "--parent-pid",
            "4242",
            "--memory-limit-bytes",
            "8000000000",
            "--kv-budget-bytes",
            "3000000000",
            "--max-num-seqs",
            "7",
            "--max-model-len",
            "4096",
            "--max-lanes",
            "3",
            "--prefill-batch-size",
            "5",
            "--max-decode-stall-ms",
            "150.5",
            "--max-prefill-chunk-ms",
            "800",
            "--decode-reserve-tokens",
            "128",
            "--lane-waste-fraction",
            "0.5",
            "--cache-dir",
            str(cache_dir),
            "--cache-disk-bytes",
            "1000000",
            "--cache-ram-bytes",
            "2000000",
            "--cache-min-tokens",
            "96",
            "--max-waiting",
            "10",
            "--chat-template-kwargs",
            '{"enable_thinking": false}',
            "--log-level",
            "debug",
        )
    )
    assert cfg.parent_pid == 4242
    assert cfg.memory_limit_bytes == 8_000_000_000
    assert cfg.kv_budget_bytes == 3_000_000_000
    assert cfg.max_num_seqs == 7
    assert cfg.max_model_len == 4096
    assert cfg.max_lanes == 3
    assert cfg.prefill_batch_size == 5
    assert cfg.max_decode_stall_ms == 150.5
    assert cfg.max_prefill_chunk_ms == 800.0
    assert cfg.decode_reserve_tokens == 128
    assert cfg.lane_waste_fraction == 0.5
    assert cfg.cache_dir == cache_dir
    assert cfg.cache_disk_bytes == 1_000_000
    assert cfg.cache_ram_bytes == 2_000_000
    assert cfg.cache_min_tokens == 96
    assert cfg.max_waiting == 10
    assert cfg.chat_template_kwargs == {"enable_thinking": False}
    assert cfg.log_level == "debug"
    assert cfg.disk_cache_enabled is True


def test_user_home_is_expanded(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(
        ["--model", str(model_dir), "--socket", "~/e.sock", "--cache-dir", "~/silica-cache"]
    )
    assert cfg.socket == Path.home() / "e.sock"
    assert cfg.cache_dir == Path.home() / "silica-cache"


def test_disk_cache_disabled_by_zero_budget(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(
        _argv(model_dir, tmp_path, "--cache-dir", str(tmp_path / "c"), "--cache-disk-bytes", "0")
    )
    assert cfg.disk_cache_enabled is False


@pytest.mark.parametrize("flag", ["--model", "--socket"])
def test_required_flags(flag: str, model_dir: Path, tmp_path: Path) -> None:
    argv = _argv(model_dir, tmp_path)
    index = argv.index(flag)
    del argv[index : index + 2]
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_invalid_log_level_is_rejected(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--log-level", "loud"))


def test_non_numeric_value_is_rejected(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--max-num-seqs", "many"))


@pytest.mark.parametrize(
    "flag",
    [
        "--max-num-seqs",
        "--max-lanes",
        "--prefill-batch-size",
        "--max-decode-stall-ms",
        "--max-prefill-chunk-ms",
        "--decode-reserve-tokens",
        "--cache-min-tokens",
        "--max-waiting",
    ],
)
@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_values_are_rejected(
    flag: str, value: str, model_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ConfigError, match="must be > 0"):
        parse_args(_argv(model_dir, tmp_path, flag, value))


@pytest.mark.parametrize(
    "flag",
    ["--memory-limit-bytes", "--kv-budget-bytes", "--max-model-len", "--cache-ram-bytes"],
)
@pytest.mark.parametrize("value", ["0", "-5"])
def test_non_positive_optional_values_are_rejected(
    flag: str, value: str, model_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ConfigError, match="must be > 0"):
        parse_args(_argv(model_dir, tmp_path, flag, value))


@pytest.mark.parametrize("value", ["-0.1", "1.5"])
def test_lane_waste_fraction_out_of_range(value: str, model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="lane_waste_fraction"):
        parse_args(_argv(model_dir, tmp_path, "--lane-waste-fraction", value))


@pytest.mark.parametrize("value", ["0", "1"])
def test_lane_waste_fraction_bounds_are_inclusive(
    value: str, model_dir: Path, tmp_path: Path
) -> None:
    cfg = parse_args(_argv(model_dir, tmp_path, "--lane-waste-fraction", value))
    assert cfg.lane_waste_fraction == float(value)


def test_negative_disk_budget(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cache_disk_bytes"):
        parse_args(_argv(model_dir, tmp_path, "--cache-disk-bytes", "-1"))


def test_missing_model_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="model directory not found"):
        parse_args(_argv(tmp_path / "absent", tmp_path))


def test_model_without_config_json(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ConfigError, match=r"no config\.json"):
        parse_args(_argv(empty, tmp_path))


def test_chat_template_kwargs_invalid_json(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not valid JSON"):
        parse_args(_argv(model_dir, tmp_path, "--chat-template-kwargs", "{oops"))


@pytest.mark.parametrize("raw", ["[1, 2]", '"text"', "3", "null"])
def test_chat_template_kwargs_must_be_object(raw: str, model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="JSON object"):
        parse_args(_argv(model_dir, tmp_path, "--chat-template-kwargs", raw))


def test_engine_config_rejects_non_positive_stats_interval(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stats_interval_s"):
        EngineConfig(model=model_dir, socket=tmp_path / "s", stats_interval_s=0)


# --- memory ceilings -------------------------------------------------------------------------

GIB = 1024**3
PHYSICAL = 64 * GIB
FIXED = ("--sizing", "fixed")


def test_ceiling_flags(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(
        _argv(model_dir, tmp_path, "--hard-limit-bytes", str(9 * GIB), "--swap-limit-bytes", "0")
    )
    assert cfg.hard_limit_bytes == 9 * GIB
    assert cfg.swap_limit_bytes == 0


def test_without_limits_the_engine_takes_a_fixed_share(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(_argv(model_dir, tmp_path, *FIXED)).with_memory_ceilings(PHYSICAL)
    assert cfg.memory_limit_bytes == int(PHYSICAL * config.DEFAULT_MEMORY_FRACTION)
    assert cfg.hard_limit_bytes == cfg.memory_limit_bytes + config.PROCESS_OVERHEAD_BYTES


def test_hard_limit_is_derived_from_the_memory_limit(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(
        _argv(model_dir, tmp_path, "--memory-limit-bytes", str(6 * GIB))
    ).with_memory_ceilings(PHYSICAL)
    assert cfg.memory_limit_bytes == 6 * GIB
    assert cfg.hard_limit_bytes == 6 * GIB + config.PROCESS_OVERHEAD_BYTES


def test_memory_limit_is_derived_from_the_hard_limit(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(
        _argv(model_dir, tmp_path, "--hard-limit-bytes", str(6 * GIB), *FIXED)
    ).with_memory_ceilings(PHYSICAL)
    assert cfg.hard_limit_bytes == 6 * GIB
    assert cfg.memory_limit_bytes == 6 * GIB - config.PROCESS_OVERHEAD_BYTES


def test_both_limits_given_are_kept(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(
        _argv(
            model_dir,
            tmp_path,
            "--memory-limit-bytes",
            str(4 * GIB),
            "--hard-limit-bytes",
            str(7 * GIB),
        )
    ).with_memory_ceilings(PHYSICAL)
    assert (cfg.memory_limit_bytes, cfg.hard_limit_bytes) == (4 * GIB, 7 * GIB)


def test_hard_limit_too_small_for_the_process_itself(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(_argv(model_dir, tmp_path, "--hard-limit-bytes", str(GIB // 2), *FIXED))
    with pytest.raises(ConfigError, match="hard_limit_bytes must be above"):
        cfg.with_memory_ceilings(PHYSICAL)


def test_hard_limit_below_memory_limit_is_rejected(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="must not be below memory_limit_bytes"):
        parse_args(
            _argv(
                model_dir,
                tmp_path,
                "--memory-limit-bytes",
                str(4 * GIB),
                "--hard-limit-bytes",
                str(3 * GIB),
            )
        )


def test_negative_swap_limit_is_rejected(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="swap_limit_bytes must be >= 0"):
        parse_args(_argv(model_dir, tmp_path, "--swap-limit-bytes", "-1"))


def test_fast_path_is_on_by_default(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).fast_path is True


def test_fast_path_can_be_switched_off_and_on(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path, "--no-fast-path")).fast_path is False
    assert parse_args(_argv(model_dir, tmp_path, "--no-fast-path", "--fast-path")).fast_path is True


def test_fused_moe_fast_path_is_opt_in(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).fast_path_fused_moe is False
    argv = _argv(model_dir, tmp_path, "--fast-path-fused-moe")
    assert parse_args(argv).fast_path_fused_moe is True


def test_generic_fast_path_is_opt_in(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).fast_path_generic is False
    assert parse_args(_argv(model_dir, tmp_path, "--fast-path-generic")).fast_path_generic is True


def test_load_strategy_defaults_to_auto(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).load_strategy == "auto"


def test_load_strategy_accepts_known_values_only(model_dir: Path, tmp_path: Path) -> None:
    assert (
        parse_args(_argv(model_dir, tmp_path, "--load-strategy", "nocache")).load_strategy
        == "nocache"
    )
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--load-strategy", "mmap"))


def test_lookup_drafting_is_the_default_and_seeded_drafting_is_not(
    model_dir: Path, tmp_path: Path
) -> None:
    cfg = parse_args(_argv(model_dir, tmp_path))
    assert cfg.draft == config.DRAFT_LOOKUP
    assert cfg.draft_seeded is False
    assert parse_args(_argv(model_dir, tmp_path, "--draft", "off")).draft == config.DRAFT_OFF


def test_draft_modes_and_seeded_opt_in(model_dir: Path, tmp_path: Path) -> None:
    cfg = parse_args(_argv(model_dir, tmp_path, "--draft", "lookup", "--draft-seeded"))
    assert cfg.draft == config.DRAFT_LOOKUP
    assert cfg.draft_seeded is True
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--draft", "magic"))
    with pytest.raises(ConfigError, match="draft"):
        EngineConfig(model=model_dir, socket=tmp_path / "e.sock", draft="magic")


@pytest.mark.parametrize(("sent", "kept"), [("auto", "auto"), ("off", "off"), (512, 512), (0, 0)])
def test_a_load_frame_carries_the_thinking_budget_as_a_word_or_a_number(
    model_dir: Path, sent: object, kept: object
) -> None:
    assert _load(model_dir, thinking_budget=sent).thinking_budget == kept


def test_a_load_frame_with_a_bad_thinking_budget_is_refused(model_dir: Path) -> None:
    for bad in ("forever", -1):
        with pytest.raises(ConfigError, match="thinking"):
            _load(model_dir, thinking_budget=bad)


def test_thinking_budget_is_automatic_by_default_and_never_negative(
    model_dir: Path, tmp_path: Path
) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).thinking_budget == "auto"
    assert EngineConfig(model=model_dir, socket=tmp_path / "e.sock").thinking_budget == "auto"
    assert parse_args(_argv(model_dir, tmp_path, "--thinking-budget", "auto")).thinking_budget == (
        "auto"
    )
    assert parse_args(_argv(model_dir, tmp_path, "--thinking-budget", "off")).thinking_budget == (
        "off"
    )
    with pytest.raises(SystemExit):
        parse_args(_argv(model_dir, tmp_path, "--thinking-budget", "forever"))
    with pytest.raises(ConfigError, match="thinking_budget"):
        EngineConfig(model=model_dir, socket=tmp_path / "e.sock", thinking_budget=-1)
    assert parse_args(_argv(model_dir, tmp_path, "--thinking-budget", "0")).thinking_budget == 0
    assert (
        parse_args(_argv(model_dir, tmp_path, "--thinking-budget", "2048")).thinking_budget == 2048
    )
    with pytest.raises(ConfigError, match="thinking_budget"):
        parse_args(_argv(model_dir, tmp_path, "--thinking-budget", "-1"))


# --- automatic sizing ------------------------------------------------------------------------


def _load(model_dir: Path, **values: object) -> EngineConfig:
    return config.config_from_load(
        {"model": str(model_dir), **values},
        socket=Path("s.sock"),
        parent_pid=None,
        log_level="info",
    )


def test_sizing_is_automatic_by_default(model_dir: Path, tmp_path: Path) -> None:
    assert parse_args(_argv(model_dir, tmp_path)).sizing == "auto"


def test_an_unknown_sizing_mode_is_a_config_error(model_dir: Path) -> None:
    with pytest.raises(ConfigError, match="sizing"):
        _load(model_dir, sizing="bogus")


def test_a_load_without_a_memory_limit_is_accepted_in_auto(model_dir: Path) -> None:
    cfg = _load(model_dir, hard_limit_bytes=9 * GIB).with_memory_ceilings(PHYSICAL)
    assert cfg.hard_limit_bytes == 9 * GIB
    assert cfg.memory_limit_bytes is None


def test_the_memory_limit_follows_the_measured_runtime(model_dir: Path) -> None:
    cfg = _load(model_dir, hard_limit_bytes=9 * GIB).with_memory_ceilings(PHYSICAL)
    runtime = 500 * 1024 * 1024
    assert cfg.with_runtime(runtime).memory_limit_bytes == 9 * GIB - 2 * runtime


def test_the_limit_in_force_replaces_the_requested_one(model_dir: Path) -> None:
    cfg = _load(model_dir, hard_limit_bytes=9 * GIB).with_memory_ceilings(PHYSICAL)
    assert cfg.with_runtime(GIB // 2, 8 * GIB).memory_limit_bytes == 7 * GIB


def test_an_unmeasured_runtime_falls_back_to_the_fixed_overhead(model_dir: Path) -> None:
    cfg = _load(model_dir, hard_limit_bytes=9 * GIB).with_memory_ceilings(PHYSICAL)
    assert cfg.with_runtime(0).memory_limit_bytes == 9 * GIB - config.PROCESS_OVERHEAD_BYTES


def test_a_runtime_above_the_hard_limit_is_refused(model_dir: Path) -> None:
    cfg = _load(model_dir, hard_limit_bytes=GIB).with_memory_ceilings(PHYSICAL)
    with pytest.raises(ConfigError, match="leaves no memory for a model"):
        cfg.with_runtime(GIB)


def test_an_explicit_memory_limit_wins_in_auto(model_dir: Path) -> None:
    cfg = _load(model_dir, memory_limit_bytes=4 * GIB, hard_limit_bytes=9 * GIB)
    cfg = cfg.with_memory_ceilings(PHYSICAL).with_runtime(GIB // 2)
    assert (cfg.memory_limit_bytes, cfg.hard_limit_bytes) == (4 * GIB, 9 * GIB)


def test_auto_without_limits_takes_a_share_of_the_machine(model_dir: Path) -> None:
    cfg = _load(model_dir).with_memory_ceilings(PHYSICAL)
    assert cfg.hard_limit_bytes == int(PHYSICAL * config.DEFAULT_MEMORY_FRACTION)
    assert cfg.memory_limit_bytes is None


def test_fixed_sizing_with_only_a_hard_limit_keeps_the_old_arithmetic(model_dir: Path) -> None:
    cfg = _load(model_dir, sizing="fixed", hard_limit_bytes=9 * GIB).with_memory_ceilings(PHYSICAL)
    assert cfg.memory_limit_bytes == 9 * GIB - config.PROCESS_OVERHEAD_BYTES
    assert cfg.with_runtime(GIB // 2) is cfg
    assert cfg.swap_limit_bytes == config.DEFAULT_SWAP_LIMIT_BYTES


def test_the_swap_limit_is_a_share_of_physical_memory_in_auto(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.jail, "physical_memory_bytes", lambda: 16 * GIB)
    assert _load(model_dir).swap_limit_bytes == 16 * GIB // 64
    assert _load(model_dir, swap_limit_bytes=0).swap_limit_bytes == 0
    assert _load(model_dir, swap_limit_bytes=123).swap_limit_bytes == 123


def test_the_working_reserve_is_carried_and_checked(model_dir: Path) -> None:
    assert _load(model_dir, working_reserve_bytes=3 * GIB).working_reserve_bytes == 3 * GIB
    with pytest.raises(ConfigError, match="working_reserve_bytes"):
        _load(model_dir, working_reserve_bytes=-1)

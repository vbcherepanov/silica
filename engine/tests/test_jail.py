"""The kernel memory ceiling. The spawn tests start real processes that the kernel kills."""

from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest

from silica_engine import jail

MIB = 1024 * 1024
CEILING = "300MiB"
HOG = (
    "import sys\n"
    "blocks = []\n"
    "for _ in range(int(sys.argv[1])):\n"
    "    block = bytearray(16 * 1024 * 1024)\n"
    "    for offset in range(0, len(block), 4096):\n"
    "        block[offset] = 1\n"
    "    blocks.append(block)\n"
    "print('survived')\n"
)


def _jailed(*command: str, limit: str = CEILING) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "silica_engine.jail", "--limit", limit, "--", *command],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1048576", 1048576),
        ("512MiB", 512 * MIB),
        ("4GiB", 4 * 1024**3),
        ("1.5gib", int(1.5 * 1024**3)),
        (" 2 KiB ", 2048),
        ("7B", 7),
    ],
)
def test_parse_size(text: str, expected: int) -> None:
    assert jail.parse_size(text) == expected


@pytest.mark.parametrize("text", ["", "GiB", "4GB", "-1MiB", "four"])
def test_parse_size_rejects_what_it_cannot_read(text: str) -> None:
    with pytest.raises(ValueError, match="not a size"):
        jail.parse_size(text)


def test_limit_is_rounded_down_to_whole_mebibytes() -> None:
    assert jail.limit_megabytes(300 * MIB + 5) == 300


def test_limit_below_one_mebibyte_is_refused() -> None:
    with pytest.raises(jail.JailError, match="below one mebibyte"):
        jail.limit_megabytes(MIB - 1)


def test_installed_limit_reads_the_marker() -> None:
    own = {jail.ENV_HARD_LIMIT: "314572800", jail.ENV_HARD_LIMIT_PID: str(os.getpid())}
    assert jail.installed_limit_bytes(own) == 300 * MIB
    inherited = {jail.ENV_HARD_LIMIT: "314572800", jail.ENV_HARD_LIMIT_PID: str(os.getpid() + 1)}
    assert jail.installed_limit_bytes(inherited) == 0
    assert jail.installed_limit_bytes({jail.ENV_HARD_LIMIT: "314572800"}) == 0
    assert jail.installed_limit_bytes({}) == 0
    assert jail.installed_limit_bytes({jail.ENV_HARD_LIMIT: "plenty"}) == 0


def test_enter_returns_at_once_when_already_under_the_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(jail.ENV_HARD_LIMIT, str(300 * MIB))
    monkeypatch.setenv(jail.ENV_HARD_LIMIT_PID, str(os.getpid()))
    assert jail.enter(300 * MIB + 7) == 300 * MIB


def test_enter_does_not_trust_a_limit_inherited_from_another_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(jail.ENV_HARD_LIMIT, str(300 * MIB))
    monkeypatch.setenv(jail.ENV_HARD_LIMIT_PID, str(os.getpid() + 1))
    called: list[int] = []

    def fake_exec(limit: int, argv: object, environ: object) -> None:
        called.append(limit)

    monkeypatch.setattr(jail, "exec_with_limit", fake_exec)
    jail.enter(300 * MIB)
    assert called == [300 * MIB]


def test_exec_without_a_command_is_refused() -> None:
    with pytest.raises(jail.JailError, match="no command"):
        jail.exec_with_limit(300 * MIB, [], {})


def test_physical_memory_is_reported() -> None:
    assert jail.physical_memory_bytes() >= 1024**3


def test_process_memory_sees_its_own_allocations() -> None:
    probe = jail.ProcessMemory()
    before = probe.footprint_bytes()
    block = bytearray(64 * MIB)
    for offset in range(0, len(block), 4096):
        block[offset] = 1
    after = probe.footprint_bytes()
    assert before > 0
    assert after - before >= 48 * MIB
    del block


def test_system_swap_usage_is_readable() -> None:
    assert jail.system_swap_used_bytes() >= 0


def test_swap_growth_counts_from_its_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    used = iter([1000, 1500, 400])
    monkeypatch.setattr(jail, "system_swap_used_bytes", lambda: next(used))
    growth = jail.SwapGrowth()
    assert growth.read() == 500
    assert growth.read() == 0


def test_swap_growth_accepts_a_given_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jail, "system_swap_used_bytes", lambda: 900)
    assert jail.SwapGrowth(baseline_bytes=100).read() == 800


def test_process_under_the_ceiling_runs_to_the_end() -> None:
    result = _jailed(sys.executable, "-c", HOG, "4")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "survived"


def test_kernel_kills_a_process_that_crosses_the_ceiling() -> None:
    result = _jailed(sys.executable, "-c", HOG, "64")
    assert result.returncode == -signal.SIGKILL
    assert "survived" not in result.stdout


def test_jailed_process_knows_its_ceiling() -> None:
    code = "from silica_engine import jail; print(jail.installed_limit_bytes())"
    result = _jailed(sys.executable, "-c", code)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == 300 * MIB


GPU_HOG = (
    "import mlx.core as mx\n"
    "keep = []\n"
    "for _ in range(16):\n"
    "    block = mx.random.uniform(shape=(16 * 1024 * 1024,))\n"
    "    mx.eval(block)\n"
    "    keep.append(block)\n"
    "print('survived', mx.get_active_memory() // (1024 * 1024))\n"
)


def test_ceiling_counts_gpu_memory() -> None:
    result = _jailed(sys.executable, "-c", GPU_HOG, limit="600MiB")
    assert result.returncode == -signal.SIGKILL
    assert "survived" not in result.stdout


def test_gpu_allocations_under_the_ceiling_survive() -> None:
    result = _jailed(sys.executable, "-c", GPU_HOG, limit="4GiB")
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.split()[1]) >= 1024


def test_missing_command_is_reported() -> None:
    result = _jailed("/nonexistent/silica-test-binary")
    assert result.returncode == 126
    assert "cannot start" in result.stderr


def test_usage_error_without_a_command() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "silica_engine.jail", "--limit", CEILING],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2


def test_process_memory_keeps_the_lifetime_peak() -> None:
    probe = jail.ProcessMemory()
    block = bytearray(96 * MIB)
    for offset in range(0, len(block), 4096):
        block[offset] = 1
    held = probe.footprint_bytes()
    del block
    assert probe.peak_footprint_bytes() >= held
    assert probe.peak_footprint_bytes() >= probe.footprint_bytes()

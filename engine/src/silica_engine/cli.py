"""Process start: settle the memory ceilings and get under them before MLX is loaded."""

from __future__ import annotations

import sys

from silica_engine import jail, prefetch
from silica_engine.config import ConfigError, parse_args
from silica_engine.exitcodes import EXIT_FATAL, EXIT_USAGE
from silica_engine.torchless import hide_torch


def _special_mode(args: list[str]) -> int | None:
    """The two modes that never serve a model from this command line: probe and standby."""
    if any(a == "--probe" or a.startswith("--probe=") for a in args):
        from silica_engine.modalities.probe import main as probe_main  # noqa: PLC0415 - no MLX

        return probe_main(args)
    if "--standby" in args:
        from silica_engine.standby import run as run_standby  # noqa: PLC0415 - imports MLX itself

        return run_standby(args)
    return None


def main(argv: list[str] | None = None) -> int:
    """Entry point of the engine process.

    The first pass re-executes the interpreter under the kernel memory ceiling and never
    gets past `jail.enter`; the second pass, already under the ceiling, loads the model.
    """
    args = sys.argv[1:] if argv is None else argv
    special = _special_mode(args)
    if special is not None:
        return special
    try:
        cfg = parse_args(argv).with_memory_ceilings(jail.physical_memory_bytes())
    except ConfigError as exc:
        sys.stderr.write(f"silica_engine: {exc}\n")
        return EXIT_USAGE
    if cfg.hard_limit_bytes is None:
        sys.stderr.write("silica_engine: no memory ceiling was derived\n")
        return EXIT_FATAL
    try:
        jail.enter(cfg.hard_limit_bytes)
    except jail.JailError as exc:
        sys.stderr.write(f"silica_engine: cannot install the memory ceiling: {exc}\n")
        return EXIT_FATAL

    if cfg.modality.kind == "chat" or cfg.runs_on_llama_cpp:
        hide_torch()
    if cfg.runs_on_llama_cpp:
        from silica_engine.llamacpp.entry import run as run_gguf  # noqa: PLC0415 - no MLX

        return run_gguf(cfg)

    reading = prefetch.start_for(cfg)
    from silica_engine.app import run  # noqa: PLC0415 - MLX must load under the ceiling

    if reading is not None:
        reading.stop()
    return run(cfg)

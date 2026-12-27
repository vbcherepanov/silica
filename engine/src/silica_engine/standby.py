"""A warm engine without a model: heavy imports done, waiting for one `load` frame.

The gateway keeps a few of these so that switching models costs the weights and nothing else.
A standby runs under the memory ceiling it was spawned with; macOS cannot tighten that ceiling
on a running process, so `load` may ask for less (enforced by the engine's own governor) but
never for more.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import socket
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import msgspec

from silica_engine import PROCESS_STARTED, __version__, jail, log, sizing
from silica_engine.config import ConfigError, EngineConfig, config_from_load
from silica_engine.exitcodes import EXIT_FATAL, EXIT_OK, EXIT_USAGE
from silica_engine.protocol import (
    Bye,
    ConnectionClosed,
    Fatal,
    ProtocolError,
    Refused,
    Standby,
    encode_frame,
    read_frame,
)
from silica_engine.server import Endpoint, accept, listen
from silica_engine.torchless import hide_torch

OP_LOAD: Final = "load"
OP_SHUTDOWN: Final = "shutdown"
WARM_MODULES: Final = (
    "silica_engine.app",
    "silica_engine.guided.factory",
    "silica_engine.llamacpp.embed_entry",
    "silica_engine.llamacpp.entry",
    "silica_engine.modalities.entry",
)
CEILING_SLACK_FACTOR: Final = 1.25
CEILING_SLACK_BYTES: Final = 1024**3
CEILING_SLACK_MAX_BYTES: Final = 2 * 1024**3
# Stacks the non-chat kinds import after `load`; measured on the modality venv, with
# mlx + transformers already in: mlx_vlm 1.8 s / +313 MB, misaki (Kokoro, spacy) 1.0 s / +208 MB.
PREIMPORT: Final = {
    "vision": ("mlx_vlm",),
    "tts": ("misaki.en",),
    "speech": ("mlx_audio.stt.utils", "mlx_audio.tts.utils"),
    "separation": ("mlx_audio.audio_io",),
}
# Work that does not depend on the model, run after the imports of the same stack.
PREBUILD: Final = {"tts": ("silica_engine.modalities.tts_backends", "prebuild_g2p")}
LOG_LEVELS: Final = ("debug", "info", "warning", "error")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="silica_engine --standby",
        description="Warm engine: imports everything, then waits for a `load` frame.",
    )
    parser.add_argument("--standby", action="store_true", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--hard-limit-bytes", type=int, help="ceiling to re-exec under")
    parser.add_argument("--log-level", choices=LOG_LEVELS, default="info")
    parser.add_argument(
        "--sizing",
        choices=sizing.SIZING_MODES,
        default=sizing.DEFAULT_SIZING.value,
        help="how far the ceiling of this standby may sit above a model's hard limit: a share "
        "of physical memory (auto) or fixed byte amounts (fixed)",
    )
    parser.add_argument(
        "--no-torch",
        action="store_true",
        help="hide PyTorch from this process (saves 0.4-0.9 s and ~170 MB; for text and "
        "embedding engines, not for image generation or vision)",
    )
    parser.add_argument(
        "--preimport",
        default="",
        help=f"comma-separated stacks to import in the background while waiting: "
        f"{', '.join(sorted(PREIMPORT))}",
    )
    return parser


def preimport_names(stacks: str) -> list[str]:
    names = [name for name in stacks.split(",") if name]
    unknown = [name for name in names if name not in PREIMPORT]
    if unknown:
        raise ConfigError(f"unknown --preimport stack {unknown[0]!r}; known: {sorted(PREIMPORT)}")
    return names


def _prebuild(name: str, logger: Any) -> None:
    target = PREBUILD.get(name)
    if target is None:
        return
    try:
        getattr(importlib.import_module(target[0]), target[1])()
    except ImportError as exc:
        logger.warning("prebuild_missing", stack=name, error=str(exc))


def preimport(stacks: str) -> threading.Thread | None:
    """Import the named stacks on a background thread; a missing package is only logged."""
    names = preimport_names(stacks)
    if not names:
        return None

    def run() -> None:
        logger = log.get("standby")
        for name in names:
            started = time.perf_counter()
            for module in PREIMPORT[name]:
                try:
                    importlib.import_module(module)
                except ImportError as exc:
                    logger.warning("preimport_missing", module=module, error=str(exc))
            _prebuild(name, logger)
            logger.info("preimported", stack=name, ms=round((time.perf_counter() - started) * 1000))

    thread = threading.Thread(target=run, name="preimport", daemon=True)
    thread.start()
    return thread


def warm_imports() -> None:
    """Everything a chat or modality engine imports that does not depend on the model."""
    import mlx.core as mx  # noqa: PLC0415 - the point of a standby is to pay for these early

    for name in WARM_MODULES:
        importlib.import_module(name)
    mx.eval(mx.zeros(1))


def _decode(payload: bytes) -> dict[str, Any]:
    try:
        frame = msgspec.json.decode(payload)
    except msgspec.MsgspecError as exc:
        raise ProtocolError(f"invalid frame: {exc}") from exc
    if not isinstance(frame, dict) or not isinstance(frame.get("op"), str):
        raise ProtocolError("a frame is an object with an `op`")
    return frame


class LoadRefused(Exception):
    """The standby cannot serve this load and stays available for another."""


def allowed_ceiling(wanted: int, mode: str, physical_bytes: int) -> int:
    """The highest kernel ceiling under which a model wanting `wanted` bytes is still protected."""
    if mode == sizing.Sizing.AUTO:
        return wanted + sizing.ceiling_slack(wanted, physical_bytes)
    return min(
        max(int(wanted * CEILING_SLACK_FACTOR), wanted + CEILING_SLACK_BYTES),
        wanted + CEILING_SLACK_MAX_BYTES,
    )


def check_ceiling(
    cfg: EngineConfig,
    installed_bytes: int,
    *,
    mode: str = sizing.Sizing.FIXED,
    physical_bytes: int = 0,
) -> None:
    """The kernel limit of a standby is fixed at spawn, so a model gets it only when it fits:
    the ceiling must cover the model's hard limit and not exceed it by more than the slack."""
    wanted = cfg.hard_limit_bytes
    if not installed_bytes or wanted is None:
        return
    wanted = jail.limit_megabytes(wanted) * jail.MIB
    if wanted > installed_bytes:
        raise LoadRefused(
            f"the model needs a hard limit of {wanted} bytes, above the ceiling this standby "
            f"was spawned under ({installed_bytes})"
        )
    if installed_bytes > allowed_ceiling(wanted, mode, physical_bytes):
        raise LoadRefused(
            f"this standby's ceiling ({installed_bytes} bytes) is too far above the model's hard "
            f"limit ({wanted} bytes): the kernel would not protect the model"
        )


def config_for(frame: dict[str, Any], args: argparse.Namespace) -> EngineConfig:
    values = {key: value for key, value in frame.items() if key != "op"}
    installed = jail.installed_limit_bytes()
    if installed and not {"hard_limit_bytes", "memory_limit_bytes"} & values.keys():
        values["hard_limit_bytes"] = installed
    physical = jail.physical_memory_bytes()
    cfg = config_from_load(
        values, socket=args.socket, parent_pid=args.parent_pid, log_level=args.log_level
    ).with_memory_ceilings(physical)
    check_ceiling(cfg, installed, mode=args.sizing, physical_bytes=physical)
    return cfg


def receive_load(conn: socket.socket, args: argparse.Namespace) -> EngineConfig | None:
    """The settings of the `load` frame; None when the gateway shut the standby down or left.
    A load that does not fit this standby is refused and the next frame is awaited."""
    logger = log.get("standby")
    while True:
        try:
            frame = _decode(read_frame(conn))
        except ConnectionClosed:
            return None
        if frame["op"] == OP_SHUTDOWN:
            conn.sendall(encode_frame(Bye()))
            return None
        if frame["op"] != OP_LOAD:
            raise ProtocolError(f"a standby engine takes `load` or `shutdown`, not {frame['op']!r}")
        try:
            return config_for(frame, args)
        except LoadRefused as exc:
            logger.warning("load_refused", reason=str(exc))
            conn.sendall(encode_frame(Refused(reason=str(exc))))


def prepare(args: argparse.Namespace) -> int | None:
    """Validate the command line and install the ceiling; an exit code when that fails."""
    try:
        preimport_names(args.preimport)
    except ConfigError as exc:
        sys.stderr.write(f"silica_engine: {exc}\n")
        return EXIT_USAGE
    if args.hard_limit_bytes is not None:
        try:
            jail.enter(args.hard_limit_bytes)
        except jail.JailError as exc:
            sys.stderr.write(f"silica_engine: cannot install the memory ceiling: {exc}\n")
            return EXIT_FATAL
    return None


def _footprint_bytes(logger: Any) -> int:
    """The footprint of the warm process; 0 (not measured) when the kernel refuses the reading."""
    try:
        return jail.ProcessMemory().footprint_bytes()
    except jail.JailError as exc:
        logger.warning("footprint_unreadable", error=str(exc))
        return 0


def run(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(argv)
    refused = prepare(args)
    if refused is not None:
        return refused
    if args.no_torch:
        hide_torch()
    log.configure(args.log_level)
    logger = log.get("standby")
    warm_imports()
    footprint = _footprint_bytes(logger)
    preimport(args.preimport)
    imports_ms = (time.perf_counter() - PROCESS_STARTED) * 1000.0
    server = listen(args.socket)
    try:
        conn = accept(server, args.parent_pid)
    finally:
        server.close()
        args.socket.unlink(missing_ok=True)
    if conn is None:
        logger.warning("parent_gone_before_connect")
        return EXIT_OK
    logger.info("standby", imports_ms=round(imports_ms, 1), ceiling=jail.installed_limit_bytes())
    try:
        conn.sendall(
            encode_frame(
                Standby(
                    engine_version=__version__,
                    imports_ms=imports_ms,
                    footprint_bytes=footprint,
                )
            )
        )
        cfg = receive_load(conn, args)
    except (ConfigError, ProtocolError) as exc:
        logger.error("load_refused", error=str(exc))
        with contextlib.suppress(OSError):
            conn.sendall(encode_frame(Fatal(message=str(exc))))
        conn.close()
        return EXIT_USAGE if isinstance(exc, ConfigError) else EXIT_FATAL
    except OSError:
        conn.close()
        return EXIT_OK
    if cfg is None:
        conn.close()
        return EXIT_OK
    return serve_loaded(cfg, Endpoint(cfg.socket, conn))


def serve_loaded(cfg: EngineConfig, endpoint: Endpoint) -> int:
    """From here the process is an ordinary engine that was handed its connection."""
    if cfg.runs_on_llama_cpp:
        from silica_engine.llamacpp.entry import run as run_gguf  # noqa: PLC0415

        return run_gguf(cfg, endpoint)
    from silica_engine.app import run as run_mlx  # noqa: PLC0415

    return run_mlx(cfg, endpoint)

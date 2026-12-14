"""Runs a command under a memory ceiling and kills it when its owner process disappears.

llama-server cannot watch the engine itself, and macOS has no parent-death signal, so a
small guard process stands between them: it starts the server through the jail, and ends it
when the engine (the `--parent` pid) is gone, however the engine died.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Final

POLL_S: Final = 0.5
TERMINATE_GRACE_S: Final = 10.0
EXIT_USAGE: Final = 2
EXIT_TERMINATED: Final = 143


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop(child: subprocess.Popen[bytes]) -> None:
    if child.poll() is not None:
        return
    child.terminate()
    deadline = time.monotonic() + TERMINATE_GRACE_S
    while child.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if child.poll() is None:
        child.kill()
        child.wait()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m silica_engine.llamacpp.guard")
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--limit", required=True, help="ceiling for the command, e.g. 8GiB")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.print_usage(sys.stderr)
        return EXIT_USAGE
    jailed = [sys.executable, "-m", "silica_engine.jail", "--limit", args.limit, "--", *command]
    child = subprocess.Popen(jailed)  # noqa: S603 - argv list built from our own arguments
    terminated = False

    def on_signal(_signum: int, _frame: object) -> None:
        nonlocal terminated
        terminated = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        while child.poll() is None:
            if terminated or not _alive(args.parent):
                _stop(child)
                break
            time.sleep(POLL_S)
    finally:
        _stop(child)
    if terminated:
        return EXIT_TERMINATED
    return child.returncode if child.returncode is not None else 1


if __name__ == "__main__":
    sys.exit(main())

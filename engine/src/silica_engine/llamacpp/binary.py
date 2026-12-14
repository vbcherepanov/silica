"""Finding llama-server and reading its version."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Final

ENV_VARIABLE: Final = "SILICA_LLAMA_SERVER"
EXECUTABLE: Final = "llama-server"
# A gateway started from a launcher often has a PATH without the Homebrew prefixes.
FALLBACK_DIRECTORIES: Final = ("/opt/homebrew/bin", "/usr/local/bin")
VERSION_TIMEOUT_S: Final = 20.0
BUILD_PATTERN: Final = re.compile(r"version:\s*(\S+)\s*\(build\s+(\d+)")
INSTALL_HINT: Final = "install it with `brew install llama.cpp` or pass --llama-server PATH"


def find_llama_server(explicit: Path | None = None) -> Path | None:
    """The executable to run: the explicit path, then the environment, then PATH."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    elif os.environ.get(ENV_VARIABLE):
        candidates.append(Path(os.environ[ENV_VARIABLE]))
    else:
        found = shutil.which(EXECUTABLE)
        if found:
            candidates.append(Path(found))
        candidates.extend(Path(directory) / EXECUTABLE for directory in FALLBACK_DIRECTORIES)
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def server_version(binary: Path) -> str:
    """`version (build N)` as printed by `--version`; empty when it cannot be read."""
    try:
        done = subprocess.run(  # noqa: S603 - the executable is the configured llama-server
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=VERSION_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    match = BUILD_PATTERN.search(done.stdout + done.stderr)
    return f"{match.group(1)} (build {match.group(2)})" if match else ""


LOAD_MODE_FLAG: Final = "--load-mode"
NO_MMAP_FLAG: Final = "--no-mmap"


def resident_weights_flags(binary: Path) -> list[str]:
    """Flags that load the weights into process memory instead of memory-mapping the file.

    Mapped weights are file-backed pages that the kernel's footprint ceiling does not count;
    resident ones are, so the jail can enforce the memory the model really takes. Newer
    builds spell this `--load-mode none`, older ones `--no-mmap`.
    """
    try:
        done = subprocess.run(  # noqa: S603 - the executable is the configured llama-server
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=VERSION_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return [NO_MMAP_FLAG]
    return (
        [LOAD_MODE_FLAG, "none"] if LOAD_MODE_FLAG in done.stdout + done.stderr else [NO_MMAP_FLAG]
    )

"""What a second load of the same model can skip: the tokenizers and the startup probe.

Both are deterministic for a model folder, an engine version and a machine, so the results are
kept under the gateway's cache directory, keyed by the folder's content fingerprint. Anything
unreadable is rebuilt; a cache can only make a load faster, never different.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import mlx.core as mx

from silica_engine import __version__, disk_budget, log
from silica_engine.prefix_cache import model_fingerprint
from silica_engine.sizing import Sizing

CACHE_SUBDIR: Final = ".warm"
TOKENIZER_FILE: Final = "tokenizers.pkl"
PROBE_FILE: Final = "probe.json"
# Raised when a field of the probe changes its meaning: 2 counts only the layers that hold KV.
PROBE_SCHEMA: Final = 2
FASTPATH_FILE: Final = "fastpath.json"
FUSED_SUFFIX: Final = ".safetensors"
FUSED_FILE: Final = f"fused{FUSED_SUFFIX}"
FUSED_META_FILE: Final = "fused.json"
# Free disk space that must remain after a rewritten-weights file is written.
FUSED_FREE_MARGIN_BYTES: Final = 4 * 1024**3
TOKENIZER_SOURCES: Final = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
PACKAGES: Final = ("mlx", "mlx-lm", "transformers", "tokenizers")


@dataclass(frozen=True, slots=True)
class FusedWeights:
    """The rewritten weights of a fast-path model, saved by an earlier start."""

    path: Path
    applied: dict[str, int]


@dataclass(frozen=True, slots=True)
class ProbeResult:
    kv_bytes_per_token: int
    state_bytes_per_seq: int
    prefill_tokens_per_s: float
    logits_width: int
    kv_layers: int
    activation_bytes_per_token: int


FASTPATH_SOURCES: Final = Path(__file__).parent / "fastpath"


def source_digest(root: Path) -> str:
    """A hash of the names and contents of the Python sources under `root`."""
    digest = hashlib.blake2b(digest_size=8)
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@functools.cache
def fastpath_source_hash() -> str:
    """The rewrites and kernels are code: a verdict or a rewritten weights file made by other
    code (a kernel gained a dtype, a rewrite changed) says nothing about this one, and the
    package version does not move with every change."""
    return source_digest(FASTPATH_SOURCES)


def environment_key() -> str:
    """Everything outside the model folder that the cached values depend on."""
    versions = [f"{name}={importlib.metadata.version(name)}" for name in PACKAGES]
    device = str(mx.device_info().get("architecture", ""))
    return "|".join(
        [__version__, platform.python_version(), device, *versions, fastpath_source_hash()]
    )


def _stat_line(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return f"{path.name}:-"
    return f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"


class WarmCache:
    def __init__(
        self,
        root: Path | None,
        model_dir: Path,
        variant: str = "",
        sizing: Sizing = Sizing.FIXED,
    ) -> None:
        self._logger = log.get("warm_cache")
        self._sizing = sizing
        self._dir: Path | None = None
        self._environment = ""
        self._tokenizer_key = ""
        if root is None:
            return
        self._environment = environment_key()
        self._dir = root / CACHE_SUBDIR / (model_fingerprint(model_dir) + variant)
        sources = [_stat_line(model_dir / name) for name in TOKENIZER_SOURCES]
        sources += [_stat_line(path) for path in sorted(model_dir.glob("chat_template*"))]
        self._tokenizer_key = hashlib.blake2b(
            "|".join([self._environment, *sources]).encode(), digest_size=8
        ).hexdigest()

    @property
    def enabled(self) -> bool:
        return self._dir is not None

    # --- tokenizers ------------------------------------------------------------------------

    def read_tokenizers(self) -> bytes | None:
        if self._dir is None:
            return None
        path = self._dir / f"{self._tokenizer_key}-{TOKENIZER_FILE}"
        try:
            return path.read_bytes()
        except OSError:
            return None

    def write_tokenizers(self, blob: bytes) -> None:
        if self._dir is not None:
            self._write(self._dir / f"{self._tokenizer_key}-{TOKENIZER_FILE}", blob)

    # --- probe -----------------------------------------------------------------------------

    def read_probe(self) -> ProbeResult | None:
        if self._dir is None:
            return None
        try:
            raw = json.loads((self._dir / PROBE_FILE).read_text())
            if raw["environment"] != self._environment or raw.get("schema") != PROBE_SCHEMA:
                return None
            return ProbeResult(**raw["probe"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def write_probe(self, probe: ProbeResult) -> None:
        if self._dir is not None:
            body = json.dumps(
                {"environment": self._environment, "schema": PROBE_SCHEMA, "probe": asdict(probe)}
            )
            self._write(self._dir / PROBE_FILE, body.encode())

    # --- fast path ---------------------------------------------------------------------------

    def fastpath_verified(self, settings: str) -> bool:
        """Whether this model's rewritten modules passed their self-checks under `settings`."""
        if self._dir is None:
            return False
        try:
            raw = json.loads((self._dir / FASTPATH_FILE).read_text())
            return bool(raw["environment"] == self._environment and raw["settings"] == settings)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def write_fastpath_verified(self, settings: str) -> None:
        if self._dir is not None:
            body = json.dumps({"environment": self._environment, "settings": settings})
            self._write(self._dir / FASTPATH_FILE, body.encode())

    # --- rewritten weights ---------------------------------------------------------------------

    def fused_weights(self, settings: str) -> FusedWeights | None:
        """The saved rewritten weights, if complete and made by this software for `settings`."""
        if self._dir is None:
            return None
        path = self._dir / FUSED_FILE
        try:
            meta = json.loads((self._dir / FUSED_META_FILE).read_text())
            if (
                meta["environment"] != self._environment
                or meta["settings"] != settings
                or path.stat().st_size != meta["size"]
            ):
                return None
            applied = {str(k): int(v) for k, v in meta["applied"].items()}
            return FusedWeights(path=path, applied=applied)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _free_margin(self, volume_bytes: int) -> int:
        """Free space a saved copy of the weights must leave on the cache volume."""
        if self._sizing is Sizing.AUTO:
            return disk_budget.reserve_bytes(volume_bytes)
        return FUSED_FREE_MARGIN_BYTES

    def write_fused_weights(
        self,
        settings: str,
        parameters: Mapping[str, mx.array],
        applied: Mapping[str, int],
        budget_bytes: int,
    ) -> bool:
        """Save the rewritten weights unless they exceed the budget or the disk; older files of
        other models are removed first when the budget needs the room. Returns whether it saved."""
        if self._dir is None or budget_bytes <= 0:
            return False
        size = sum(value.nbytes for value in parameters.values())
        if size > budget_bytes:
            return False
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            self._prune_fused(budget_bytes - size)
            for stale in self._dir.glob(f"fused.*.tmp{FUSED_SUFFIX}"):
                with contextlib.suppress(OSError):
                    stale.unlink()
            usage = shutil.disk_usage(self._dir)
            if usage.free < size + self._free_margin(usage.total):
                return False
            # MLX appends the suffix itself unless the name already ends with it.
            temporary = self._dir / f"fused.{os.getpid()}.tmp{FUSED_SUFFIX}"
            try:
                mx.save_safetensors(str(temporary), dict(parameters))
                written = temporary.stat().st_size
                _sync_file(temporary)
                temporary.replace(self._dir / FUSED_FILE)
            finally:
                with contextlib.suppress(OSError):
                    temporary.unlink()
            meta = {
                "environment": self._environment,
                "settings": settings,
                "size": written,
                "applied": dict(applied),
            }
            self._write(self._dir / FUSED_META_FILE, json.dumps(meta).encode())
        except (OSError, RuntimeError) as exc:
            self._logger.warning("fused_weights_write_failed", error=str(exc))
            self.forget_fused_weights()
            return False
        return True

    def forget_fused_weights(self) -> None:
        if self._dir is not None:
            for name in (FUSED_META_FILE, FUSED_FILE):
                with contextlib.suppress(OSError):
                    (self._dir / name).unlink()

    def _prune_fused(self, room_bytes: int) -> None:
        """Delete the oldest files of other models until the rest fits in `room_bytes`."""
        if self._dir is None:
            return
        others = sorted(
            (path for path in self._dir.parent.glob(f"*/{FUSED_FILE}") if path.parent != self._dir),
            key=lambda path: path.stat().st_mtime,
        )
        total = sum(path.stat().st_size for path in others)
        for path in others:
            if total <= room_bytes:
                break
            total -= path.stat().st_size
            for name in (FUSED_META_FILE, FUSED_FILE):
                with contextlib.suppress(OSError):
                    (path.parent / name).unlink()

    def forget_probe(self) -> None:
        if self._dir is not None:
            with contextlib.suppress(OSError):
                (self._dir / PROBE_FILE).unlink()

    def _write(self, path: Path, data: bytes) -> None:
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        except OSError as exc:
            self._logger.warning("warm_cache_write_failed", path=str(path), error=str(exc))
            with contextlib.suppress(OSError):
                temporary.unlink()


def _sync_file(path: Path) -> None:
    """Make the bytes of a finished file durable before it is renamed into place: a crash after
    the rename must not leave a file of the right size with a torn body."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def pickle_pair(tokenizer: Any) -> bytes:
    return pickle.dumps(tokenizer, protocol=pickle.HIGHEST_PROTOCOL)

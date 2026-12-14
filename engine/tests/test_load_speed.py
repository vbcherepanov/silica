"""Load strategy choice, torch hiding, and that neither changes what the model computes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from harness import small_model_dir

from silica_engine.config import config_from_load
from silica_engine.loader import (
    AUTO_CACHED_MAX_FRACTION,
    AUTO_CACHED_MAX_PHYSICAL_FRACTION,
    resolve_strategy,
)

MODEL = small_model_dir()
GIB = 1024**3
SUBPROCESS_TIMEOUT_S = 120

needs_model = pytest.mark.skipif(not MODEL.is_dir(), reason="model not found")


def config(**load: object):  # type: ignore[no-untyped-def]
    return config_from_load(
        {"model": str(MODEL), **load}, socket=Path("s.sock"), parent_pid=None, log_level="info"
    )


def _args(cfg):  # type: ignore[no-untyped-def]
    return cfg.load_strategy, cfg.model, cfg.memory_limit_bytes


@needs_model
def test_auto_keeps_small_weights_in_the_page_cache() -> None:
    weights = sum(path.stat().st_size for path in MODEL.glob("*.safetensors"))
    assert resolve_strategy(*_args(config(memory_limit_bytes=8 * GIB))) == "stock"
    tight = int(weights / AUTO_CACHED_MAX_FRACTION) - 1
    small_machine = int(weights / AUTO_CACHED_MAX_PHYSICAL_FRACTION) - 1
    tight_args = _args(config(memory_limit_bytes=tight))
    assert resolve_strategy(*tight_args, physical_bytes=small_machine) == "evict"
    assert resolve_strategy(*tight_args, physical_bytes=small_machine * 2) == "stock"


@needs_model
@pytest.mark.parametrize("strategy", ["evict", "nocache", "stock"])
def test_an_explicit_strategy_is_kept(strategy: str) -> None:
    assert resolve_strategy(*_args(config(load_strategy=strategy))) == strategy


FORWARD = """
import hashlib, sys
from pathlib import Path
import mlx.core as mx
from mlx_lm.utils import load_model
from silica_engine import loader
with loader.loading(sys.argv[2]):
    model, _ = load_model(Path(sys.argv[1]), False)
logits = model(mx.array([[1, 2, 3, 4, 5, 6, 7, 8]]))
mx.eval(logits)
print(hashlib.sha256(repr(logits.astype(mx.float32).tolist()).encode()).hexdigest())
"""


@needs_model
def test_every_strategy_computes_the_same_logits() -> None:
    digests = {
        strategy: subprocess.run(
            [
                sys.executable,
                "-c",
                FORWARD,
                str(MODEL),
                strategy.split("+")[0],
                "lazy" if "+lazy" in strategy else "eager",
            ],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S,
            check=True,
        ).stdout.strip()
        for strategy in ("evict", "nocache", "stock")
    }
    assert len(set(digests.values())) == 1, digests


def test_hiding_torch_makes_it_unavailable_to_transformers() -> None:
    code = (
        "import sys\n"
        "from silica_engine.torchless import hide_torch\n"
        "assert hide_torch()\n"
        "import silica_engine.app\n"
        "from transformers.utils import is_torch_available\n"
        "assert not is_torch_available()\n"
        "assert sys.modules['torch'] is None\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
    )
    assert done.returncode == 0, done.stderr


def test_hiding_after_the_import_changes_nothing() -> None:
    code = (
        "import sys, types\n"
        "sys.modules['torch'] = types.ModuleType('torch')\n"
        "from silica_engine.torchless import hide_torch\n"
        "assert not hide_torch()\n"
        "assert sys.modules['torch'] is not None\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
    )
    assert done.returncode == 0, done.stderr

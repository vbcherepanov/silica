from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import harness
import pytest
from mlx_lm.utils import load_tokenizer

# Modules whose engines run under both dtypes (the engine default `auto` is float16 on this Mac).
DTYPE_MODULES = ("test_e2e", "test_guided_e2e", "test_draft_e2e")
COMPUTE_DTYPES = ("native", "float16")


def model_dir() -> Path:
    return harness.small_model_dir()


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if metafunc.module.__name__.rpartition(".")[2] in DTYPE_MODULES:
        metafunc.parametrize("compute_dtype", COMPUTE_DTYPES, indirect=True, scope="module")


@pytest.fixture(scope="module", autouse=True)
def compute_dtype(request: pytest.FixtureRequest) -> Iterator[str]:
    """The dtype of the engines this module starts; modules not listed keep `native`."""
    dtype = str(getattr(request, "param", "native"))
    previous, harness.DEFAULT_COMPUTE_DTYPE = harness.DEFAULT_COMPUTE_DTYPE, dtype
    yield dtype
    harness.DEFAULT_COMPUTE_DTYPE = previous


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if model_dir().is_dir():
        return
    skip = pytest.mark.skip(reason=f"model directory not found: {model_dir()}")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def model_path() -> Path:
    if not model_dir().is_dir():
        pytest.skip(f"model directory not found: {model_dir()}")
    return model_dir()


@pytest.fixture(scope="session")
def tokenizer() -> Any:
    if not model_dir().is_dir():
        pytest.skip(f"model directory not found: {model_dir()}")
    return load_tokenizer(model_dir())

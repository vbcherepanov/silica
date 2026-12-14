"""Multimodal embeddings from the real WeMM-Embedding-Omni GGUF through a real engine.

Skipped unless SILICA_TEST_MODAL=1, the model folder exists and llama-server is installed. The
engine starts its own managed llama-server, so nothing here compares against another one.
"""

# ruff: noqa: PT018 - compound asserts keep the table-like checks on one line

from __future__ import annotations

import base64
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from harness import EngineProcess, models_root
from numpy.typing import NDArray

from silica_engine import protocol
from silica_engine.llamacpp.binary import find_llama_server
from silica_engine.modalities.frames import Embed, Embeddings, EmbedItem, ImagePart, TextPart

pytestmark = pytest.mark.modal

ROOT = models_root()
FOLDER = ROOT / "wemm-embedding-omni-0.9b-gguf"
ENABLED = os.environ.get("SILICA_TEST_MODAL") == "1"
GIB = 1024**3
NATIVE_DIMENSIONS = 1024
SHORT_DIMENSIONS = 256
UNIT_TOLERANCE = 1e-4
PREFIX_TOLERANCE = 1e-5
SIDE = 384
LIMITS = (
    "--hard-limit-bytes",
    str(8 * GIB),
    "--memory-limit-bytes",
    str(6 * GIB),
    "--swap-limit-bytes",
    str(8 * GIB),
)

Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")


def draw_image(path: Path, painter: str) -> str:
    image = Image.new("RGB", (SIDE, SIDE), "white")
    pen = ImageDraw.Draw(image)
    if painter == "circle":
        pen.ellipse((60, 60, 320, 320), fill="red")
    elif painter == "square":
        pen.rectangle((60, 60, 320, 320), fill="blue")
    else:
        for row, line in enumerate(("INVOICE #1042", "Total due: $350.00", "Acme Corp")):
            pen.text((30, 30 + 30 * row), line, fill="black")
    image.save(path, format="PNG")
    return str(path.resolve())


@pytest.fixture(scope="module")
def media() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="silica-embed-media-") as tmp:
        Path(tmp).chmod(0o700)
        yield Path(tmp)


@pytest.fixture(scope="module")
def engine(media: Path) -> Iterator[EngineProcess]:
    if not ENABLED or not FOLDER.is_dir() or find_llama_server() is None:
        pytest.skip("needs SILICA_TEST_MODAL=1, the WeMM GGUF folder and llama-server")
    process = EngineProcess(FOLDER, *LIMITS, "--media-dir", str(media))
    try:
        yield process
    finally:
        process.close()


def embed(engine: EngineProcess, op: Embed) -> NDArray[np.float32]:
    engine.send(op)
    while True:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            continue
        assert isinstance(event, Embeddings), event
        raw = np.frombuffer(base64.b64decode(event.data), dtype="<f4")
        return raw.reshape(event.count, event.dimensions)


def test_ready_advertises_text_and_image_inputs(engine: EngineProcess) -> None:
    caps = engine.ready.model.capabilities["embedding"]
    assert engine.ready.model.kind == "embedding"
    assert caps["dimensions"] == NATIVE_DIMENSIONS
    assert caps["matryoshka_dimensions"] == [64, 128, 256, 512, 1024]
    assert caps["inputs"] == ["text", "image"] and caps["normalized"] is True


def test_a_text_vector_is_1024_wide_and_unit_length(engine: EngineProcess) -> None:
    rows = embed(engine, Embed(id="t1", input=["a red circle", "an invoice"]))
    assert rows.shape == (2, NATIVE_DIMENSIONS)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=UNIT_TOLERANCE)
    assert not np.allclose(rows[0], rows[1], atol=1e-3)


def test_dimensions_give_the_renormalised_prefix_of_the_full_vector(engine: EngineProcess) -> None:
    full = embed(engine, Embed(id="f", input=["quarterly invoice"]))[0]
    cut = embed(engine, Embed(id="c", input=["quarterly invoice"], dimensions=SHORT_DIMENSIONS))[0]
    prefix = full[:SHORT_DIMENSIONS] / np.linalg.norm(full[:SHORT_DIMENSIONS])
    assert cut.shape == (SHORT_DIMENSIONS,)
    assert abs(float(np.linalg.norm(cut)) - 1.0) < UNIT_TOLERANCE
    assert float(np.max(np.abs(cut - prefix))) < PREFIX_TOLERANCE


def test_a_text_query_ranks_its_image_first(engine: EngineProcess, media: Path) -> None:
    paths = [
        draw_image(media / "circle.png", "circle"),
        draw_image(media / "square.png", "square"),
        draw_image(media / "invoice.png", "invoice"),
    ]
    queries = ["a red circle", "a blue square", "an invoice with a total due"]
    q = embed(engine, Embed(id="q", input=queries))
    images = embed(engine, Embed(id="i", items=[EmbedItem(parts=[ImagePart(p)]) for p in paths]))
    scores = q @ images.T
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=UNIT_TOLERANCE)
    for row, expected in enumerate(range(len(paths))):
        assert int(np.argmax(scores[row])) == expected, scores


def test_text_with_an_image_lands_in_the_same_space(engine: EngineProcess, media: Path) -> None:
    circle = draw_image(media / "circle.png", "circle")
    mixed = embed(
        engine,
        Embed(id="m", items=[EmbedItem(parts=[ImagePart(circle), TextPart("a red circle")])]),
    )[0]
    plain = embed(engine, Embed(id="p", input=["a red circle"]))[0]
    other = embed(engine, Embed(id="o", input=["an invoice"]))[0]
    assert float(mixed @ plain) > float(mixed @ other)
    assert abs(float(np.linalg.norm(mixed)) - 1.0) < UNIT_TOLERANCE

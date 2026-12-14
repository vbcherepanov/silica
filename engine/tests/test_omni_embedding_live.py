"""WeMM-Embedding-Omni on MLX through a real engine process, against its references.

Skipped unless SILICA_TEST_MODAL=1 and the safetensors folder exist. The references are the
PyTorch (transformers, bfloat16, MPS) vectors of the model card code, stored next to the
fixtures; the GGUF folder, when present, is the second reference (Q8 weights, llama.cpp).
"""

# ruff: noqa: PT018 - compound asserts keep the table-like checks on one line

from __future__ import annotations

import base64
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import msgspec
import numpy as np
import pytest
from harness import EngineProcess, bench_data_dir, models_root
from numpy.typing import NDArray

from silica_engine import protocol
from silica_engine.llamacpp.binary import find_llama_server
from silica_engine.modalities.frames import (
    AudioPart,
    Embed,
    Embeddings,
    EmbedItem,
    ImagePart,
    TextPart,
    VideoPart,
)

pytestmark = pytest.mark.modal

ROOT = models_root()
FOLDER = ROOT / "WeMM-Embedding-Omni-0.9B"
GGUF = ROOT / "wemm-embedding-omni-0.9b-gguf"
BENCH = bench_data_dir()
DATA = Path(__file__).parent / "data" / "omni"
ENABLED = os.environ.get("SILICA_TEST_MODAL") == "1"
GIB = 1024**3
LIMITS = (
    "--hard-limit-bytes",
    str(10 * GIB),
    "--memory-limit-bytes",
    str(8 * GIB),
    "--swap-limit-bytes",
    str(8 * GIB),
)
TEXT_VS_REFERENCE = 0.999
MEDIA_VS_REFERENCE = 0.99
TEXT_VS_GGUF = 0.999
IMAGE_VS_GGUF = 0.99
BATCH_VS_SINGLE = 0.9999
UNIT_TOLERANCE = 1e-5
PREFIX_TOLERANCE = 1e-5
SIDE = 384
SHORT = 256

Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")
av = pytest.importorskip("av")


def cosine(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def read_vectors(engine: EngineProcess, op: Embed) -> NDArray[np.float32]:
    engine.send(op)
    while True:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            continue
        assert isinstance(event, Embeddings), event
        raw = np.frombuffer(base64.b64decode(event.data), dtype="<f4")
        return raw.reshape(event.count, event.dimensions)


def read_error(engine: EngineProcess, op: Embed) -> protocol.RequestError:
    engine.send(op)
    while True:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            continue
        assert isinstance(event, protocol.RequestError), event
        return event


def item(*parts: str | tuple[str, str]) -> EmbedItem:
    built = []
    for part in parts:
        if isinstance(part, str):
            built.append(TextPart(part))
            continue
        kind, path = part
        built.append({"image": ImagePart, "audio": AudioPart, "video": VideoPart}[kind](path))
    return EmbedItem(parts=built)


def draw(path: Path, painter: str) -> str:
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
    return str(path)


def make_clip(path: Path, shape: str) -> str:
    """A 4 s, 8 fps, 320x240 clip: a red circle crossing the frame, or a still blue square."""
    width, height, fps, frames = 320, 240, 8, 32
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for index in range(frames):
            canvas = Image.new("RGB", (width, height), "white")
            pen = ImageDraw.Draw(canvas)
            if shape == "circle":
                left = 10 + index * 8
                pen.ellipse((left, 80, left + 70, 150), fill="red")
            else:
                pen.rectangle((100, 60, 220, 180), fill="blue")
            frame = av.VideoFrame.from_image(canvas)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


@pytest.fixture(scope="module")
def media() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="silica-omni-media-") as tmp:
        Path(tmp).chmod(0o700)
        yield Path(tmp)


def stage(media: Path, source: Path) -> str:
    target = media / source.name
    shutil.copyfile(source, target)
    return str(target)


@pytest.fixture(scope="module")
def reference() -> dict[str, NDArray[np.float32]]:
    with np.load(DATA / "reference.npz") as stored:
        return {name: stored[name] for name in stored.files}


@pytest.fixture(scope="module")
def gguf_vectors(media: Path) -> dict[str, NDArray[np.float32]]:
    """Text and image vectors from the llama.cpp path; its process is closed before returning."""
    if not ENABLED or not GGUF.is_dir() or find_llama_server() is None:
        return {}
    process = EngineProcess(GGUF, *LIMITS, "--media-dir", str(media))
    try:
        rows = read_vectors(process, Embed(id="t", input=["a red circle", "hello world"]))
        circle = stage(media, DATA / "circle.png")
        invoice = stage(media, DATA / "invoice.png")
        images = read_vectors(
            process,
            Embed(id="i", items=[item(("image", circle)), item(("image", invoice), "invoice")]),
        )
    finally:
        process.close()
    return {"t1": rows[0], "t2": rows[1], "i1": images[0], "i2": images[1]}


@pytest.fixture(scope="module")
def engine(media: Path, gguf_vectors: dict[str, NDArray[np.float32]]) -> Iterator[EngineProcess]:
    del gguf_vectors  # the llama.cpp process is closed before the native one starts
    if not ENABLED or not (FOLDER / "model.safetensors").is_file():
        pytest.skip("needs SILICA_TEST_MODAL=1 and the WeMM-Embedding-Omni safetensors folder")
    process = EngineProcess(FOLDER, *LIMITS, "--media-dir", str(media))
    try:
        yield process
    finally:
        process.close()


def test_ready_advertises_every_medium_with_its_limits(engine: EngineProcess) -> None:
    caps = engine.ready.model.capabilities
    embedding = caps["embedding"]
    assert engine.ready.model.kind == "embedding"
    assert caps["backend"] == "mlx"
    assert embedding["inputs"] == ["text", "image", "audio", "video"]
    assert embedding["matryoshka_dimensions"] == [64, 128, 256, 512, 1024]
    assert embedding["instruction"] is False and embedding["normalized"] is True
    assert embedding["audio"]["max_audio_seconds"] > 0 and embedding["video"]["max_frames"] > 0


def test_vectors_are_exactly_unit_length(engine: EngineProcess) -> None:
    rows = read_vectors(engine, Embed(id="u", input=["a red circle", "an invoice"]))
    assert rows.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=UNIT_TOLERANCE)


def test_text_matches_the_pytorch_reference(
    engine: EngineProcess, reference: dict[str, NDArray[np.float32]]
) -> None:
    rows = read_vectors(engine, Embed(id="r", input=["a red circle", "hello world"]))
    assert cosine(rows[0], reference["t1"]) >= TEXT_VS_REFERENCE
    assert cosine(rows[1], reference["t2"]) >= TEXT_VS_REFERENCE


def test_image_matches_the_pytorch_reference(
    engine: EngineProcess, media: Path, reference: dict[str, NDArray[np.float32]]
) -> None:
    circle, invoice = stage(media, DATA / "circle.png"), stage(media, DATA / "invoice.png")
    rows = read_vectors(
        engine, Embed(id="ri", items=[item(("image", circle)), item(("image", invoice), "invoice")])
    )
    assert cosine(rows[0], reference["i1"]) >= MEDIA_VS_REFERENCE
    assert cosine(rows[1], reference["i2"]) >= MEDIA_VS_REFERENCE


def test_video_matches_the_pytorch_reference(
    engine: EngineProcess, media: Path, reference: dict[str, NDArray[np.float32]]
) -> None:
    clip = stage(media, DATA / "moving.mp4")
    rows = read_vectors(
        engine, Embed(id="rv", items=[item(("video", clip)), item(("video", clip), "red circle")])
    )
    assert cosine(rows[0], reference["v1"]) >= MEDIA_VS_REFERENCE
    assert cosine(rows[1], reference["v2"]) >= MEDIA_VS_REFERENCE


def test_audio_matches_the_pytorch_reference(
    engine: EngineProcess, media: Path, reference: dict[str, NDArray[np.float32]]
) -> None:
    if not (BENCH / "10s.wav").is_file():
        pytest.skip("the bench audio is not on this machine")
    ten, fox = stage(media, BENCH / "10s.wav"), stage(media, BENCH / "fox.wav")
    rows = read_vectors(engine, Embed(id="ra", items=[item(("audio", ten)), item(("audio", fox))]))
    assert cosine(rows[0], reference["a1"]) >= MEDIA_VS_REFERENCE
    assert cosine(rows[1], reference["a2"]) >= MEDIA_VS_REFERENCE


def test_native_text_and_images_agree_with_the_gguf_path(
    engine: EngineProcess,
    media: Path,
    gguf_vectors: dict[str, NDArray[np.float32]],
) -> None:
    if not gguf_vectors:
        pytest.skip("needs the WeMM GGUF folder and llama-server")
    texts = read_vectors(engine, Embed(id="gt", input=["a red circle", "hello world"]))
    circle, invoice = stage(media, DATA / "circle.png"), stage(media, DATA / "invoice.png")
    images = read_vectors(
        engine, Embed(id="gi", items=[item(("image", circle)), item(("image", invoice), "invoice")])
    )
    assert cosine(texts[0], gguf_vectors["t1"]) >= TEXT_VS_GGUF
    assert cosine(texts[1], gguf_vectors["t2"]) >= TEXT_VS_GGUF
    assert cosine(images[0], gguf_vectors["i1"]) >= IMAGE_VS_GGUF
    assert cosine(images[1], gguf_vectors["i2"]) >= IMAGE_VS_GGUF


def test_a_caption_ranks_its_image_first(engine: EngineProcess, media: Path) -> None:
    paths = [
        draw(media / "c.png", "circle"),
        draw(media / "s.png", "square"),
        draw(media / "i.png", "invoice"),
    ]
    queries = read_vectors(
        engine,
        Embed(id="q", input=["a red circle", "a blue square", "an invoice with a total due"]),
    )
    images = read_vectors(engine, Embed(id="im", items=[item(("image", p)) for p in paths]))
    scores = queries @ images.T
    for row in range(len(paths)):
        assert int(np.argmax(scores[row])) == row, scores


def test_a_transcript_ranks_its_audio_first(engine: EngineProcess, media: Path) -> None:
    names = ("10s", "60s")
    if not all((BENCH / f"{n}.wav").is_file() and (BENCH / f"{n}.txt").is_file() for n in names):
        pytest.skip("the bench audio is not on this machine")
    transcripts = [(BENCH / f"{n}.txt").read_text().strip() for n in names]
    queries = read_vectors(engine, Embed(id="tq", input=transcripts))
    audio = read_vectors(
        engine,
        Embed(id="ta", items=[item(("audio", stage(media, BENCH / f"{n}.wav"))) for n in names]),
    )
    scores = queries @ audio.T
    for row in range(len(names)):
        assert int(np.argmax(scores[row])) == row, scores


def test_a_description_ranks_its_video_first(engine: EngineProcess, media: Path) -> None:
    clips = [make_clip(media / "circle.mp4", "circle"), make_clip(media / "square.mp4", "square")]
    queries = read_vectors(
        engine,
        Embed(id="vq", input=["a red circle moving across the screen", "a still blue square"]),
    )
    videos = read_vectors(engine, Embed(id="vv", items=[item(("video", c)) for c in clips]))
    scores = queries @ videos.T
    for row in range(len(clips)):
        assert int(np.argmax(scores[row])) == row, scores


def test_every_dimension_is_the_renormalised_prefix_of_the_full_vector(
    engine: EngineProcess, media: Path
) -> None:
    circle = stage(media, DATA / "circle.png")
    inputs = (
        Embed(id="f", input=["quarterly invoice"]),
        Embed(id="fi", items=[item(("image", circle))]),
    )
    for op in inputs:
        full = read_vectors(engine, op)[0]
        for dimension in (64, 128, SHORT, 512):
            cut = read_vectors(engine, msgspec.structs.replace(op, id="c", dimensions=dimension))[0]
            prefix = full[:dimension] / np.linalg.norm(full[:dimension])
            assert abs(float(np.linalg.norm(cut)) - 1.0) < UNIT_TOLERANCE
            assert float(np.max(np.abs(cut - prefix))) < PREFIX_TOLERANCE


def test_a_batch_gives_the_vectors_of_the_singles(engine: EngineProcess, media: Path) -> None:
    circle = stage(media, DATA / "circle.png")
    clip = stage(media, DATA / "moving.mp4")
    items = [
        item("a red circle"),
        item(("image", circle)),
        item(("video", clip)),
        item("a much longer sentence about quarterly invoices, totals and the harbor market"),
        item(("image", circle), "a red circle"),
    ]
    together = read_vectors(engine, Embed(id="b", items=items))
    for index, one in enumerate(items):
        alone = read_vectors(engine, Embed(id=f"s{index}", items=[one]))[0]
        assert cosine(together[index], alone) >= BATCH_VS_SINGLE


def test_text_in_items_equals_the_same_text_in_input(engine: EngineProcess) -> None:
    plain = read_vectors(engine, Embed(id="p", input=["a red circle"]))[0]
    wrapped = read_vectors(engine, Embed(id="w", items=[item("a red circle")]))[0]
    assert cosine(plain, wrapped) >= BATCH_VS_SINGLE


def test_refusals_are_request_errors_not_crashes(engine: EngineProcess, media: Path) -> None:
    circle = stage(media, DATA / "circle.png")
    clip = stage(media, DATA / "moving.mp4")
    junk = media / "junk.mp4"
    junk.write_bytes(b"not a video at all, just text")
    long_audio = BENCH / "10min.wav"
    cases: list[tuple[str, Embed, str]] = [
        (
            "mix",
            Embed(id="e1", items=[item(("image", circle), ("video", clip))]),
            "unsupported_feature",
        ),
        (
            "two videos",
            Embed(id="e2", items=[item(("video", clip), ("video", clip))]),
            "unsupported_feature",
        ),
        ("not a video", Embed(id="e3", items=[item(("video", str(junk)))]), "unsupported_media"),
        ("dimension", Embed(id="e4", input=["x"], dimensions=100), "invalid_request"),
        ("instruction", Embed(id="e5", input=["x"], instruction="y"), "unsupported_feature"),
        ("placeholder", Embed(id="e6", input=["<|image_pad|>"]), "invalid_request"),
    ]
    if long_audio.is_file():
        staged = stage(media, long_audio)
        cases.append(
            ("ten minutes", Embed(id="e7", items=[item(("audio", staged))]), "audio_too_long")
        )
    for name, op, code in cases:
        assert read_error(engine, op).code == code, name
    assert read_vectors(engine, Embed(id="ok", input=["still alive"])).shape == (1, 1024)


def test_the_loaded_model_runs_in_inference_mode() -> None:
    """Training mode sends the fused GatedDeltaNet through its slow ops loop (5x slower)."""
    if not ENABLED or not (FOLDER / "model.safetensors").is_file():
        pytest.skip("needs SILICA_TEST_MODAL=1 and the WeMM-Embedding-Omni safetensors folder")
    from silica_engine.modalities.omni.model import OmniModel  # noqa: PLC0415 - loads MLX

    model = OmniModel(FOLDER)
    bodies = [model.bodies.compact, *([model.bodies.half] if model.bodies.half else [])]
    for body in [*bodies, model.visual, model.audio]:
        assert not any(module.training for _, module in body.named_modules())

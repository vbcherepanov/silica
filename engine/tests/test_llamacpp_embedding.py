"""GGUF embeddings: prompts, pooling, capabilities, detection and the service over a fake server."""

# ruff: noqa: PT018 - compound asserts keep the table-like checks on one line

from __future__ import annotations

import base64
import io
import threading
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import pytest
from test_llamacpp import write_gguf

from silica_engine.config import EngineConfig
from silica_engine.llamacpp import gguf
from silica_engine.llamacpp.client import ServerError
from silica_engine.llamacpp.embed_entry import plan_embedding, server_arguments
from silica_engine.llamacpp.embed_service import EmbeddingService
from silica_engine.llamacpp.embedding import (
    EMBEDDING_SLOTS,
    POOLED_TEXT,
    WEMM_OMNI,
    PoolingPolicy,
    capabilities_of,
    family_of,
    pool,
    read_embedding_model,
    render,
)
from silica_engine.modalities import probe
from silica_engine.modalities.frames import (
    Embed,
    Embeddings,
    EmbedItem,
    ImagePart,
    TextPart,
)
from silica_engine.modalities.kinds import Kind, detect_kind
from silica_engine.modalities.options import ModalityOptions
from silica_engine.protocol import Cancel, RequestError

Image = pytest.importorskip("PIL.Image")

HIDDEN = 16
MARKER = "<__media__>"


def _dense(arch: str, **extra: Any) -> dict[str, Any]:
    return {
        "general.architecture": arch,
        f"{arch}.block_count": 2,
        f"{arch}.context_length": 8192,
        f"{arch}.embedding_length": HIDDEN,
        f"{arch}.attention.head_count": 2,
        f"{arch}.attention.head_count_kv": 2,
        f"{arch}.attention.key_length": 8,
        f"{arch}.attention.value_length": 8,
        **extra,
    }


WEMM = _dense("qwen35", **{"general.basename": "WeMM-Embedding-Omni", "qwen35.pooling_type": 3})
PLAIN_POOLED = _dense("bert", **{"bert.pooling_type": 1})
CHAT_ONLY = _dense("qwen3")


def text_item(*texts: str, system: str | None = None) -> EmbedItem:
    return EmbedItem(parts=[TextPart(t) for t in texts], system=system)


# --- prompts ---------------------------------------------------------------------------------


def test_a_text_item_is_one_chatml_user_turn() -> None:
    rendered = render(text_item("  hello ", "world\n"), WEMM_OMNI, MARKER)
    assert rendered.prompt == "<|im_start|>user\nhello \nworld<|im_end|>"
    assert rendered.images == 0 and rendered.body == "hello \nworld"
    assert rendered.prefix == "<|im_start|>user\n" and rendered.suffix == "<|im_end|>"


def test_a_system_text_comes_first_in_its_own_turn() -> None:
    rendered = render(text_item("q", system=" find invoices "), WEMM_OMNI, MARKER)
    assert rendered.prompt == (
        "<|im_start|>system\nfind invoices<|im_end|>\n<|im_start|>user\nq<|im_end|>"
    )


def test_images_become_markers_and_text_follows_without_a_separator() -> None:
    item = EmbedItem(
        parts=[ImagePart("/m/a.png"), TextPart("  red circle "), ImagePart("/m/b.png")]
    )
    rendered = render(item, WEMM_OMNI, MARKER)
    assert rendered.prompt == f"<|im_start|>user{MARKER}red circle{MARKER}<|im_end|>"
    assert rendered.images == 2
    assert rendered.body is None, "an item with images is never cut"


def test_a_family_without_a_chat_turn_sends_the_text_as_it_is() -> None:
    rendered = render(text_item("plain text"), POOLED_TEXT, MARKER)
    assert rendered.prompt == "plain text" and rendered.prefix == "" and rendered.suffix == ""


# --- pooling ---------------------------------------------------------------------------------


def hidden_state(seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=HIDDEN).astype(np.float32) * 7


@pytest.mark.parametrize("policy", list(PoolingPolicy))
def test_the_full_vector_has_unit_length(policy: PoolingPolicy) -> None:
    vector = pool(hidden_state(), None, policy)
    assert vector.shape == (HIDDEN,) and abs(float(np.linalg.norm(vector)) - 1.0) < 1e-6


@pytest.mark.parametrize("policy", list(PoolingPolicy))
def test_a_shorter_vector_is_the_renormalised_prefix_of_the_full_one(
    policy: PoolingPolicy,
) -> None:
    state = hidden_state()
    full, cut = pool(state, None, policy), pool(state, 4, policy)
    expected = full[:4] / np.linalg.norm(full[:4])
    assert cut.shape == (4,)
    assert abs(float(np.linalg.norm(cut)) - 1.0) < 1e-6
    np.testing.assert_allclose(cut, expected, atol=1e-6)


def test_the_bf16_policy_rounds_the_state_before_the_first_normalisation() -> None:
    state = np.full(HIDDEN, 1.0 + 2**-10, dtype=np.float32)  # not representable in bfloat16
    rounded = pool(state, None, PoolingPolicy.BF16_FULL_THEN_FP32_MRL)
    exact = pool(state, None, PoolingPolicy.FP32_PREFIX)
    np.testing.assert_allclose(rounded, np.full(HIDDEN, HIDDEN**-0.5), atol=1e-6)
    np.testing.assert_allclose(exact, np.full(HIDDEN, HIDDEN**-0.5), atol=1e-6)
    uneven = state.copy()
    uneven[0] = 1.0 + 2**-8 + 2**-10  # rounds up to 1 + 2**-7 in bfloat16
    assert not np.allclose(
        pool(uneven, None, PoolingPolicy.BF16_FULL_THEN_FP32_MRL),
        pool(uneven, None, PoolingPolicy.FP32_PREFIX),
        atol=0,
        rtol=0,
    )


def test_a_zero_state_stays_finite() -> None:
    vector = pool(np.zeros(HIDDEN, dtype=np.float32), 4, PoolingPolicy.FP32_PREFIX)
    assert np.isfinite(vector).all()


# --- model detection and capabilities --------------------------------------------------------


def folder_with(tmp_path: Path, meta: dict[str, Any], projector: bool = False) -> Path:
    write_gguf(tmp_path / "model-Q8_0.gguf", meta)
    if projector:
        write_gguf(
            tmp_path / "mmproj.gguf",
            {
                "general.architecture": "clip",
                "clip.vision.patch_size": 16,
                "clip.vision.spatial_merge_size": 2,
            },
        )
    return tmp_path


def test_family_follows_the_header() -> None:
    assert family_of(WEMM) is WEMM_OMNI
    assert family_of({"wemm.embedding_token_id": 5}) is WEMM_OMNI
    assert family_of(PLAIN_POOLED) is POOLED_TEXT


def test_pooling_metadata_marks_an_embedding_folder(tmp_path: Path) -> None:
    folder = folder_with(tmp_path, WEMM, projector=True)
    assert gguf.is_embedding_folder(folder)
    assert detect_kind(folder) is Kind.EMBEDDING


def test_a_chat_gguf_and_a_folder_with_config_are_not_embedding_folders(tmp_path: Path) -> None:
    chat = tmp_path / "chat"
    chat.mkdir()
    write_gguf(chat / "m.gguf", CHAT_ONLY)
    assert not gguf.is_embedding_folder(chat)
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    write_gguf(mixed / "m.gguf", WEMM)
    (mixed / "config.json").write_text("{}")
    assert not gguf.is_embedding_folder(mixed)
    assert not gguf.is_embedding_folder(tmp_path / "missing")


def test_wemm_with_a_projector_takes_images_and_matryoshka_sizes(tmp_path: Path) -> None:
    model = read_embedding_model(folder_with(tmp_path, WEMM, projector=True))
    assert model.hidden_size == HIDDEN and model.pooling == "last"
    assert model.matryoshka == (), "sizes above the native width are dropped"
    assert model.projector is not None and model.projector.patch_size == 16
    caps = capabilities_of(model, ModalityOptions(), "test")["embedding"]
    assert caps["inputs"] == ["text", "image"] and caps["dimensions"] == HIDDEN
    assert caps["image"]["processor_max_pixels"] == 8192 * (16 * 2) ** 2
    assert caps["image"]["max_images"] == ModalityOptions().max_images


def test_wemm_native_width_gives_the_five_sizes(tmp_path: Path) -> None:
    meta = {**WEMM, "qwen35.embedding_length": 1024, "qwen35.attention.head_count": 2}
    model = read_embedding_model(folder_with(tmp_path, meta, projector=True))
    assert model.matryoshka == (64, 128, 256, 512, 1024) and model.min_dimensions == 64
    assert [model.allows(d) for d in (63, 64, 100, 1024, 2048)] == [False, True, False, True, False]
    caps = capabilities_of(model, ModalityOptions(), "test")
    assert caps["embedding"]["matryoshka_dimensions"] == [64, 128, 256, 512, 1024]
    assert caps["max_concurrency"] == EMBEDDING_SLOTS and caps["embedding"]["instruction"] is False


def test_without_a_projector_the_model_is_text_only(tmp_path: Path) -> None:
    model = read_embedding_model(folder_with(tmp_path, WEMM))
    caps = capabilities_of(model, ModalityOptions(), "test")["embedding"]
    assert model.projector is None and caps["inputs"] == ["text"] and "image" not in caps


def test_an_unknown_pooled_model_is_plain_text_with_a_free_dimension_range(
    tmp_path: Path,
) -> None:
    model = read_embedding_model(folder_with(tmp_path, PLAIN_POOLED))
    assert model.family is POOLED_TEXT and model.pooling == "mean"
    assert model.allows(0) is False and model.allows(1) and model.allows(HIDDEN)
    assert not model.allows(HIDDEN + 1)
    assert (
        "matryoshka_dimensions" not in capabilities_of(model, ModalityOptions(), "t")["embedding"]
    )


def test_a_chat_gguf_is_refused_as_an_embedding_model(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="do not pool"):
        read_embedding_model(folder_with(tmp_path, CHAT_ONLY))


# --- the service over a fake llama-server ----------------------------------------------------


class FakeServer:
    """Answers /v1/embeddings with a vector derived from the prompt, /tokenize by words."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: ServerError | None = None
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.lock = threading.Lock()

    def post(self, route: str, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
        del timeout
        with self.lock:
            self.calls.append((route, payload))
        if route == "/tokenize":
            words = payload["content"].split()
            return {"tokens": list(range(len(words)))}
        if route == "/detokenize":
            return {"content": " ".join(f"w{t}" for t in payload["tokens"])}
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail is not None:
            raise self.fail
        text = (
            payload["input"]
            if isinstance(payload["input"], str)
            else payload["input"]["prompt_string"]
        )
        vector = np.arange(1, HIDDEN + 1, dtype=np.float32) + len(text)
        return {
            "data": [{"embedding": vector.tolist()}],
            "usage": {"prompt_tokens": len(text.split()) + 1},
        }

    def embeddings(self) -> list[dict[str, Any]]:
        return [p for r, p in self.calls if r == "/v1/embeddings"]


class Sink:
    def __init__(self) -> None:
        self.frames: list[msgspec.Struct] = []
        self.event = threading.Event()

    def __call__(self, frame: msgspec.Struct) -> None:
        self.frames.append(frame)
        self.event.set()

    def one(self) -> msgspec.Struct:
        assert self.event.wait(5), "no frame came"
        return self.frames[-1]


def make_service(
    tmp_path: Path, meta: dict[str, Any], *, projector: bool = True, **options: Any
) -> tuple[EmbeddingService, FakeServer, Sink, Path]:
    folder = tmp_path / "model"
    folder.mkdir()
    media = tmp_path / "media"
    media.mkdir(mode=0o700)
    model = read_embedding_model(folder_with(folder, meta, projector))
    fake, sink = FakeServer(), Sink()
    service = EmbeddingService(
        client=fake,  # type: ignore[arg-type]
        emit=sink,
        model=model,
        marker=MARKER,
        options=ModalityOptions(media_dir=media, **options),
        max_waiting=2,
    )
    return service, fake, sink, media


def png(path: Path, size: int = 8) -> str:
    Image.new("RGB", (size, size), "red").save(path, format="PNG")
    return str(path.resolve())


def vectors(frame: msgspec.Struct) -> np.ndarray:
    assert isinstance(frame, Embeddings), frame
    raw = np.frombuffer(base64.b64decode(frame.data), dtype="<f4")
    return raw.reshape(frame.count, frame.dimensions)


def test_text_inputs_come_back_in_order_unit_length_and_counted(tmp_path: Path) -> None:
    service, fake, sink, _ = make_service(tmp_path, WEMM)
    service.dispatch(Embed(id="r1", input=["alpha beta", "gamma"]))
    frame = sink.one()
    rows = vectors(frame)
    assert rows.shape == (2, HIDDEN) and np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-6)
    assert not np.allclose(rows[0], rows[1])
    assert isinstance(frame, Embeddings) and frame.usage.prompt_tokens == sum(
        len(p["input"].split()) + 1 for p in fake.embeddings()
    )
    assert {p["input"] for p in fake.embeddings()} == {
        "<|im_start|>user\nalpha beta<|im_end|>",
        "<|im_start|>user\ngamma<|im_end|>",
    }
    assert service.modality_fields()["items_total"] == 2
    service.stop()


def test_dimensions_cut_and_renormalise_the_vector(tmp_path: Path) -> None:
    service, _, sink, _ = make_service(tmp_path, PLAIN_POOLED, projector=False)
    service.dispatch(Embed(id="full", input=["a b"]))
    full = vectors(sink.one())[0]
    sink.event.clear()
    service.dispatch(Embed(id="cut", input=["a b"], dimensions=4))
    assert sink.event.wait(5)
    cut = vectors(sink.frames[-1])[0]
    np.testing.assert_allclose(cut, full[:4] / np.linalg.norm(full[:4]), atol=1e-6)
    service.stop()


def test_images_go_as_marked_prompts_with_base64_data(tmp_path: Path) -> None:
    service, fake, sink, media = make_service(tmp_path, WEMM)
    path = png(media / "a.png")
    item = EmbedItem(parts=[ImagePart(path), TextPart("a red square")])
    service.dispatch(Embed(id="img", items=[item]))
    frame = sink.one()
    assert isinstance(frame, Embeddings), frame
    body = fake.embeddings()[0]["input"]
    assert body["prompt_string"] == f"<|im_start|>user{MARKER}a red square<|im_end|>"
    decoded = base64.b64decode(body["multimodal_data"][0])
    assert decoded.startswith(b"\x89PNG")
    assert service.modality_fields()["images_total"] == 1
    service.stop()


def test_webp_is_transcoded_to_png_for_llama_cpp(tmp_path: Path) -> None:
    service, fake, sink, media = make_service(tmp_path, WEMM)
    path = media / "w.webp"
    Image.new("RGB", (8, 8), "blue").save(path, format="WEBP")
    service.dispatch(Embed(id="w", items=[EmbedItem(parts=[ImagePart(str(path.resolve()))])]))
    assert isinstance(sink.one(), Embeddings)
    sent = base64.b64decode(fake.embeddings()[0]["input"]["multimodal_data"][0])
    assert Image.open(io.BytesIO(sent)).format == "PNG"
    service.stop()


def refused(sink: Sink, code: str) -> None:
    frame = sink.one()
    assert isinstance(frame, RequestError) and frame.code == code, frame


@pytest.mark.parametrize(
    ("op", "code"),
    [
        (Embed(id="e", input=[]), "invalid_request"),
        (Embed(id="b", input=["a"], items=[text_item("a")]), "invalid_request"),
        (Embed(id="d", input=["a"], dimensions=99), "invalid_request"),
        (Embed(id="i", input=["a"], instruction="find"), "unsupported_feature"),
        (Embed(id="p", items=[EmbedItem(parts=[])]), "invalid_request"),
        (Embed(id="s", items=[text_item("a", system="  ")]), "invalid_request"),
        (Embed(id="w", items=[text_item("   ")]), "invalid_request"),
    ],
)
def test_bad_requests_never_reach_the_server(tmp_path: Path, op: Embed, code: str) -> None:
    service, fake, sink, _ = make_service(tmp_path, PLAIN_POOLED, projector=False)
    service.dispatch(op)
    refused(sink, code)
    assert fake.calls == []
    service.stop()


def test_images_are_refused_by_a_text_only_model(tmp_path: Path) -> None:
    service, fake, sink, media = make_service(tmp_path, PLAIN_POOLED, projector=False)
    item = EmbedItem(parts=[ImagePart(png(media / "a.png"))])
    service.dispatch(Embed(id="x", items=[item]))
    refused(sink, "unsupported_feature")
    assert fake.calls == []
    service.stop()


def test_image_paths_outside_the_media_dir_and_non_images_are_refused(tmp_path: Path) -> None:
    service, fake, sink, media = make_service(tmp_path, WEMM)
    outside = tmp_path / "outside.png"
    png(outside)
    service.dispatch(Embed(id="o", items=[EmbedItem(parts=[ImagePart(str(outside))])]))
    assert isinstance(sink.one(), RequestError)
    sink.event.clear()
    junk = media / "junk.png"
    junk.write_bytes(b"not an image at all")
    service.dispatch(Embed(id="j", items=[EmbedItem(parts=[ImagePart(str(junk.resolve()))])]))
    assert sink.event.wait(5) and isinstance(sink.frames[-1], RequestError)
    assert fake.calls == []
    service.stop()


def test_too_many_items_and_images_per_item_are_refused(tmp_path: Path) -> None:
    service, fake, sink, media = make_service(tmp_path, WEMM, max_batch=2, max_images=1)
    service.dispatch(Embed(id="n", input=["a", "b", "c"]))
    refused(sink, "too_many_items")
    sink.event.clear()
    path = png(media / "a.png")
    two = EmbedItem(parts=[ImagePart(path), ImagePart(path)])
    service.dispatch(Embed(id="m", items=[two]))
    assert sink.event.wait(5)
    assert isinstance(sink.frames[-1], RequestError) and sink.frames[-1].code == "too_many_images"
    assert fake.calls == []
    service.stop()


def test_an_oversize_text_is_cut_only_when_truncate_is_set(tmp_path: Path) -> None:
    service, fake, sink, _ = make_service(tmp_path, WEMM, max_input_tokens=8)
    long_text = " ".join(f"w{i}" for i in range(30))
    service.dispatch(Embed(id="t", input=[long_text], truncate=True))
    assert isinstance(sink.one(), Embeddings)
    sent = fake.embeddings()[-1]["input"]
    assert sent.startswith("<|im_start|>user\n") and sent.endswith("<|im_end|>")
    assert len(sent.split()) < len(long_text.split())
    service.stop()


def test_a_context_overflow_from_the_server_is_input_too_long(tmp_path: Path) -> None:
    service, fake, sink, _ = make_service(tmp_path, WEMM)
    fake.fail = ServerError(400, "too long", "exceed_context_size_error")
    service.dispatch(Embed(id="l", input=["a"]))
    refused(sink, "input_too_long")
    service.stop()


def test_a_server_failure_becomes_a_request_error_and_the_counters_settle(
    tmp_path: Path,
) -> None:
    service, fake, sink, _ = make_service(tmp_path, WEMM)
    fake.fail = ServerError(503, "busy", "unavailable")
    service.dispatch(Embed(id="f", input=["a"]))
    refused(sink, "overloaded")
    assert service.running() == 0
    service.stop()


def test_cancel_stops_a_request_that_is_waiting_on_the_server(tmp_path: Path) -> None:
    service, fake, sink, _ = make_service(tmp_path, WEMM)
    fake.gate = threading.Event()
    service.dispatch(Embed(id="c", input=["a"]))
    assert fake.entered.wait(5)
    service.dispatch(Cancel(id="c"))
    fake.gate.set()
    frame = sink.one()
    assert type(frame).__name__ == "Cancelled", frame
    service.stop()


# --- server arguments and the probe ----------------------------------------------------------


def test_the_server_gets_one_token_of_headroom_per_slot_and_the_projector(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    model = read_embedding_model(folder_with(folder, WEMM, projector=True))
    plan = plan_embedding(model, EngineConfig(model=folder, socket=tmp_path / "e.sock"))
    args = server_arguments(Path("/bin/llama-server"), model, tmp_path / "s.sock", plan)
    flags = {a: args[i + 1] for i, a in enumerate(args[:-1]) if a.startswith("--")}
    per_slot = ModalityOptions().max_input_tokens
    assert flags["--kv-unified-per-slot"] == str(per_slot + 1)
    assert flags["--batch-size"] == flags["--ubatch-size"] == str(per_slot)
    assert flags["--parallel"] == str(EMBEDDING_SLOTS)
    assert flags["--pooling"] == "last" and flags["--embd-normalize"] == "-1"
    assert flags["--host"].endswith(".sock") and flags["--mmproj"].endswith("mmproj.gguf")
    assert (flags["--image-min-tokens"], flags["--image-max-tokens"]) == ("64", "8192")


def test_the_probe_reports_the_model_and_counts_the_vision_encoder(tmp_path: Path) -> None:
    exe = tmp_path / "llama-server"
    exe.write_text("#!/bin/sh\necho 'version: 1.1.1 (build 12977)'\n")
    exe.chmod(0o755)
    with_images = tmp_path / "with"
    with_images.mkdir()
    folder_with(with_images, WEMM, projector=True)
    text_only = tmp_path / "text"
    text_only.mkdir()
    folder_with(text_only, WEMM)
    options = ModalityOptions(llama_server=exe)
    full = probe.probe_model(with_images, options)
    plain = probe.probe_model(text_only, options)
    assert full.supported and full.kind is Kind.EMBEDDING, full.reason
    assert full.capabilities["embedding"]["inputs"] == ["text", "image"]
    assert plain.capabilities["embedding"]["inputs"] == ["text"]
    patches = 8192 * 4
    assert full.scratch_bytes - plain.scratch_bytes == (
        EMBEDDING_SLOTS * patches * probe.LLAMA_IMAGE_PATCH_BYTES
    )

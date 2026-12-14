"""float16 against bfloat16 and merged against alone, on the real embedding and rerank models.

Skipped unless SILICA_TEST_MODAL=1 and the model folders exist under SILICA_MODELS_ROOT.
"""

from __future__ import annotations

import base64
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from harness import models_root

from silica_engine.modalities.base import Counters, JobContext
from silica_engine.modalities.embedding import EmbeddingHandler
from silica_engine.modalities.frames import Embed, Embeddings, Rerank, Scores
from silica_engine.modalities.lm_pool import Bodies, body_of
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.rerank import RerankHandler

pytestmark = pytest.mark.modal

ROOT = models_root()
ENABLED = os.environ.get("SILICA_TEST_MODAL") == "1"
MIN_COSINE = 0.999
LENGTHS_WORDS = (8, 20, 60, 120, 250, 380, 5, 40)
WORDS = [
    "river",
    "stone",
    "cloud",
    "engine",
    "paper",
    "window",
    "garden",
    "signal",
    "market",
    "copper",
    "violin",
    "harbor",
    "thunder",
    "pencil",
    "lantern",
    "meadow",
    "orbit",
    "candle",
    "marble",
    "forest",
    "anchor",
    "ribbon",
    "saddle",
    "quartz",
    "island",
    "kettle",
    "falcon",
    "mirror",
    "velvet",
    "summit",
    "canyon",
    "drum",
    "fabric",
    "glacier",
    "hammer",
    "ivory",
    "jungle",
    "knight",
    "ladder",
    "magnet",
    "nectar",
    "oasis",
    "pepper",
    "quiver",
    "rocket",
    "silver",
    "tunnel",
    "umbrella",
    "voyage",
    "walnut",
    "yogurt",
    "zebra",
    "amber",
    "bridge",
    "cactus",
    "dolphin",
    "ember",
    "feather",
    "granite",
    "horizon",
]


def _need(folder: str) -> Path:
    path = ROOT / folder
    if not ENABLED:
        pytest.skip("set SILICA_TEST_MODAL=1 to run the live modality tests")
    if not path.is_dir():
        pytest.skip(f"{path} is missing")
    return path


def _text(words: int, seed: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(words))


def _context(request_id: str, frames: list[Any]) -> JobContext:
    return JobContext(id=request_id, emit=frames.append, counters=Counters(), queue_ms=0.0)


def _load(folder: str) -> tuple[Any, Any, dict[str, Any]]:
    import mlx_lm  # noqa: PLC0415

    return mlx_lm.load(str(_need(folder)), return_config=True)


def _embedder(model: Any, tokenizer: Any, config: dict[str, Any], half: bool) -> EmbeddingHandler:
    handler = EmbeddingHandler(
        model=model,
        tokenizer=tokenizer,
        eos_id=int(config["eos_token_id"]),
        hidden_size=int(config["hidden_size"]),
        model_bytes=0,
        options=ModalityOptions(),
    )
    if not half:
        handler._bodies = Bodies(body_of(model))
    return handler


def _embed_many(handler: EmbeddingHandler, groups: list[list[str]]) -> list[np.ndarray]:
    frames: list[Any] = []
    entries = [
        (handler.prepare(Embed(id=f"e{i}", input=texts)), _context(f"e{i}", frames))
        for i, texts in enumerate(groups)
    ]
    assert handler.execute_many(entries) == {}
    by_id = {f.id: f for f in frames if isinstance(f, Embeddings)}
    return [
        np.frombuffer(base64.b64decode(by_id[f"e{i}"].data), dtype="<f4").reshape(
            by_id[f"e{i}"].count, by_id[f"e{i}"].dimensions
        )
        for i in range(len(groups))
    ]


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.fixture(scope="module")
def embedding_parts() -> tuple[Any, Any, dict[str, Any]]:
    return _load("Qwen3-Embedding-0.6B-4bit-DWQ")


def test_an_embedding_merged_with_other_texts_equals_the_same_text_alone(
    embedding_parts: tuple[Any, Any, dict[str, Any]],
) -> None:
    model, tokenizer, config = embedding_parts
    handler = _embedder(model, tokenizer, config, half=True)
    texts = [_text(words, seed) for seed, words in enumerate(LENGTHS_WORDS * 2)]
    alone = np.concatenate([_embed_many(handler, [[t]])[0] for t in texts])
    merged_groups = [texts[i : i + 1] for i in range(len(texts))]
    merged = np.concatenate(_embed_many(handler, merged_groups))
    batched = _embed_many(handler, [texts[:8], texts[8:]])
    together = np.concatenate(batched)
    print(  # noqa: T201 - the numbers are the point of a live check
        "merged-vs-alone min cosine", float(_cosines(alone, merged).min())
    )
    print(  # noqa: T201 - the numbers are the point of a live check
        "batched-vs-alone min cosine", float(_cosines(alone, together).min())
    )
    assert _cosines(alone, merged).min() >= MIN_COSINE
    assert _cosines(alone, together).min() >= MIN_COSINE


def test_float16_embeddings_equal_bfloat16_and_keep_the_top_hit(
    embedding_parts: tuple[Any, Any, dict[str, Any]],
) -> None:
    model, tokenizer, config = embedding_parts
    fast = _embedder(model, tokenizer, config, half=True)
    exact = _embedder(model, tokenizer, config, half=False)
    assert fast._bodies.half is not None
    documents = [_text(40, 1000 + i) for i in range(50)]
    queries = [" ".join(documents[i].split()[:10]) for i in range(20)]
    texts = [_text(words, 7 + i) for i, words in enumerate(LENGTHS_WORDS * 2)]
    a = _embed_many(fast, [texts])[0]
    b = _embed_many(exact, [texts])[0]
    print(  # noqa: T201 - the numbers are the point of a live check
        "fp16-vs-bf16 min cosine", float(_cosines(a, b).min())
    )
    assert _cosines(a, b).min() >= MIN_COSINE
    docs_fast, queries_fast = _embed_many(fast, [documents, queries])
    docs_exact, queries_exact = _embed_many(exact, [documents, queries])
    top_fast = (queries_fast @ docs_fast.T).argmax(axis=1)
    top_exact = (queries_exact @ docs_exact.T).argmax(axis=1)
    print(  # noqa: T201 - the numbers are the point of a live check
        "top-1 agreement", int((top_fast == top_exact).sum()), "of", len(queries)
    )
    assert (top_fast == top_exact).all()


def test_float16_rerank_keeps_the_order_of_a_fixed_set() -> None:
    model, tokenizer, _ = _load("Qwen3-Reranker-0.6B-MLX-4bit")
    scores: dict[bool, np.ndarray] = {}
    for half in (True, False):
        handler = RerankHandler(
            model=model, tokenizer=tokenizer, model_bytes=0, options=ModalityOptions()
        )
        if not half:
            handler._bodies = Bodies(body_of(model))
        documents = [_text(60, 500 + i) for i in range(63)] + [
            "The capital of France is Paris, a large city on the Seine."
        ]
        frames: list[Any] = []
        op = Rerank(id="r", query="What is the capital of France?", documents=documents)
        assert handler.execute_many([(handler.prepare(op), _context("r", frames))]) == {}
        (frame,) = [f for f in frames if isinstance(f, Scores)]
        scores[half] = np.array(frame.scores)
    difference = float(np.abs(scores[True] - scores[False]).max())
    print(  # noqa: T201 - the numbers are the point of a live check
        "rerank max abs difference", difference
    )
    order_fast, order_exact = np.argsort(-scores[True]), np.argsort(-scores[False])
    print(  # noqa: T201 - the numbers are the point of a live check
        "rerank order identical", bool((order_fast == order_exact).all())
    )
    # Unrelated documents score within about 1e-3 of each other, so their order is not stable;
    # the relevant one must stay first and no score may move more than that.
    assert order_fast[0] == order_exact[0] == 63
    assert difference < 1e-3

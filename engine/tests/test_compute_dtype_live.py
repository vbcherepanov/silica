"""float16 must not overflow on the models the benchmarks run: no inf or NaN in the logits of a
prompt, for six prompts per model. Needs the real models; skipped where they are missing."""

from __future__ import annotations

import mlx.core as mx
import pytest
from harness import models_root
from PIL import Image, ImageDraw

from silica_engine import compute_dtype

MODELS = models_root()
TEXT_MODELS = ("Qwen3-8B-4bit-mlx", "Qwen3.6-35B-A3B-5bit")
VISION_MODEL = "Qwen3-VL-4B-Instruct-4bit"
PROMPTS = (
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Translate to French: the library closes at nine tonight.",
    "List five prime numbers greater than one hundred and say how you found them.",
    "Summarise the plot of a story about a lighthouse keeper who finds a message in a bottle.",
    "What is 17 times 23? Show the steps.",
)
pytestmark = pytest.mark.skipif(not MODELS.is_dir(), reason="no model folder")


def _finite(logits: mx.array) -> bool:
    return bool(mx.isfinite(logits).all().item())


@pytest.mark.parametrize("name", TEXT_MODELS)
def test_text_logits_stay_finite_in_float16(name: str) -> None:
    folder = MODELS / name
    if not folder.is_dir():
        pytest.skip(f"{folder} is missing")
    from mlx_lm.utils import load_model, load_tokenizer  # noqa: PLC0415

    model, _ = load_model(folder, False)
    tokenizer = load_tokenizer(folder)
    assert compute_dtype.apply(model, compute_dtype.FLOAT16, "text") == compute_dtype.FLOAT16
    for prompt in PROMPTS:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        logits = model(mx.array([ids]))
        assert logits.dtype == mx.float16
        assert _finite(logits), prompt


def _picture(kind: int) -> Image.Image:
    image = Image.new("RGB", (448, 448), (30 * kind, 200 - 20 * kind, 90 + 15 * kind))
    draw = ImageDraw.Draw(image)
    for step in range(12):
        offset = 30 * step
        draw.rectangle(
            [offset, offset // 2, offset + 120, offset + 90], fill=(255 - 20 * step, 20 * step, 128)
        )
    return image


def test_vision_logits_stay_finite_in_float16() -> None:
    folder = MODELS / VISION_MODEL
    if not folder.is_dir():
        pytest.skip(f"{folder} is missing")
    from mlx_vlm import load, stream_generate  # noqa: PLC0415

    model, processor = load(str(folder))
    assert compute_dtype.apply(model, compute_dtype.FLOAT16, "vision") == compute_dtype.FLOAT16
    for index, prompt in enumerate(PROMPTS):
        image = [_picture(index)] if index < 3 else None
        content = ([{"type": "image"}] if image else []) + [{"type": "text", "text": prompt}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        first = next(iter(stream_generate(model, processor, text, image=image, max_tokens=1)))
        assert _finite(first.logprobs), prompt

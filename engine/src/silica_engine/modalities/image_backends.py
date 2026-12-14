"""Diffusion backends. FLUX through mflux, which reads its own quantised folder layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from silica_engine.modalities.capabilities import GPU, MLX
from silica_engine.modalities.image import ImageFeatures, StepCallback

FLUX_SIDE_MULTIPLE: Final = 16
SCHNELL_STEPS: Final = 4
SCHNELL_MAX_STEPS: Final = 12
DEV_STEPS: Final = 20
DEV_MAX_STEPS: Final = 60
DEV_GUIDANCE: Final = 3.5
WARM_UP_SIDE: Final = 256
WARM_UP_SEED: Final = 0


def flux_variant(model_dir: Path) -> str:
    """`schnell` or `dev`, from the model card's base model or else the folder name."""
    try:
        readme = (model_dir / "README.md").read_text(errors="replace")[:4096].lower()
    except OSError:
        readme = ""
    text = f"{model_dir.name.lower()} {readme}"
    return "schnell" if "schnell" in text or "dev" not in text else "dev"


def flux_features(variant: str) -> ImageFeatures:
    schnell = variant == "schnell"
    return ImageFeatures(
        name=MLX,
        device=GPU,
        side_multiple=FLUX_SIDE_MULTIPLE,
        default_steps=SCHNELL_STEPS if schnell else DEV_STEPS,
        max_steps=SCHNELL_MAX_STEPS if schnell else DEV_MAX_STEPS,
        guidance=not schnell,
        negative_prompt=False,
        default_guidance=0.0 if schnell else DEV_GUIDANCE,
    )


def is_flux_folder(model_dir: Path) -> bool:
    """mflux layout: transformer, text encoders and VAE as separate directories of shards."""
    names = ("transformer", "text_encoder", "text_encoder_2", "vae", "tokenizer", "tokenizer_2")
    return all((model_dir / name).is_dir() for name in names)


def quantization_bits(model_dir: Path) -> int | None:
    """The `quantization_level` the folder was saved with, read from its config or None."""
    try:
        raw = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None
    bits = raw.get("quantization_config", {}).get("bits") if isinstance(raw, dict) else None
    return int(bits) if isinstance(bits, int) else None


class MfluxBackend:
    """FLUX.1 through mflux; the weights stay quantised exactly as the folder holds them."""

    def __init__(self, model: Any, variant: str) -> None:
        self._model = model
        self.features = flux_features(variant)

    def warm_up(self) -> None:
        self.generate(
            prompt="warm up",
            negative_prompt=None,
            width=WARM_UP_SIDE,
            height=WARM_UP_SIDE,
            steps=1,
            guidance=self.features.default_guidance,
            seed=WARM_UP_SEED,
            on_step=lambda step, steps: None,
        )

    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str | None,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: int,
        on_step: StepCallback,
    ) -> Any:
        step_hook = _StepHook(on_step, steps)
        self._model.callbacks.register(step_hook)
        try:
            result = self._model.generate_image(
                seed=seed,
                prompt=prompt,
                num_inference_steps=steps,
                height=height,
                width=width,
                guidance=guidance,
            )
        finally:
            self._model.callbacks.in_loop.remove(step_hook)
        return result.image


class _StepHook:
    """mflux in-loop callback: one call per finished denoising step."""

    def __init__(self, on_step: StepCallback, steps: int) -> None:
        self._on_step = on_step
        self._steps = steps

    def call_in_loop(self, t: int, **_: Any) -> None:
        self._on_step(t + 1, self._steps)

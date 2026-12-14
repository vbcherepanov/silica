"""Text to image: validate the request, run a diffusion backend step by step, write PNG files."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final, Protocol

from silica_engine.modalities.base import Description, JobContext, Prepared
from silica_engine.modalities.capabilities import image_capabilities
from silica_engine.modalities.errors import InvalidRequest, TooManyItems, UnsupportedFeature
from silica_engine.modalities.frames import (
    Cancelled,
    ComputeTiming,
    GenerateImage,
    ImageFile,
    ImageProgress,
    Images,
)
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions

FORMAT_PNG: Final = "png"
MAX_PROMPT_CHARS: Final = 8000
SEED_BITS: Final = 31
StepCallback = Callable[[int, int], None]


@dataclass(frozen=True, slots=True)
class ImageFeatures:
    name: str
    device: str
    side_multiple: int
    default_steps: int
    max_steps: int
    guidance: bool
    negative_prompt: bool
    default_guidance: float


class ImageBackend(Protocol):
    features: ImageFeatures

    def warm_up(self) -> None: ...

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
        """One PIL image. `on_step(step, steps)` is called after every denoising step and
        may raise to stop the generation."""
        ...


@dataclass(frozen=True, slots=True)
class ImageJob:
    prompt: str
    negative_prompt: str | None
    width: int
    height: int
    steps: int
    guidance: float
    seed: int
    n: int


class ImageHandler:
    kind: ClassVar[Kind] = Kind.IMAGE
    ops: ClassVar[tuple[type, ...]] = (GenerateImage,)

    def __init__(
        self,
        *,
        backend: ImageBackend,
        media: MediaDir,
        options: ModalityOptions,
        model_bytes: int,
    ) -> None:
        self._backend = backend
        self._media = media
        self._options = options
        self._model_bytes = model_bytes

    def describe(self) -> Description:
        f = self._backend.features
        return Description(
            model_bytes=self._model_bytes,
            capabilities=image_capabilities(
                options=self._options,
                side_multiple=f.side_multiple,
                default_steps=f.default_steps,
                max_steps=f.max_steps,
                guidance=f.guidance,
                negative_prompt=f.negative_prompt,
                backend=f.name,
                device=f.device,
            ),
        )

    def warm_up(self) -> None:
        self._backend.warm_up()

    def prepare(self, op: GenerateImage) -> Prepared[ImageJob]:
        f = self._backend.features
        o = self._options
        prompt = op.prompt.strip()
        if not prompt:
            raise InvalidRequest("prompt is empty")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise InvalidRequest(f"prompt is longer than {MAX_PROMPT_CHARS} characters")
        if op.format != FORMAT_PNG:
            raise InvalidRequest(f"format must be {FORMAT_PNG!r}")
        if op.negative_prompt and not f.negative_prompt:
            raise UnsupportedFeature("this model does not take a negative prompt")
        if op.guidance is not None and not f.guidance:
            raise UnsupportedFeature("this model does not use guidance")
        if not 1 <= op.n <= o.max_gen_images:
            raise TooManyItems(f"n must be within 1..{o.max_gen_images}")
        width = op.width if op.width is not None else o.default_image_side
        height = op.height if op.height is not None else o.default_image_side
        for name, side in (("width", width), ("height", height)):
            if not o.min_image_side <= side <= o.max_image_side or side % f.side_multiple:
                raise InvalidRequest(
                    f"{name} must be a multiple of {f.side_multiple} within "
                    f"{o.min_image_side}..{o.max_image_side}"
                )
        if width * height > o.max_gen_pixels:
            raise InvalidRequest(f"width x height must not exceed {o.max_gen_pixels} pixels")
        steps = op.steps if op.steps is not None else f.default_steps
        if not 1 <= steps <= f.max_steps:
            raise InvalidRequest(f"steps must be within 1..{f.max_steps}")
        seed = op.seed if op.seed is not None else secrets.randbits(SEED_BITS)
        job = ImageJob(
            prompt=prompt,
            negative_prompt=op.negative_prompt or None,
            width=width,
            height=height,
            steps=steps,
            guidance=op.guidance if op.guidance is not None else f.default_guidance,
            seed=seed,
            n=op.n,
        )
        return Prepared(id=op.id, data=job)

    def execute(self, job: Prepared[ImageJob], ctx: JobContext) -> None:
        request = job.data
        files: list[ImageFile] = []
        for index in range(request.n):
            ctx.checkpoint()
            seed = request.seed + index

            def on_step(step: int, steps: int, index: int = index) -> None:
                ctx.checkpoint()
                ctx.counters.steps += 1
                ctx.emit(ImageProgress(id=job.id, image=index, step=step, steps=steps))

            image = self._backend.generate(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                width=request.width,
                height=request.height,
                steps=request.steps,
                guidance=request.guidance,
                seed=seed,
                on_step=on_step,
            )
            files.append(self._write(image, seed, ctx))
            ctx.counters.items += 1
            ctx.counters.images += 1
        ctx.emit(
            Images(
                id=job.id,
                images=files,
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=ctx.elapsed_ms()),
            )
        )
        # Announced: from here on the gateway owns the files. Until now a cancel or a failure
        # on a later image leaves them tracked, and the runtime deletes them.
        for file in files:
            ctx.release_output(Path(file.path))

    def _write(self, image: Any, seed: int, ctx: JobContext) -> ImageFile:
        path, fd = self._media.create_output(".png")
        ctx.track_output(path)
        with os.fdopen(fd, "wb") as handle:
            image.save(handle, format="PNG")
        return ImageFile(
            path=str(path),
            width=int(image.width),
            height=int(image.height),
            seed=seed,
            bytes=path.stat().st_size,
        )

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)

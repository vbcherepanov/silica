"""Embeddings of text, images, video and audio by the checkpoint's own MLX model.

Requests are validated and turned into token sequences on the reader thread; the GPU thread
merges the sequences of every queued request, plans length-bucketed batches over them and runs
each batch as one forward pass, whatever mix of media it holds.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import numpy as np

from silica_engine.modalities.base import (
    Description,
    JobCancelled,
    JobContext,
    MergePolicy,
    Prepared,
)
from silica_engine.modalities.capabilities import (
    BATCH_TOKEN_BUDGET,
    IMAGE_FORMATS,
    MERGE_TOKEN_CAP,
)
from silica_engine.modalities.errors import (
    AudioTooLarge,
    AudioTooLong,
    ImageTooLarge,
    InputTooLong,
    InvalidMedia,
    InvalidRequest,
    TooManyImages,
    TooManyItems,
    UnsupportedFeature,
    VideoTooLarge,
)
from silica_engine.modalities.frames import (
    AudioPart as WireAudio,
)
from silica_engine.modalities.frames import (
    Cancelled,
    ComputeTiming,
    Embed,
    Embeddings,
    EmbedItem,
    PromptUsage,
)
from silica_engine.modalities.frames import (
    ImagePart as WireImage,
)
from silica_engine.modalities.frames import (
    TextPart as WireText,
)
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.lm_pool import live_batches
from silica_engine.modalities.media import (
    MediaDir,
    check_audio_bytes,
    check_image_bytes,
    check_video_bytes,
    require_format,
    sniff_audio,
    sniff_image,
    sniff_video,
)
from silica_engine.modalities.omni.capabilities import (
    VIDEO_FORMATS,
    audio_formats,
    audio_limit_seconds,
    image_token_limit,
    omni_capabilities,
)
from silica_engine.modalities.omni.media import (
    MediaSupport,
    audio_seconds,
    available_media,
    decode_audio,
    image_block,
    open_image,
    video_clip,
)
from silica_engine.modalities.omni.model import OmniModel, Pooling, pool
from silica_engine.modalities.omni.prompt import (
    AudioPart,
    ImagePart,
    OmniInput,
    OmniSequence,
    Part,
    PromptBuilder,
    TextPart,
    VideoPart,
)
from silica_engine.modalities.options import ModalityOptions

TRUNCATE_ROUNDS: Final = 4


@dataclass(frozen=True, slots=True)
class OmniJob:
    sequences: list[OmniSequence]
    dimensions: int | None
    images: int
    audio_seconds: float


class OmniEmbeddingHandler:
    kind: ClassVar[Kind] = Kind.EMBEDDING
    ops: ClassVar[tuple[type, ...]] = (Embed,)

    def __init__(
        self,
        *,
        model: OmniModel,
        tokenizer: Any,
        media: MediaDir | None,
        options: ModalityOptions,
        model_bytes: int,
        support: MediaSupport | None = None,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._media = media
        self._options = options
        self._config = model.config
        self._support = support or available_media()
        self._model_bytes = model_bytes + model.extra_bytes
        self._builder = PromptBuilder(tokenizer, model.config)

    # --- handler protocol --------------------------------------------------------------------

    def describe(self) -> Description:
        return Description(
            model_bytes=self._model_bytes,
            max_model_len=self._options.max_input_tokens,
            vocab_size=self._tokenizer.get_vocab_size(),
            capabilities=omni_capabilities(self._config, self._options, self._support),
        )

    def warm_up(self) -> None:
        self._model.warm_up()

    @property
    def merge_policy(self) -> MergePolicy:
        return MergePolicy(
            max_items=self._options.max_batch,
            max_tokens=MERGE_TOKEN_CAP,
            wait_s=self._options.merge_wait_ms / 1000.0,
        )

    def size(self, job: Prepared[OmniJob]) -> tuple[int, int]:
        sequences = job.data.sequences
        return len(sequences), sum(len(s) for s in sequences)

    def cancelled(self, job: Prepared[Any]) -> Cancelled:
        return Cancelled(id=job.id)

    # --- validation --------------------------------------------------------------------------

    def prepare(self, op: Embed) -> Prepared[OmniJob]:
        if op.items is not None and op.input:
            raise InvalidRequest("send input or items, not both")
        if op.instruction is not None:
            raise UnsupportedFeature("this model does not take an instruction")
        items = (
            op.items if op.items is not None else [EmbedItem(parts=[WireText(t)]) for t in op.input]
        )
        if not items:
            raise InvalidRequest("input must be a non-empty list")
        if len(items) > self._options.max_batch:
            raise TooManyItems(
                f"{len(items)} inputs exceed the batch limit of {self._options.max_batch}"
            )
        if op.dimensions is not None and op.dimensions not in self._config.matryoshka:
            raise InvalidRequest(f"dimensions must be one of {list(self._config.matryoshka)}")
        inputs = [self._input(index, item) for index, item in enumerate(items)]
        sequences = [self._sequence(index, i, op.truncate) for index, i in enumerate(inputs)]
        images = sum(len(s.images) for s in sequences)
        seconds = sum(
            audio_seconds(p.samples) for i in inputs for p in i.parts if isinstance(p, AudioPart)
        )
        return Prepared(id=op.id, data=OmniJob(sequences, op.dimensions, images, seconds))

    def _input(self, index: int, item: EmbedItem) -> OmniInput:
        if not item.parts:
            raise InvalidRequest(f"input[{index}] has no parts")
        if item.system is not None and not item.system.strip():
            raise InvalidRequest(f"input[{index}] has an empty system text")
        parts: list[Part] = []
        kinds: set[str] = set()
        images = 0
        for part in item.parts:
            if isinstance(part, WireText):
                parts.append(TextPart(part.text))
            elif isinstance(part, WireImage):
                images += 1
                if images > self._options.max_images:
                    raise TooManyImages(
                        f"input[{index}] has more than {self._options.max_images} images"
                    )
                kinds.add("image")
                parts.append(ImagePart(self._image(part.path)))
            elif isinstance(part, WireAudio):
                kinds.add("audio")
                parts.append(AudioPart(self._audio(part.path)))
            else:
                kinds.add("video")
                parts.append(VideoPart(self._video(part.path)))
        if len(kinds) > 1 or sum(isinstance(p, AudioPart | VideoPart) for p in parts) > 1:
            raise UnsupportedFeature(
                f"input[{index}] mixes media: an input holds images, or one video, or one audio"
            )
        if not kinds and not any(p.text.strip() for p in parts if isinstance(p, TextPart)):
            raise InvalidRequest(f"input[{index}] is empty")
        return OmniInput(parts, item.system)

    def _sequence(self, index: int, item: OmniInput, truncate: bool) -> OmniSequence:
        limit = self._options.max_input_tokens
        sequence = self._builder.build(item)
        text_only = all(isinstance(p, TextPart) for p in item.parts)
        for _ in range(TRUNCATE_ROUNDS):
            if len(sequence) <= limit or not (truncate and text_only):
                break
            item = self._cut(item, len(sequence) - limit)
            sequence = self._builder.build(item)
        if len(sequence) > limit:
            hint = " (pass truncate to cut a text)" if text_only else ""
            raise InputTooLong(
                f"input[{index}] is {len(sequence)} tokens; the limit is {limit}{hint}"
            )
        return sequence

    def _cut(self, item: OmniInput, excess: int) -> OmniInput:
        """The text of a text-only input, with `excess` tokens fewer."""
        body = "\n".join(p.text for p in item.parts if isinstance(p, TextPart)).strip()
        ids = self._tokenizer.encode(body, add_special_tokens=False).ids
        keep = max(len(ids) - excess, 1)
        return OmniInput(
            [TextPart(self._tokenizer.decode(ids[:keep], skip_special_tokens=False))], item.system
        )

    def _image(self, raw: str) -> Any:
        if not self._support.images:
            raise UnsupportedFeature("this engine cannot decode images (extra 'vision')")
        options = self._options
        if self._media is None:
            raise UnsupportedFeature("this engine has no media directory")
        file = self._media.open_input(
            raw, too_large=ImageTooLarge, max_bytes=options.max_image_bytes
        )
        check_image_bytes(file, options.max_image_bytes)
        require_format(sniff_image(file.head), IMAGE_FORMATS)
        image = open_image(file.path)
        if image.width * image.height > options.max_image_pixels:
            raise ImageTooLarge(
                f"image is {image.width}x{image.height} pixels; "
                f"the limit is {options.max_image_pixels}"
            )
        return image_block(image, self._config, image_token_limit(self._config, options))

    def _audio(self, raw: str) -> np.ndarray:
        if not self._support.audio:
            raise UnsupportedFeature("this engine cannot decode audio (extra 'ctranslate2')")
        options = self._options
        if self._media is None:
            raise UnsupportedFeature("this engine has no media directory")
        file = self._media.open_input(
            raw, too_large=AudioTooLarge, max_bytes=options.max_audio_bytes
        )
        check_audio_bytes(file, options.max_audio_bytes)
        require_format(sniff_audio(file.head), audio_formats())
        limit = audio_limit_seconds(self._config, options)
        samples = decode_audio(file.path, limit)
        if audio_seconds(samples) > limit:
            raise AudioTooLong(f"audio is longer than the limit of {limit:g} seconds")
        return samples

    def _video(self, raw: str) -> Any:
        if not self._support.video:
            raise UnsupportedFeature(
                "this engine cannot decode video (extras 'vision', 'ctranslate2')"
            )
        options = self._options
        if self._media is None:
            raise UnsupportedFeature("this engine has no media directory")
        file = self._media.open_input(
            raw, too_large=VideoTooLarge, max_bytes=options.max_video_bytes
        )
        check_video_bytes(file, options.max_video_bytes)
        require_format(sniff_video(file.head), VIDEO_FORMATS)
        try:
            return video_clip(file.path, self._config)
        except (ValueError, OSError) as exc:
            raise InvalidMedia(f"video cannot be decoded: {exc}") from exc

    # --- execution ---------------------------------------------------------------------------

    def execute(self, job: Prepared[OmniJob], ctx: JobContext) -> None:
        failed = self.execute_many([(job, ctx)])
        if failed:
            raise failed[job.id]

    def execute_many(
        self, entries: Sequence[tuple[Prepared[OmniJob], JobContext]]
    ) -> dict[str, Exception]:
        failed: dict[str, Exception] = {}

        def dead(owner: int) -> bool:
            job, ctx = entries[owner]
            if job.id in failed:
                return True
            if ctx.cancel.is_set():
                failed[job.id] = JobCancelled()
                return True
            return False

        flat = [seq for job, _ in entries for seq in job.data.sequences]
        owners = [k for k, (job, _) in enumerate(entries) for _ in job.data.sequences]
        states = np.empty((len(flat), self._model.hidden_size), dtype=np.float32)
        for batch in live_batches(
            [len(s) for s in flat], owners, dead, self._options.max_batch, BATCH_TOKEN_BUDGET
        ):
            states[batch] = self._model.pooled([flat[i] for i in batch])
        start = 0
        for k, (job, ctx) in enumerate(entries):
            count = len(job.data.sequences)
            rows = states[start : start + count]
            start += count
            if not dead(k):
                self._answer(job, ctx, rows)
        return failed

    def _answer(self, job: Prepared[OmniJob], ctx: JobContext, rows: np.ndarray) -> None:
        dims = job.data.dimensions or self._config.dimension
        vectors = np.ascontiguousarray(
            pool(rows, Pooling(self._config.pooling_normalization, dims)), dtype="<f4"
        )
        tokens = sum(len(s) for s in job.data.sequences)
        ctx.counters.items += len(vectors)
        ctx.counters.input_tokens += tokens
        ctx.counters.images += job.data.images
        ctx.counters.audio_in_s += job.data.audio_seconds
        ctx.emit(
            Embeddings(
                id=job.id,
                count=len(vectors),
                dimensions=dims,
                data=base64.b64encode(vectors.tobytes()).decode("ascii"),
                usage=PromptUsage(prompt_tokens=tokens),
                timing=ComputeTiming(queue_ms=ctx.queue_ms, compute_ms=ctx.elapsed_ms()),
            )
        )

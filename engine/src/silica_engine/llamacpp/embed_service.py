"""Serves the `embed` op of the wire protocol from a llama-server child running `--embedding`.

An `embed` request is split into its items; every item is one HTTP call to llama-server, and the
calls of all requests share a pool as wide as the server's slots, so concurrency is real. The
reply of a request is sent once all its vectors are in.
"""

from __future__ import annotations

import base64
import http.client
import io
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import msgspec
import numpy as np
from numpy.typing import NDArray

from silica_engine import log
from silica_engine.errors import InvalidRequest, Overloaded, RequestRejected, ShuttingDown
from silica_engine.llamacpp.client import LlamaClient, ServerError
from silica_engine.llamacpp.embedding import (
    EMBEDDING_SLOTS,
    EmbeddingModel,
    Rendered,
    pool,
    render,
)
from silica_engine.llamacpp.service import CONTEXT_ERROR_KINDS, MS_PER_S, Counters
from silica_engine.modalities.base import Counters as ModalityCounters
from silica_engine.modalities.capabilities import IMAGE_FORMATS
from silica_engine.modalities.errors import (
    ImageTooLarge,
    InputTooLong,
    InvalidMedia,
    TooManyImages,
    TooManyItems,
    UnsupportedFeature,
    UnsupportedModality,
)
from silica_engine.modalities.frames import (
    MODALITY_OP_TYPES,
    AudioPart,
    Cancelled,
    ComputeTiming,
    Embed,
    Embeddings,
    EmbedItem,
    ImagePart,
    PromptUsage,
    TextPart,
    VideoPart,
)
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.media import MediaDir, check_image_bytes, require_format, sniff_image
from silica_engine.modalities.options import ModalityOptions
from silica_engine.protocol import Cancel, RequestError

EMBEDDINGS_ROUTE: Final = "/v1/embeddings"
TOKENIZE_ROUTE: Final = "/tokenize"
DETOKENIZE_ROUTE: Final = "/detokenize"
# One item is a forward pass over at most `max_input_tokens`; this only bounds a hung server.
ITEM_TIMEOUT_S: Final = 300.0
# llama.cpp reads these natively; every other accepted format is re-encoded as PNG first.
NATIVE_IMAGE_FORMATS: Final = frozenset({"png", "jpeg", "gif", "bmp"})
# Rounds of cutting a text by the excess tokens (detokenizing can shift a boundary by a token).
FIT_ROUNDS: Final = 3


class _Cancelled(Exception):
    """The request was cancelled while its items were running."""


@dataclass(frozen=True, slots=True)
class _Input:
    rendered: Rendered
    paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class _Job:
    id: str
    inputs: tuple[_Input, ...]
    dimensions: int | None
    truncate: bool


class EmbeddingService:
    def __init__(
        self,
        *,
        client: LlamaClient,
        emit: Callable[[msgspec.Struct], None],
        model: EmbeddingModel,
        marker: str,
        options: ModalityOptions,
        max_waiting: int,
    ) -> None:
        self._client = client
        self._emit = emit
        self._model = model
        self._marker = marker
        self._options = options
        self._max_waiting = max_waiting
        self._media = MediaDir(options.media_dir) if options.media_dir is not None else None
        self._pool = ThreadPoolExecutor(max_workers=EMBEDDING_SLOTS, thread_name_prefix="embed")
        self._cancels: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._stopping = False
        self.counters = Counters()
        self._totals = ModalityCounters()
        self._log = log.get("embed_service")

    @property
    def stopping(self) -> bool:
        return self._stopping

    def running(self) -> int:
        return self.counters.snapshot()[0]

    def modality_fields(self) -> dict[str, Any]:
        """The `modality` object of `stats`."""
        running, _, _ = self.counters.snapshot()
        with self._lock:
            return self._totals.fields(
                Kind.EMBEDDING, busy=running > 0, queued=max(running - EMBEDDING_SLOTS, 0)
            )

    def dispatch(self, op: msgspec.Struct) -> None:
        """Handle one op; request-level failures become `error` frames."""
        request_id = getattr(op, "id", "")
        try:
            if isinstance(op, Embed):
                self._embed(op)
            elif isinstance(op, Cancel):
                self.cancel(op.id)
            elif isinstance(op, MODALITY_OP_TYPES):
                raise UnsupportedModality(f"an embedding model does not serve {type(op).__name__}")
            else:
                raise UnsupportedModality("an embedding model does not generate text")
        except RequestRejected as rejected:
            self._reject(request_id, rejected)

    def stop(self) -> None:
        self._stopping = True
        with self._lock:
            events = list(self._cancels.values())
        for event in events:
            event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def cancel(self, request_id: str) -> None:
        with self._lock:
            event = self._cancels.get(request_id)
        if event is not None:
            event.set()

    def _reject(self, request_id: str, rejected: RequestRejected) -> None:
        with self._lock:
            self._totals.requests += 1
            self._totals.errors += 1
        self._emit(
            RequestError(
                id=request_id,
                code=rejected.code,
                status=int(rejected.status),
                message=rejected.message,
            )
        )

    # -- validation ------------------------------------------------------------------------

    def _embed(self, op: Embed) -> None:
        if self._stopping:
            raise ShuttingDown("the engine is shutting down")
        job = self._prepare(op)
        if self.counters.snapshot()[0] >= EMBEDDING_SLOTS + self._max_waiting:
            raise Overloaded(f"{self._max_waiting} requests are already waiting")
        cancel = threading.Event()
        arrived = time.monotonic()
        self.counters.begin()
        with self._lock:
            self._cancels[op.id] = cancel
        threading.Thread(
            target=self._work, args=(job, cancel, arrived), name=f"embed-{op.id[:8]}", daemon=True
        ).start()

    def _prepare(self, op: Embed) -> _Job:
        if op.items is not None and op.input:
            raise InvalidRequest("send input or items, not both")
        items = op.items if op.items is not None else [_text_item(t) for t in op.input]
        if not items:
            raise InvalidRequest("input must be a non-empty list")
        if len(items) > self._options.max_batch:
            raise TooManyItems(
                f"{len(items)} inputs exceed the batch limit of {self._options.max_batch}"
            )
        if op.instruction is not None:
            raise UnsupportedFeature("this model does not take an instruction")
        if op.dimensions is not None and not self._model.allows(op.dimensions):
            allowed = self._model.matryoshka or (
                f"{self._model.min_dimensions}..{self._model.hidden_size}"
            )
            raise InvalidRequest(f"dimensions must be one of {allowed}")
        inputs = tuple(self._input(index, item) for index, item in enumerate(items))
        return _Job(op.id, inputs, op.dimensions, op.truncate)

    def _input(self, index: int, item: EmbedItem) -> _Input:
        if not item.parts:
            raise InvalidRequest(f"input[{index}] has no parts")
        if any(isinstance(p, AudioPart | VideoPart) for p in item.parts):
            raise UnsupportedFeature("this model takes text and images only")
        paths = tuple(p.path for p in item.parts if isinstance(p, ImagePart))
        texts = [p.text for p in item.parts if isinstance(p, TextPart)]
        if not paths and not any(t.strip() for t in texts):
            raise InvalidRequest(f"input[{index}] is empty")
        if item.system is not None and not item.system.strip():
            raise InvalidRequest(f"input[{index}] has an empty system text")
        if paths and self._model.projector is None:
            raise UnsupportedFeature("this model embeds text only")
        if len(paths) > self._options.max_images:
            raise TooManyImages(
                f"input[{index}] has {len(paths)} images; the limit is {self._options.max_images}"
            )
        checked = tuple(self._check_image(raw) for raw in paths)
        return _Input(render(item, self._model.family, self._marker), checked)

    def _check_image(self, raw: str) -> Path:
        from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - optional extra

        if self._media is None:
            raise UnsupportedFeature("this engine has no media directory")
        file = self._media.open_input(
            raw, too_large=ImageTooLarge, max_bytes=self._options.max_image_bytes
        )
        check_image_bytes(file, self._options.max_image_bytes)
        require_format(sniff_image(file.head), IMAGE_FORMATS)
        try:
            with Image.open(file.path) as image:
                width, height = image.size
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise InvalidMedia(f"image cannot be read: {exc}") from exc
        if width * height > self._options.max_image_pixels:
            raise ImageTooLarge(
                f"image is {width}x{height} pixels; the limit is {self._options.max_image_pixels}"
            )
        return file.path

    # -- execution -------------------------------------------------------------------------

    def _work(self, job: _Job, cancel: threading.Event, arrived: float) -> None:
        tokens = 0
        try:
            vectors, tokens = self._run(job, cancel)
            self._answer(job, vectors, tokens, arrived)
        except _Cancelled:
            with self._lock:
                self._totals.requests += 1
                self._totals.cancelled += 1
            self._emit(Cancelled(id=job.id))
        except RequestRejected as rejected:
            self._reject(job.id, rejected)
        except ServerError as exc:
            self._reject(job.id, self._rejection(exc))
        except (OSError, http.client.HTTPException) as exc:
            self._reject(job.id, RequestRejected(f"llama-server is unreachable: {exc}"))
        except Exception as exc:  # noqa: BLE001 - one request must not end the connection
            self._log.exception("embed_failed", id=job.id)
            self._reject(job.id, RequestRejected(f"{type(exc).__name__}: {exc}"))
        finally:
            with self._lock:
                self._cancels.pop(job.id, None)
            self.counters.end(tokens, 0)

    def _run(self, job: _Job, cancel: threading.Event) -> tuple[NDArray[np.float32], int]:
        futures: list[Future[tuple[NDArray[np.float32], int]]] = [
            self._pool.submit(self._one, job, cancel, item) for item in job.inputs
        ]
        try:
            results = [future.result() for future in futures]
        except BaseException:
            cancel.set()
            for future in futures:
                future.cancel()
            raise
        if cancel.is_set():
            raise _Cancelled
        matrix = np.stack([vector for vector, _ in results])
        return matrix, sum(tokens for _, tokens in results)

    def _one(
        self, job: _Job, cancel: threading.Event, item: _Input
    ) -> tuple[NDArray[np.float32], int]:
        if cancel.is_set():
            raise _Cancelled
        prompt = item.rendered.prompt
        if job.truncate and item.rendered.body is not None:
            prompt = self._fit(item.rendered)
        body: dict[str, Any]
        if item.paths:
            body = {
                "input": {
                    "prompt_string": prompt,
                    "multimodal_data": [self._image_data(p) for p in item.paths],
                }
            }
        else:
            body = {"input": prompt}
        reply = self._client.post(EMBEDDINGS_ROUTE, body, timeout=ITEM_TIMEOUT_S)
        return self._vector(reply)

    def _vector(self, reply: dict[str, Any]) -> tuple[NDArray[np.float32], int]:
        try:
            raw = reply["data"][0]["embedding"]
            tokens = int(reply["usage"]["prompt_tokens"])
            hidden = np.asarray(raw, dtype=np.float32)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RequestRejected(f"llama-server sent an unreadable embedding: {exc!r}") from exc
        if hidden.shape != (self._model.hidden_size,) or not np.isfinite(hidden).all():
            raise RequestRejected("llama-server sent an embedding of the wrong size or with NaN")
        return hidden, tokens

    def _answer(self, job: _Job, hidden: NDArray[np.float32], tokens: int, arrived: float) -> None:
        policy = self._model.family.policy
        vectors = np.stack([pool(row, job.dimensions, policy) for row in hidden])
        data = base64.b64encode(np.ascontiguousarray(vectors, dtype="<f4").tobytes())
        compute_ms = (time.monotonic() - arrived) * MS_PER_S
        images = sum(len(i.paths) for i in job.inputs)
        with self._lock:
            totals = self._totals
            totals.requests += 1
            totals.items += len(job.inputs)
            totals.images += images
            totals.input_tokens += tokens
            totals.compute_ms += compute_ms
        self._emit(
            Embeddings(
                id=job.id,
                count=len(vectors),
                dimensions=int(vectors.shape[1]),
                data=data.decode("ascii"),
                usage=PromptUsage(prompt_tokens=tokens),
                timing=ComputeTiming(queue_ms=0.0, compute_ms=compute_ms),
            )
        )

    # -- helpers ---------------------------------------------------------------------------

    def _image_data(self, path: Path) -> str:
        """The image as base64 of a format llama.cpp reads."""
        raw = path.read_bytes()
        name = sniff_image(raw[:16])
        if name in NATIVE_IMAGE_FORMATS:
            return base64.b64encode(raw).decode("ascii")
        from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - optional extra

        try:
            with Image.open(io.BytesIO(raw)) as image:
                out = io.BytesIO()
                image.convert("RGB").save(out, format="PNG")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise InvalidMedia(f"image cannot be decoded: {exc}") from exc
        return base64.b64encode(out.getvalue()).decode("ascii")

    def _tokens(self, text: str) -> list[int]:
        reply = self._client.post(
            TOKENIZE_ROUTE, {"content": text, "add_special": True, "parse_special": True}
        )
        return [int(t) for t in reply.get("tokens", [])]

    def _fit(self, rendered: Rendered) -> str:
        """The prompt of a text-only item, with its text cut so that the prompt fits."""
        limit = self._options.max_input_tokens
        body = rendered.body or ""
        for _ in range(FIT_ROUNDS):
            prompt = f"{rendered.prefix}{body}{rendered.suffix}"
            excess = len(self._tokens(prompt)) - limit
            if excess <= 0:
                return prompt
            ids = [
                int(t)
                for t in self._client.post(
                    TOKENIZE_ROUTE,
                    {"content": body, "add_special": False, "parse_special": True},
                ).get("tokens", [])
            ]
            keep = max(len(ids) - excess, 1)
            cut = self._client.post(DETOKENIZE_ROUTE, {"tokens": ids[:keep]})
            body = str(cut.get("content", ""))
        raise InputTooLong(f"the text does not fit {limit} tokens even after cutting")

    def _rejection(self, exc: ServerError) -> RequestRejected:
        if exc.kind in CONTEXT_ERROR_KINDS:
            return InputTooLong(
                f"an input is longer than {self._options.max_input_tokens} tokens "
                "(pass truncate to cut a text)"
            )
        if exc.status == http.client.BAD_REQUEST:
            return InvalidRequest(exc.message)
        if exc.status == http.client.SERVICE_UNAVAILABLE:
            return Overloaded(exc.message)
        return RequestRejected(exc.message)


def _text_item(text: str) -> EmbedItem:
    return EmbedItem(parts=[TextPart(text)])

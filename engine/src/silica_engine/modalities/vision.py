"""Vision chat: images in `generate` messages, answered by an mlx-vlm model."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

import msgspec
from mlx_lm.generate import make_text_state_machine

from silica_engine.control_tokens import ControlTokens
from silica_engine.errors import ContextLengthExceeded, TemplateError
from silica_engine.modalities.base import (
    Description,
    JobCancelled,
    JobContext,
    MemoryInUse,
    Prepared,
    RowDone,
)
from silica_engine.modalities.capabilities import (
    IMAGE_FORMATS,
    vision_capabilities,
)
from silica_engine.modalities.capabilities import (
    VISION_DEFAULT_MAX_NEW_TOKENS as DEFAULT_MAX_NEW_TOKENS,
)
from silica_engine.modalities.errors import (
    ImageTooLarge,
    InvalidMedia,
    InvalidRequest,
    TooManyImages,
    UnsupportedFeature,
)
from silica_engine.modalities.frames import Cancelled
from silica_engine.modalities.kinds import Kind
from silica_engine.modalities.media import MediaDir, check_image_bytes, require_format, sniff_image
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.vision_backend import BatchBackend
from silica_engine.modalities.vision_batch import (
    FIN_CANCELLED,
    FIN_ERROR,
    FIN_LENGTH,
    FIN_STOP,
    BatchEngine,
    Request,
    Run,
    Tally,
    accepted,
    close,
    send,
)
from silica_engine.prompt import (
    STATE_NORMAL,
    THINKING_INSIDE,
    THINKING_NONE,
    generation_prompt,
    initial_state,
    normalize_tool_calls,
    thinking_of,
)
from silica_engine.protocol import (
    Delta,
    Detokenize,
    Generate,
    GrammarSpec,
    ResponseFormat,
    Result,
    Sampling,
    Step,
    Timing,
    Tokenize,
    Usage,
)
from silica_engine.reasoning import apply_reasoning_effort
from silica_engine.sampling import SamplerFactory
from silica_engine.textstream import CHANNEL_CONTENT, TextPipeline
from silica_engine.thinking import Budget, markers_of
from silica_engine.thinking_policy import OFF, BudgetSetting
from silica_engine.thinking_policy import resolve as resolve_budget

if TYPE_CHECKING:
    from silica_engine.guided.factory import Compiled
    from silica_engine.guided.guard import Guard
    from silica_engine.guided.lazy import Guides
    from silica_engine.offload import blocks as offload_blocks
    from silica_engine.protocol import OffloadReport

MIN_IMAGE_SIDE: Final = 32
KIND_CHAT: Final = "chat"
KIND_COMPLETION: Final = "completion"
_TEXT_PART_TYPES: Final = frozenset({"text", "input_text", "output_text"})
WHITE: Final = (255, 255, 255, 255)
_ALPHA_MODES: Final = frozenset({"RGBA", "LA", "PA", "La", "RGBa"})

StreamGenerate = Callable[..., Iterator[Any]]


@dataclass(frozen=True, slots=True)
class VisionJob:
    """A chat request (`messages`) or a text-only completion (`prompt`)."""

    messages: list[dict[str, Any]] | None
    prompt: str | list[int] | None
    image_paths: list[Path]
    tools: list[dict[str, Any]] | None
    guide: Compiled | None
    sampling: Sampling | None
    stop: list[str]
    max_tokens: int | None
    template_kwargs: dict[str, Any]
    add_generation_prompt: bool
    echo: bool
    # The setting in force (the request's, else the server's); the plan turns it into tokens.
    thinking_budget: BudgetSetting = OFF


@dataclass(frozen=True, slots=True)
class TextSide:
    """What the language model's text handling needs: an mlx-lm tokenizer wrapper (reasoning and
    tool-call markers, tool parser, streaming detokenizer), structured output, and the width of
    the logits a grammar mask must cover."""

    tokenizer: Any
    guides: Guides | None
    logits_width: int


@dataclass(frozen=True, slots=True)
class Plan:
    """A request rendered and measured, before its images are decoded."""

    prompt: str
    tokens: list[int]
    state: str
    thinking: str
    echo_text: str | None
    wanted: int
    bound: int
    # The model is fed `tokens`, not `prompt`: a completion, or a chat whose text had to be
    # encoded piece by piece to keep control tokens in it from taking effect.
    from_tokens: bool = False


class VisionHandler:
    kind: ClassVar[Kind] = Kind.VISION
    ops: ClassVar[tuple[type, ...]] = (Generate, Tokenize, Detokenize)

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        text: TextSide,
        stream_generate: StreamGenerate,
        samplers: SamplerFactory,
        media: MediaDir,
        options: ModalityOptions,
        model_bytes: int,
        max_model_len: int,
        tokens_per_image: int,
        default_template_kwargs: dict[str, Any],
        batch: BatchBackend | None = None,
        concurrency: int = 1,
        kv_bytes_per_token: int = 0,
        kv_layers: int = 0,
        thinking_budget: BudgetSetting = OFF,
        offload: offload_blocks.Installed | None = None,
        offload_report: OffloadReport | None = None,
        warm_up: Callable[[], None] | None = None,
    ) -> None:
        self._warm = warm_up
        self._thinking_budget = thinking_budget
        # The expert store of a model whose experts stay on disk, and what the ready frame says
        # of the experts either way.
        self.offload = offload
        self.offload_report = offload_report
        self._markers = markers_of(text.tokenizer)
        self._answer_markers = markers_of(text.tokenizer, with_suffix=False)
        self._model = model
        self._processor = processor
        self._tokenizer = getattr(processor, "tokenizer", processor)
        self._text = text.tokenizer
        self._control = ControlTokens(self._text)
        self._guides = text.guides
        self._machine = make_text_state_machine(text.tokenizer)
        self._stream_generate = stream_generate
        self._samplers = samplers
        self._media = media
        self._options = options
        self._model_bytes = model_bytes
        self._max_model_len = max_model_len
        self._tokens_per_image = tokens_per_image
        self._template_kwargs = default_template_kwargs
        self._concurrency = concurrency if batch is not None else 1
        self._kv_bytes_per_token = kv_bytes_per_token
        self._kv_layers = kv_layers
        # Plans of rows that did not fit the batch yet, by request id: the runtime offers such
        # a row again every turn, and rendering and tokenising it each time costs more than a
        # decode step. An entry ends when the row starts or is cancelled while it waits.
        self._waiting_plans: dict[str, Plan] = {}
        self._engine = (
            BatchEngine(
                batch,
                samplers,
                capacity=concurrency,
                kv_bytes_per_token=kv_bytes_per_token,
                prefix_share=options.vision_prefix_cache_share,
                seeded_draft=options.mtp_seeded,
            )
            if batch is not None
            else None
        )

    def warm_up(self) -> None:
        """Compile what the first request would: the MTP head's verify kernels, when it has one."""
        if self._warm is not None:
            self._warm()

    def describe(self) -> Description:
        options = self._options
        structured = self._guides.capabilities if self._guides is not None else ()
        return Description(
            model_bytes=self._model_bytes,
            max_model_len=self._max_model_len,
            vocab_size=len(self._tokenizer),
            has_chat_template=bool(getattr(self._tokenizer, "chat_template", None)),
            has_thinking=bool(self._text.has_thinking),
            has_tool_calling=bool(self._text.has_tool_calling),
            capabilities=vision_capabilities(options, structured, self._concurrency),
            max_concurrency=self._concurrency,
            kv_bytes_per_token=self._kv_bytes_per_token,
            kv_layers=self._kv_layers,
        )

    # --- reader thread -------------------------------------------------------------------------

    def prepare(self, op: Generate | Tokenize | Detokenize) -> Prepared[Any]:
        if isinstance(op, Detokenize):
            return Prepared(id=op.id, data=op)
        if isinstance(op, Tokenize):
            if op.messages is not None:
                messages, paths = self._messages(op.messages)
                if paths:
                    raise UnsupportedFeature("tokenize does not take image parts")
                return Prepared(id=op.id, data=(op, messages))
            if op.tools:
                raise InvalidRequest("tools need 'messages'")
            return Prepared(id=op.id, data=(op, None))
        return self._prepare_generate(op)

    def _prepare_generate(self, op: Generate) -> Prepared[VisionJob]:
        if op.kind not in (KIND_CHAT, KIND_COMPLETION):
            raise UnsupportedFeature("the vision kind serves chat and completion requests only")
        if op.logprobs or op.top_logprobs:
            raise UnsupportedFeature("logprobs are not supported by the vision kind")
        if op.continue_final_message:
            raise UnsupportedFeature("continue_final_message is not supported")
        if op.max_tokens is not None and op.max_tokens <= 0:
            raise InvalidRequest("max_tokens must be > 0")
        self._samplers.validate(op.sampling)
        template_kwargs = self._effective_kwargs(op)
        if op.kind == KIND_COMPLETION:
            data = self._prepare_completion(op, template_kwargs)
        else:
            data = self._prepare_chat(op, template_kwargs)
        return Prepared(id=op.id, priority=op.priority, data=data)

    def _effective_kwargs(self, op: Generate | Tokenize) -> dict[str, Any]:
        """Template arguments of a request: server defaults, the request's own, and what its
        `reasoning_effort` means to this model's template."""
        template = getattr(self._processor, "chat_template", None) or getattr(
            self._tokenizer, "chat_template", None
        )
        return apply_reasoning_effort(
            template,
            {**self._template_kwargs, **(op.chat_template_kwargs or {})},
            op.reasoning_effort,
        )

    def _prepare_chat(self, op: Generate, template_kwargs: dict[str, Any]) -> VisionJob:
        if op.echo:
            raise UnsupportedFeature("echo is only supported for completion requests")
        messages, paths = self._messages(op.messages)
        if len(paths) > self._options.max_images:
            raise TooManyImages(
                f"{len(paths)} images exceed the limit of {self._options.max_images}"
            )
        resolved = [self._check_image(raw) for raw in paths]
        return VisionJob(
            messages=messages,
            prompt=None,
            image_paths=resolved,
            tools=op.tools or None,
            guide=self._plan_guide(op),
            sampling=op.sampling,
            stop=list(op.stop or []),
            max_tokens=op.max_tokens,
            template_kwargs=template_kwargs,
            add_generation_prompt=op.add_generation_prompt,
            echo=False,
            thinking_budget=self._budget_of(op),
        )

    def _prepare_completion(self, op: Generate, template_kwargs: dict[str, Any]) -> VisionJob:
        if op.tools:
            raise UnsupportedFeature("tools need a chat request")
        if not isinstance(op.prompt, str | list) or not op.prompt:
            raise InvalidRequest("prompt must be a non-empty string or a list of token ids")
        return VisionJob(
            messages=None,
            prompt=op.prompt,
            image_paths=[],
            tools=None,
            guide=self._plan_guide(op),
            sampling=op.sampling,
            stop=list(op.stop or []),
            max_tokens=op.max_tokens,
            template_kwargs=template_kwargs,
            add_generation_prompt=False,
            echo=op.echo,
            thinking_budget=self._budget_of(op),
        )

    def _budget_of(self, op: Generate) -> BudgetSetting:
        """The request's thinking budget setting, or the server's."""
        return op.thinking_budget if op.thinking_budget is not None else self._thinking_budget

    def _plan_guide(self, op: Generate) -> Compiled | None:
        """Compile the request's structured-output fields; this is where a bad schema is refused."""
        constrained = _is_constrained(op.grammar, op.response_format, op.tools, op.tool_choice)
        if self._guides is None:
            if constrained:
                raise UnsupportedFeature(
                    "structured output is not available for this model "
                    "(response_format, grammar, forced tool_choice)"
                )
            return None
        return self._guides.plan(
            response_format=op.response_format,
            grammar=op.grammar,
            tools=op.tools,
            tool_choice=op.tool_choice,
        )

    def _messages(self, raw: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], list[str]]:
        if not raw:
            raise InvalidRequest("messages must be a non-empty list")
        messages: list[dict[str, Any]] = []
        paths: list[str] = []
        for message in raw:
            role = message.get("role")
            if not isinstance(role, str):
                raise InvalidRequest("every message needs a string 'role'")
            item = {key: value for key, value in message.items() if key != "content"}
            if message.get("tool_calls") is not None:
                item["tool_calls"] = normalize_tool_calls(message["tool_calls"])
            content = message.get("content")
            if content is None or isinstance(content, str):
                messages.append({**item, "content": content or ""})
                continue
            if not isinstance(content, list):
                raise InvalidRequest("message content must be a string or a list of parts")
            parts = [_part(part, role, paths) for part in content]
            if any(p["type"] == "image" for p in parts):
                messages.append({**item, "content": parts})
            else:
                messages.append({**item, "content": "".join(p["text"] for p in parts)})
        return messages, paths

    def _check_image(self, raw: str) -> Path:
        from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - optional extra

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

    # --- engine thread -------------------------------------------------------------------------

    def execute(self, job: Prepared[Any], ctx: JobContext) -> None:
        data = job.data
        if isinstance(data, VisionJob):
            self._generate(job.id, data, ctx)
        elif isinstance(data, Detokenize):
            text = self._tokenizer.decode(data.tokens)
            ctx.emit(Result(id=job.id, text=text))
        else:
            self._tokenize(job.id, data[0], data[1], ctx)

    def _tokenize(
        self, request_id: str, op: Tokenize, messages: list[dict[str, Any]] | None, ctx: JobContext
    ) -> None:
        if messages is not None:
            _, tokens, _ = self._encode_chat(
                messages,
                self._effective_kwargs(op),
                tools=op.tools or None,
                add_generation_prompt=op.add_generation_prompt,
            )
        elif op.text is not None:
            tokens = list(self._tokenizer.encode(op.text, add_special_tokens=op.add_special_tokens))
        else:
            raise InvalidRequest("tokenize needs 'text' or 'messages'")
        ctx.emit(
            Result(
                id=request_id, tokens=tokens, count=len(tokens), max_model_len=self._max_model_len
            )
        )

    def _render(
        self,
        messages: list[dict[str, Any]],
        kwargs: dict[str, Any],
        *,
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool,
    ) -> str:
        try:
            rendered = self._processor.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **{**self._template_kwargs, **kwargs},
            )
        except Exception as exc:
            raise TemplateError(f"chat template failed: {exc}") from exc
        return str(rendered)

    def _encode_chat(
        self,
        messages: list[dict[str, Any]],
        kwargs: dict[str, Any],
        *,
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool,
        images: bool = False,
    ) -> tuple[str, list[int], bool]:
        """The prompt, its tokens, and whether the model must be fed those tokens. With images
        the processor has to tokenize the prompt itself, so its text is taken as it is."""
        shielded, found = (messages, False) if images else self._control.shield(messages)
        prompt = self._render(
            shielded, kwargs, tools=tools, add_generation_prompt=add_generation_prompt
        )
        if found:
            return prompt, self._control.encode(prompt), True
        return prompt, list(self._tokenizer.encode(prompt, add_special_tokens=False)), False

    def _reply_opening(self, job: VisionJob, messages: list[dict[str, Any]]) -> list[int]:
        """The tokens the template adds for the reply to continue from."""
        if not (self._text.has_thinking and job.add_generation_prompt):
            return []
        text = generation_prompt(
            lambda add: self._render(
                messages, job.template_kwargs, tools=job.tools, add_generation_prompt=add
            )
        )
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def _scale(self, size: tuple[int, int]) -> float:
        """Factor (<= 1) that brings an image of `size` under the pixel budget."""
        pixels = size[0] * size[1]
        limit = self._options.vision_max_pixels
        return 1.0 if pixels <= limit else math.sqrt(limit / pixels)

    def _load_images(self, paths: list[Path]) -> list[Any]:
        from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: PLC0415 - optional extra

        images: list[Any] = []
        for path in paths:
            try:
                with Image.open(path) as opened:
                    scale = self._scale(opened.size)
                    if scale < 1.0:
                        # JPEG decoders can skip detail while decoding, which is much cheaper.
                        opened.draft("RGB", (int(opened.width * scale), int(opened.height * scale)))
                    rgb = _flatten(ImageOps.exif_transpose(opened))
                scale = self._scale(rgb.size)
                if scale < 1.0:
                    rgb = rgb.resize(
                        (
                            max(MIN_IMAGE_SIDE, int(rgb.width * scale)),
                            max(MIN_IMAGE_SIDE, int(rgb.height * scale)),
                        ),
                        Image.Resampling.BICUBIC,
                    )
                images.append(rgb)
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
                raise InvalidMedia(f"image cannot be decoded: {exc}") from exc
        return images

    def _plan(self, job: VisionJob) -> Plan:
        """Render and measure a request: its tokens, where its reply starts, the room it needs."""
        echo_text: str | None = None
        if job.messages is not None:
            prompt, tokens, from_tokens = self._encode_chat(
                job.messages,
                job.template_kwargs,
                tools=job.tools,
                add_generation_prompt=job.add_generation_prompt,
                images=bool(job.image_paths),
            )
            opening = self._reply_opening(job, job.messages)
            state = initial_state(self._text, opening)
            thinking = thinking_of(self._text, opening, state)
        else:
            tokens, text = self._completion_tokens(job.prompt)
            prompt, state, thinking, from_tokens = "", STATE_NORMAL, THINKING_NONE, True
            echo_text = text if job.echo else None
        images = len(job.image_paths)
        bound = len(tokens) + images * self._tokens_per_image
        room = self._max_model_len - bound
        wanted = job.max_tokens if job.max_tokens is not None else min(DEFAULT_MAX_NEW_TOKENS, room)
        if room < 1 or wanted > room:
            raise ContextLengthExceeded(
                f"the prompt needs up to {bound} tokens (text {len(tokens)}, "
                f"{images} images) plus {max(wanted, 1)} to generate; the model's context "
                f"is {self._max_model_len}"
            )
        return Plan(prompt, tokens, state, thinking, echo_text, wanted, bound, from_tokens)

    def _budget(self, job: VisionJob, plan: Plan) -> Budget | None:
        """The reasoning budget of a request that can reason; a grammar takes no newline after
        the closing marker, since the grammar decides what comes first."""
        markers = self._markers if job.guide is None else self._answer_markers
        if markers is None or plan.thinking == THINKING_NONE:
            return None
        resolved = resolve_budget(None, job.thinking_budget, plan.wanted)
        if resolved.limit is None:
            return None
        return Budget(
            resolved.limit,
            markers,
            inside=plan.thinking == THINKING_INSIDE,
            automatic=resolved.automatic,
        )

    def _run_of(self, job: VisionJob, plan: Plan) -> Run:
        return Run(
            pipeline=TextPipeline(
                self._text,
                machine=self._machine if job.messages is not None else None,
                initial_state=plan.state,
                stop=job.stop,
                tools=job.tools,
            ),
            guard=self._guard(job, plan.thinking),
            echo_text=plan.echo_text,
            budget=self._budget(job, plan),
        )

    def _generate(self, request_id: str, job: VisionJob, ctx: JobContext) -> None:
        plan = self._plan(job)
        ctx.kv_reserved_bytes = (plan.bound + plan.wanted) * self._kv_bytes_per_token
        images = self._load_images(job.image_paths)
        run = self._run_of(job, plan)
        inputs: dict[str, Any] = {}
        if plan.from_tokens:
            inputs["input_ids"] = _as_input_ids(plan.tokens)
        else:
            inputs["image"] = images or None
        processors = self._samplers.logits_processors(job.sampling)
        if run.budget is not None:
            processors = [*processors, run.budget.processor()]
        ctx.counters.images += len(images)
        ctx.counters.items += len(images)
        stream = self._stream_generate(
            self._model,
            self._processor,
            plan.prompt,
            max_tokens=plan.wanted,
            sampler=self._samplers.sampler(job.sampling),
            logits_processors=[*processors, run.guard] if run.guard is not None else processors,
            **inputs,
            **(
                {"seed": job.sampling.seed}
                if job.sampling and job.sampling.seed is not None
                else {}
            ),
        )
        tally = Tally(temperature=self._samplers.resolve(job.sampling).temperature)
        self._stream(Request(request_id, ctx, run, tally), stream)

    def _completion_tokens(self, prompt: str | list[int] | None) -> tuple[list[int], str]:
        """The token ids of a completion prompt and its text."""
        if isinstance(prompt, str):
            return [int(t) for t in self._tokenizer.encode(prompt)], prompt
        assert isinstance(prompt, list)
        vocab = len(self._tokenizer)
        if any(not 0 <= token < vocab for token in prompt):
            raise InvalidRequest("prompt contains token ids outside the vocabulary")
        return prompt, str(self._tokenizer.decode(prompt))

    def _guard(self, job: VisionJob, thinking: str) -> Guard | None:
        if job.guide is None:
            return None
        assert self._guides is not None
        return self._guides.guard(job.guide, thinking)

    def _stream(self, request: Request, stream: Iterator[Any]) -> None:
        """One request at a time: mlx-vlm's own generation loop, for models not verified for
        batching."""
        pipeline, tally, ctx = request.run.pipeline, request.tally, request.ctx
        fin = FIN_LENGTH
        ended = False
        failure: str | None = None
        try:
            for result in stream:
                if tally.first_at is None:
                    tally.prompt_tokens = int(result.prompt_tokens)
                    accepted(request)
                ctx.checkpoint()
                new_tokens = int(result.generation_tokens) - tally.sent_tokens
                tally.sent_tokens += new_tokens
                ended = result.finish_reason is not None
                text = result.text or ""
                chunks = pipeline.finish_text(text) if ended else pipeline.push_text(text)
                if request.run.echo_text is not None:
                    chunks.insert(0, (CHANNEL_CONTENT, request.run.echo_text))
                    request.run.echo_text = None
                send(request, chunks, new_tokens)
                guard = request.run.guard
                if guard is not None and guard.failed is not None:
                    failure, fin = guard.failed, FIN_ERROR
                    break
                if pipeline.stopped:
                    fin = FIN_STOP
                    break
                if ended:
                    fin = FIN_STOP if result.finish_reason == "stop" else FIN_LENGTH
        except JobCancelled:
            fin = FIN_CANCELLED
        finally:
            closer = getattr(stream, "close", None)
            if closer is not None:
                closer()
        if not (ended or pipeline.stopped or fin in (FIN_CANCELLED, FIN_ERROR)):
            send(request, pipeline.finish_text(""), 0)
        close(request, fin, failure)

    # --- batched requests ----------------------------------------------------------------------

    @property
    def continuous(self) -> bool:
        return self._engine is not None

    def bind_memory(self, kv_budget_bytes: int, working_bytes: int = 0) -> None:
        """Tell the batch how much memory the gateway reserved for its rows."""
        if self._engine is not None:
            self._engine.bind_budget(kv_budget_bytes, working_bytes)

    def memory_in_use(self) -> MemoryInUse:
        return self._engine.memory_in_use() if self._engine is not None else MemoryInUse()

    def is_row(self, job: Prepared[Any]) -> bool:
        return isinstance(job.data, VisionJob)

    def has_room(self) -> bool:
        return self._engine is not None and self._engine.active() < self._engine.capacity

    def active(self) -> int:
        return self._engine.active() if self._engine is not None else 0

    def start(self, job: Prepared[Any], ctx: JobContext) -> bool:
        engine = self._engine
        data = job.data
        if engine is None or not isinstance(data, VisionJob):
            raise UnsupportedFeature("this request is not served in batches")
        plan = self._waiting_plans.get(job.id) or self._plan(data)
        if not engine.fits(plan.bound + plan.wanted):
            self._waiting_plans[job.id] = plan
            return False
        self._waiting_plans.pop(job.id, None)
        images = self._load_images(data.image_paths)
        embedded = (
            engine.embed_ids(plan.tokens) if plan.from_tokens else engine.embed(plan.prompt, images)
        )
        ctx.counters.images += len(images)
        ctx.counters.items += len(images)
        engine.add(
            request_id=job.id,
            ctx=ctx,
            run=self._run_of(data, plan),
            embedded=embedded,
            sampling=data.sampling,
            max_tokens=plan.wanted,
            tokens=plan.bound + plan.wanted,
        )
        return True

    def step(self) -> list[RowDone]:
        assert self._engine is not None
        return self._engine.step()

    def abort(self) -> list[str]:
        return self._engine.abort() if self._engine is not None else []

    def cancelled(self, job: Prepared[Any]) -> msgspec.Struct:
        """Answer for a request cancelled while it still waited."""
        self._waiting_plans.pop(job.id, None)
        if isinstance(job.data, VisionJob):
            return Step(
                d=[
                    Delta(
                        id=job.id,
                        fin=FIN_CANCELLED,
                        usage=Usage(prompt_tokens=0, completion_tokens=0, cached_tokens=0),
                        timing=Timing(queue_ms=0.0, prefill_ms=0.0, decode_ms=0.0),
                    )
                ]
            )
        return Cancelled(id=job.id)


def _flatten(image: Any) -> Any:
    """The picture as plain RGB; transparency is composed over white. A picture without any
    (nearly all of them) is only converted, which saves two full-size copies."""
    from PIL import Image  # noqa: PLC0415 - optional extra

    transparent = image.mode in _ALPHA_MODES or "transparency" in image.info
    if not transparent:
        return image.convert("RGB")
    flat = Image.new("RGBA", image.size, WHITE)
    flat.alpha_composite(image.convert("RGBA"))
    return flat.convert("RGB")


def _part(part: Any, role: str, paths: list[str]) -> dict[str, Any]:
    """One content part in template form; image paths are collected into `paths` in order."""
    kind = part.get("type") if isinstance(part, dict) else None
    if kind in _TEXT_PART_TYPES:
        text = part.get("text")
        if not isinstance(text, str):
            raise InvalidRequest("text content part has no string 'text'")
        return {"type": "text", "text": text}
    if kind == "image":
        if role != "user":
            raise InvalidRequest("image parts are only allowed in user messages")
        path = part.get("path")
        if not isinstance(path, str) or not path:
            raise InvalidRequest("image content part has no 'path'")
        paths.append(path)
        return {"type": "image"}
    raise InvalidRequest(f"unsupported content part type: {kind!r}")


def build_text_side(model_dir: Path, processor: Any, logits_width: int) -> TextSide:
    """The text handling of a vision model: mlx-lm's tokenizer wrapper over the tokenizer the
    processor already holds (it finds the reasoning and tool-call markers and the tool parser),
    and structured output when llguidance is installed. The grammar compiler is built on the
    first constrained request."""
    from mlx_lm import tokenizer_utils  # noqa: PLC0415
    from mlx_lm.utils import load_tokenizer  # noqa: PLC0415

    from silica_engine.guided.lazy import LazyGuides, available  # noqa: PLC0415

    held = getattr(processor, "tokenizer", processor)
    eos = sorted(
        int(t) for t in getattr(getattr(held, "stopping_criteria", None), "eos_token_ids", ()) or ()
    )

    class Held:
        """Stands for `AutoTokenizer` while mlx-lm builds its wrapper, so the tokenizer files
        are not parsed a second time."""

        @staticmethod
        def from_pretrained(*_: Any, **__: Any) -> Any:
            return held

    original = tokenizer_utils.AutoTokenizer
    tokenizer_utils.AutoTokenizer = Held
    try:
        tokenizer = load_tokenizer(model_dir, eos_token_ids=eos or None)
    finally:
        tokenizer_utils.AutoTokenizer = original
    guides: Guides | None = None
    if available(model_dir):
        guides = LazyGuides(lambda: _guide_factory(model_dir, tokenizer, logits_width))
    return TextSide(tokenizer=tokenizer, guides=guides, logits_width=logits_width)


def _guide_factory(model_dir: Path, tokenizer: Any, logits_width: int) -> Any:
    from silica_engine.guided.factory import GuideFactory  # noqa: PLC0415 - optional

    return GuideFactory.create(model_dir, tokenizer, logits_width)


def _is_constrained(
    grammar: GrammarSpec | None,
    response_format: ResponseFormat | None,
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
) -> bool:
    return (
        grammar is not None
        or (response_format is not None and response_format.type != "text")
        or (bool(tools) and tool_choice not in (None, "auto", "none"))
    )


def _as_input_ids(tokens: list[int]) -> Any:
    import mlx.core as mx  # noqa: PLC0415 - the handler only runs where MLX is installed

    return mx.array([tokens])

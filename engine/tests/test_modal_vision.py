"""The vision handler with a fake mlx-vlm: prompt building, limits, streaming, cancellation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from silica_engine.errors import ContextLengthExceeded, TemplateError
from silica_engine.modalities.base import Counters, JobCancelled, JobContext, Prepared
from silica_engine.modalities.errors import (
    ImageTooLarge,
    InvalidMedia,
    InvalidRequest,
    TooManyImages,
    UnsupportedFeature,
    UnsupportedMedia,
)
from silica_engine.modalities.frames import Cancelled
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.vision import TextSide, VisionHandler
from silica_engine.protocol import (
    Accepted,
    Delta,
    Detokenize,
    Generate,
    Result,
    Sampling,
    Step,
    Tokenize,
)
from silica_engine.sampling import SamplerFactory, SamplingDefaults

Image = pytest.importorskip("PIL.Image")


class FakeTokenizer:
    chat_template = "{{ messages }}"

    def __len__(self) -> int:
        return 1000

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [1] * len(text.split())

    def decode(self, tokens: list[int]) -> str:
        return " ".join(f"t{t}" for t in tokens)


class FakeText:
    """The part of mlx-lm's tokenizer wrapper the handler reads, for a model without markers."""

    has_thinking = False
    has_tool_calling = False
    response_initial_state = None
    response_transitions: ClassVar[dict[str, list[tuple[str, str]]]] = {}
    structural_markers = None
    tool_parser = None
    detokenizer = None


class FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.rendered: list[list[dict[str, Any]]] = []
        self.tools: list[Any] = []
        self.fail = False

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kw: Any,
    ) -> str:
        if self.fail:
            raise ValueError("template exploded")
        self.rendered.append(messages)
        self.tools.append(kw.get("tools"))
        assert tokenize is False
        pieces = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = " ".join(
                    "<image>" if p["type"] == "image" else p["text"] for p in content
                )
            pieces.append(f"{message['role']}: {content}")
        return " ".join(pieces) + (" assistant:" if add_generation_prompt else "")


class FakeStream:
    """Yields one result per word and records whether it was closed."""

    def __init__(self, words: list[str], finish: str | None, prompt_tokens: int = 12) -> None:
        self._results = [
            SimpleNamespace(
                text=word,
                generation_tokens=index + 1,
                prompt_tokens=prompt_tokens,
                finish_reason=finish if index == len(words) - 1 else None,
            )
            for index, word in enumerate(words)
        ]
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        return iter(self._results)

    def close(self) -> None:
        self.closed = True


class Recorder:
    def __init__(self, stream: FakeStream) -> None:
        self.stream = stream
        self.calls: list[dict[str, Any]] = []

    def __call__(self, model: Any, processor: Any, prompt: str, **kwargs: Any) -> FakeStream:
        self.calls.append({"prompt": prompt, **kwargs})
        return self.stream


@pytest.fixture
def media(tmp_path: Path) -> MediaDir:
    root = tmp_path / "media"
    root.mkdir(mode=0o700)
    return MediaDir(root)


def _png(media: MediaDir, name: str = "i.png", size: tuple[int, int] = (64, 48), **kw: Any) -> str:
    path = media.root / name
    Image.new(kw.get("mode", "RGB"), size, kw.get("color", (255, 0, 0))).save(path)
    return str(path)


def _handler(
    media: MediaDir,
    stream: FakeStream | None = None,
    processor: FakeProcessor | None = None,
    max_model_len: int = 4096,
    **options: Any,
) -> tuple[VisionHandler, Recorder, FakeProcessor]:
    recorder = Recorder(stream or FakeStream(["A", " red", " square"], "stop"))
    proc = processor or FakeProcessor()
    handler = VisionHandler(
        model=object(),
        processor=proc,
        text=TextSide(tokenizer=FakeText(), guides=None, logits_width=1000),
        stream_generate=recorder,
        samplers=SamplerFactory(SamplingDefaults(), 1000),
        media=media,
        options=ModalityOptions(**options),
        model_bytes=1,
        max_model_len=max_model_len,
        tokens_per_image=100,
        default_template_kwargs={},
    )
    return handler, recorder, proc


class Sink:
    def __init__(self) -> None:
        self.frames: list[Any] = []

    def context(self) -> JobContext:
        return JobContext(id="g", emit=self.frames.append, counters=Counters(), queue_ms=2.0)

    def deltas(self) -> list[Delta]:
        return [d for f in self.frames if isinstance(f, Step) for d in f.d]


def _generate(content: Any, **fields: Any) -> Generate:
    return Generate(id="g", kind="chat", messages=[{"role": "user", "content": content}], **fields)


def _run(handler: VisionHandler, op: Generate) -> tuple[Sink, JobContext]:
    sink = Sink()
    ctx = sink.context()
    handler.execute(handler.prepare(op), ctx)
    return sink, ctx


def test_text_only_chat_streams_and_finishes(media: MediaDir) -> None:
    handler, recorder, _ = _handler(media)
    sink, ctx = _run(handler, _generate("hello there"))
    assert isinstance(sink.frames[0], Accepted)
    assert sink.frames[0].prompt_tokens == 12
    deltas = sink.deltas()
    assert "".join(d.t for d in deltas) == "A red square"
    assert sum(d.n for d in deltas) == 3
    final = deltas[-1]
    assert final.fin == "stop"
    assert (final.usage.prompt_tokens, final.usage.completion_tokens) == (12, 3)
    assert final.usage.cached_tokens == 0
    assert final.timing.queue_ms == 2.0
    assert recorder.calls[0]["image"] is None
    assert recorder.calls[0]["prompt"] == "user: hello there assistant:"
    assert (ctx.counters.prompt_tokens, ctx.counters.generation_tokens) == (12, 3)
    assert recorder.stream.closed


def test_images_reach_the_model_in_order_and_are_flattened_to_rgb(media: MediaDir) -> None:
    handler, recorder, proc = _handler(media)
    first = _png(media, "a.png", (64, 48))
    second = _png(media, "b.png", (30, 30), mode="RGBA", color=(0, 0, 255, 0))
    content = [
        {"type": "text", "text": "compare"},
        {"type": "image", "path": first},
        {"type": "text", "text": "with"},
        {"type": "image", "path": second},
    ]
    sink, ctx = _run(handler, _generate(content))
    images = recorder.calls[0]["image"]
    assert [i.mode for i in images] == ["RGB", "RGB"]
    assert images[0].size == (64, 48)
    assert images[1].getpixel((0, 0)) == (255, 255, 255)  # transparent pixels become white
    assert recorder.calls[0]["prompt"] == "user: compare <image> with <image> assistant:"
    assert proc.rendered[0][0]["content"][1] == {"type": "image"}
    assert (ctx.counters.images, ctx.counters.items) == (2, 2)
    assert sink.deltas()[-1].fin == "stop"


def test_large_images_are_shrunk_to_the_pixel_budget(media: MediaDir) -> None:
    handler, recorder, _ = _handler(media, vision_max_pixels=100 * 100)
    path = _png(media, "big.png", (400, 200))
    _run(handler, _generate([{"type": "image", "path": path}]))
    (image,) = recorder.calls[0]["image"]
    assert image.width * image.height <= 100 * 100
    assert image.width == pytest.approx(2 * image.height, abs=2)


def test_sampling_and_seed_are_passed_through(media: MediaDir) -> None:
    handler, recorder, _ = _handler(media)
    _run(handler, _generate("hi", sampling=Sampling(temperature=0.0, seed=7), max_tokens=33))
    call = recorder.calls[0]
    assert call["max_tokens"] == 33
    assert call["seed"] == 7
    assert callable(call["sampler"])
    assert isinstance(call["logits_processors"], list)


def test_stop_string_cuts_the_text_and_finishes_with_stop(media: MediaDir) -> None:
    stream = FakeStream(["one ", "tw", "o thr", "ee"], None)
    handler, _, _ = _handler(media, stream)
    sink, _ = _run(handler, _generate("count", stop=["two"]))
    deltas = sink.deltas()
    assert "".join(d.t for d in deltas) == "one "
    assert deltas[-1].fin == "stop"
    assert stream.closed


def test_held_back_text_is_flushed_when_generation_ends_by_itself(media: MediaDir) -> None:
    stream = FakeStream(["ends with t"], "length")
    handler, _, _ = _handler(media, stream)
    sink, _ = _run(handler, _generate("x", stop=["two"]))
    deltas = sink.deltas()
    assert "".join(d.t for d in deltas) == "ends with t"
    assert deltas[-1].fin == "length"


def test_cancel_mid_stream_finishes_with_cancelled_and_usage(media: MediaDir) -> None:
    stream = FakeStream(["a", "b", "c", "d"], "stop")
    handler, _, _ = _handler(media, stream)
    sink = Sink()
    ctx = sink.context()
    original = sink.frames.append

    def emit(frame: Any) -> None:
        original(frame)
        if isinstance(frame, Step) and frame.d[0].t == "b":
            ctx.cancel.set()

    ctx.emit = emit
    handler.execute(handler.prepare(_generate("go")), ctx)
    deltas = sink.deltas()
    assert deltas[-1].fin == "cancelled"
    assert deltas[-1].usage.completion_tokens == 2  # what was sent, not what was computed
    assert stream.closed


def test_cancel_while_waiting_answers_in_the_form_of_the_request(media: MediaDir) -> None:
    handler, _, _ = _handler(media)
    generate = handler.prepare(_generate("x"))
    frame = handler.cancelled(generate)
    assert isinstance(frame, Step)
    assert frame.d[0].fin == "cancelled"
    assert frame.d[0].usage.completion_tokens == 0
    tokenize = handler.prepare(Tokenize(id="t", text="hello"))
    assert isinstance(handler.cancelled(tokenize), Cancelled)
    ctx = Sink().context()
    ctx.cancel.set()
    with pytest.raises(JobCancelled):
        ctx.checkpoint()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"logprobs": True}, "logprobs"),
        ({"top_logprobs": 2}, "logprobs"),
        ({"echo": True}, "echo"),
        ({"continue_final_message": True}, "continue_final_message"),
        ({"kind": "image"}, "chat and completion requests only"),
    ],
)
def test_unsupported_features_are_named(
    media: MediaDir, fields: dict[str, Any], message: str
) -> None:
    handler, _, _ = _handler(media)
    base = {"id": "g", "kind": "chat", "messages": [{"role": "user", "content": "x"}]}
    with pytest.raises(UnsupportedFeature, match=message):
        handler.prepare(Generate(**{**base, **fields}))


def test_message_validation(media: MediaDir) -> None:
    handler, _, _ = _handler(media)
    path = _png(media)
    cases: list[tuple[Any, str]] = [
        (None, "non-empty"),
        ([{"content": "x"}], "'role'"),
        ([{"role": "user", "content": 5}], "string or a list"),
        ([{"role": "user", "content": [{"type": "video"}]}], "unsupported content part"),
        ([{"role": "user", "content": [{"type": "text"}]}], "'text'"),
        ([{"role": "user", "content": [{"type": "image"}]}], "no 'path'"),
        (
            [{"role": "assistant", "content": [{"type": "image", "path": path}]}],
            "only allowed in user",
        ),
    ]
    for messages, message in cases:
        with pytest.raises(InvalidRequest, match=message):
            handler.prepare(Generate(id="g", kind="chat", messages=messages))
    with pytest.raises(InvalidRequest, match="max_tokens"):
        handler.prepare(_generate("x", max_tokens=0))
    with pytest.raises(InvalidRequest, match="temperature"):
        handler.prepare(_generate("x", sampling=Sampling(temperature=-1.0)))


def test_image_limits_and_formats(media: MediaDir) -> None:
    handler, _, _ = _handler(media, max_images=2, max_image_pixels=64 * 48, max_image_bytes=2000)
    ok = _png(media, "ok.png", (64, 48))
    part = {"type": "image", "path": ok}
    handler.prepare(_generate([part, part]))
    with pytest.raises(TooManyImages, match="3 images exceed the limit of 2"):
        handler.prepare(_generate([part, part, part]))
    with pytest.raises(ImageTooLarge, match="pixels"):
        handler.prepare(_generate([{"type": "image", "path": _png(media, "wide.png", (65, 48))}]))
    noisy = media.root / "noisy.png"
    noisy.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 2500)
    with pytest.raises(ImageTooLarge, match="2000"):
        handler.prepare(_generate([{"type": "image", "path": str(noisy)}]))
    text = media.root / "notes.png"
    text.write_text("this is not an image")
    with pytest.raises(UnsupportedMedia, match="png, jpeg"):
        handler.prepare(_generate([{"type": "image", "path": str(text)}]))
    broken = media.root / "broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage-garbage")
    with pytest.raises(InvalidMedia, match="cannot be read"):
        handler.prepare(_generate([{"type": "image", "path": str(broken)}]))
    with pytest.raises(InvalidRequest, match="outside"):
        handler.prepare(_generate([{"type": "image", "path": "/etc/hosts"}]))


def test_a_truncated_image_fails_at_decode_time(media: MediaDir) -> None:
    handler, _, _ = _handler(media)
    good = Path(_png(media, "g.png", (200, 200), color=(1, 2, 3)))
    cut = media.root / "cut.png"
    cut.write_bytes(good.read_bytes()[:-40])
    job = handler.prepare(_generate([{"type": "image", "path": str(cut)}]))
    with pytest.raises(InvalidMedia, match="cannot be decoded"):
        handler.execute(job, Sink().context())


def test_prompt_longer_than_the_context_is_refused(media: MediaDir) -> None:
    handler, _, _ = _handler(media, max_model_len=150)
    path = _png(media)
    with pytest.raises(ContextLengthExceeded, match="up to"):
        _run(
            handler,
            _generate([{"type": "image", "path": path}, {"type": "text", "text": "word " * 60}]),
        )
    with pytest.raises(ContextLengthExceeded):
        _run(handler, _generate("short", max_tokens=500))


def test_template_failure_is_a_domain_error(media: MediaDir) -> None:
    proc = FakeProcessor()
    proc.fail = True
    handler, _, _ = _handler(media, processor=proc)
    with pytest.raises(TemplateError, match="template exploded"):
        _run(handler, _generate("x"))


def test_tokenize_and_detokenize(media: MediaDir) -> None:
    handler, _, _ = _handler(media)
    sink = Sink()
    handler.execute(handler.prepare(Tokenize(id="t", text="a b c")), sink.context())
    handler.execute(
        handler.prepare(Tokenize(id="t2", messages=[{"role": "user", "content": "x y"}])),
        sink.context(),
    )
    handler.execute(handler.prepare(Detokenize(id="d", tokens=[3, 4])), sink.context())
    first, second, third = sink.frames
    assert (first.tokens, first.count, first.max_model_len) == ([1, 1, 1], 3, 4096)
    assert second.count == 4
    assert isinstance(third, Result)
    assert third.text == "t3 t4"
    with pytest.raises(UnsupportedFeature, match="image parts"):
        handler.prepare(
            Tokenize(
                id="t",
                messages=[{"role": "user", "content": [{"type": "image", "path": _png(media)}]}],
            )
        )
    with pytest.raises(InvalidRequest, match="tools need"):
        handler.prepare(Tokenize(id="t", text="x", tools=[{"type": "function"}]))
    with pytest.raises(InvalidRequest, match=r"text.*messages"):
        handler.execute(handler.prepare(Tokenize(id="t")), Sink().context())


def test_capabilities(media: MediaDir) -> None:
    description = _handler(media, max_images=3)[0].describe()
    assert description.capabilities["operations"] == ["generate", "tokenize", "detokenize"]
    assert description.capabilities["vision"] == {
        "max_images": 3,
        "max_image_pixels": 7680 * 4320,
        "max_image_bytes": 20 * 1024 * 1024,
        "formats": ["png", "jpeg", "webp", "gif", "bmp"],
        "processor_max_pixels": 1024 * 1024,
    }
    assert (description.vocab_size, description.has_chat_template) == (1000, True)


def test_priority_is_carried_to_the_queue(media: MediaDir) -> None:
    handler, _, _ = _handler(media)
    job: Prepared[Any] = handler.prepare(_generate("x", priority=-3))
    assert job.priority == -3

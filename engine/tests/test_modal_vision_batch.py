from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from test_modal_vision import FakeProcessor, FakeText

from silica_engine.draft.stats import DraftStats
from silica_engine.modalities.base import ContinuousHandler, Counters, JobContext
from silica_engine.modalities.capabilities import vision_batched, vision_concurrency
from silica_engine.modalities.media import MediaDir
from silica_engine.modalities.options import ModalityOptions, OptionsError
from silica_engine.modalities.vision import TextSide, VisionHandler
from silica_engine.modalities.vision_backend import (
    Embedded,
    ImageFeatureCache,
    cache_vision_tower,
    with_deepstack,
)
from silica_engine.protocol import Delta, Detokenize, Generate, Sampling, Step, Tokenize
from silica_engine.sampling import SamplerFactory, SamplingDefaults

EOS = -1


class FakeDetokenizer:
    def __init__(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.last_segment = f"w{token} "

    def finalize(self) -> None:
        self.last_segment = ""


class FakeRunner:
    """Each inserted row answers with the tokens 1..max_tokens, or less when `stop_after` says."""

    def __init__(self, backend: FakeBackend) -> None:
        self.backend = backend
        self.rows: dict[int, list[int]] = {}
        self.removed: list[int] = []
        self.closed = False
        self.processors: dict[int, list[Any]] = {}
        self.cached: dict[int, int] = {}

    def insert(
        self, ids: list[int], *, max_tokens: int, kwargs: dict[str, Any], processors: list[Any]
    ) -> int:
        uid = self.backend.next_uid
        self.backend.next_uid += 1
        self.rows[uid] = list(range(1, max_tokens + 1))
        self.processors[uid] = processors
        return uid

    def remove(self, uid: int) -> bool:
        self.removed.append(uid)
        return self.rows.pop(uid, None) is not None

    def decode_step(self) -> list[Any]:
        out = []
        for uid, pending in list(self.rows.items()):
            token = pending.pop(0)
            last = not pending
            out.append(
                SimpleNamespace(uid=uid, token=token, finish_reason="length" if last else None)
            )
            if last:
                del self.rows[uid]
        return out

    def prefill_step(self) -> dict[int, int]:
        reported, self.cached = self.cached, {}
        return reported

    @property
    def has_work(self) -> bool:
        return bool(self.rows)

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    def __init__(self) -> None:
        self.next_uid = 0
        self.runners: list[FakeRunner] = []
        self.wired_depth = 0
        self.max_wired_depth = 0
        self.prefix_budget = -1
        self.drafting: list[bool] = []
        self.draft_stats: DraftStats | None = None

    def embed(self, prompt: str, images: list[Any]) -> Embedded:
        return Embedded(ids=list(range(10 + 5 * len(images))), kwargs={})

    def embed_ids(self, ids: list[int]) -> Embedded:
        return Embedded(ids=ids, kwargs={})

    def runner(
        self, sampler: Callable[..., Any], *, greedy: bool, capacity: int, draft: bool = True
    ) -> FakeRunner:
        runner = FakeRunner(self)
        self.drafting.append(draft)
        self.runners.append(runner)
        return runner

    def configure_prefix_cache(self, budget_bytes: int, kv_bytes_per_token: int) -> None:
        self.prefix_budget = budget_bytes

    def detokenizer(self) -> FakeDetokenizer:
        return FakeDetokenizer()

    def wired(self) -> Any:
        backend = self

        class Wired:
            def __enter__(self) -> None:
                backend.wired_depth += 1
                backend.max_wired_depth = max(backend.max_wired_depth, backend.wired_depth)

            def __exit__(self, *exc: object) -> None:
                backend.wired_depth -= 1

        return Wired()


@pytest.fixture
def media(tmp_path: Path) -> MediaDir:
    root = tmp_path / "media"
    root.mkdir(mode=0o700)
    return MediaDir(root)


def _handler(
    media: MediaDir, backend: FakeBackend, concurrency: int = 3, kv: int = 100
) -> VisionHandler:
    return VisionHandler(
        model=object(),
        processor=FakeProcessor(),
        text=TextSide(tokenizer=FakeText(), guides=None, logits_width=1000),
        stream_generate=lambda *a, **k: iter(()),
        samplers=SamplerFactory(SamplingDefaults(), 1000),
        media=media,
        options=ModalityOptions(),
        model_bytes=1,
        max_model_len=4096,
        tokens_per_image=100,
        default_template_kwargs={},
        batch=backend,
        concurrency=concurrency,
        kv_bytes_per_token=kv,
    )


class Client:
    def __init__(self, request_id: str) -> None:
        self.frames: list[Any] = []
        self.ctx = JobContext(
            id=request_id, emit=self.frames.append, counters=Counters(), queue_ms=1.0
        )

    def deltas(self) -> list[Delta]:
        return [d for f in self.frames if isinstance(f, Step) for d in f.d]

    def text(self) -> str:
        return "".join(d.t for d in self.deltas())

    def fin(self) -> str | None:
        return next((d.fin for d in self.deltas() if d.fin), None)


def _op(request_id: str, max_tokens: int = 3, **fields: Any) -> Generate:
    return Generate(
        id=request_id,
        kind="chat",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=max_tokens,
        **fields,
    )


def _start(handler: VisionHandler, op: Generate) -> tuple[bool, Client]:
    client = Client(op.id)
    return handler.start(handler.prepare(op), client.ctx), client


def _drain(handler: VisionHandler) -> None:
    while handler.active():
        handler.step()


def test_a_batched_handler_is_continuous_and_reports_its_capacity(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend(), concurrency=3, kv=77)
    assert isinstance(handler, ContinuousHandler)
    assert handler.continuous
    description = handler.describe()
    assert description.max_concurrency == 3
    assert description.kv_bytes_per_token == 77
    assert description.capabilities["max_concurrency"] == 3


def test_a_handler_without_a_backend_stays_serial(media: MediaDir) -> None:
    handler = VisionHandler(
        model=object(),
        processor=FakeProcessor(),
        text=TextSide(tokenizer=FakeText(), guides=None, logits_width=1000),
        stream_generate=lambda *a, **k: iter(()),
        samplers=SamplerFactory(SamplingDefaults(), 1000),
        media=media,
        options=ModalityOptions(),
        model_bytes=1,
        max_model_len=4096,
        tokens_per_image=100,
        default_template_kwargs={},
        concurrency=4,
    )
    assert not handler.continuous
    assert handler.describe().max_concurrency == 1


def test_rows_decode_together_and_each_gets_its_own_frames(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    ok_a, a = _start(handler, _op("a", 2))
    ok_b, b = _start(handler, _op("b", 4))
    assert ok_a
    assert ok_b
    assert len(backend.runners) == 1  # one sampler: one batch
    _drain(handler)
    assert a.text() == "w1 w2 "
    assert b.text() == "w1 w2 w3 w4 "
    assert (a.fin(), b.fin()) == ("length", "length")
    assert a.deltas()[-1].usage.completion_tokens == 2
    assert b.deltas()[-1].usage.completion_tokens == 4
    assert a.ctx.counters.generation_tokens == 2
    assert not handler.active()
    assert backend.runners[0].closed


def test_the_closing_usage_reports_the_prompt_tokens_taken_from_the_cache(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _, warm = _start(handler, _op("warm", 2))
    _, cold = _start(handler, _op("cold", 2))
    backend.runners[0].cached = {0: 8}
    _drain(handler)
    assert warm.deltas()[-1].usage.cached_tokens == 8
    assert cold.deltas()[-1].usage.cached_tokens == 0


def test_different_sampling_gets_its_own_batch(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _start(handler, _op("a"))
    _start(handler, _op("b", sampling=Sampling(temperature=0.7)))
    _start(handler, _op("c"))
    assert len(backend.runners) == 2
    assert {len(r.rows) for r in backend.runners} == {2, 1}
    _drain(handler)


def test_seeded_hot_requests_never_share_a_batch(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    hot = Sampling(temperature=0.7, seed=3)
    _start(handler, _op("a", sampling=hot))
    _start(handler, _op("b", sampling=hot))
    assert len(backend.runners) == 2
    _drain(handler)


def test_seeded_hot_requests_are_not_drafted(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _start(handler, _op("a", sampling=Sampling(temperature=0.7, seed=3)))
    _start(handler, _op("b", sampling=Sampling(temperature=0.7)))
    _start(handler, _op("c", sampling=Sampling(temperature=0.0, seed=3)))
    assert backend.drafting == [False, True, True]
    _drain(handler)


def test_draft_totals_reach_the_engine_counters(media: MediaDir) -> None:
    backend = FakeBackend()
    backend.draft_stats = DraftStats(drafted=9, accepted=6, passes=3)
    handler = _handler(media, backend)
    _, ctx = _start(handler, _op("a"))
    _drain(handler)
    counters = ctx.ctx.counters
    assert (counters.draft_tokens, counters.draft_accepted, counters.draft_passes) == (9, 6, 3)


def test_room_follows_the_number_of_rows(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend(), concurrency=2)
    assert handler.has_room()
    _start(handler, _op("a"))
    assert handler.has_room()
    _start(handler, _op("b"))
    assert not handler.has_room()
    _drain(handler)
    assert handler.has_room()


def test_a_row_that_does_not_fit_the_memory_budget_waits(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend(), concurrency=4, kv=100)
    row_tokens = 4 + 3  # words of the rendered prompt plus the room to generate
    handler.bind_memory(int(2 * row_tokens * 100 / 0.75))  # a quarter goes to the prefix cache
    ok1, _ = _start(handler, _op("a"))
    ok2, _ = _start(handler, _op("b"))
    ok3, third = _start(handler, _op("c"))
    assert (ok1, ok2, ok3) == (True, True, False)
    assert third.frames == []
    _drain(handler)
    ok4, _ = _start(handler, _op("c"))
    assert ok4


def test_a_waiting_row_is_planned_once_however_often_it_is_offered(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend(), concurrency=4, kv=100)
    row_tokens = 4 + 3
    handler.bind_memory(int(2 * row_tokens * 100 / 0.75))
    planned: list[str] = []
    original = handler._plan

    def counting(job: Any) -> Any:
        planned.append("plan")
        return original(job)

    handler._plan = counting  # type: ignore[method-assign]
    _start(handler, _op("a"))
    _start(handler, _op("b"))
    waiting = handler.prepare(_op("c"))
    client = Client("c")
    offers = [handler.start(waiting, client.ctx) for _ in range(5)]
    assert offers == [False] * 5
    assert len(planned) == 3  # a, b and one plan for c
    _drain(handler)
    assert handler.start(waiting, client.ctx)
    assert len(planned) == 3
    assert handler._waiting_plans == {}


def test_cancelling_a_waiting_row_drops_its_plan(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend(), concurrency=4, kv=100)
    handler.bind_memory(int(2 * 7 * 100 / 0.75))
    _start(handler, _op("a"))
    _start(handler, _op("b"))
    waiting = handler.prepare(_op("c"))
    assert not handler.start(waiting, Client("c").ctx)
    assert "c" in handler._waiting_plans
    handler.cancelled(waiting)
    assert handler._waiting_plans == {}


def test_a_request_alone_always_runs_even_over_budget(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend(), kv=100)
    handler.bind_memory(1)
    ok, _ = _start(handler, _op("a"))
    assert ok


def test_cancel_removes_only_that_row(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _, a = _start(handler, _op("a", 5))
    _, b = _start(handler, _op("b", 5))
    handler.step()
    a.ctx.cancel.set()
    done = handler.step()
    assert [(d.id, d.cancelled) for d in done] == [("a", True)]
    assert a.fin() == "cancelled"
    assert backend.runners[0].removed
    _drain(handler)
    assert b.fin() == "length"
    assert b.text() == "w1 w2 w3 w4 w5 "


def test_a_stop_string_ends_one_row_and_frees_its_slot(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _, a = _start(handler, _op("a", 6, stop=["w3"]))
    _, b = _start(handler, _op("b", 6))
    _drain(handler)
    assert a.fin() == "stop"
    assert "w3" not in a.text()
    assert b.fin() == "length"
    assert len(backend.runners[0].removed) == 1


def test_the_wired_limit_is_held_once_while_any_row_runs(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _start(handler, _op("a"))
    _start(handler, _op("b", 5))
    assert backend.wired_depth == 1
    _drain(handler)
    assert backend.wired_depth == 0
    assert backend.max_wired_depth == 1
    _start(handler, _op("c"))
    assert backend.wired_depth == 1
    _drain(handler)
    assert backend.wired_depth == 0


def test_abort_returns_every_row_and_releases_everything(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _start(handler, _op("a", 5))
    _start(handler, _op("b", 5))
    assert sorted(handler.abort()) == ["a", "b"]
    assert handler.active() == 0
    assert backend.wired_depth == 0
    assert backend.runners[0].closed


def test_a_guard_sees_each_sampled_token(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    _start(handler, _op("a"))
    runner = backend.runners[0]
    assert next(iter(runner.processors.values())) == []
    _drain(handler)


def test_concurrency_resolution() -> None:
    auto = ModalityOptions()
    assert vision_concurrency(auto, "qwen3_vl") == 4
    assert vision_concurrency(auto, "qwen4_moe") == 4
    assert vision_concurrency(auto, "gemma3") == 1
    assert vision_concurrency(ModalityOptions(vision_max_concurrency=6), "gemma3") == 6
    assert vision_concurrency(ModalityOptions(vision_max_concurrency=1), "qwen3_vl") == 1
    assert vision_batched(auto, "qwen3_vl")
    assert not vision_batched(auto, "gemma3")
    assert not vision_batched(ModalityOptions(vision_max_concurrency=1), "qwen3_vl")
    assert vision_batched(ModalityOptions(vision_max_concurrency=2), "gemma3")


def test_deepstack_merge_gives_text_only_rows_an_empty_mask_and_keeps_every_image() -> None:
    seen: list[list[dict[str, Any]]] = []

    def merge(rows: list[Any], ids: list[list[int]]) -> tuple[mx.array, dict[str, Any]]:
        seen.append(rows)
        return mx.zeros((len(rows), 1)), {}

    merged = with_deepstack(merge)
    text_only = {"inputs_embeds": 0}
    first = {
        "deepstack_visual_embeds": [mx.array([[1.0], [2.0]])] * 2,
        "visual_pos_masks": mx.array([[True, True, False]]),
    }
    second = {
        "deepstack_visual_embeds": [mx.array([[3.0]])] * 2,
        "visual_pos_masks": mx.array([[False, True, False]]),
    }
    _, kwargs = merged([text_only, first, second], [[0, 1], [0, 1, 2], [0, 1, 2]])
    assert seen[0][0]["visual_pos_masks"].shape == (1, 2)
    assert not seen[0][0]["visual_pos_masks"].any().item()
    layers = kwargs["deepstack_visual_embeds"]
    assert len(layers) == 2
    assert layers[0].flatten().tolist() == [1.0, 2.0, 3.0]


def test_deepstack_merge_leaves_text_batches_alone() -> None:
    calls: list[int] = []

    def merge(rows: list[Any], ids: list[list[int]]) -> tuple[mx.array, dict[str, Any]]:
        calls.append(len(rows))
        return mx.zeros((1, 1)), {"x": 1}

    _, kwargs = with_deepstack(merge)([{}, {}], [[1], [2]])
    assert calls == [2]
    assert kwargs == {"x": 1}


def test_image_feature_cache_is_lru_and_bounded_in_bytes() -> None:
    cache = ImageFeatureCache(100)
    cache.put("a", "A", 40)
    cache.put("b", "B", 40)
    assert cache.get("a") == "A"  # a is now the most recent
    cache.put("c", "C", 40)  # over budget: b, the least recent, goes
    assert cache.get("b") is None
    assert cache.get("a") == "A"
    assert cache.get("c") == "C"
    cache.put("huge", "H", 101)
    assert cache.get("huge") is None
    assert len(cache) == 2


def test_image_key_follows_content_and_grid() -> None:
    pixels = mx.arange(12, dtype=mx.float32).reshape(3, 4)
    grid = mx.array([[1, 1, 3]])
    key = ImageFeatureCache.key(pixels, grid)
    assert key == ImageFeatureCache.key(mx.array(pixels), mx.array(grid))
    assert key != ImageFeatureCache.key(pixels + 1, grid)
    assert key != ImageFeatureCache.key(pixels, mx.array([[1, 3, 1]]))


def test_a_cached_tower_encodes_each_picture_once() -> None:
    calls: list[int] = []

    class Tower:
        def __call__(self, pixels: mx.array, grid: mx.array) -> tuple[mx.array, list[mx.array]]:
            calls.append(1)
            return pixels * 2, [pixels]

    tower = Tower()
    cache = ImageFeatureCache(1 << 20)
    cache_vision_tower(tower, cache)
    first = mx.ones((4, 4))
    grid = mx.array([[1, 2, 2]])
    a = tower(first, grid)
    b = tower(mx.ones((4, 4)), grid)
    assert len(calls) == 1
    assert a[0].tolist() == b[0].tolist()
    tower(first * 3, grid)
    assert len(calls) == 2
    cache_vision_tower(tower, cache)  # a second install changes nothing
    tower(first, grid)
    assert len(calls) == 2


def test_the_prefix_cache_gets_its_share_of_the_budget(media: MediaDir) -> None:
    backend = FakeBackend()
    handler = _handler(media, backend)
    handler.bind_memory(1000)
    assert backend.prefix_budget == 250


def test_prefix_share_is_validated() -> None:
    with pytest.raises(OptionsError):
        ModalityOptions(vision_prefix_cache_share=0.95)
    with pytest.raises(OptionsError):
        ModalityOptions(vision_image_cache_bytes=-1)
    with pytest.raises(OptionsError):
        ModalityOptions(vision_prefill_rows=0)
    ModalityOptions(vision_prefix_cache_share=0.0, vision_image_cache_bytes=0)


def test_vision_dtype_is_validated() -> None:
    assert ModalityOptions().vision_dtype == "auto"
    ModalityOptions(vision_dtype="float16")
    ModalityOptions(vision_dtype="native")
    with pytest.raises(OptionsError):
        ModalityOptions(vision_dtype="float8")


def test_only_generation_is_a_row(media: MediaDir) -> None:
    handler = _handler(media, FakeBackend())
    assert handler.is_row(handler.prepare(_op("a")))
    tokenize = handler.prepare(Tokenize(id="t", text="hello there"))
    assert not handler.is_row(tokenize)
    assert not handler.is_row(handler.prepare(Detokenize(id="d", tokens=[1, 2])))

"""What keeps the first token of an image request quick: one cheap content digest, and a
prompt's cache stored after its first token instead of before it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

pytest.importorskip("mlx_vlm")

from mlx_vlm import apc
from mlx_vlm.generate import ar
from PIL import Image

from silica_engine.modalities import vision_backend as vb
from silica_engine.modalities.vision import _flatten


def _picture(colour: tuple[int, int, int], size: tuple[int, int] = (8, 8)) -> Image.Image:
    return Image.new("RGB", size, colour)


def test_digest_follows_pixels_mode_size_and_order() -> None:
    red, blue = _picture((255, 0, 0)), _picture((0, 0, 255))
    assert vb.image_digest([red]) == vb.image_digest([_picture((255, 0, 0))])
    assert vb.image_digest([red]) != vb.image_digest([blue])
    assert vb.image_digest([red]) != vb.image_digest([_picture((255, 0, 0), (4, 16))])
    assert vb.image_digest([red]) != vb.image_digest([red.convert("L")])
    assert vb.image_digest([red, blue]) != vb.image_digest([blue, red])
    assert len(vb.image_digest([red])) == vb.DIGEST_BYTES


def test_key_from_a_digest_does_not_read_the_pixels() -> None:
    grid = mx.array([[1, 2, 2]])
    digest = vb.image_digest([_picture((1, 2, 3))])
    key = vb.ImageFeatureCache.key(mx.ones((4, 4)), grid, digest)
    assert key == vb.ImageFeatureCache.key(mx.zeros((4, 4)), grid, digest)
    assert key != vb.ImageFeatureCache.key(
        mx.ones((4, 4)), grid, vb.image_digest([_picture((9, 9, 9))])
    )
    assert key != vb.ImageFeatureCache.key(mx.ones((4, 4)), mx.array([[1, 4, 1]]), digest)
    assert key != vb.ImageFeatureCache.key(mx.ones((4, 4)), grid)


def test_a_cached_tower_takes_its_key_from_the_digest_in_force() -> None:
    calls: list[int] = []

    class Tower:
        def __call__(self, pixels: mx.array, grid: mx.array) -> tuple[mx.array, list[mx.array]]:
            calls.append(1)
            return pixels, [pixels]

    tower = Tower()
    vb.cache_vision_tower(tower, vb.ImageFeatureCache(1 << 20))
    grid = mx.array([[1, 2, 2]])
    token = vb.IMAGE_DIGEST.set(b"same-picture-001")
    try:
        tower(mx.ones((4, 4)), grid)
        tower(mx.zeros((4, 4)), grid)
        assert len(calls) == 1
    finally:
        vb.IMAGE_DIGEST.reset(token)
    tower(mx.zeros((4, 4)), grid)
    assert len(calls) == 2


class _Manager:
    def __init__(self) -> None:
        self.released: list[Any] = []

    def release(self, blocks: list[Any]) -> None:
        self.released.append(list(blocks))


def _batch(manager: _Manager, *, checkpoint: bool = False, meta: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        _apc_coordinator=SimpleNamespace(is_checkpoint=checkpoint),
        _apc_manager=manager,
        _apc_meta=[
            {"full_input_ids": [1, 2, 3], "extra_hash": 7, "prefix_len": 8, "apc_blocks": ["b"]}
        ]
        if meta
        else [],
        _apc_harvest_enabled=True,
        uids=[41],
    )


@pytest.fixture
def deferred(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """`PromptProcessingBatch.generate` replaced by a stub, then wrapped; the list records the
    harvest switch as the original sees it."""
    seen: list[bool] = []

    def stub(self: Any, *args: Any, **kwargs: Any) -> str:
        seen.append(self._apc_harvest_enabled)
        if kwargs.get("fail"):
            raise RuntimeError("prefill failed")
        return "generation batch"

    monkeypatch.setattr(ar.PromptProcessingBatch, "generate", stub)
    monkeypatch.setattr(
        ar.PromptProcessingBatch, "deferred_harvest_installed", False, raising=False
    )
    vb.install_deferred_harvest()
    vb._DEFERRED.clear()
    yield seen
    vb._DEFERRED.clear()


def test_the_prompt_is_kept_for_later_and_the_switch_is_restored(deferred: list[bool]) -> None:
    manager = _Manager()
    batch = _batch(manager)
    assert ar.PromptProcessingBatch.generate(batch) == "generation batch"
    assert deferred == [False]
    assert batch._apc_harvest_enabled is True
    entry = vb._DEFERRED[41]
    assert (entry.ids, entry.extra_hash, entry.skip, entry.blocks) == ([1, 2, 3], 7, 8, ["b"])
    assert manager.released == []


@pytest.mark.parametrize("kind", ["checkpoint", "no_meta"])
def test_other_prompts_go_through_unchanged(deferred: list[bool], kind: str) -> None:
    manager = _Manager()
    batch = _batch(manager, checkpoint=kind == "checkpoint", meta=kind != "no_meta")
    ar.PromptProcessingBatch.generate(batch)
    assert deferred == [True]
    assert vb._DEFERRED == {}


def test_a_failed_prefill_gives_the_blocks_back(deferred: list[bool]) -> None:
    manager = _Manager()
    batch = _batch(manager)
    with pytest.raises(RuntimeError, match="prefill failed"):
        ar.PromptProcessingBatch.generate(batch, fail=True)
    assert manager.released == [["b"]]
    assert vb._DEFERRED == {}
    assert batch._apc_harvest_enabled is True


def test_a_row_that_leaves_releases_what_it_held() -> None:
    manager = _Manager()
    vb._DEFERRED[5] = vb._Deferred(manager, [1], 0, 0, ["x"])
    vb._drop_deferred(5)
    vb._drop_deferred(5)
    assert manager.released == [["x"]]


class _Inner:
    def __init__(self, uids: list[int], *, pending: bool) -> None:
        self.has_pending_prompts = pending
        self.prefills = 0
        self._generation_batch = SimpleNamespace(
            uids=uids, prompt_cache=["cache"], _eval_pending_state=lambda: None
        )

    def prefill_step(self) -> list[Any]:
        self.prefills += 1
        return []


def _runner(inner: _Inner, uids: set[int]) -> vb._Runner:
    runner = vb._Runner(inner, None)
    runner._uids = set(uids)
    return runner


@pytest.fixture
def commits(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def commit(manager: Any, cache: Any, ids: Any, **kwargs: Any) -> list[Any]:
        calls.append({"cache": cache, "ids": ids, **kwargs})
        return []

    monkeypatch.setattr(apc, "commit_prefix_blocks", commit)
    vb._DEFERRED.clear()
    yield calls
    vb._DEFERRED.clear()


def test_the_next_turn_stores_the_prompt_of_a_live_row(commits: list[dict[str, Any]]) -> None:
    vb._DEFERRED[9] = vb._Deferred(_Manager(), [1, 2], 3, 4, ["b"])
    inner = _Inner([8, 9], pending=False)
    _runner(inner, {9}).prefill_step()
    assert commits == [
        {
            "cache": ["cache"],
            "ids": [1, 2],
            "batch_idx": 1,
            "extra_hash": 3,
            "skip_first_n_tokens": 4,
            "blocks_in_use": ["b"],
        }
    ]
    assert inner.prefills == 1
    assert vb._DEFERRED == {}


def test_a_waiting_prompt_keeps_the_storing_back(commits: list[dict[str, Any]]) -> None:
    vb._DEFERRED[9] = vb._Deferred(_Manager(), [1], 0, 0, [])
    _runner(_Inner([9], pending=True), {9}).prefill_step()
    assert commits == []
    assert 9 in vb._DEFERRED


def test_a_row_that_is_gone_is_not_stored_but_releases_its_blocks(
    commits: list[dict[str, Any]],
) -> None:
    manager = _Manager()
    vb._DEFERRED[9] = vb._Deferred(manager, [1], 0, 0, ["b"])
    _runner(_Inner([], pending=False), {9}).prefill_step()
    assert commits == []
    assert manager.released == [["b"]]


def test_a_failing_store_releases_the_blocks_and_decoding_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("no room")

    monkeypatch.setattr(apc, "commit_prefix_blocks", broken)
    manager = _Manager()
    vb._DEFERRED[9] = vb._Deferred(manager, [1], 0, 0, ["b"])
    inner = _Inner([9], pending=False)
    _runner(inner, {9}).prefill_step()
    assert manager.released == [["b"]]
    assert inner.prefills == 1
    vb._DEFERRED.clear()


def test_closing_a_runner_releases_what_its_rows_held() -> None:
    manager = _Manager()
    vb._DEFERRED[9] = vb._Deferred(manager, [1], 0, 0, ["b"])
    inner = SimpleNamespace(close=lambda: None)
    runner = _runner(inner, {9})  # type: ignore[arg-type]
    runner.close()
    assert manager.released == [["b"]]
    assert vb._DEFERRED == {}


def test_a_plain_picture_is_only_converted_and_a_transparent_one_goes_over_white() -> None:
    plain = _flatten(_picture((10, 20, 30)))
    assert plain.mode == "RGB"
    assert plain.getpixel((0, 0)) == (10, 20, 30)
    grey = _flatten(Image.new("L", (2, 2), 7))
    assert grey.getpixel((0, 0)) == (7, 7, 7)
    clear = _flatten(Image.new("RGBA", (2, 2), (0, 0, 255, 0)))
    assert clear.getpixel((0, 0)) == (255, 255, 255)
    half = _flatten(Image.new("RGBA", (2, 2), (0, 0, 0, 128)))
    assert 120 <= half.getpixel((0, 0))[0] <= 135
    palette = Image.new("P", (2, 2), 0)
    palette.info["transparency"] = 0
    assert _flatten(palette).getpixel((0, 0)) == (255, 255, 255)


def test_a_runner_reports_the_cached_tokens_of_rows_whose_prefill_ended() -> None:
    progress = [SimpleNamespace(uid=41, cached_tokens=16), SimpleNamespace(uid=42, cached_tokens=0)]
    inner = SimpleNamespace(
        has_pending_prompts=False, prefill_step=lambda: progress, _generation_batch=None
    )
    assert vb._Runner(inner, None).prefill_step() == {41: 16, 42: 0}  # type: ignore[arg-type]
    inner.prefill_step = lambda: []
    assert vb._Runner(inner, None).prefill_step() == {}  # type: ignore[arg-type]

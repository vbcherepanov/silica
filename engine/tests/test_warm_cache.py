"""The warm cache, the deferred tokenizer and the lazy guides: faster loads, same results."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest
from harness import small_model_dir

from silica_engine import jail
from silica_engine.app import DeferredTokenizer, load_tokenizers
from silica_engine.guided.lazy import LazyGuides
from silica_engine.modalities.errors import UnsupportedFeature
from silica_engine.protocol import GrammarSpec, ResponseFormat
from silica_engine.warm_cache import PROBE_SCHEMA, ProbeResult, WarmCache, source_digest

PROBE = ProbeResult(
    kv_bytes_per_token=114688,
    state_bytes_per_seq=0,
    prefill_tokens_per_s=6288.5,
    logits_width=151936,
    kv_layers=28,
    activation_bytes_per_token=262144,
)
PLAIN: dict[str, Any] = {
    "response_format": None,
    "grammar": None,
    "tools": None,
    "tool_choice": None,
}


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"0" * 64)
    (folder / "tokenizer.json").write_text("{}")
    return folder


def test_a_probe_round_trips(model_dir: Path, tmp_path: Path) -> None:
    cache = WarmCache(tmp_path / "cache", model_dir)
    assert cache.read_probe() is None
    cache.write_probe(PROBE)
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() == PROBE


def test_a_probe_written_before_memory_costs_were_measured_is_measured_again(
    model_dir: Path, tmp_path: Path
) -> None:
    cache = WarmCache(tmp_path / "cache", model_dir)
    cache.write_probe(PROBE)
    (path,) = (tmp_path / "cache").rglob("probe.json")
    body = json.loads(path.read_text())
    del body["probe"]["kv_layers"], body["probe"]["activation_bytes_per_token"]
    path.write_text(json.dumps(body))
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() is None


def test_a_probe_that_counted_every_cache_layer_is_measured_again(
    model_dir: Path, tmp_path: Path
) -> None:
    """Before the schema field the probe counted the recurrent layers of a hybrid model too."""
    cache = WarmCache(tmp_path / "cache", model_dir)
    cache.write_probe(PROBE)
    (path,) = (tmp_path / "cache").rglob("probe.json")
    body = json.loads(path.read_text())
    assert body["schema"] == PROBE_SCHEMA
    del body["schema"]
    path.write_text(json.dumps(body))
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() is None
    body["schema"] = PROBE_SCHEMA - 1
    path.write_text(json.dumps(body))
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() is None
    body["schema"] = PROBE_SCHEMA
    path.write_text(json.dumps(body))
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() == PROBE


def test_no_cache_directory_means_no_cache(model_dir: Path) -> None:
    cache = WarmCache(None, model_dir)
    cache.write_probe(PROBE)
    cache.write_tokenizers(b"x")
    assert not cache.enabled
    assert cache.read_probe() is None
    assert cache.read_tokenizers() is None


def test_changed_weights_forget_the_probe(model_dir: Path, tmp_path: Path) -> None:
    WarmCache(tmp_path / "cache", model_dir).write_probe(PROBE)
    (model_dir / "model.safetensors").write_bytes(b"1" * 65)
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() is None


def test_another_engine_or_machine_forgets_the_probe(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    WarmCache(tmp_path / "cache", model_dir).write_probe(PROBE)
    monkeypatch.setattr("silica_engine.warm_cache.environment_key", lambda: "another machine")
    assert WarmCache(tmp_path / "cache", model_dir).read_probe() is None


def test_a_damaged_probe_file_is_ignored(model_dir: Path, tmp_path: Path) -> None:
    cache = WarmCache(tmp_path / "cache", model_dir)
    cache.write_probe(PROBE)
    (next((tmp_path / "cache").rglob("probe.json"))).write_text("{not json")
    assert cache.read_probe() is None
    cache.forget_probe()


def test_changed_tokenizer_files_forget_the_tokenizers(model_dir: Path, tmp_path: Path) -> None:
    cache = WarmCache(tmp_path / "cache", model_dir)
    cache.write_tokenizers(b"blob")
    assert WarmCache(tmp_path / "cache", model_dir).read_tokenizers() == b"blob"
    (model_dir / "tokenizer.json").write_text('{"changed": true}')
    assert WarmCache(tmp_path / "cache", model_dir).read_tokenizers() is None


def test_an_unwritable_cache_does_not_break_a_load(model_dir: Path, tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    cache = WarmCache(blocker, model_dir)
    cache.write_probe(PROBE)
    assert cache.read_probe() is None


def test_the_deferred_tokenizer_is_the_real_one() -> None:
    class Real:
        eos = 7

        def __len__(self) -> int:
            return 3

        def __call__(self, text: str) -> str:
            return text.upper()

        def encode(self, text: str) -> list[int]:
            return [len(text)]

    building: Future[Any] = Future()
    deferred = DeferredTokenizer(building)
    results: list[Any] = []
    reader = threading.Thread(
        target=lambda: results.append((deferred.encode("abc"), len(deferred)))
    )
    reader.start()
    building.set_result(Real())
    reader.join(timeout=10)
    assert results == [([3], 3)]
    assert deferred.eos == 7
    assert deferred("hi") == "HI"


MODEL = small_model_dir()


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_dir(), reason="model not found")
def test_restored_tokenizers_behave_like_built_ones(tmp_path: Path) -> None:
    cache = WarmCache(tmp_path / "cache", MODEL)
    built, built_reader = load_tokenizers(MODEL, None, cache, {})
    assert cache.read_tokenizers() is not None
    restored, restored_reader = load_tokenizers(MODEL, None, cache, {})
    messages = [{"role": "user", "content": "Hello there"}]
    text = "The quick brown fox, 42 times: é中"
    for first, second in ((built, restored), (built_reader, restored_reader)):
        assert first.encode(text) == second.encode(text)
        assert first.apply_chat_template(messages, add_generation_prompt=True) == (
            second.apply_chat_template(messages, add_generation_prompt=True)
        )
        assert first.eos_token_ids == second.eos_token_ids
        assert first.has_thinking == second.has_thinking
        assert len(first) == len(second)


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_dir(), reason="model not found")
def test_a_corrupt_tokenizer_cache_is_rebuilt(tmp_path: Path) -> None:
    cache = WarmCache(tmp_path / "cache", MODEL)
    load_tokenizers(MODEL, None, cache, {})
    next((tmp_path / "cache").rglob("*tokenizers.pkl")).write_bytes(b"garbage")
    tokenizer, reader = load_tokenizers(MODEL, None, cache, {})
    assert tokenizer.encode("hi") == reader.encode("hi")


def test_lazy_guides_build_once_and_only_when_needed() -> None:
    built: list[int] = []

    class Factory:
        def plan(self, **fields: Any) -> str:
            return "compiled"

        def guard(self, compiled: Any, thinking: str) -> str:
            return f"guard:{compiled}:{thinking}"

    def build() -> Any:
        built.append(1)
        return Factory()

    guides = LazyGuides(build)
    assert guides.capabilities == ["json_object", "json_schema", "grammar"]
    assert guides.plan(**PLAIN) is None
    assert guides.plan(**{**PLAIN, "tool_choice": "auto"}) is None
    assert built == []
    assert guides.plan(**{**PLAIN, "response_format": ResponseFormat("json_object")}) == "compiled"
    assert guides.plan(**{**PLAIN, "grammar": GrammarSpec("regex", "a")}) == "compiled"
    assert guides.guard("c", "none") == "guard:c:none"  # type: ignore[arg-type]
    guides.ensure()
    assert built == [1]


def test_lazy_guides_without_a_factory_refuse_constrained_requests() -> None:
    guides = LazyGuides(lambda: None)
    assert guides.plan(**PLAIN) is None
    with pytest.raises(UnsupportedFeature, match="not available"):
        guides.plan(**{**PLAIN, "response_format": ResponseFormat("json_object")})


def test_lazy_guides_pass_a_failed_build_to_the_request() -> None:
    def broken() -> Any:
        raise RuntimeError("tokenizer exploded")

    with pytest.raises(RuntimeError, match="exploded"):
        LazyGuides(broken).plan(**{**PLAIN, "grammar": GrammarSpec("regex", "a")})


def test_the_policed_limit_follows_the_request_under_the_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = 1024**2
    monkeypatch.setenv(jail.ENV_HARD_LIMIT, str(8192 * mib))
    monkeypatch.setenv(jail.ENV_HARD_LIMIT_PID, str(os.getpid()))
    assert jail.policed_limit_bytes(None) == 8192 * mib
    assert jail.policed_limit_bytes(4096 * mib + 5) == 4096 * mib
    assert jail.policed_limit_bytes(10_000 * mib) == 8192 * mib
    monkeypatch.delenv(jail.ENV_HARD_LIMIT)
    assert jail.policed_limit_bytes(4096 * mib) == 0


def test_a_verdict_made_by_other_fast_path_code_is_not_trusted(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("silica_engine.warm_cache.fastpath_source_hash", lambda: "old kernels")
    WarmCache(tmp_path / "cache", model_dir).write_fastpath_verified("generic=False")
    assert WarmCache(tmp_path / "cache", model_dir).fastpath_verified("generic=False")
    monkeypatch.setattr("silica_engine.warm_cache.fastpath_source_hash", lambda: "new kernels")
    assert not WarmCache(tmp_path / "cache", model_dir).fastpath_verified("generic=False")


def test_the_source_digest_follows_names_and_contents(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    first = source_digest(tmp_path)
    assert source_digest(tmp_path) == first
    (tmp_path / "a.py").write_text("x = 2\n")
    changed = source_digest(tmp_path)
    assert changed != first
    (tmp_path / "a.py").rename(tmp_path / "b.py")
    assert source_digest(tmp_path) != changed
    (tmp_path / "notes.txt").write_text("not code")
    renamed = source_digest(tmp_path)
    (tmp_path / "notes.txt").write_text("other")
    assert source_digest(tmp_path) == renamed

"""Grammar masks inside a batched decode: guarded and unguarded sequences share one batch."""

from __future__ import annotations

import json
from typing import Any

import jsonschema
import mlx.core as mx
import numpy as np
import pytest
import tiny_generic
import tiny_qwen
from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper

from silica_engine.batching import PhasedBatchGenerator
from silica_engine.guided.bitmask import allowed_everything, apply_bitmask, words_for
from silica_engine.guided.grammar import schema_grammar
from silica_engine.guided.guard import Guard, Phase

VOCAB = 256
EOS = 255
THINK_START = 253
THINK_END = 254
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 6},
        "age": {"type": "integer", "minimum": 0, "maximum": 99},
        "ok": {"type": "boolean"},
    },
    "required": ["name", "age", "ok"],
    "additionalProperties": False,
}
OTHER: dict[str, Any] = {
    "type": "array",
    "items": {"enum": ["a", "b", "c"]},
    "minItems": 1,
    "maxItems": 4,
}
PROMPTS = [list(range(3, 3 + length)) for length in (9, 14, 6, 11)]


class ByteVocabulary:
    """One token per byte, and an end-of-sequence token: enough for a 256-token toy model."""

    eos_token_id = EOS
    bos_token_id = None
    tokens = [bytes([i]) for i in range(EOS)] + [b"<eos>"]
    special_token_ids = [EOS]  # noqa: RUF012

    def __call__(self, text: str | bytes) -> list[int]:
        return list(text if isinstance(text, bytes) else text.encode())


@pytest.fixture(scope="module")
def llg() -> LLTokenizer:
    return LLTokenizer(TokenizerWrapper(ByteVocabulary()), n_vocab=VOCAB)


@pytest.fixture(scope="module", params=["llama", "qwen3_5"])
def model(request: pytest.FixtureRequest) -> Any:
    if request.param == "llama":
        return tiny_generic.build_model("llama", bits=None, dtype=mx.float32)
    return tiny_qwen.build_model("qwen3_5", dtype=mx.float32)


def guard_for(llg: LLTokenizer, schema: dict[str, Any], phase: Phase = Phase.ANSWER) -> Guard:
    matcher = LLMatcher(llg, schema_grammar(schema), log_level=0)
    assert not matcher.is_error()
    return Guard(
        matcher,
        phase=phase,
        vocab_size=VOCAB,
        eos=[EOS],
        think_start=THINK_START,
        think_end=THINK_END,
    )


def greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def random_sampler(logprobs: mx.array) -> mx.array:
    return mx.random.categorical(logprobs)


class Run:
    def __init__(self, model: Any, *, batch: int = 8) -> None:
        self.generator = PhasedBatchGenerator(
            model, stop_tokens=[[EOS]], prefill_batch_size=batch, completion_batch_size=batch
        )
        self.tokens: dict[int, list[int]] = {}
        self.finish: dict[int, str] = {}

    def add(
        self,
        prompt: list[int],
        *,
        guard: Guard | None = None,
        sampler: Any = greedy,
        max_tokens: int = 80,
    ) -> int:
        (uid,) = self.generator.insert(
            [prompt],
            max_tokens=[max_tokens],
            samplers=[sampler],
            all_tokens=[[]],
            logits_processors=[[guard] if guard is not None else []],
        )
        self.tokens[uid] = []
        return uid

    def step(self) -> None:
        self.generator.prefill()
        for response in self.generator.decode():
            if response.uid in self.finish:
                continue
            self.tokens[response.uid].append(int(response.token))
            if response.finish_reason is not None:
                self.finish[response.uid] = response.finish_reason

    def drain(self, *, limit: int = 400) -> None:
        for _ in range(limit):
            if len(self.finish) == len(self.tokens):
                return
            self.step()
        raise AssertionError("the batch did not finish")

    def close(self) -> None:
        self.generator.close()


def text_of(tokens: list[int]) -> str:
    return bytes(t for t in tokens if t < EOS).decode("utf-8", errors="replace")


# --- the mask kernel ----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_the_kernel_masks_rows_independently(dtype: mx.Dtype) -> None:
    vocab = 1000
    logits = mx.random.normal((4, vocab)).astype(dtype)
    bits = allowed_everything(4, vocab)
    bits[1, :] = 0
    bits[1, 3 // 32] |= np.int32(1 << (3 % 32))
    bits[1, 999 // 32] |= np.int32(1 << (999 % 32))
    bits[2, :] = 0
    out = np.array(apply_bitmask(logits, bits).astype(mx.float32))
    source = np.array(logits.astype(mx.float32))
    assert np.array_equal(out[0], source[0])
    assert np.array_equal(out[3], source[3])
    assert np.flatnonzero(np.isfinite(out[1])).tolist() == [3, 999]
    assert not np.isfinite(out[2]).any()


def test_the_kernel_rejects_a_mask_of_the_wrong_width() -> None:
    with pytest.raises(ValueError, match="mask shape"):
        apply_bitmask(mx.zeros((2, 100)), np.zeros((2, words_for(100) + 1), dtype=np.int32))


# --- guards in batches --------------------------------------------------------------------------


def test_a_guarded_sequence_writes_valid_json(model: Any, llg: LLTokenizer) -> None:
    run = Run(model)
    uids = [run.add(p, guard=guard_for(llg, SCHEMA), sampler=random_sampler) for p in PROMPTS]
    run.drain()
    for uid in uids:
        assert run.finish[uid] == "stop"
        jsonschema.validate(json.loads(text_of(run.tokens[uid])), SCHEMA)
    run.close()


def test_unguarded_neighbours_are_untouched(model: Any, llg: LLTokenizer) -> None:
    alone = Run(model)
    plain = [alone.add(p, max_tokens=20) for p in PROMPTS[:3]]
    alone.drain()
    mixed = Run(model)
    kept = [mixed.add(p, max_tokens=20) for p in PROMPTS[:3]]
    mixed.add(PROMPTS[3], guard=guard_for(llg, SCHEMA), sampler=random_sampler)
    mixed.add(PROMPTS[0], guard=guard_for(llg, OTHER), sampler=random_sampler)
    mixed.drain()
    for before, after in zip(plain, kept, strict=True):
        assert alone.tokens[before] == mixed.tokens[after]
    alone.close()
    mixed.close()


def test_two_grammars_share_a_batch(model: Any, llg: LLTokenizer) -> None:
    run = Run(model)
    first = run.add(PROMPTS[0], guard=guard_for(llg, SCHEMA), sampler=random_sampler)
    free = run.add(PROMPTS[1], sampler=random_sampler, max_tokens=15)
    second = run.add(PROMPTS[2], guard=guard_for(llg, OTHER), sampler=random_sampler)
    run.drain()
    jsonschema.validate(json.loads(text_of(run.tokens[first])), SCHEMA)
    jsonschema.validate(json.loads(text_of(run.tokens[second])), OTHER)
    assert run.finish[free] == "length"
    run.close()


def test_a_sequence_that_joins_later_is_guarded_from_its_first_token(
    model: Any, llg: LLTokenizer
) -> None:
    run = Run(model)
    early = run.add(PROMPTS[0], guard=guard_for(llg, SCHEMA), sampler=random_sampler)
    for _ in range(4):
        run.step()
    late = run.add(PROMPTS[1], guard=guard_for(llg, OTHER), sampler=random_sampler)
    run.drain()
    jsonschema.validate(json.loads(text_of(run.tokens[early])), SCHEMA)
    jsonschema.validate(json.loads(text_of(run.tokens[late])), OTHER)
    run.close()


def test_truncation_leaves_a_valid_prefix(model: Any, llg: LLTokenizer) -> None:
    run = Run(model)
    uid = run.add(PROMPTS[0], guard=guard_for(llg, SCHEMA), sampler=random_sampler, max_tokens=9)
    run.drain()
    assert run.finish[uid] == "length"
    replay = LLMatcher(llg, schema_grammar(SCHEMA), log_level=0)
    assert replay.consume_tokens(run.tokens[uid])
    assert not replay.is_accepting()
    run.close()


def test_removing_a_sequence_keeps_the_others_guarded(model: Any, llg: LLTokenizer) -> None:
    run = Run(model)
    left = run.add(PROMPTS[0], guard=guard_for(llg, SCHEMA), sampler=random_sampler)
    gone = run.add(PROMPTS[1], guard=guard_for(llg, OTHER), sampler=random_sampler)
    right = run.add(PROMPTS[2], guard=guard_for(llg, OTHER), sampler=random_sampler)
    for _ in range(3):
        run.step()
    run.generator.remove([gone])
    del run.tokens[gone]
    run.drain()
    jsonschema.validate(json.loads(text_of(run.tokens[left])), SCHEMA)
    jsonschema.validate(json.loads(text_of(run.tokens[right])), OTHER)
    run.close()


def test_a_guard_replayed_after_a_restart_continues_where_it_stopped(
    model: Any, llg: LLTokenizer
) -> None:
    first = Run(model)
    uid = first.add(PROMPTS[0], guard=guard_for(llg, SCHEMA), sampler=random_sampler)
    for _ in range(6):
        first.step()
    done = list(first.tokens[uid])
    assert 0 < len(done) < 30
    first.close()

    # The scheduler's restart: the delivered tokens become part of the prompt, and a fresh
    # guard replays them.
    fresh = guard_for(llg, SCHEMA)
    fresh.replay(done)
    second = Run(model)
    resumed = second.add(PROMPTS[0] + done, guard=fresh, sampler=random_sampler)
    second.drain()
    jsonschema.validate(json.loads(text_of(done + second.tokens[resumed])), SCHEMA)
    second.close()


def test_a_wide_batch_of_guards(model: Any, llg: LLTokenizer) -> None:
    run = Run(model, batch=16)
    uids = [
        run.add(
            PROMPTS[i % 4], guard=guard_for(llg, SCHEMA if i % 2 else OTHER), sampler=random_sampler
        )
        for i in range(12)
    ]
    run.drain()
    for i, uid in enumerate(uids):
        jsonschema.validate(json.loads(text_of(run.tokens[uid])), SCHEMA if i % 2 else OTHER)
    run.close()


# --- the guard on its own -----------------------------------------------------------------------


def _mask(guard: Guard) -> np.ndarray:
    bits = allowed_everything(1, VOCAB)
    guard.fill(bits[0])
    flags = np.unpackbits(bits.view(np.uint8), bitorder="little")[:VOCAB]
    return np.flatnonzero(flags)


def test_thinking_is_free_and_the_answer_is_not(llg: LLTokenizer) -> None:
    guard = guard_for(llg, SCHEMA, Phase.THINKING)
    assert not guard.constraining
    for token in b"anything goes here":
        guard.primed = True
        guard.advance(token)
    assert guard.phase is Phase.THINKING
    guard.advance(THINK_END)
    assert guard.phase is Phase.ANSWER
    assert guard.constraining
    assert _mask(guard).tolist() == [ord("{")]


def test_a_model_that_may_think_can_open_a_block_or_start_the_answer(llg: LLTokenizer) -> None:
    guard = guard_for(llg, SCHEMA, Phase.OPENING)
    assert set(_mask(guard).tolist()) == {ord("{"), THINK_START}
    guard.advance(THINK_START)
    assert guard.phase is Phase.THINKING
    other = guard_for(llg, SCHEMA, Phase.OPENING)
    other.advance(ord("{"))
    assert other.phase is Phase.ANSWER
    assert THINK_START not in _mask(other).tolist()


def test_end_of_sequence_is_offered_only_when_the_grammar_is_complete(llg: LLTokenizer) -> None:
    guard = guard_for(llg, {"type": "object", "properties": {}, "additionalProperties": False})
    assert EOS not in _mask(guard).tolist()
    guard.advance(ord("{"))
    guard.advance(ord("}"))
    assert _mask(guard).tolist() == [EOS]
    guard.advance(EOS)
    assert guard.phase is Phase.DONE
    assert not guard.constraining


def test_a_token_the_grammar_refuses_fails_the_guard(llg: LLTokenizer) -> None:
    guard = guard_for(llg, SCHEMA)
    guard.advance(ord("x"))
    assert guard.failed
    assert not guard.constraining


def test_replaying_gives_the_same_mask_as_following(llg: LLTokenizer) -> None:
    followed = guard_for(llg, SCHEMA)
    text = b'{"name": "ab", "ag'
    for token in text:
        followed.advance(token)
    replayed = guard_for(llg, SCHEMA)
    replayed.replay(list(text))
    assert _mask(followed).tolist() == _mask(replayed).tolist()


def test_as_a_logits_processor_it_masks_one_sequence(llg: LLTokenizer) -> None:
    guard = guard_for(llg, SCHEMA)
    logits = mx.zeros((1, VOCAB))
    first = np.array(guard(mx.array([5, 6, 7]), logits))
    assert np.flatnonzero(np.isfinite(first[0])).tolist() == [ord("{")]
    second = np.array(guard(mx.array([5, 6, 7, ord("{")]), logits))
    assert np.isfinite(second[0, ord('"')])
    assert not np.isfinite(second[0, ord("x")])


def test_the_last_token_entry_point_masks_like_the_history_entry_point(llg: LLTokenizer) -> None:
    by_history = guard_for(llg, SCHEMA)
    by_token = guard_for(llg, SCHEMA)
    logits = mx.zeros((1, VOCAB))
    prompt = mx.array([1, 2, 3])
    assert by_history(prompt, logits).tolist() == by_token(prompt, logits).tolist()
    history = prompt
    for char in b'{"a':
        history = mx.concatenate([history, mx.array([char])])
        expected = by_history(history, logits)
        got = by_token.process_last_token(char, logits)
        assert got.tolist() == expected.tolist()
    assert by_token.phase is by_history.phase

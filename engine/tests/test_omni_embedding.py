"""WeMM-Embedding-Omni on MLX: layout, preprocessing, pooling, limits and capabilities.

Needs no weights except where a test says so: the tests that build a prompt read the real
`config.json` and `tokenizer.json` (a few MB, no model load) and are skipped without them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from harness import models_root

from silica_engine.llamacpp.embedding import round_to_bf16
from silica_engine.modalities.errors import InvalidMedia, InvalidRequest, VideoTooLarge
from silica_engine.modalities.frames import AudioPart, Embed, EmbedItem, TextPart, VideoPart
from silica_engine.modalities.kinds import Kind, detect_kind
from silica_engine.modalities.media import (
    InputFile,
    check_video_bytes,
    sniff_video,
)
from silica_engine.modalities.omni.capabilities import omni_capabilities, omni_scratch_bytes
from silica_engine.modalities.omni.config import (
    POOLING_BF16_FULL,
    POOLING_BF16_PREFIX,
    OmniConfig,
    OmniConfigError,
    is_omni_config,
    omni_config,
    read_omni_config,
)
from silica_engine.modalities.omni.media import (
    MediaSupport,
    _frame_indices,
    group_timestamps,
    smart_resize,
)
from silica_engine.modalities.omni.model import Pooling, pool
from silica_engine.modalities.omni.prompt import (
    AudioPart as PromptAudio,
)
from silica_engine.modalities.omni.prompt import (
    OmniInput,
    PromptBuilder,
    audio_groups,
)
from silica_engine.modalities.omni.prompt import TextPart as PromptText
from silica_engine.modalities.options import ModalityOptions

MODELS_ROOT = models_root()
FOLDER = MODELS_ROOT / "WeMM-Embedding-Omni-0.9B"
SAMPLE_RATE = 16000
WINDOW_TOKENS = 150
GROUP_TOKENS = 25
UNIT_TOLERANCE = 1e-6
ALL_MEDIA = MediaSupport(images=True, audio=True, video=True)
TEXT_ONLY = MediaSupport(images=False, audio=False, video=False)

needs_folder = pytest.mark.skipif(
    not (FOLDER / "tokenizer.json").is_file(), reason="WeMM-Embedding-Omni folder not found"
)


@pytest.fixture(scope="module")
def config() -> OmniConfig:
    if not (FOLDER / "config.json").is_file():
        pytest.skip("WeMM-Embedding-Omni folder not found")
    return read_omni_config(FOLDER)


# --- detection and config --------------------------------------------------------------------


def test_the_architecture_is_recognised_and_the_kind_is_embedding(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["WeMMEmbeddingOmniModel"]}))
    assert is_omni_config({"architectures": ["WeMMEmbeddingOmniModel"]})
    assert not is_omni_config({"architectures": ["Qwen3ForCausalLM"]})
    assert not is_omni_config({})
    assert detect_kind(tmp_path) is Kind.EMBEDDING


def test_a_foreign_or_broken_config_is_refused_with_a_reason() -> None:
    with pytest.raises(OmniConfigError, match="not a WeMM"):
        omni_config({"architectures": ["Qwen3ForCausalLM"]})
    with pytest.raises(OmniConfigError, match="incomplete"):
        omni_config({"architectures": ["WeMMEmbeddingOmniModel"]})


def test_the_config_gives_the_checkpoints_numbers(config: OmniConfig) -> None:
    assert config.text.hidden_size == config.dimension == 1024
    assert config.matryoshka == (64, 128, 256, 512, 1024)
    assert config.pooling_normalization == POOLING_BF16_PREFIX
    assert config.audio.qformer_queries == 1
    assert config.audio.max_source_positions // config.audio.window_frames == WINDOW_TOKENS


# --- audio token groups ----------------------------------------------------------------------


@pytest.mark.parametrize("seconds", [1.0, 5.42, 9.85, 30.0])
def test_one_window_always_gives_150_audio_tokens(config: OmniConfig, seconds: float) -> None:
    samples = np.zeros(round(seconds * SAMPLE_RATE), dtype=np.float32)
    groups = audio_groups(samples, 1, config)
    assert sum(tokens for _, tokens in groups) == WINDOW_TOKENS
    assert groups[0][0] == 0.0
    assert all(tokens >= GROUP_TOKENS for _, tokens in groups[:-1])


def test_audio_groups_start_every_five_seconds(config: OmniConfig) -> None:
    groups = audio_groups(np.zeros(12 * SAMPLE_RATE, dtype=np.float32), 1, config)
    assert [start for start, _ in groups] == [0.0, 5.0, 10.0]
    assert [tokens for _, tokens in groups][:2] == [GROUP_TOKENS, GROUP_TOKENS]


def test_two_windows_double_the_tokens(config: OmniConfig) -> None:
    groups = audio_groups(np.zeros(45 * SAMPLE_RATE, dtype=np.float32), 2, config)
    assert sum(tokens for _, tokens in groups) == 2 * WINDOW_TOKENS


# --- image and video preprocessing -----------------------------------------------------------


def test_smart_resize_rounds_to_the_factor_and_stays_in_budget() -> None:
    assert smart_resize(384, 384, 32, 64 * 1024, 8192 * 1024) == (384, 384)
    assert smart_resize(100, 100, 32, 64 * 1024, 8192 * 1024) == (256, 256)  # raised to the minimum
    height, width = smart_resize(8000, 6000, 32, 64 * 1024, 8192 * 1024)
    assert height % 32 == width % 32 == 0
    assert height * width <= 8192 * 1024
    with pytest.raises(InvalidMedia, match="aspect ratio"):
        smart_resize(10, 5000, 32, 64 * 1024, 8192 * 1024)


def test_video_frames_are_sampled_at_one_per_second_and_capped() -> None:
    assert _frame_indices(32, 8.0, 64) == [0, 8, 16, 24]
    assert _frame_indices(30, 30.0, 64) == [0]
    capped = _frame_indices(1000, 10.0, 8)
    assert len(capped) == 8
    assert capped[0] == 0
    assert capped[-1] == 999


def test_a_temporal_group_is_stamped_with_the_mean_of_its_frames() -> None:
    assert group_timestamps([0.0, 1.0, 2.0, 3.0], 2) == (0.5, 2.5)
    assert group_timestamps([0.0, 1.0, 2.0], 2) == (0.5, 2.0)  # the last frame is repeated


# --- pooling ---------------------------------------------------------------------------------


def test_pooled_vectors_are_exactly_unit_length_and_prefix_consistent() -> None:
    rng = np.random.default_rng(7)
    states = rng.normal(size=(3, 1024)).astype(np.float32)
    for policy in (POOLING_BF16_PREFIX, POOLING_BF16_FULL):
        full = pool(states, Pooling(policy, 1024))
        assert np.allclose(np.linalg.norm(full, axis=1), 1.0, atol=UNIT_TOLERANCE)
        cut = pool(states, Pooling(policy, 256))
        assert cut.shape == (3, 256)
        assert np.allclose(np.linalg.norm(cut, axis=1), 1.0, atol=UNIT_TOLERANCE)


def test_the_prefix_policy_cuts_the_rounded_state_then_normalises() -> None:
    states = np.random.default_rng(3).normal(size=(2, 1024)).astype(np.float32)
    rounded = round_to_bf16(states)[:, :64]
    expected = rounded / np.linalg.norm(rounded, axis=1, keepdims=True)
    assert np.allclose(pool(states, Pooling(POOLING_BF16_PREFIX, 64)), expected, atol=1e-6)


def test_the_policies_differ_only_in_what_is_normalised_before_the_cut() -> None:
    states = np.random.default_rng(5).normal(size=(1, 1024)).astype(np.float32)
    assert np.allclose(
        pool(states, Pooling(POOLING_BF16_PREFIX, 1024)),
        pool(states, Pooling(POOLING_BF16_FULL, 1024)),
        atol=1e-6,
    )


# --- video container and size ----------------------------------------------------------------


def test_the_video_container_is_found_by_content() -> None:
    assert sniff_video(b"\x00\x00\x00\x18ftypisom") == "mp4"
    assert sniff_video(b"\x1a\x45\xdf\xa3\x01") == "webm"
    assert sniff_video(b"RIFF\x00\x00\x00\x00AVI LIST") == "avi"
    assert sniff_video(b"RIFF\x00\x00\x00\x00WAVEfmt ") is None
    assert sniff_video(b"") is None


def test_a_video_above_the_byte_limit_is_refused() -> None:
    check_video_bytes(InputFile(path=Path("v.mp4"), size=10, head=b""), 10)
    with pytest.raises(VideoTooLarge):
        check_video_bytes(InputFile(path=Path("v.mp4"), size=11, head=b""), 10)


# --- capabilities ----------------------------------------------------------------------------


def test_capabilities_list_exactly_the_media_that_can_be_decoded(config: OmniConfig) -> None:
    options = ModalityOptions()
    full = omni_capabilities(config, options, ALL_MEDIA)["embedding"]
    assert full["inputs"] == ["text", "image", "audio", "video"]
    assert full["matryoshka_dimensions"] == [64, 128, 256, 512, 1024]
    assert full["instruction"] is False
    assert full["min_dimensions"] == 64
    assert full["audio"]["max_audio_seconds"] == min(options.max_audio_seconds, 360)
    assert full["video"]["max_video_bytes"] == options.max_video_bytes
    assert "mp4" in full["video"]["formats"]
    assert "wav" in full["audio"]["formats"]
    text = omni_capabilities(config, options, TEXT_ONLY)["embedding"]
    assert text["inputs"] == ["text"]
    assert not {"image", "audio", "video"} & set(text)
    audio_only = omni_capabilities(config, options, MediaSupport(False, True, False))["embedding"]
    assert audio_only["inputs"] == ["text", "audio"]
    assert "video" not in audio_only


def test_the_audio_limit_follows_the_option_when_it_is_lower(config: OmniConfig) -> None:
    caps = omni_capabilities(config, ModalityOptions(max_audio_seconds=60), ALL_MEDIA)
    assert caps["embedding"]["audio"]["max_audio_seconds"] == 60


def test_the_scratch_estimate_grows_with_nothing_but_the_constants(config: OmniConfig) -> None:
    scratch = omni_scratch_bytes(config, ModalityOptions())
    assert 1 << 30 < scratch < 8 << 30
    assert scratch == omni_scratch_bytes(config, ModalityOptions(max_images=1))


# --- prompt layout (needs the tokenizer) -----------------------------------------------------


@pytest.fixture(scope="module")
def builder(config: OmniConfig) -> PromptBuilder:
    if not (FOLDER / "tokenizer.json").is_file():
        pytest.skip("WeMM-Embedding-Omni tokenizer not found")
    from tokenizers import Tokenizer  # noqa: PLC0415 - only the layout tests need it

    return PromptBuilder(Tokenizer.from_file(str(FOLDER / "tokenizer.json")), config)


def decode(builder: PromptBuilder, ids: np.ndarray) -> str:
    return str(builder._tokenizer.decode(ids.tolist(), skip_special_tokens=False))


@needs_folder
def test_a_text_is_one_user_turn_ending_in_the_embedding_token(
    builder: PromptBuilder, config: OmniConfig
) -> None:
    sequence = builder.build(OmniInput([PromptText("a red circle")], None))
    assert decode(builder, sequence.ids) == "<|im_start|>user\na red circle<|im_end|><embedding>"
    assert int(sequence.ids[-1]) == config.embedding_token_id
    assert sequence.positions.shape == (3, len(sequence))
    assert np.array_equal(sequence.positions[0], np.arange(len(sequence)))


@needs_folder
def test_text_parts_are_joined_by_a_newline_and_trimmed(builder: PromptBuilder) -> None:
    one = builder.build(OmniInput([PromptText("  a\n"), PromptText("b  ")], None))
    assert "a\n\nb" in decode(builder, one.ids) or "a\nb" in decode(builder, one.ids)
    assert decode(builder, one.ids).startswith("<|im_start|>user\na")


@needs_folder
def test_a_system_text_leads_as_its_own_turn(builder: PromptBuilder) -> None:
    sequence = builder.build(OmniInput([PromptText("q")], " find invoices "))
    assert decode(builder, sequence.ids).startswith(
        "<|im_start|>system\nfind invoices<|im_end|><|im_start|>user\nq"
    )


@needs_folder
def test_user_text_cannot_smuggle_placeholder_tokens(builder: PromptBuilder) -> None:
    for sneaky in ("<|image_pad|>", "<|vision_start|>", "<|audio_start|>", "<embedding>"):
        with pytest.raises(InvalidRequest):
            builder.build(OmniInput([PromptText(f"hi {sneaky}")], None))


@needs_folder
def test_audio_is_wrapped_in_audio_tokens_with_150_slots_per_window(
    builder: PromptBuilder, config: OmniConfig
) -> None:
    samples = np.zeros(10 * SAMPLE_RATE, dtype=np.float32)
    sequence = builder.build(OmniInput([PromptAudio(samples)], None))
    ids = sequence.ids
    assert int((ids == config.audio_token_id).sum()) == WINDOW_TOKENS
    assert sequence.mel is not None
    assert sequence.mel.shape[0] == 1
    text = decode(builder, ids)
    assert text.startswith("<|im_start|>user<|audio_start|>")
    assert "<0.0 seconds>" in text
    assert "<5.0 seconds>" in text
    assert text.endswith("<|audio_end|><|im_end|><embedding>")


@needs_folder
def test_audio_text_budget_is_enforced_instead_of_truncating(builder: PromptBuilder) -> None:
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    long_text = "word " * 2000
    with pytest.raises(InvalidRequest, match="tokens"):
        builder.build(OmniInput([PromptAudio(samples), PromptText(long_text)], None))


# --- wire frames -----------------------------------------------------------------------------


def test_audio_and_video_parts_roundtrip_on_the_wire() -> None:
    import msgspec  # noqa: PLC0415 - only this test needs it

    raw = (
        b'{"op":"embed","id":"e","items":[{"parts":[{"type":"audio","path":"/m/a.wav"}]},'
        b'{"parts":[{"type":"video","path":"/m/v.mp4"},{"type":"text","text":"clip"}]}]}'
    )
    op: Any = msgspec.json.decode(raw, type=Embed)
    assert op.items == [
        EmbedItem(parts=[AudioPart(path="/m/a.wav")]),
        EmbedItem(parts=[VideoPart(path="/m/v.mp4"), TextPart(text="clip")]),
    ]


# --- probe -----------------------------------------------------------------------------------


@needs_folder
def test_the_probe_describes_the_folder_without_loading_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from silica_engine.cli import main  # noqa: PLC0415 - the CLI imports the whole engine

    assert main(["--probe", str(FOLDER)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kind"] == "embedding"
    assert out["supported"] is True
    embedding = out["capabilities"]["embedding"]
    assert embedding["dimensions"] == 1024
    assert embedding["inputs"][0] == "text"
    assert out["capabilities"]["backend"] == "mlx"
    assert out["weights_bytes"] > 1 << 30
    assert out["scratch_bytes"] > 1 << 30

from __future__ import annotations

import json
from pathlib import Path

import pytest

from silica_engine.config import ConfigError, parse_args
from silica_engine.modalities.kinds import Kind, detect_kind


def _folder(root: Path, name: str, config: dict[str, object] | None, readme: str = "") -> Path:
    path = root / name
    path.mkdir()
    if config is not None:
        (path / "config.json").write_text(json.dumps(config))
    if readme:
        (path / "README.md").write_text(readme)
    return path


@pytest.mark.parametrize(
    ("name", "config", "readme", "expected"),
    [
        ("Qwen3-0.6B-4bit", {"model_type": "qwen3"}, "---\ntags:\n- mlx\n---", Kind.CHAT),
        ("Qwen3-Embedding-0.6B-4bit", {"model_type": "qwen3"}, "", Kind.EMBEDDING),
        ("emb", {"model_type": "qwen3"}, "tags:\n- sentence-transformers", Kind.EMBEDDING),
        ("Qwen3-Reranker-0.6B", {"model_type": "qwen3"}, "", Kind.RERANK),
        ("Qwen3-VL-4B", {"model_type": "qwen3_vl", "vision_config": {}}, "", Kind.VISION),
        ("Qwen4-35B", {"model_type": "qwen4_moe", "vision_config": {}}, "", Kind.VISION),
        ("kokoro", {"istftnet": {}, "plbert": {}}, "", Kind.TTS),
        ("chatter", {"model_type": "chatterbox"}, "", Kind.TTS),
        ("parakeet", {"encoder": {}, "decoder": {}, "joint": {}, "preprocessor": {}}, "", Kind.ASR),
        ("any", {"model_type": "x"}, "pipeline_tag: text-to-speech\n", Kind.TTS),
        ("any", {"model_type": "x"}, "pipeline_tag: automatic-speech-recognition\n", Kind.ASR),
    ],
)
def test_detects_kind(
    tmp_path: Path, name: str, config: dict[str, object], readme: str, expected: Kind
) -> None:
    assert detect_kind(_folder(tmp_path, name, config, readme)) is expected


def test_text_llm_with_vision_config_stays_chat(tmp_path: Path) -> None:
    # Qwen3.5/3.6 checkpoints carry a vision_config but are served by the text scheduler.
    config = {"model_type": "qwen3_5_moe", "vision_config": {"depth": 27}}
    assert detect_kind(_folder(tmp_path, "Qwen3.6-35B", config)) is Kind.CHAT


def test_explicit_kind_wins(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "Qwen3-Embedding-0.6B", {"model_type": "qwen3"})
    assert detect_kind(folder, "chat") is Kind.CHAT
    assert detect_kind(_folder(tmp_path, "plain", {}), "vision") is Kind.VISION


def test_ggml_whisper_is_detected_as_asr(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "whisper-ggml", None)
    (folder / "ggml-large-v3-turbo.bin").write_bytes(b"x")
    assert detect_kind(folder) is Kind.ASR


def test_ctranslate2_whisper_is_detected_as_asr(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "faster-whisper", {"alignment_heads": []})
    (folder / "model.bin").write_bytes(b"x")
    (folder / "vocabulary.json").write_text("[]")
    assert detect_kind(folder) is Kind.ASR


def test_flux_pipeline_folder_is_an_image_model(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "flux1-schnell-q4", None)
    for part in ("transformer", "text_encoder", "text_encoder_2", "vae", "tokenizer"):
        (folder / part).mkdir()
    assert detect_kind(folder) is Kind.IMAGE


def _argv(model: Path, tmp_path: Path, *extra: str) -> list[str]:
    return ["--model", str(model), "--socket", str(tmp_path / "e.sock"), *extra]


def test_media_kinds_require_a_media_dir(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "kokoro", {"istftnet": {}, "plbert": {}})
    with pytest.raises(ConfigError, match="--media-dir"):
        parse_args(_argv(folder, tmp_path))


def test_media_dir_must_be_private(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "kokoro", {"istftnet": {}, "plbert": {}})
    media = tmp_path / "media"
    media.mkdir(mode=0o755)
    media.chmod(0o755)
    with pytest.raises(ConfigError, match="0700"):
        parse_args(_argv(folder, tmp_path, "--media-dir", str(media)))
    media.chmod(0o700)
    cfg = parse_args(_argv(folder, tmp_path, "--media-dir", str(media)))
    assert cfg.modality.kind == "tts"
    assert cfg.modality.media_dir == media.resolve()


def test_modality_flags_and_defaults(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "Qwen3-Embedding-x", {"model_type": "qwen3"})
    cfg = parse_args(_argv(folder, tmp_path, "--max-batch", "16", "--max-input-tokens", "512"))
    assert cfg.modality.kind == "embedding"
    assert (cfg.modality.max_batch, cfg.modality.max_input_tokens) == (16, 512)
    assert cfg.modality.max_images == 8
    assert cfg.modality.media_dir is None


def test_chat_default_is_untouched(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "Qwen3-0.6B", {"model_type": "qwen3"})
    assert parse_args(_argv(folder, tmp_path)).modality.kind == "chat"


def test_override_flag_and_bad_values(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "m", {"model_type": "qwen3"})
    assert parse_args(_argv(folder, tmp_path, "--kind", "rerank")).modality.kind == "rerank"
    with pytest.raises(ConfigError, match="max_batch"):
        parse_args(_argv(folder, tmp_path, "--max-batch", "0"))

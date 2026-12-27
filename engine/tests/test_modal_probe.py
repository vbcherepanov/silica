"""`--probe` describes a folder without loading it."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from harness import models_root
from test_llamacpp import write_gguf

from silica_engine.cli import main
from silica_engine.llamacpp.binary import find_llama_server
from silica_engine.modalities import probe
from silica_engine.modalities.options import ModalityOptions

MODELS_ROOT = models_root()
SCHEMA = {
    "kind",
    "kind_source",
    "capabilities",
    "weights_bytes",
    "scratch_bytes",
    "supported",
    "reason",
    "features",
}


def run_probe(
    capsys: pytest.CaptureFixture[str], folder: Path, *extra: str
) -> tuple[int, dict[str, Any]]:
    code = main(["--probe", str(folder), *extra])
    out = capsys.readouterr().out
    return code, json.loads(out) if out else {}


def write(folder: Path, name: str, size: int = 8) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"\0" * size)


def make_embedding(folder: Path) -> None:
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "hidden_size": 64, "intermediate_size": 128})
    )
    write(folder, "model.safetensors", 100)


def test_embedding_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "toy-embedding"
    make_embedding(folder)
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert set(out) == SCHEMA
    assert out["kind"] == "embedding"
    assert out["kind_source"] == "detected"
    assert out["supported"] is True
    assert out["reason"] == ""
    assert out["weights_bytes"] == 100
    assert out["capabilities"]["embedding"]["dimensions"] == 64
    options = ModalityOptions()
    expected = (
        probe.BATCH_TOKEN_BUDGET
        * (probe.ACTIVATION_WIDTHS * 64 + probe.MLP_WIDTHS * 128)
        * probe.BYTES_PER_ELEMENT
        + probe.SLACK_BYTES
    )
    assert out["scratch_bytes"] == expected
    assert out["capabilities"]["embedding"]["max_batch"] == options.max_batch


def test_hyper_connections_reserve_memory_for_every_stream() -> None:
    plain = {"hidden_size": 2048}
    assert probe._hyper_connection_bytes(plain) == 0
    assert probe._hyper_connection_bytes({**plain, "hc_count": 1}) == 0
    one_stream = 2048 * probe.HYPER_CHUNK_TOKENS * probe.HYPER_WIDTHS * probe.BYTES_PER_ELEMENT
    assert probe._hyper_connection_bytes({**plain, "hc_count": 4}) == 4 * one_stream


def test_kind_override_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "toy"
    make_embedding(folder)
    code, out = run_probe(capsys, folder, "--kind", "rerank")
    assert code == 0
    assert out["kind"] == "rerank"
    assert out["kind_source"] == "override"
    assert "max_documents" in out["capabilities"]["rerank"]


def test_override_on_the_wrong_folder_is_unsupported_not_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "toy"
    make_embedding(folder)
    code, out = run_probe(capsys, folder, "--kind", "tts")
    assert code == 0
    assert out["supported"] is False
    assert out["capabilities"] is None
    assert out["reason"]


def test_chat_folder_has_no_scratch_and_no_capabilities(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "toy-chat"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 8}))
    write(folder, "model.safetensors")
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert (out["kind"], out["supported"], out["scratch_bytes"]) == ("chat", True, 0)
    assert out["capabilities"] is None


@pytest.mark.parametrize(
    ("files", "needle"),
    [
        (["Qwen3-8B-Q4.gguf"], "GGUF"),
        ([], "no config.json"),
    ],
)
def test_foreign_formats_are_unsupported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], files: list[str], needle: str
) -> None:
    folder = tmp_path / "foreign"
    folder.mkdir()
    for name in files:
        write(folder, name, 50)
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert out["supported"] is False
    assert needle in out["reason"]
    assert out["capabilities"] is None
    assert out["weights_bytes"] == 50 * len(files)


def test_chatterbox_without_built_in_voice_requires_a_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "cb"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"model_type": "chatterbox", "multilingual": True})
    )
    write(folder, "model.safetensors")
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert out["kind"] == "tts"
    assert out["supported"] is True
    tts = out["capabilities"]["tts"]
    assert tts["voices"] == []
    assert tts["voice_cloning"]["reference_required"] is True
    assert tts["voice_cloning"]["reference_text"] == "ignored"
    assert out["capabilities"]["backend"] == "mlx"


def test_english_only_chatterbox_is_unsupported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "cb-en"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "chatterbox"}))
    write(folder, "model.safetensors")
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert out["supported"] is False
    assert "English-only" in out["reason"]


def test_ggml_folder_probes_as_whisper_cpp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "ggml"
    folder.mkdir()
    write(folder, "ggml-large-v3-turbo.bin", 50)
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert out["kind"] == "asr"
    if out["supported"]:
        assert out["capabilities"]["backend"] == "whisper.cpp"
        assert out["capabilities"]["asr"]["word_timestamps"] is True
    else:
        assert "whispercpp" in out["reason"]


def test_gguf_speech_model_is_refused_with_a_pointer_to_mlx(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "nemo-gguf"
    folder.mkdir()
    write_gguf(folder / "model.gguf", {"general.architecture": "asr"})
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert out["kind"] == "asr"
    assert out["supported"] is False
    assert "GGUF" in out["reason"]


def test_incomplete_sharded_checkpoint_is_unsupported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "partial"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}})
    )
    write(folder, "model-00002-of-00002.safetensors")
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert out["supported"] is False
    assert "model-00001-of-00002.safetensors" in out["reason"]


def test_missing_path_fails_with_status_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = run_probe(capsys, tmp_path / "absent")
    assert code == 1
    assert out == {}


def test_unreadable_config_fails_with_status_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "config.json").write_text("{not json")
    code, _ = run_probe(capsys, tmp_path)
    assert code == 1


def test_bad_option_is_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--probe", str(tmp_path), "--kind", "nonsense"])
    assert raised.value.code == 2


def test_probe_does_not_import_mlx(tmp_path: Path) -> None:
    folder = tmp_path / "toy-embedding"
    make_embedding(folder)
    code = (
        "import sys\n"
        "from silica_engine.cli import main\n"
        f"rc = main(['--probe', {str(folder)!r}])\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in "
        "('mlx', 'mlx_lm', 'mlx_vlm', 'mlx_audio', 'torch', 'transformers')]\n"
        "sys.stderr.write('HEAVY=' + ','.join(heavy))\n"
        "sys.exit(rc)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr.strip() == "HEAVY="


def llama_server_installed() -> bool:
    return find_llama_server() is not None


def real(name: str) -> Path:
    path = MODELS_ROOT / name
    if not (path / "config.json").is_file() and not path.is_dir():
        pytest.skip(f"{path} is not present")
    return path


@pytest.mark.parametrize(
    ("name", "kind", "supported"),
    [
        ("Qwen3-Embedding-0.6B-4bit-DWQ", "embedding", True),
        ("Qwen3-Reranker-0.6B-MLX-4bit", "rerank", True),
        ("Qwen3-VL-4B-Instruct-4bit", "vision", True),
        ("parakeet-tdt-0.6b-v3", "asr", True),
        ("Kokoro-82M-bf16", "tts", True),
        ("Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit", "tts", True),
        ("Qwen3-0.6B-4bit", "chat", True),
        ("Qwen3.6-35B-A3B-5bit", "chat", True),
        ("whisper-large-v3-turbo-ggml", "asr", True),
        ("faster-whisper-large-v3-sr", "asr", True),
        ("whisper-large-v3-turbo-mlx", "asr", True),
        ("nemotron-3.5-asr-streaming-0.6b-mlx", "asr", True),
        ("chatterbox-multilingual-v3", "tts", True),
        ("kugelaudio-0-open", "tts", True),
        ("nemotron-3.5-asr-streaming-0.6b-gguf", "asr", False),
        ("Qwen3-8B-GGUF", "chat", llama_server_installed()),
    ],
)
def test_real_folders(
    capsys: pytest.CaptureFixture[str], name: str, kind: str, supported: bool
) -> None:
    code, out = run_probe(capsys, real(name))
    assert code == 0
    assert (out["kind"], out["supported"]) == (kind, supported)
    announces = kind != "chat" or name.endswith("GGUF")  # MLX chat models announce none
    assert (out["capabilities"] is not None) == (supported and announces)
    assert bool(out["reason"]) != supported
    if supported and kind != "chat":
        assert out["scratch_bytes"] > 0
    assert out["weights_bytes"] > 0


def test_real_kokoro_and_qwen_voices(capsys: pytest.CaptureFixture[str]) -> None:
    _, kokoro = run_probe(capsys, real("Kokoro-82M-bf16"))
    assert len(kokoro["capabilities"]["tts"]["voices"]) >= 41
    assert kokoro["capabilities"]["tts"]["sample_rate"] == 24000
    _, qwen = run_probe(capsys, real("Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit"))
    tts = qwen["capabilities"]["tts"]
    assert len(tts["voices"]) == 9
    assert tts["default_voice"] == "ryan"
    assert tts["speed_range"] == [1.0, 1.0]


def test_real_parakeet_capabilities(capsys: pytest.CaptureFixture[str]) -> None:
    _, out = run_probe(capsys, real("parakeet-tdt-0.6b-v3"))
    asr = out["capabilities"]["asr"]
    assert asr["sample_rate"] == 16000
    assert len(asr["languages"]) == 25
    assert asr["language_detection"] is True
    assert "wav" in asr["formats"]


def test_missing_extra_makes_the_folder_unsupported_with_the_install_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = real("Kokoro-82M-bf16")
    monkeypatch.setattr(probe.importlib.util, "find_spec", lambda name: None)
    code, out = run_probe(capsys, folder)
    assert code == 0
    assert (out["kind"], out["supported"], out["capabilities"]) == ("tts", False, None)
    assert out["reason"].startswith("needs optional dependencies: ")
    assert "uv sync --extra audio" in out["reason"]
    assert "uv sync --extra media" in out["reason"]
    assert "/" not in out["reason"].split("install with")[0]


def _only_missing(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    real_find = probe.importlib.util.find_spec
    monkeypatch.setattr(
        probe.importlib.util, "find_spec", lambda name: None if name == module else real_find(name)
    )


def _ggml(folder: Path) -> None:
    write(folder, "ggml-large.bin", 50)


def _ctranslate2(folder: Path) -> None:
    write(folder, "model.bin", 50)
    (folder / "vocabulary.json").write_text("[]")
    (folder / "config.json").write_text(json.dumps({"alignment_heads": []}))


@pytest.mark.parametrize(
    ("make", "module", "extra"),
    [(_ggml, "pywhispercpp", "whispercpp"), (_ctranslate2, "faster_whisper", "ctranslate2")],
)
def test_every_non_mlx_backend_reports_its_missing_extra(  # noqa: PLR0917
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    make: Callable[[Path], None],
    module: str,
    extra: str,
) -> None:
    folder = tmp_path / "asr"
    folder.mkdir()
    make(folder)
    _only_missing(monkeypatch, module)
    _, out = run_probe(capsys, folder)
    assert (out["kind"], out["supported"]) == ("asr", False)
    assert out["reason"].startswith("needs optional dependencies: ")
    assert f"--extra {extra}" in out["reason"]


def test_non_mlx_backends_do_not_need_mlx_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "asr"
    folder.mkdir()
    _ggml(folder)
    _only_missing(monkeypatch, "mlx_audio")
    _, out = run_probe(capsys, folder)
    assert "mlx_audio" not in out["reason"]


def test_image_kind_reports_its_missing_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "flux1-schnell-q4"
    for part in (
        "transformer",
        "text_encoder",
        "text_encoder_2",
        "vae",
        "tokenizer",
        "tokenizer_2",
    ):
        (folder / part).mkdir(parents=True)
    for part in ("transformer", "text_encoder", "vae"):
        write(folder / part, "0.safetensors")
    _only_missing(monkeypatch, "mflux")
    _, out = run_probe(capsys, folder)
    assert (out["kind"], out["supported"]) == ("image", False)
    assert "--extra image" in out["reason"]


def test_consolidated_weights_with_a_stale_shard_index_are_complete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "vl"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen3_vl", "vision_config": {}, "text_config": {}})
    )
    write(folder, "model.safetensors")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}})
    )
    _, out = run_probe(capsys, folder)
    assert "incomplete" not in out["reason"]


def test_reasons_never_carry_the_folder_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "plain-folder"
    folder.mkdir()
    write(folder, "Qwen3-Q4.gguf", 50)
    _, out = run_probe(capsys, folder)
    assert out["supported"] is False
    assert str(tmp_path) not in out["reason"]
    assert "plain-folder" in out["reason"]


def test_chat_and_embedding_need_no_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "toy-embedding"
    make_embedding(folder)
    monkeypatch.setattr(probe.importlib.util, "find_spec", lambda name: None)
    code, out = run_probe(capsys, folder)
    assert (code, out["supported"]) == (0, True)


def test_vision_scratch_and_concurrency_grow_with_the_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "vl"
    folder.mkdir()
    text = {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_attention_heads": 4,
        "head_dim": 16,
    }
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen3_vl", "vision_config": {}, "text_config": text})
    )
    write(folder, "model.safetensors")
    _, auto = run_probe(capsys, folder)
    _, serial = run_probe(capsys, folder, "--vision-max-concurrency", "1")
    _, wide = run_probe(capsys, folder, "--vision-max-concurrency", "8")
    assert auto["capabilities"]["max_concurrency"] == 4
    assert serial["capabilities"]["max_concurrency"] == 1
    assert wide["capabilities"]["max_concurrency"] == 8
    assert serial["scratch_bytes"] < auto["scratch_bytes"] < wide["scratch_bytes"]


def _nemotron_folder(folder: Path, style: str = "chunked_limited") -> None:
    folder.mkdir()
    config = {
        "model_type": "nemotron_asr",
        "preprocessor": {"sample_rate": 16000},
        "encoder": {
            "att_context_style": style,
            "att_context_size": [[56, 3], [56, 0], [56, 6], [56, 13]],
        },
        "prompt": {"prompt_dictionary": {"en-US": 0, "de-DE": 1}},
    }
    (folder / "config.json").write_text(json.dumps(config))
    write(folder, "model.safetensors")


def test_a_streaming_nemotron_announces_incremental_live_transcription(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "nemotron"
    _nemotron_folder(folder)
    code, out = run_probe(capsys, folder)
    assert code == 0
    caps = out["capabilities"]
    assert caps["operations"] == [
        "transcribe",
        "transcribe_open",
        "transcribe_append",
        "transcribe_commit",
        "transcribe_close",
    ]
    assert caps["asr"]["live"] == {
        "incremental": True,
        "sample_rate": 16000,
        "delays_ms": [80, 320, 560, 1120],
        "default_delay_ms": 1120,
        "max_sessions": 8,
        "max_pending_seconds": 60.0,
    }


def test_a_buffered_nemotron_is_served_by_re_transcription(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "nemotron-unified"
    _nemotron_folder(folder, style="chunked_limited_with_rc")
    _, out = run_probe(capsys, folder)
    live = out["capabilities"]["asr"]["live"]
    assert (live["incremental"], live["delays_ms"], live["max_sessions"]) == (False, [], 4)


def test_live_limits_follow_the_options_and_the_scratch_estimate(tmp_path: Path) -> None:
    folder = tmp_path / "nemotron"
    _nemotron_folder(folder)
    plain = probe.probe_model(folder, ModalityOptions())
    wide = probe.probe_model(
        folder, ModalityOptions(live_max_sessions=12, live_max_pending_seconds=120.0)
    )
    live = wide.capabilities["asr"]["live"]
    assert (live["max_sessions"], live["max_pending_seconds"]) == (12, 120.0)
    assert wide.scratch_bytes > plain.scratch_bytes

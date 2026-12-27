"""`--probe`: describe a model folder without loading it.

Reads config.json, the model card and file sizes only, so it runs in well under a second and
imports neither MLX nor any optional library. The gateway calls it once per folder at scan
time. The capabilities it prints are built by the same functions the running handlers use, so
they equal what `ready.model.capabilities` carries; `kind` equals `ready.model.kind`.

`scratch_bytes` is the working memory the engine needs on top of the weights when a request
sits at the capability limits. The formulas live next to the constants below and are listed in
docs/wire-protocol.md. For chat it is 0 because chat memory is the KV budget the scheduler
derives itself (`--kv-budget-bytes`, `memory.derive_kv_budget`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from silica_engine.exitcodes import EXIT_USAGE
from silica_engine.guided.lazy import STRUCTURED_OUTPUT
from silica_engine.guided.lazy import available as guides_available
from silica_engine.llamacpp.binary import INSTALL_HINT, find_llama_server, server_version
from silica_engine.llamacpp.embedding import EMBEDDING_SLOTS, capabilities_of, read_embedding_model
from silica_engine.llamacpp.gguf import GgufError, GgufFolderError, gguf_weights, read_info
from silica_engine.modalities import mtp_head, ngram_table
from silica_engine.modalities import options as modality_options
from silica_engine.modalities.asr import AsrFeatures
from silica_engine.modalities.asr_backends import (
    CTRANSLATE2,
    WHISPER_CPP,
    nemotron_features,
    nemotron_prompt_keys,
    parakeet_features,
    whisper_features,
)
from silica_engine.modalities.asr_families import AsrFamily, asr_family, gguf_architecture
from silica_engine.modalities.capabilities import (
    BATCH_TOKEN_BUDGET,
    CPU,
    GPU,
    MLX,
    VISION_DEFAULT_MAX_NEW_TOKENS,
    accepted_audio_formats,
    asr_capabilities,
    chat_capabilities,
    embedding_capabilities,
    image_capabilities,
    rerank_capabilities,
    tokens_per_image,
    tts_capabilities,
    vision_capabilities,
    vision_concurrency,
    voice_cloning_capabilities,
)
from silica_engine.modalities.image_backends import flux_features, flux_variant, is_flux_folder
from silica_engine.modalities.kinds import (
    AUTO,
    Kind,
    UnsupportedModel,
    detect_kind,
    readme_languages,
)
from silica_engine.modalities.live_features import live_features, live_info
from silica_engine.modalities.omni.capabilities import omni_capabilities, omni_scratch_bytes
from silica_engine.modalities.omni.config import OmniConfigError, is_omni_config, omni_config
from silica_engine.modalities.omni.media import available_media
from silica_engine.modalities.options import ModalityOptions
from silica_engine.modalities.separation import (
    scratch_bytes,
    separation_capabilities_of,
    sepformer_features,
)
from silica_engine.modalities.sepformer_config import SepformerConfig, SepformerConfigError
from silica_engine.modalities.tts import REFERENCE_IGNORED, REFERENCE_REQUIRED
from silica_engine.modalities.tts_backends import (
    CHATTERBOX_LANGUAGES,
    CHATTERBOX_SPEED_RANGE,
    KOKORO_LANGUAGES,
    KOKORO_SAMPLE_RATE,
    KOKORO_SPEED_RANGE,
    KUGEL_LANGUAGES,
    KUGEL_SPEED_RANGE,
    KUGEL_VOICE,
    QWEN3_CUSTOM_VOICE,
    QWEN3_LANGUAGES,
    QWEN3_MODEL_TYPES,
    QWEN3_SPEED_RANGE,
    kokoro_default_voice,
    kokoro_voices,
    kokoro_voices_by_language,
    qwen3_default_voice,
)
from silica_engine.offload.layout import ExpertLayout
from silica_engine.offload.layout import find as find_expert_layout

EXIT_PROBE_FAILED: Final = 1
WEIGHT_SUFFIXES: Final = (".safetensors", ".gguf", ".bin")
MIB: Final = 1 << 20

# Embedding and rerank: activations of one packed batch of BATCH_TOKEN_BUDGET tokens, with
# ACTIVATION_WIDTHS hidden-sized and MLP_WIDTHS intermediate-sized bf16 tensors live at once,
# plus the allocator's fixed slack.
LINEAR_ATTENTION: Final = "linear_attention"
BYTES_PER_ELEMENT: Final = 2
ACTIVATION_WIDTHS: Final = 4
MLP_WIDTHS: Final = 2
SLACK_BYTES: Final = 256 * MIB

# Vision: KV cache of (max_images * tokens_per_image + VISION_PROMPT_TOKENS + max new tokens)
# positions, plus the image encoder's activations (patches * ENCODER_WIDTHS hidden-sized
# tensors per image), plus the slack.
# Each further request that decodes in the same batch adds a typical row: one image, a short
# prompt, and VISION_ROW_NEW_TOKENS of output. A request that asks for more than the row it fits
# in waits until the batch has room (a request alone always runs).
VISION_PROMPT_TOKENS: Final = 4096
VISION_ROW_PROMPT_TOKENS: Final = 512
VISION_ROW_NEW_TOKENS: Final = 1024
ENCODER_WIDTHS: Final = 16
DEFAULT_ENCODER_HIDDEN: Final = 1024
# A text model with hyper-connections carries `hc_count` hidden streams through every layer, so
# reading a prompt holds far more than the KV cache. Streams x hidden size x one chunk of the
# prompt, HYPER_WIDTHS tensors at once; calibrated on Qwen4-35B-A3B (tests/test_modal_peaks.py).
HYPER_CHUNK_TOKENS: Final = 2048
HYPER_WIDTHS: Final = 48
# Any other text model holds about this many hidden-sized tensors per layer while it reads a
# prompt: the chat engine's load-time probe measured 1.52 MB per token on Qwen3-8B-4bit
# (36 layers of 4096).
PREFILL_LAYER_WIDTHS: Final = 5

# ASR: the decoded float32 audio of max_audio_seconds, plus the encoder working set of one
# chunk, calibrated on Parakeet-TDT 0.6B (1.5 GiB for a 120 s chunk), plus the slack.
ASR_CHUNK_SECONDS: Final = 120
ASR_CHUNK_BYTES_PER_SECOND: Final = 16 * MIB
PCM_BYTES_PER_SAMPLE: Final = 4

# TTS: a per-family base plus the generated audio of a maximal request at 16 audio seconds per
# 1000 characters, as float32, plus the decoded reference sample for the families that clone.
# The bases are measured (tests/test_modal_peaks.py): the peak footprint of a maximal request,
# or of the load for KugelAudio, minus the weights, with 15 percent headroom.
TTS_BASE_BYTES: Final = {
    "kokoro": 1536 * MIB,
    "qwen3_tts": 5888 * MIB,
    "chatterbox": 5376 * MIB,
    "kugelaudio": 10240 * MIB,
}
CHATTERBOX_SAMPLE_RATE: Final = 24000
KUGEL_SAMPLE_RATE: Final = 24000
TTS_SECONDS_PER_CHAR: Final = 0.016

# Modules a kind imports at load time, and the extra that installs them. Checked with find_spec,
# which does not import anything, so the probe stays light.
REQUIRED_MODULES: Final = {
    Kind.VISION: ("vision", ("mlx_vlm", "PIL")),
    Kind.ASR: ("audio", ("mlx_audio",)),
    Kind.TTS: ("audio", ("mlx_audio", "misaki")),
    Kind.IMAGE: ("image", ("mflux",)),
    Kind.SEPARATION: ("audio", ("mlx_audio",)),  # decodes the upload
}
INSTALL_ALL: Final = "uv sync --extra media"  # also what a plain `uv sync` (dev group) installs
# What this engine understands beyond the first protocol, for a gateway that must not send an
# option an older engine would refuse. `sizing`: every kind's entry point parses `sizing` and
# `working_reserve_bytes`; `activation`: and `activation_bytes_per_token` (all three are part of
# the configuration all kinds share).
FEATURE_SIZING: Final = "sizing"
FEATURE_ACTIVATION: Final = "activation"
# `offload`: the engine takes `offload` and `offload_cache_bytes`, describes the experts of a
# mixture-of-experts model in the probe and reports the offload objects in ready and stats.
FEATURE_OFFLOAD: Final = "offload"
FEATURES: Final = (FEATURE_SIZING, FEATURE_ACTIVATION, FEATURE_OFFLOAD)
# Kinds whose models may keep their experts on disk.
OFFLOAD_KINDS: Final = frozenset({Kind.CHAT, Kind.VISION})


@dataclass(frozen=True, slots=True)
class Probe:
    kind: Kind
    kind_source: str
    capabilities: dict[str, Any] | None
    weights_bytes: int
    scratch_bytes: int
    supported: bool
    reason: str
    # Scales and biases of the n-gram table, already inside `weights_bytes` (counted resident);
    # whoever resolves `ngram_resident_scales` to false subtracts them. Left out of the JSON when 0.
    ngram_scales_bytes: int = 0
    # The experts of a mixture-of-experts model that can stay on disk, read from the file headers
    # and already inside `weights_bytes`. Left out of the JSON when the model has none.
    offload: ExpertLayout | None = None

    def to_json(self) -> dict[str, Any]:
        found: dict[str, Any] = {}
        if self.ngram_scales_bytes:
            found["ngram_scales_bytes"] = self.ngram_scales_bytes
        if self.offload is not None:
            found["offload"] = {
                "experts_bytes": self.offload.experts_bytes,
                "expert_bytes": self.offload.expert_bytes,
                "layers": self.offload.layers,
                "experts": self.offload.experts,
                "experts_per_token": self.offload.experts_per_token,
            }
        return {
            "kind": self.kind.value,
            "kind_source": self.kind_source,
            "capabilities": self.capabilities,
            "weights_bytes": self.weights_bytes,
            "scratch_bytes": self.scratch_bytes,
            "supported": self.supported,
            "reason": self.reason,
            "features": list(FEATURES),
            **found,
        }


class ProbeError(Exception):
    """The folder cannot be read at all (as opposed to being a model the engine cannot serve)."""


def probe_model(model_dir: Path, options: ModalityOptions) -> Probe:
    if not model_dir.is_dir():
        raise ProbeError(f"{model_dir.name} is not a directory")
    config = _config(model_dir)
    weights = _weights_bytes(model_dir)
    source = "detected" if options.kind == AUTO else "override"
    try:
        kind = detect_kind(model_dir, options.kind)
    except UnsupportedModel as exc:
        return Probe(exc.kind or Kind.CHAT, source, None, weights, 0, False, str(exc))
    builder = _BUILDERS[kind]
    try:
        capabilities, scratch = builder(model_dir, config, options)
        family = asr_family(model_dir, config) if kind is Kind.ASR else None
        missing = missing_extra(kind, family)
        if missing:
            return Probe(kind, source, None, weights, 0, False, missing)
    except UnsupportedModel as exc:
        return Probe(kind, source, None, weights, 0, False, str(exc))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        reason = f"{model_dir.name}/config.json does not describe a {kind.value} model: {exc!r}"
        return Probe(kind, source, None, weights, 0, False, reason)
    scales = 0
    if kind is Kind.VISION:
        table = _ngram_table(model_dir, config)
        if table is not None:
            weights -= table.mapped_nbytes
            scales = table.resident_nbytes
        weights -= mtp_head.unused_head_bytes(model_dir, str(config.get("model_type", "")))
    experts = find_expert_layout(model_dir, config) if kind in OFFLOAD_KINDS else None
    if experts is not None and experts.experts_bytes > weights:
        experts = None
    return Probe(kind, source, capabilities, weights, scratch, True, "", scales, experts)


def missing_extra(kind: Kind, family: AsrFamily | None = None) -> str:
    """A reason when the libraries this kind needs are not installed here, else an empty string."""
    needs: list[tuple[str, tuple[str, ...]]]
    if family in FAMILY_MODULES:
        needs = [FAMILY_MODULES[family]]  # these backends do not use mlx-audio
    else:
        needs = [REQUIRED_MODULES[kind]] if kind in REQUIRED_MODULES else []
    for extra, modules in needs:
        absent = [m for m in modules if importlib.util.find_spec(m) is None]
        if absent:
            return (
                f"needs optional dependencies: {', '.join(absent)} (extra '{extra}'); "
                f"install with `uv sync --extra {extra}` or everything with `{INSTALL_ALL}`"
            )
    return ""


def _config(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "config.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ProbeError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProbeError(f"{path} is not a JSON object")
    return raw


def _weights_bytes(model_dir: Path) -> int:
    total = 0
    for path in model_dir.rglob("*"):
        if path.suffix in WEIGHT_SUFFIXES and path.is_file():
            total += path.stat().st_size
    return total


def _has_safetensors(model_dir: Path) -> bool:
    return any(model_dir.glob("*.safetensors"))


def _need_safetensors(model_dir: Path, config: dict[str, Any]) -> None:
    if not config:
        raise UnsupportedModel(
            f"{model_dir.name} has no config.json; MLX loads Hugging Face folders"
        )
    index = model_dir / "model.safetensors.index.json"
    if index.is_file() and not (model_dir / "model.safetensors").is_file():
        missing = _missing_shards(model_dir, index)
        if missing:
            raise UnsupportedModel(
                f"{model_dir.name} is incomplete: shard files missing: {', '.join(missing[:3])}"
            )
    if not _has_safetensors(model_dir):
        formats = sorted({p.suffix.lstrip(".") for p in model_dir.glob("*") if p.suffix == ".gguf"})
        found = f" (found {', '.join(formats)} weights)" if formats else ""
        raise UnsupportedModel(f"{model_dir.name} has no .safetensors weights in its root{found}")


Built = tuple[dict[str, Any] | None, int]
Builder = Callable[[Path, dict[str, Any], ModalityOptions], Built]


def _missing_shards(model_dir: Path, index: Path) -> list[str]:
    try:
        shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
    except (OSError, ValueError):
        return []
    return sorted(name for name in shards if not (model_dir / name).is_file())


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    nested = config.get("text_config")
    return nested if isinstance(nested, dict) else config


def _chat(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    if not config and any(model_dir.glob("*.gguf")):
        return _gguf_chat(model_dir, options)
    _need_safetensors(model_dir, config)
    return None, 0


def _gguf_chat(model_dir: Path, options: ModalityOptions) -> Built:
    """GGUF weights are served by a supervised llama-server, so the binary is the dependency."""
    binary = find_llama_server(options.llama_server)
    if binary is None:
        raise UnsupportedModel(
            f"needs optional dependencies: llama-server (GGUF chat models); {INSTALL_HINT}"
        )
    try:
        info = read_info(gguf_weights(model_dir))
    except (GgufFolderError, GgufError) as exc:
        raise UnsupportedModel(f"{model_dir.name}: {exc}") from exc
    scratch = LLAMA_BASE_BYTES + info.vocab_size * LLAMA_UBATCH_TOKENS * LLAMA_LOGITS_BYTES
    return chat_capabilities(server_version(binary)), scratch


def _lm_scratch(config: dict[str, Any], options: ModalityOptions) -> int:
    text = _text_config(config)
    hidden = int(text["hidden_size"])
    inter = int(text.get("intermediate_size", 4 * hidden))
    per_token = (ACTIVATION_WIDTHS * hidden + MLP_WIDTHS * inter) * BYTES_PER_ELEMENT
    return BATCH_TOKEN_BUDGET * per_token + SLACK_BYTES


def _gguf_embedding(model_dir: Path, options: ModalityOptions) -> Built:
    """A pooled GGUF model is served by a supervised llama-server, as GGUF chat is."""
    binary = find_llama_server(options.llama_server)
    if binary is None:
        raise UnsupportedModel(
            f"needs optional dependencies: llama-server (GGUF embedding models); {INSTALL_HINT}"
        )
    try:
        model = read_embedding_model(model_dir)
    except (GgufFolderError, GgufError) as exc:
        raise UnsupportedModel(f"{model_dir.name}: {exc}") from exc
    if model.projector is not None and importlib.util.find_spec("PIL") is None:
        raise UnsupportedModel(
            "needs optional dependencies: PIL (extra 'vision', image inputs); "
            "install with `uv sync --extra vision`"
        )
    context = EMBEDDING_SLOTS * options.max_input_tokens
    kv = context * model.info.kv_bytes_per_token + EMBEDDING_SLOTS * model.info.state_bytes_per_seq
    compute = options.max_input_tokens * model.hidden_size * LLAMA_EMBED_ACTIVATION_BYTES
    scratch = LLAMA_BASE_BYTES + kv + compute
    if model.projector is not None and model.family.image_tokens is not None:
        merge = model.projector.merge_size
        patches = model.family.image_tokens[1] * merge * merge
        scratch += EMBEDDING_SLOTS * patches * LLAMA_IMAGE_PATCH_BYTES
    return capabilities_of(model, options, server_version(binary)), scratch


def _omni_embedding(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    """WeMM-Embedding-Omni on MLX: text, plus each modality whose decoder is installed."""
    _need_safetensors(model_dir, config)
    try:
        omni = omni_config(config)
    except OmniConfigError as exc:
        raise UnsupportedModel(f"{model_dir.name}: {exc}") from exc
    return omni_capabilities(omni, options, available_media()), omni_scratch_bytes(omni, options)


def _embedding(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    if not config and any(model_dir.glob("*.gguf")):
        return _gguf_embedding(model_dir, options)
    if is_omni_config(config):
        return _omni_embedding(model_dir, config, options)
    _need_safetensors(model_dir, config)
    hidden = int(_text_config(config)["hidden_size"])
    return embedding_capabilities(hidden, options), _lm_scratch(config, options)


def _rerank(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    _need_safetensors(model_dir, config)
    return rerank_capabilities(options), _lm_scratch(config, options)


def kv_bytes_per_token(text: dict[str, Any]) -> int:
    heads = int(text["num_attention_heads"])
    kv_heads = int(text.get("num_key_value_heads", heads))
    head_dim = int(text.get("head_dim", int(text["hidden_size"]) // heads))
    width = 2 * kv_heads * head_dim
    # Sparse attention keeps its indexer's keys next to the KV: one per token, and one more
    # for every compressed block of tokens.
    if text.get("indexer_compress_ratio"):
        index = int(text.get("indexer_kv_heads", 1)) * int(text["indexer_head_dim"])
        width += index + math.ceil(index / int(text["indexer_compress_ratio"]))
    return _attention_layers(text) * width * BYTES_PER_ELEMENT


def _hyper_connection_bytes(text: dict[str, Any], chunk_tokens: int = HYPER_CHUNK_TOKENS) -> int:
    """The working memory of reading `chunk_tokens` tokens of a prompt through the streams."""
    streams = int(text.get("hc_count", 1))
    if streams <= 1:
        return 0
    return streams * int(text["hidden_size"]) * chunk_tokens * HYPER_WIDTHS * BYTES_PER_ELEMENT


def prefill_activation_bytes_per_token(text: dict[str, Any]) -> int:
    """Working memory one prompt token costs while it is read, from the model's shape alone;
    0 when the configuration does not give the shape.

    A prior: the engine replaces it with what its own prompt passes measure. The estimate of a
    hyper-connection model was calibrated on a whole pass, so it stands for the layers too.
    """
    streams = _hyper_connection_bytes(text, 1)
    if streams:
        return streams
    layers = int(text.get("num_hidden_layers", 0)) * int(text["hidden_size"])
    return layers * PREFILL_LAYER_WIDTHS * BYTES_PER_ELEMENT


def _attention_layers(text: dict[str, Any]) -> int:
    """Layers whose cache grows with the prompt; a recurrent layer keeps a state of fixed size."""
    layers = int(text["num_hidden_layers"])
    types = text.get("layer_types")
    if not isinstance(types, list) or len(types) != layers:
        return layers
    return layers - types.count(LINEAR_ATTENTION)


def _ngram_table(model_dir: Path, config: dict[str, Any]) -> ngram_table.TableInfo | None:
    try:
        return ngram_table.find(model_dir, config)
    except ngram_table.NgramTableError as exc:
        raise UnsupportedModel(f"{model_dir.name}: {exc}") from exc


def _vision(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    _need_safetensors(model_dir, config)
    _ngram_table(model_dir, config)
    vision_config = config.get("vision_config")
    if not isinstance(vision_config, dict):
        raise UnsupportedModel(f"{model_dir.name} has no vision_config; it is not a vision model")
    per_image = tokens_per_image(vision_config, options)
    positions = (
        options.max_images * per_image + VISION_PROMPT_TOKENS + VISION_DEFAULT_MAX_NEW_TOKENS
    )
    patch = int(vision_config.get("patch_size", 16))
    patches = options.vision_max_pixels // (patch * patch)
    hidden = int(vision_config.get("hidden_size", DEFAULT_ENCODER_HIDDEN))
    encoder = options.max_images * patches * hidden * ENCODER_WIDTHS * BYTES_PER_ELEMENT
    kv = kv_bytes_per_token(_text_config(config))
    scratch = positions * kv + encoder + SLACK_BYTES
    row = (per_image + VISION_ROW_PROMPT_TOKENS + VISION_ROW_NEW_TOKENS) * kv
    row += patches * hidden * ENCODER_WIDTHS * BYTES_PER_ELEMENT
    concurrency = vision_concurrency(options, str(config.get("model_type", "")))
    scratch += (concurrency - 1) * row + _hyper_connection_bytes(
        _text_config(config),
        options.vision_prefill_tokens or modality_options.DEFAULT_VISION_PREFILL_TOKENS,
    )
    structured = STRUCTURED_OUTPUT if guides_available(model_dir) else ()
    return vision_capabilities(options, structured, concurrency), int(
        scratch * VISION_SAFETY_FACTOR
    )


# llama.cpp compute buffers: a fixed graph allowance plus the logits of one physical batch.
LLAMA_BASE_BYTES: Final = 768 * MIB
LLAMA_UBATCH_TOKENS: Final = 512
LLAMA_LOGITS_BYTES: Final = 8
# Embedding compute buffers per batch token and hidden unit, in bytes (calibrated live).
LLAMA_EMBED_ACTIVATION_BYTES: Final = 64
# Vision encoder activations of one image patch; measured on WeMM-Embedding-Omni with four
# concurrent maximum-size images (4.85 GB resident against 1.47 GB of weights).
LLAMA_IMAGE_PATCH_BYTES: Final = 16 * 1024
VISION_SAFETY_FACTOR: Final = 1.15  # the measured peak sat within 4 percent of the raw estimate
ASR_WHISPER_WORKING_BYTES: Final = 1024 * MIB
ASR_WHISPER_MLX_WORKING_BYTES: Final = 2304 * MIB  # measured: 1.8 GiB over the audio and weights
ASR_CTRANSLATE2_WORKING_BYTES: Final = 1536 * MIB  # int8 model copies on the CPU side
FAMILY_MODULES: Final = {
    AsrFamily.WHISPER_CPP: ("whispercpp", ("pywhispercpp",)),
    AsrFamily.CTRANSLATE2: ("ctranslate2", ("faster_whisper",)),
}


def _asr_features(model_dir: Path, config: dict[str, Any], family: AsrFamily) -> AsrFeatures:
    match family:
        case AsrFamily.PARAKEET:
            _need_safetensors(model_dir, config)
            rate = int(config["preprocessor"].get("sample_rate", config.get("sample_rate", 16000)))
            return parakeet_features(rate, readme_languages(model_dir))
        case AsrFamily.NEMOTRON:
            _need_safetensors(model_dir, config)
            rate = int(config["preprocessor"].get("sample_rate", 16000))
            return nemotron_features(rate, tuple(sorted(nemotron_prompt_keys(config))))
        case AsrFamily.WHISPER_MLX:
            _need_safetensors(model_dir, config)
            return whisper_features(MLX, GPU)
        case AsrFamily.WHISPER_CPP:
            return whisper_features(WHISPER_CPP, GPU)
        case AsrFamily.CTRANSLATE2:
            return whisper_features(CTRANSLATE2, CPU)


def _asr(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    family = asr_family(model_dir, config)
    if family is None:
        raise UnsupportedModel(_asr_refusal(model_dir, config))
    features = _asr_features(model_dir, config, family)
    live = live_features(live_info(family, config), features.sample_rate, options)
    capabilities = asr_capabilities(
        sample_rate=features.sample_rate,
        languages=features.languages,
        language_detection=features.language_detection,
        timestamps=features.timestamps,
        word_timestamps=features.word_timestamps,
        tasks=features.tasks,
        prompt=features.prompt,
        formats=accepted_audio_formats(),
        options=options,
        backend=features.name,
        device=features.device,
        live=live,
    )
    seconds = int(options.max_audio_seconds)
    pcm = seconds * features.sample_rate * PCM_BYTES_PER_SAMPLE
    if family in (AsrFamily.PARAKEET, AsrFamily.NEMOTRON):
        working = min(seconds, ASR_CHUNK_SECONDS) * ASR_CHUNK_BYTES_PER_SECOND
    elif family is AsrFamily.CTRANSLATE2:
        working = ASR_CTRANSLATE2_WORKING_BYTES
    elif family is AsrFamily.WHISPER_MLX:
        working = ASR_WHISPER_MLX_WORKING_BYTES
    else:
        working = ASR_WHISPER_WORKING_BYTES
    return capabilities, pcm + working + live.working_bytes + SLACK_BYTES


def _asr_refusal(model_dir: Path, config: dict[str, Any]) -> str:
    if any(gguf_architecture(p) == "asr" for p in model_dir.glob("*.gguf")):
        return (
            f"{model_dir.name} holds a GGUF speech model (transcribe.cpp format) that no runtime "
            "in this engine reads; use the MLX conversion of the same model"
        )
    return f"{model_dir.name} is not a speech model the engine can run"


def _tts(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    model_type = str(config.get("model_type", ""))
    if {"istftnet", "plbert"} <= config.keys():
        family = "kokoro"
        capabilities, rate = _kokoro(model_dir, config, options)
    elif model_type == "qwen3_tts":
        family = "qwen3_tts"
        capabilities, rate = _qwen3_tts(model_dir, config, options)
    elif model_type == "chatterbox":
        family = "chatterbox"
        capabilities, rate = _chatterbox(model_dir, config, options)
    elif model_type == "kugelaudio":
        family = "kugelaudio"
        capabilities, rate = _kugel(model_dir, config, options)
    else:
        raise UnsupportedModel(
            f"{model_dir.name} is not a Kokoro, Qwen3-TTS, Chatterbox or KugelAudio model; "
            "no other "
            "text-to-speech model has been validated"
        )
    audio = int(options.max_tts_chars * TTS_SECONDS_PER_CHAR * rate * PCM_BYTES_PER_SAMPLE)
    clone = (
        options.max_reference_seconds * rate * PCM_BYTES_PER_SAMPLE if _clones(capabilities) else 0
    )
    return capabilities, TTS_BASE_BYTES[family] + audio + int(clone)


def _clones(capabilities: dict[str, Any]) -> bool:
    return capabilities["tts"]["voice_cloning"] is not None


def _kokoro(
    model_dir: Path, config: dict[str, Any], options: ModalityOptions
) -> tuple[dict[str, Any], int]:
    _need_safetensors(model_dir, config)
    voices = kokoro_voices(model_dir / "voices")
    if not voices:
        raise UnsupportedModel(f"{model_dir.name}/voices holds no usable voice packs")
    capabilities = tts_capabilities(
        sample_rate=KOKORO_SAMPLE_RATE,
        voices=voices,
        default_voice=kokoro_default_voice(voices),
        languages=KOKORO_LANGUAGES,
        speed_range=KOKORO_SPEED_RANGE,
        options=options,
        voices_by_language=kokoro_voices_by_language(voices),
    )
    return capabilities, KOKORO_SAMPLE_RATE


def _qwen3_tts(
    model_dir: Path, config: dict[str, Any], options: ModalityOptions
) -> tuple[dict[str, Any], int]:
    _need_safetensors(model_dir, config)
    variant = str(config.get("tts_model_type", ""))
    if variant not in QWEN3_MODEL_TYPES:
        raise UnsupportedModel(
            f"{model_dir.name} is a Qwen3-TTS {variant or 'unknown'} model; "
            "only the CustomVoice and "
            "Base variants are wired in"
        )
    rate = _qwen3_sample_rate(model_dir)
    if variant == QWEN3_CUSTOM_VOICE:
        speakers = config.get("talker_config", {}).get("spk_id", {})
        voices = tuple(sorted(str(name).lower() for name in speakers))
        if not voices:
            raise UnsupportedModel(f"{model_dir.name} has no preset speakers")
        capabilities = tts_capabilities(
            sample_rate=rate,
            voices=voices,
            default_voice=qwen3_default_voice(voices),
            languages=QWEN3_LANGUAGES,
            speed_range=QWEN3_SPEED_RANGE,
            options=options,
            instructions=True,
        )
    else:
        capabilities = tts_capabilities(
            sample_rate=rate,
            voices=(),
            default_voice="",
            languages=QWEN3_LANGUAGES,
            speed_range=QWEN3_SPEED_RANGE,
            options=options,
            voice_cloning=voice_cloning_capabilities(
                options, reference_text=REFERENCE_REQUIRED, reference_required=True
            ),
        )
    return capabilities, rate


def _kugel(
    model_dir: Path, config: dict[str, Any], options: ModalityOptions
) -> tuple[dict[str, Any], int]:
    _need_safetensors(model_dir, config)
    capabilities = tts_capabilities(
        sample_rate=KUGEL_SAMPLE_RATE,
        voices=(KUGEL_VOICE,),
        default_voice=KUGEL_VOICE,
        languages=KUGEL_LANGUAGES,
        speed_range=KUGEL_SPEED_RANGE,
        options=options,
    )
    return capabilities, KUGEL_SAMPLE_RATE


def _chatterbox(
    model_dir: Path, config: dict[str, Any], options: ModalityOptions
) -> tuple[dict[str, Any], int]:
    _need_safetensors(model_dir, config)
    if not config.get("multilingual"):
        raise UnsupportedModel(
            f"{model_dir.name} is an English-only Chatterbox; the multilingual one is wired in"
        )
    capabilities = tts_capabilities(
        sample_rate=CHATTERBOX_SAMPLE_RATE,
        voices=(),
        default_voice="",
        languages=CHATTERBOX_LANGUAGES,
        speed_range=CHATTERBOX_SPEED_RANGE,
        options=options,
        voice_cloning=voice_cloning_capabilities(
            options, reference_text=REFERENCE_IGNORED, reference_required=True
        ),
    )
    return capabilities, CHATTERBOX_SAMPLE_RATE


def _qwen3_sample_rate(model_dir: Path) -> int:
    path = model_dir / "speech_tokenizer" / "config.json"
    try:
        return int(json.loads(path.read_text())["output_sample_rate"])
    except (OSError, ValueError, KeyError) as exc:
        raise UnsupportedModel(f"{path} does not name the output sample rate: {exc}") from exc


IMAGE_BYTES_PER_PIXEL: Final = 14336  # measured: 12 GiB over the weights at 1024 x 1024


def _image(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    if not is_flux_folder(model_dir):
        raise UnsupportedModel(
            f"{model_dir.name} is not a FLUX folder in the mflux layout; no other image model "
            "is wired in"
        )
    shards = [model_dir / name for name in ("transformer", "text_encoder", "vae")]
    if not all(any(p.glob("*.safetensors")) for p in shards):
        raise UnsupportedModel(
            f"{model_dir.name} has no .safetensors shards in its model directories"
        )
    features = flux_features(flux_variant(model_dir))
    capabilities = image_capabilities(
        options=options,
        side_multiple=features.side_multiple,
        default_steps=features.default_steps,
        max_steps=features.max_steps,
        guidance=features.guidance,
        negative_prompt=features.negative_prompt,
        backend=features.name,
        device=features.device,
    )
    scratch = options.max_gen_pixels * IMAGE_BYTES_PER_PIXEL + SLACK_BYTES
    return capabilities, scratch


def _separation(model_dir: Path, config: dict[str, Any], options: ModalityOptions) -> Built:
    _need_safetensors(model_dir, config)
    try:
        cfg = SepformerConfig.from_dict(config)
        features = sepformer_features(cfg, options.separation_window_bytes, MLX, GPU)
        scratch = scratch_bytes(cfg, options)
    except SepformerConfigError as exc:
        raise UnsupportedModel(f"{model_dir.name}: {exc}") from exc
    return separation_capabilities_of(features, options, accepted_audio_formats()), scratch


_BUILDERS: Final[dict[Kind, Builder]] = {
    Kind.CHAT: _chat,
    Kind.EMBEDDING: _embedding,
    Kind.RERANK: _rerank,
    Kind.VISION: _vision,
    Kind.ASR: _asr,
    Kind.TTS: _tts,
    Kind.IMAGE: _image,
    Kind.SEPARATION: _separation,
}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="silica_engine --probe")
    parser.add_argument("--probe", type=Path, required=True, metavar="MODEL_PATH")
    modality_options.add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        options = modality_options.from_args(args)
        result = probe_model(args.probe.expanduser().resolve(), options)
    except (modality_options.OptionsError, ProbeError, OSError) as exc:
        sys.stderr.write(f"silica_engine --probe: {exc}\n")
        return EXIT_PROBE_FAILED if isinstance(exc, ProbeError | OSError) else EXIT_USAGE
    sys.stdout.write(json.dumps(result.to_json(), separators=(",", ":")) + "\n")
    return 0

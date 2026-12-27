"""Offline tool: SpeechBrain SepFormer checkpoint folder -> Silica model folder.

Not part of the runtime and never imported by it: it reads the PyTorch checkpoints, so it needs
torch (the engine's dev environment has it). The runtime reads the result with
`silica_engine.modalities.sepformer.load_sepformer`.

    uv run python tools/convert_sepformer.py SRC_DIR DEST_DIR [--dtype float32|float16]

SRC_DIR holds encoder.ckpt, masknet.ckpt, decoder.ckpt and hyperparams.yaml (the Hugging Face
folder of speechbrain/sepformer-whamr16k). DEST_DIR gets config.json, model.safetensors and a
README.md carrying the licence. The recomputable `pe` position tables are dropped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from numpy.typing import NDArray
from safetensors.numpy import save_file

Tensors = dict[str, NDArray[np.float32]]

MODEL_TYPE: Final = "sepformer"
DTYPES: Final = {"float32": np.float32, "float16": np.float16}
GROUP_NORM_EPS: Final = 1e-8  # speechbrain select_norm("ln") default
LAYER_NORM_EPS: Final = 1e-6  # speechbrain TransformerEncoderLayer
MAX_POSITIONS: Final = 2500  # speechbrain PositionalEncoding default (max_len)
SOURCE: Final = "https://huggingface.co/speechbrain/sepformer-whamr16k"
LICENSE: Final = "apache-2.0"

_LAYER = re.compile(r"dual_mdl\.(\d+)\.(intra|inter)_mdl\.mdl\.layers\.(\d+)\.(.+)$")
_STACK_NORM = re.compile(r"dual_mdl\.(\d+)\.(intra|inter)_mdl\.mdl\.norm\.norm\.(weight|bias)$")
_BLOCK_NORM = re.compile(r"dual_mdl\.(\d+)\.(intra|inter)_norm\.(weight|bias)$")
_STACK_PE = re.compile(r"dual_mdl\.\d+\.(intra|inter)_mdl\.pos_enc\.pe$")
_LAYER_PARTS: Final = {
    "self_att.att.in_proj_weight": "qkv.weight",
    "self_att.att.in_proj_bias": "qkv.bias",
    "self_att.att.out_proj.weight": "out.weight",
    "self_att.att.out_proj.bias": "out.bias",
    "pos_ffn.ffn.0.weight": "ffn_in.weight",
    "pos_ffn.ffn.0.bias": "ffn_in.bias",
    "pos_ffn.ffn.3.weight": "ffn_out.weight",
    "pos_ffn.ffn.3.bias": "ffn_out.bias",
    "norm1.norm.weight": "norm1.weight",
    "norm1.norm.bias": "norm1.bias",
    "norm2.norm.weight": "norm2.weight",
    "norm2.norm.bias": "norm2.bias",
}
_MASKNET_DIRECT: Final = {
    "norm.weight": "masknet.norm.weight",
    "norm.bias": "masknet.norm.bias",
    "conv2d.bias": "masknet.spk_proj.bias",
    "prelu.weight": "masknet.prelu.weight",
    "output.0.bias": "masknet.out.bias",
    "output_gate.0.bias": "masknet.gate.bias",
}
# 1x1 convolutions become linear layers: drop the trailing kernel axes.
_MASKNET_POINTWISE: Final = {
    "conv1d.weight": "masknet.proj.weight",
    "conv2d.weight": "masknet.spk_proj.weight",
    "end_conv1x1.weight": "masknet.end_proj.weight",
    "output.0.weight": "masknet.out.weight",
    "output_gate.0.weight": "masknet.gate.weight",
}


class ConversionError(ValueError):
    """The checkpoint does not have the layout this converter knows."""


def convert_masknet(source: Tensors) -> Tensors:
    out: Tensors = {}
    for key, value in source.items():
        if _STACK_PE.match(key):
            continue
        if key in _MASKNET_DIRECT:
            out[_MASKNET_DIRECT[key]] = value
        elif key in _MASKNET_POINTWISE:
            out[_MASKNET_POINTWISE[key]] = value.reshape(value.shape[:2])
        elif match := _LAYER.match(key):
            block, stack, layer, rest = match.groups()
            if rest not in _LAYER_PARTS:
                raise ConversionError(f"unexpected transformer tensor {key}")
            out[f"masknet.blocks.{block}.{stack}.layers.{layer}.{_LAYER_PARTS[rest]}"] = value
        elif match := _STACK_NORM.match(key):
            block, stack, kind = match.groups()
            out[f"masknet.blocks.{block}.{stack}.norm.{kind}"] = value
        elif match := _BLOCK_NORM.match(key):
            block, stack, kind = match.groups()
            out[f"masknet.blocks.{block}.{stack}_norm.{kind}"] = value
        else:
            raise ConversionError(f"unexpected masknet tensor {key}")
    return out


def convert(encoder: Tensors, masknet: Tensors, decoder: Tensors) -> Tensors:
    """MLX layout of the three checkpoints; every source tensor must be consumed."""
    if set(encoder) != {"conv1d.weight"} or set(decoder) != {"weight"}:
        raise ConversionError("encoder.ckpt and decoder.ckpt must each hold one weight")
    out = convert_masknet(masknet)
    # Conv1d: [out, in, k] -> MLX [out, k, in].
    out["encoder.weight"] = encoder["conv1d.weight"].transpose(0, 2, 1)
    # ConvTranspose1d [in, 1, k] -> one linear layer from channels onto the kernel's samples.
    if decoder["weight"].shape[1] != 1:
        raise ConversionError("the decoder must write one channel")
    out["decoder.weight"] = decoder["weight"][:, 0, :].T
    return {key: np.ascontiguousarray(value) for key, value in out.items()}


def read_hyperparams(path: Path) -> dict[str, Any]:
    """hyperparams.yaml uses `!new:` constructors; read them as plain mappings."""

    class Loader(yaml.SafeLoader):
        pass

    def construct(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> Any:
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        return loader.construct_scalar(node)  # type: ignore[arg-type]

    Loader.add_multi_constructor("!", construct)
    Loader.add_constructor("!ref", lambda loader, node: loader.construct_scalar(node))  # type: ignore[arg-type]
    loaded = yaml.load(path.read_text(), Loader=Loader)  # noqa: S506 - restricted subclass of SafeLoader
    if not isinstance(loaded, dict):
        raise ConversionError(f"{path} is not a mapping")
    return loaded


def build_config(hp: dict[str, Any], tensors: Tensors) -> dict[str, Any]:
    """config.json from the hyperparameters, checked against the tensor shapes."""
    try:
        mask = hp["MaskNet"]
        intra, inter = hp["SBtfintra"], hp["SBtfinter"]
        encoder = hp["Encoder"]
        decoder = hp["Decoder"]
        speakers = int(hp["num_spks"])
        config: dict[str, Any] = {
            "model_type": MODEL_TYPE,
            "architectures": ["SepFormer"],
            "sample_rate": int(hp["sample_rate"]),
            "num_speakers": speakers,
            "encoder_kernel_size": int(encoder["kernel_size"]),
            "channels": int(encoder["out_channels"]),
            "chunk_size": int(mask["K"]),
            "num_blocks": int(mask["num_layers"]),
            "num_transformer_layers": int(intra["num_layers"]),
            "num_heads": int(intra["nhead"]),
            "ffn_dim": int(intra["d_ffn"]),
            "max_positions": MAX_POSITIONS,
            "layer_norm_eps": LAYER_NORM_EPS,
            "group_norm_eps": GROUP_NORM_EPS,
            "license": LICENSE,
            "source": SOURCE,
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ConversionError(
            f"hyperparams.yaml lacks a field this converter reads: {exc!r}"
        ) from exc
    unsupported = {
        "norm": mask.get("norm") == "ln",
        "skip_around_intra": mask.get("skip_around_intra") is True,
        "linear_layer_after_inter_intra": mask.get("linear_layer_after_inter_intra") is False,
        "norm_before": intra.get("norm_before") is True and inter.get("norm_before") is True,
        "positional encoding": intra.get("use_positional_encoding") is True,
        "equal stacks": {k: intra[k] for k in ("num_layers", "d_model", "nhead", "d_ffn")}
        == {k: inter[k] for k in ("num_layers", "d_model", "nhead", "d_ffn")},
        "decoder": decoder.get("bias") is False and int(decoder["out_channels"]) == 1,
        "d_model": int(intra["d_model"]) == config["channels"],
        "stride": int(decoder["stride"]) * 2 == config["encoder_kernel_size"],
    }
    broken = [name for name, ok in unsupported.items() if not ok]
    if broken:
        raise ConversionError(f"hyperparameters outside what the runtime implements: {broken}")
    expected = {
        "masknet.spk_proj.weight": (config["channels"] * speakers, config["channels"]),
        "masknet.blocks.0.intra.layers.0.ffn_in.weight": (config["ffn_dim"], config["channels"]),
        "encoder.weight": (config["channels"], config["encoder_kernel_size"], 1),
        "decoder.weight": (config["encoder_kernel_size"], config["channels"]),
    }
    for name, shape in expected.items():
        if tuple(tensors[name].shape) != shape:
            raise ConversionError(f"{name} is {tensors[name].shape}, hyperparameters say {shape}")
    layers = {k for k in tensors if ".intra.layers." in k and k.startswith("masknet.blocks.0.")}
    if len({k.split(".")[5] for k in layers}) != config["num_transformer_layers"]:
        raise ConversionError("layer count differs from hyperparameters")
    return config


def _load_ckpt(path: Path) -> Tensors:
    import torch  # noqa: PLC0415 - converter only

    state = torch.load(path, map_location="cpu", weights_only=True)
    return {key: value.numpy().astype(np.float32) for key, value in state.items()}


def write_folder(dest: Path, config: dict[str, Any], tensors: Tensors, dtype: str) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    cast = {key: value.astype(DTYPES[dtype]) for key, value in tensors.items()}
    config = {**config, "torch_dtype": dtype}
    save_file(cast, str(dest / "model.safetensors"), metadata={"format": "mlx"})
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (dest / "README.md").write_text(
        "---\n"
        f"license: {LICENSE}\n"
        "library_name: mlx\n"
        "pipeline_tag: audio-to-audio\n"
        "tags:\n- speech-separation\n- sepformer\n"
        "---\n\n"
        "# SepFormer whamr16k (MLX)\n\n"
        f"Two-speaker speech separation at {config['sample_rate']} Hz, converted from "
        f"{SOURCE} (Apache-2.0, SpeechBrain) by `tools/convert_sepformer.py`.\n"
        f"Weights are stored as {dtype}.\n"
    )
    return (dest / "model.safetensors").stat().st_size


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    args = parser.parse_args(argv)
    src: Path = args.source
    tensors = convert(
        _load_ckpt(src / "encoder.ckpt"),
        _load_ckpt(src / "masknet.ckpt"),
        _load_ckpt(src / "decoder.ckpt"),
    )
    config = build_config(read_hyperparams(src / "hyperparams.yaml"), tensors)
    size = write_folder(args.dest, config, tensors, args.dtype)
    sys.stdout.write(f"{args.dest}: {len(tensors)} tensors, {size} bytes, {args.dtype}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

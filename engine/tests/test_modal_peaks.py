"""Measured peak memory of every supported folder against what the probe promises.

Live and slow: skipped unless SILICA_TEST_MODAL=1. Each folder is loaded in a real engine process
and then given the largest request its capabilities allow; the process' lifetime peak footprint
(the number the kernel enforces) must stay under `weights x 1.05 + 1.5 GiB + scratch_bytes`, the
budget the gateway grants, with 15 percent of headroom. Set SILICA_PEAKS_OUT to a file to get the
measurements as JSON lines (folder, weights, load peak, request peak, scratch).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
from harness import EngineProcess, models_root

from silica_engine import protocol
from silica_engine.modalities import options as modality_options
from silica_engine.modalities import probe
from silica_engine.modalities.frames import (
    Embed,
    GenerateImage,
    Rerank,
    Separate,
    Speak,
    Transcribe,
)

pytestmark = pytest.mark.modal

ROOT = models_root()
ENABLED = os.environ.get("SILICA_TEST_MODAL") == "1"
OUT = os.environ.get("SILICA_PEAKS_OUT")
GIB: Final = 1024**3
HEADROOM: Final = 1.15
GATEWAY_WEIGHT_FACTOR: Final = 1.05
GATEWAY_FIXED_BYTES: Final = GIB + GIB // 2  # 512 MiB runtime overhead + 1 GiB margin
LIMITS: Final = (
    "--hard-limit-bytes",
    str(48 * GIB),
    "--memory-limit-bytes",
    str(44 * GIB),
    "--swap-limit-bytes",
    str(16 * GIB),
)
SPEECH_TEXT: Final = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
REQUEST_TIMEOUT_S: Final = 3600.0
# The audio of the largest ASR request: the engine is started with this as its limit, so the
# probe budget is the one for exactly this request. A CPU model decodes in about real time.
ASR_SECONDS: Final = {"cpu": 600.0, "gpu": 3600.0}
ASR_MAX_BYTES: Final = 300 * 1024**2
# Separation runs the whole model over the audio (about 0.07 s per audio second), so its largest
# request is ten minutes: the engine is started with this limit and the probe budgets for it.
SEPARATION_SECONDS: Final = 600.0
# Folders whose real-time factor makes a 4096-character request take minutes.
# The 35B GGUF is never loaded on this machine (a standing rule of the owner); the llama.cpp
# budget is the same formula and is checked on the smaller model.
MAX_CHAT_WEIGHTS: Final = 8 * GIB
CHAT_SLOTS: Final = 4
CHAT_CONTEXT: Final = 4096
SLOW_TTS: Final = {"kugelaudio-0-open": ("--max-tts-chars", "1024")}
RUSAGE_INFO_V4: Final = 4


class _RusageV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in [
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
            "ri_child_user_time",
            "ri_child_system_time",
            "ri_child_pkg_idle_wkups",
            "ri_child_interrupt_wkups",
            "ri_child_pageins",
            "ri_child_elapsed_abstime",
            "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
            "ri_cpu_time_qos_default",
            "ri_cpu_time_qos_maintenance",
            "ri_cpu_time_qos_background",
            "ri_cpu_time_qos_utility",
            "ri_cpu_time_qos_legacy",
            "ri_cpu_time_qos_user_initiated",
            "ri_cpu_time_qos_user_interactive",
            "ri_billed_system_time",
            "ri_serviced_system_time",
            "ri_logical_writes",
            "ri_lifetime_max_phys_footprint",
            "ri_instructions",
            "ri_cycles",
            "ri_billed_energy",
            "ri_serviced_energy",
            "ri_interval_max_phys_footprint",
            "ri_runnable_time",
        ]
    ]


def descendants(pid: int) -> list[int]:
    """Every process below `pid`: llama-server runs under a guard under the engine."""
    done = subprocess.run(
        ["/usr/bin/pgrep", "-P", str(pid)], capture_output=True, text=True, check=False
    )
    children = [int(p) for p in done.stdout.split()]
    return children + [grandchild for child in children for grandchild in descendants(child)]


def total_peak(pid: int) -> int:
    """Peak footprint of the engine and of everything it started (an upper bound of the sum)."""
    return lifetime_peak(pid) + sum(lifetime_peak(child) for child in descendants(pid))


def lifetime_peak(pid: int) -> int:
    """The highest footprint the kernel has charged the process so far."""
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = _RusageV4()
    if libproc.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return int(info.ri_lifetime_max_phys_footprint)


def supported_folders() -> list[str]:
    if not ENABLED or not ROOT.is_dir():
        return []
    options = modality_options.ModalityOptions()
    names = []
    for folder in sorted(ROOT.iterdir()):
        try:
            found = probe.probe_model(folder, options)
        except probe.ProbeError:
            continue
        if not found.supported:
            continue
        if found.kind.value != "chat" or (
            found.capabilities is not None and found.weights_bytes <= MAX_CHAT_WEIGHTS
        ):
            names.append(folder.name)
    return names


def budget(weights: int, scratch: int, kv_budget: int = 0) -> int:
    return int(weights * GATEWAY_WEIGHT_FACTOR) + GATEWAY_FIXED_BYTES + scratch + kv_budget


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Thirty seconds of speech made once by Kokoro; ASR and cloning requests tile it."""
    folder = ROOT / "Kokoro-82M-bf16"
    if not ENABLED or not folder.is_dir():
        pytest.skip("needs SILICA_TEST_MODAL=1 and the Kokoro folder")
    media = Path(tempfile.mkdtemp(prefix="silica-media-"))
    media.chmod(0o700)
    engine = EngineProcess(folder, *LIMITS, "--media-dir", str(media))
    try:
        engine.send(Speak(id="s", text=SPEECH_TEXT * 5, voice="af_heart"))
        end = _wait(engine, "s")
        target = tmp_path_factory.mktemp("sample") / "speech.wav"
        shutil.copy(end.path, target)
        return target
    finally:
        engine.close()
        shutil.rmtree(media, ignore_errors=True)


def _wait(engine: EngineProcess, request_id: str) -> Any:
    while True:
        event = engine.read()
        if isinstance(event, protocol.Stats):
            continue
        if getattr(event, "id", None) != request_id:
            continue
        if isinstance(event, protocol.RequestError):
            raise AssertionError(f"{request_id}: {event.code}: {event.message}")
        if not isinstance(event, protocol.Accepted | protocol.Step) and not type(
            event
        ).__name__.startswith(("AudioStart", "AudioChunk", "ImageProgress")):
            return event


def _tiled_wav(sample: Path, target: Path, seconds: float) -> None:
    with wave.open(str(sample), "rb") as src:
        rate, frames = src.getframerate(), src.readframes(src.getnframes())
    unit = np.frombuffer(frames, dtype="<i2")
    count = int(seconds * rate)
    tiled = np.tile(unit, count // len(unit) + 1)[:count]
    with wave.open(str(target), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(tiled.astype("<i2").tobytes())


def _words(tokens: int) -> str:
    return " ".join(["hello"] * tokens)


def _requests(
    engine: EngineProcess, caps: dict[str, Any], media: Path, sample: Path, extra: tuple[str, ...]
) -> list[Callable[[], None]]:
    """The largest request of each kind, as callables that send it and wait for the answer."""
    kind = engine.ready.model.kind
    options = argparse.ArgumentParser()
    modality_options.add_arguments(options)
    limits = modality_options.from_args(options.parse_known_args(list(extra))[0])

    def run(op: Any) -> Callable[[], None]:
        def go() -> None:
            engine.send(op)
            _wait(engine, op.id)

        return go

    if kind == "embedding":
        texts = [_words(limits.max_input_tokens - 64)] * limits.max_batch
        return [run(Embed(id="e", input=texts))]
    if kind == "rerank":
        docs = [_words(limits.max_input_tokens // 2)] * limits.max_batch
        return [run(Rerank(id="r", query=_words(64), documents=docs))]
    if kind == "asr":
        seconds = limits.max_audio_seconds
        path = media / "long.wav"
        _tiled_wav(sample, path, seconds)
        return [run(Transcribe(id="a", path=str(path), word_timestamps=True, timestamps=True))]
    if kind == "separation":
        path = media / "mixture.wav"
        _tiled_wav(sample, path, limits.max_audio_seconds)
        return [run(Separate(id="p", path=str(path)))]
    if kind == "tts":
        tts = caps["tts"]
        text = (SPEECH_TEXT * (limits.max_tts_chars // len(SPEECH_TEXT) + 1))[
            : limits.max_tts_chars
        ]
        fields: dict[str, Any] = {"text": text, "language": None}
        clone = tts["voice_cloning"]
        if clone and clone["reference_required"]:
            reference = media / "reference.wav"
            _tiled_wav(sample, reference, min(clone["max_seconds"], 29.0))
            fields["reference_audio"] = str(reference)
        else:
            fields["voice"] = tts["default_voice"]
        return [run(Speak(id="t", **fields))]
    if kind == "image":
        side = int(limits.max_gen_pixels**0.5) // 16 * 16
        return [
            run(GenerateImage(id="i", prompt="a lighthouse at sunset", width=side, height=side))
        ]
    raise AssertionError(f"no max request for kind {kind}")


def _vision_request(
    engine: EngineProcess, media: Path, extra: tuple[str, ...]
) -> Callable[[], None]:
    from PIL import Image  # noqa: PLC0415 - optional extra

    options = argparse.ArgumentParser()
    modality_options.add_arguments(options)
    limits = modality_options.from_args(options.parse_known_args(list(extra))[0])
    rng = np.random.default_rng(0)
    side = 2048
    content: list[dict[str, Any]] = []
    for index in range(limits.max_images):
        path = media / f"noise-{index}.png"
        Image.fromarray(rng.integers(0, 255, (side, side, 3), dtype=np.uint8)).save(path)
        content.append({"type": "image", "path": str(path)})
    content.append({"type": "text", "text": "Describe every image in detail."})
    op = protocol.Generate(
        id="v",
        kind="chat",
        messages=[{"role": "user", "content": content}],
        max_tokens=256,
        sampling=protocol.Sampling(temperature=0.0),
    )

    def go() -> None:
        engine.send(op)
        while True:
            event = engine.read()
            if isinstance(event, protocol.RequestError) and event.id == "v":
                raise AssertionError(f"{event.code}: {event.message}")
            if isinstance(event, protocol.Step) and any(d.fin for d in event.d):
                return

    return go


def _chat_request(engine: EngineProcess) -> Callable[[], None]:
    """Every slot busy with a prompt that fills its share of the context."""
    slots = engine.ready.limits.max_num_seqs
    tokens = engine.ready.model.max_model_len // slots - 64
    ops = [
        protocol.Generate(id=f"c{i}", kind="completion", prompt=_words(tokens), max_tokens=16)
        for i in range(slots)
    ]

    def go() -> None:
        for op in ops:
            engine.send(op)
        pending = {op.id for op in ops}
        while pending:
            event = engine.read()
            if isinstance(event, protocol.RequestError) and event.id in pending:
                raise AssertionError(f"{event.code}: {event.message}")
            if isinstance(event, protocol.Step):
                pending -= {d.id for d in event.d if d.fin}

    return go


@pytest.fixture
def media() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="silica-media-"))
    path.chmod(0o700)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _probe(folder: Path, extra: tuple[str, ...]) -> probe.Probe:
    parser = argparse.ArgumentParser()
    modality_options.add_arguments(parser)
    return probe.probe_model(
        folder, modality_options.from_args(parser.parse_known_args(list(extra))[0])
    )


@pytest.mark.parametrize("name", supported_folders())
def test_measured_peak_fits_the_budget(name: str, media: Path, sample: Path) -> None:
    folder = ROOT / name
    extra = SLOW_TTS.get(name, ())
    found = _probe(folder, extra)
    if found.kind.value == "asr" and found.capabilities:
        seconds = ASR_SECONDS[found.capabilities["device"]]
        extra = ("--max-audio-seconds", str(seconds), "--max-audio-bytes", str(ASR_MAX_BYTES))
        found = _probe(folder, extra)
    if found.kind.value == "separation":
        extra = ("--max-audio-seconds", str(SEPARATION_SECONDS))
        found = _probe(folder, extra)
    if found.kind.value == "chat":
        extra = (
            "--max-num-seqs",
            str(CHAT_SLOTS),
            "--max-model-len",
            str(CHAT_CONTEXT),
        )
    engine = EngineProcess(folder, *LIMITS, "--media-dir", str(media), *extra)
    try:
        pid = engine.process.pid
        load_peak = total_peak(pid)
        caps = engine.ready.model.capabilities
        if found.kind.value == "chat":
            steps = [_chat_request(engine)]
        elif found.kind.value == "vision":
            steps = [_vision_request(engine, media, extra)]
        else:
            steps = _requests(engine, caps, media, sample, extra)
        for step in steps:
            step()
        request_peak = total_peak(pid)
        kv_budget = engine.ready.limits.kv_budget_bytes if found.kind.value == "chat" else 0
    finally:
        engine.close()
    allowed = budget(found.weights_bytes, found.scratch_bytes, kv_budget)
    record = {
        "folder": name,
        "kind": found.kind.value,
        "weights": found.weights_bytes,
        "load_peak": load_peak,
        "request_peak": request_peak,
        "scratch": found.scratch_bytes,
        "budget": allowed,
    }
    if OUT:
        with Path(OUT).open("a") as handle:
            handle.write(json.dumps(record) + "\n")
    assert request_peak * HEADROOM <= allowed, record
    assert load_peak <= request_peak

"""What an engine announces about live transcription (`capabilities.asr.live`), derived from the
options and the model folder alone, so that `--probe` and the running engine agree. No MLX."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from silica_engine.modalities.asr_families import AsrFamily
from silica_engine.modalities.options import ModalityOptions

MS_PER_S: Final = 1000
# One encoder frame of a streaming FastConformer is 80 ms; a chunk waits for lookahead + 1 frames.
ENCODER_FRAME_MS: Final = 80
PCM16_BYTES: Final = 2
FLOAT32_BYTES: Final = 4
# mlx-audio's streaming session refuses more than this much queued input (session.py).
MODEL_QUEUE_SECONDS: Final = 30.0
# A client may replay up to the model's queue (30 s) in one burst; the engine must also hold the
# audio that keeps arriving while it drains the burst. Twice the replay covers both.
PENDING_BURST_FACTOR: Final = 2.0
# Sessions served at once. A streaming session at the default delay takes 0.05 of the engine
# thread's time per second of audio (measured on Nemotron 3.5 0.6B, M2 Max; 0.08 at a delay of
# 560 ms, 0.12 to 0.14 at 320 ms), so eight take 0.4 of it at the default delay and leave the rest
# to batch requests.
# A re-transcribing session spaces its passes by the number of open sessions (see
# live_backends.PASS_SHARE), so its bound only limits memory and the latency the engine thread
# adds to every session.
DEFAULT_INCREMENTAL_SESSIONS: Final = 8
DEFAULT_RETRANSCRIBE_SESSIONS: Final = 4
# Memory a session holds besides its pending audio: the encoder caches of a streaming model
# (measured 14 MiB mid-turn), or the two copies (the buffer and the array handed to the model)
# of a re-transcription window.
STREAM_STATE_BYTES: Final = 16 * 1024 * 1024
RETRANSCRIBE_WINDOW_SECONDS: Final = 30.0
# Nominal delay of re-transcription: a word is sent once three consecutive passes show it, a
# pass is due every 0.5 s of audio, and the last word of a pass is held back. Measured on
# Parakeet TDT: the text trails the audio by about 1.5 s, the first words come 2 to 5 s in.
RETRANSCRIBE_DEFAULT_DELAY_MS: Final = 2000
# Delay of the streaming model when the client names none: 1120 ms, the context the checkpoint is
# published with. Measured on four LibriSpeech clips, text compared with the same model's batch
# transcription (word error rate): 0.49 at 320 ms, 0.37 at 560 ms, 0.0 at 1120 ms; on clean
# synthetic speech all delays match it. The price is the first word: 1.2 s after the speaker
# starts against 0.5 to 0.7 s at 320 and 560 ms, and the cost per second of audio is the lowest
# (0.05 of the engine against 0.08 and 0.12 to 0.14).
INCREMENTAL_DEFAULT_DELAY_MS: Final = 1120
STREAMING_ATTENTION_STYLE: Final = "chunked_limited"


@dataclass(frozen=True, slots=True)
class LiveBackendInfo:
    """What the model contributes: whether it decodes incrementally and which delays it offers."""

    incremental: bool
    delays_ms: tuple[int, ...]
    default_delay_ms: int


@dataclass(frozen=True, slots=True)
class LiveFeatures:
    incremental: bool
    sample_rate: int
    delays_ms: tuple[int, ...]
    default_delay_ms: int
    max_sessions: int
    max_pending_seconds: float

    def capabilities(self) -> dict[str, Any]:
        return {
            "incremental": self.incremental,
            "sample_rate": self.sample_rate,
            "delays_ms": list(self.delays_ms),
            "default_delay_ms": self.default_delay_ms,
            "max_sessions": self.max_sessions,
            "max_pending_seconds": self.max_pending_seconds,
        }

    @property
    def state_bytes(self) -> int:
        """Memory one session holds at most: pending audio plus its model-side state."""
        pending = int(self.max_pending_seconds * self.sample_rate) * PCM16_BYTES
        if self.incremental:
            return pending + STREAM_STATE_BYTES
        window = int(RETRANSCRIBE_WINDOW_SECONDS * self.sample_rate) * FLOAT32_BYTES * 2
        return pending + window

    @property
    def working_bytes(self) -> int:
        """Memory all sessions hold at most, for the probe's estimate."""
        return self.max_sessions * self.state_bytes


RETRANSCRIBE_INFO: Final = LiveBackendInfo(False, (), RETRANSCRIBE_DEFAULT_DELAY_MS)


def streaming_delays(att_context_size: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Delays (ms) a cache-aware streaming checkpoint offers: its right contexts, in frames of
    80 ms, plus the frame that completes a chunk."""
    return tuple(sorted({(right + 1) * ENCODER_FRAME_MS for _left, right in att_context_size}))


def nemotron_info(encoder: dict[str, Any]) -> LiveBackendInfo:
    """Live support of a Nemotron checkpoint from its `encoder` config block.

    Only the cache-aware (`chunked_limited`) layout is driven incrementally. A buffered
    ("Unified") checkpoint is served by re-transcription like the other models.
    """
    if encoder.get("att_context_style") != STREAMING_ATTENTION_STYLE:
        return RETRANSCRIBE_INFO
    delays = streaming_delays(encoder.get("att_context_size", []))
    if not delays:
        return RETRANSCRIBE_INFO
    default = min(delays, key=lambda delay: abs(delay - INCREMENTAL_DEFAULT_DELAY_MS))
    return LiveBackendInfo(True, delays, default)


def live_info(family: AsrFamily, config: dict[str, Any]) -> LiveBackendInfo:
    """Live support of a model family: streaming for a cache-aware Nemotron, else the
    re-transcription of the growing turn."""
    if family is AsrFamily.NEMOTRON:
        return nemotron_info(config.get("encoder", {}))
    return RETRANSCRIBE_INFO


def live_features(
    info: LiveBackendInfo, sample_rate: int, options: ModalityOptions
) -> LiveFeatures:
    """The announced limits: options win, else the defaults above."""
    default_sessions = (
        DEFAULT_INCREMENTAL_SESSIONS if info.incremental else DEFAULT_RETRANSCRIBE_SESSIONS
    )
    sessions = options.live_max_sessions or default_sessions
    pending = options.live_max_pending_seconds or MODEL_QUEUE_SECONDS * PENDING_BURST_FACTOR
    return LiveFeatures(
        incremental=info.incremental,
        sample_rate=sample_rate,
        delays_ms=info.delays_ms,
        default_delay_ms=info.default_delay_ms,
        max_sessions=sessions,
        max_pending_seconds=pending,
    )

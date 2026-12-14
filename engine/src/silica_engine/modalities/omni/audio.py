"""The audio tower of WeMM-Embedding-Omni: log-mel front end, Whisper encoder, Q-Former.

The encoder reads one 30 second window (3000 mel frames) and yields 1500 frames; every
`window_frames` of them are cross-attended by one learned query, so a window becomes
`1500 / window_frames` audio tokens (150 for the 0.2 second window of the checkpoint).
Parameter names are the checkpoint's, so the tower loads without a remap.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Final

import mlx.core as mx
import numpy as np
from mlx import nn

from silica_engine.modalities.omni.config import (
    ENCODER_WINDOW_BATCH,
    WHISPER_CHUNK_FRAMES,
    WHISPER_CHUNK_SECONDS,
    WHISPER_HOP_LENGTH,
    WHISPER_N_FFT,
    WHISPER_SAMPLE_RATE,
    AudioTowerConfig,
)

WHISPER_LAYER_NORM_EPS: Final = 1e-5
LOG_FLOOR: Final = 1e-10
# Log-mel values are clipped this far below the loudest bin of the window, then rescaled.
LOG_DYNAMIC_RANGE: Final = 8.0
LOG_OFFSET: Final = 4.0
LOG_SCALE: Final = 4.0
MEL_MAX_HZ: Final = 8000.0
# Slaney mel scale: linear below the knee, logarithmic above.
SLANEY_KNEE_HZ: Final = 1000.0
SLANEY_LINEAR_SLOPE: Final = 3.0 / 200.0
SLANEY_LOG_STEP: Final = math.log(6.4) / 27.0
# Audio shorter than this is zero-padded before it is windowed.
MIN_AUDIO_SAMPLES: Final = WHISPER_SAMPLE_RATE


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    knee_mel = SLANEY_KNEE_HZ * SLANEY_LINEAR_SLOPE
    safe = np.maximum(hz, SLANEY_KNEE_HZ)
    return np.where(
        hz >= SLANEY_KNEE_HZ,
        knee_mel + np.log(safe / SLANEY_KNEE_HZ) / SLANEY_LOG_STEP,
        hz * SLANEY_LINEAR_SLOPE,
    )


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    knee_mel = SLANEY_KNEE_HZ * SLANEY_LINEAR_SLOPE
    return np.where(
        mel >= knee_mel,
        SLANEY_KNEE_HZ * np.exp(SLANEY_LOG_STEP * (mel - knee_mel)),
        mel / SLANEY_LINEAR_SLOPE,
    )


@lru_cache(maxsize=4)
def mel_filters(mel_bins: int) -> np.ndarray:
    """Slaney-normalised triangular filter bank, shape (n_fft // 2 + 1, mel_bins)."""
    fft_freqs = np.linspace(0.0, WHISPER_SAMPLE_RATE / 2, WHISPER_N_FFT // 2 + 1)
    edges = _mel_to_hz(
        np.linspace(_hz_to_mel(np.array(0.0)), _hz_to_mel(np.array(MEL_MAX_HZ)), mel_bins + 2)
    )
    widths = np.diff(edges)
    slopes = edges[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / widths[:-1]
    up = slopes[:, 2:] / widths[1:]
    bank = np.maximum(0.0, np.minimum(down, up))
    return (bank * (2.0 / (edges[2 : mel_bins + 2] - edges[:mel_bins]))[None, :]).astype(np.float32)


@lru_cache(maxsize=1)
def _window() -> np.ndarray:
    return np.hanning(WHISPER_N_FFT + 1)[:-1].astype(np.float32)  # periodic Hann


def log_mel(chunk: np.ndarray, mel_bins: int) -> np.ndarray:
    """Whisper log-mel of one chunk of up to 30 seconds, zero-padded to the full window.

    Returns (mel_bins, 3000) float32.
    """
    window_samples = WHISPER_CHUNK_SECONDS * WHISPER_SAMPLE_RATE
    padded = np.zeros(window_samples, dtype=np.float32)
    padded[: min(len(chunk), window_samples)] = chunk[:window_samples]
    pad = WHISPER_N_FFT // 2
    signal = np.pad(padded, pad, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(signal, WHISPER_N_FFT)[::WHISPER_HOP_LENGTH]
    spectrum = np.fft.rfft(frames * _window(), axis=-1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)[:-1]
    mel = mel_filters(mel_bins).T @ power.T
    spec = np.log10(np.maximum(mel, LOG_FLOOR))
    spec = np.maximum(spec, spec.max() - LOG_DYNAMIC_RANGE)
    return ((spec + LOG_OFFSET) / LOG_SCALE).astype(np.float32)


def chunk_waveform(samples: np.ndarray) -> list[np.ndarray]:
    """Split a waveform into 30 second chunks; anything under a second is zero-padded first."""
    if len(samples) < MIN_AUDIO_SAMPLES:
        samples = np.pad(samples, (0, MIN_AUDIO_SAMPLES - len(samples)))
    step = WHISPER_CHUNK_SECONDS * WHISPER_SAMPLE_RATE
    return [samples[offset : offset + step] for offset in range(0, len(samples), step)]


def mel_chunks(samples: np.ndarray, mel_bins: int) -> np.ndarray:
    """(chunks, mel_bins, 3000) log-mel windows of a mono 16 kHz waveform."""
    return np.stack([log_mel(chunk, mel_bins) for chunk in chunk_waveform(samples)])


class WhisperAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, dim = x.shape
        shape = (batch, length, self.heads, dim // self.heads)
        q = self.q_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=(dim // self.heads) ** -0.5)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, dim))


class WhisperLayer(nn.Module):
    def __init__(self, config: AudioTowerConfig) -> None:
        super().__init__()
        self.self_attn = WhisperAttention(config.d_model, config.heads)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model, eps=WHISPER_LAYER_NORM_EPS)
        self.fc1 = nn.Linear(config.d_model, config.ffn_dim)
        self.fc2 = nn.Linear(config.ffn_dim, config.d_model)
        self.final_layer_norm = nn.LayerNorm(config.d_model, eps=WHISPER_LAYER_NORM_EPS)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class _Linear(nn.Module):
    """A BERT `dense` projection, kept as its own module so parameter paths match."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.dense = nn.Linear(inputs, outputs, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.dense(x)


class _ProjectNorm(nn.Module):
    """BERT output block: dense, residual add, post-LayerNorm."""

    def __init__(self, inputs: int, outputs: int, eps: float) -> None:
        super().__init__()
        self.dense = nn.Linear(inputs, outputs, bias=True)
        self.LayerNorm = nn.LayerNorm(outputs, eps=eps)

    def __call__(self, x: mx.array, residual: mx.array) -> mx.array:
        return self.LayerNorm(self.dense(x) + residual)


class _AttentionCore(nn.Module):
    def __init__(self, dim: int, kv_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim, bias=True)
        self.key = nn.Linear(kv_dim, dim, bias=True)
        self.value = nn.Linear(kv_dim, dim, bias=True)

    def __call__(self, x: mx.array, source: mx.array) -> mx.array:
        batch, length, dim = x.shape
        head_dim = dim // self.heads

        def split(t: mx.array) -> mx.array:
            return t.reshape(batch, -1, self.heads, head_dim).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(
            split(self.query(x)), split(self.key(source)), split(self.value(source)),
            scale=head_dim**-0.5,
        )  # fmt: skip
        return out.transpose(0, 2, 1, 3).reshape(batch, length, dim)


class QFormerAttention(nn.Module):
    """Attention followed by its post-LayerNorm output block (BERT layout)."""

    def __init__(self, dim: int, kv_dim: int, heads: int, eps: float) -> None:
        super().__init__()
        self.self = _AttentionCore(dim, kv_dim, heads)
        self.output = _ProjectNorm(dim, dim, eps)

    def __call__(self, x: mx.array, source: mx.array) -> mx.array:
        return self.output(self.self(x, source), x)


class QFormerLayer(nn.Module):
    def __init__(self, config: AudioTowerConfig) -> None:
        super().__init__()
        dim = config.d_model
        self.attention = QFormerAttention(dim, dim, config.qformer_heads, config.qformer_eps)
        self.crossattention = QFormerAttention(dim, dim, config.qformer_heads, config.qformer_eps)
        self.intermediate_query = _Linear(dim, config.qformer_ffn)
        self.output_query = _ProjectNorm(config.qformer_ffn, dim, config.qformer_eps)

    def __call__(self, queries: mx.array, frames: mx.array) -> mx.array:
        queries = self.attention(queries, queries)
        queries = self.crossattention(queries, frames)
        return self.output_query(nn.gelu(self.intermediate_query(queries)), queries)


class QFormerEmbeddings(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.LayerNorm = nn.LayerNorm(dim, eps=eps)

    def __call__(self, x: mx.array) -> mx.array:
        return self.LayerNorm(x)


class QFormerEncoder(nn.Module):
    def __init__(self, config: AudioTowerConfig) -> None:
        super().__init__()
        self.layer = [QFormerLayer(config) for _ in range(config.qformer_layers)]


class QFormerBert(nn.Module):
    def __init__(self, config: AudioTowerConfig) -> None:
        super().__init__()
        self.embeddings = QFormerEmbeddings(config.d_model, config.qformer_eps)
        self.encoder = QFormerEncoder(config)

    def __call__(self, queries: mx.array, frames: mx.array) -> mx.array:
        x = self.embeddings(queries)
        for layer in self.encoder.layer:
            x = layer(x, frames)
        return x


class QFormer(nn.Module):
    def __init__(self, config: AudioTowerConfig) -> None:
        super().__init__()
        self.bert = QFormerBert(config)


class AudioTower(nn.Module):
    def __init__(self, config: AudioTowerConfig) -> None:
        super().__init__()
        self.config = config
        self.conv1 = nn.Conv1d(config.mel_bins, config.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(config.d_model, config.d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(config.max_source_positions, config.d_model)
        self.layers = [WhisperLayer(config) for _ in range(config.layers)]
        self.layer_norm = nn.LayerNorm(config.d_model, eps=WHISPER_LAYER_NORM_EPS)
        self.qformer = QFormer(config)
        self.q_tokens = mx.zeros((1, config.qformer_queries, config.d_model))
        self.audio_proj = nn.Linear(config.d_model, config.out_hidden_size, bias=True)

    @property
    def tokens_per_window(self) -> int:
        return self.config.max_source_positions // self.config.window_frames

    def __call__(self, mel: mx.array) -> mx.array:
        """(windows, mel_bins, 3000) log-mel -> (windows, tokens_per_window, out_hidden)."""
        if mel.shape[-1] != WHISPER_CHUNK_FRAMES:
            raise ValueError(f"expected {WHISPER_CHUNK_FRAMES} mel frames, got {mel.shape[-1]}")
        outputs = [
            self._encode(mel[start : start + ENCODER_WINDOW_BATCH])
            for start in range(0, mel.shape[0], ENCODER_WINDOW_BATCH)
        ]
        return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=0)

    def _encode(self, mel: mx.array) -> mx.array:
        windows = mel.shape[0]
        x = nn.gelu(self.conv1(mel.transpose(0, 2, 1).astype(self.conv1.weight.dtype)))
        x = nn.gelu(self.conv2(x)) + self.embed_positions.weight
        for layer in self.layers:
            x = layer(x)
        x = self.layer_norm(x)
        frames = x.reshape(windows * self.tokens_per_window, self.config.window_frames, -1)
        queries = mx.broadcast_to(
            self.q_tokens, (frames.shape[0], *self.q_tokens.shape[1:])
        ).astype(frames.dtype)
        out = self.audio_proj(self.qformer.bert(queries, frames))
        return out.reshape(windows, self.tokens_per_window * self.config.qformer_queries, -1)

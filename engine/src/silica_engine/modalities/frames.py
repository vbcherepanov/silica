"""Typed frames of the non-chat operations (docs/wire-protocol.md, section Modalities)."""

from __future__ import annotations

from typing import Annotated

import msgspec

NonNegative = Annotated[int, msgspec.Meta(ge=0)]

# --- gateway -> engine -------------------------------------------------------------------------


class TextPart(msgspec.Struct, tag_field="type", tag="text"):
    text: str


class ImagePart(msgspec.Struct, tag_field="type", tag="image"):
    path: str


class AudioPart(msgspec.Struct, tag_field="type", tag="audio"):
    path: str


class VideoPart(msgspec.Struct, tag_field="type", tag="video"):
    path: str


EmbedPart = TextPart | ImagePart | AudioPart | VideoPart


class EmbedItem(msgspec.Struct):
    """One multimodal embedding input: ordered parts and an optional system text."""

    parts: list[EmbedPart]
    system: str | None = None


class Embed(msgspec.Struct, tag_field="op", tag="embed"):
    id: str
    input: list[str] = msgspec.field(default_factory=list)
    dimensions: int | None = None
    instruction: str | None = None
    truncate: bool = False
    items: list[EmbedItem] | None = None


class Rerank(msgspec.Struct, tag_field="op", tag="rerank"):
    id: str
    query: str
    documents: list[str]
    instruction: str | None = None
    truncate: bool = False


class Transcribe(msgspec.Struct, tag_field="op", tag="transcribe"):
    id: str
    path: str
    language: str | None = None
    timestamps: bool = False
    task: str = "transcribe"
    prompt: str | None = None
    word_timestamps: bool = False


class TranscribeOpen(msgspec.Struct, tag_field="op", tag="transcribe_open"):
    """Opens a live (incremental-input) transcription session; see wire-protocol.md."""

    id: str
    sample_rate: int
    language: str | None = None
    delay_ms: int | None = None


class TranscribeAppend(msgspec.Struct, tag_field="op", tag="transcribe_append"):
    id: str
    seq: NonNegative
    audio: str


class TranscribeCommit(msgspec.Struct, tag_field="op", tag="transcribe_commit"):
    id: str
    turn: NonNegative


class TranscribeClose(msgspec.Struct, tag_field="op", tag="transcribe_close"):
    id: str


LiveOp = TranscribeOpen | TranscribeAppend | TranscribeCommit | TranscribeClose
LIVE_FOLLOW_UP_TYPES = (TranscribeAppend, TranscribeCommit, TranscribeClose)


class Speak(msgspec.Struct, tag_field="op", tag="speak"):
    id: str
    text: str
    voice: str | None = None
    speed: float | None = None
    language: str | None = None
    stream: bool = False
    format: str = "wav"
    instruct: str | None = None
    reference_audio: str | None = None
    reference_text: str | None = None


class Separate(msgspec.Struct, tag_field="op", tag="separate"):
    id: str
    path: str
    speakers: int | None = None


class GenerateImage(msgspec.Struct, tag_field="op", tag="generate_image"):
    id: str
    prompt: str
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance: float | None = None
    seed: int | None = None
    n: int = 1
    format: str = "png"


ModalityOp = Embed | Rerank | Transcribe | LiveOp | Speak | Separate | GenerateImage
MODALITY_OP_TYPES = (
    Embed,
    Rerank,
    Transcribe,
    TranscribeOpen,
    TranscribeAppend,
    TranscribeCommit,
    TranscribeClose,
    Speak,
    Separate,
    GenerateImage,
)

# --- engine -> gateway -------------------------------------------------------------------------


class PromptUsage(msgspec.Struct):
    prompt_tokens: int


class ComputeTiming(msgspec.Struct):
    queue_ms: float
    compute_ms: float


class Embeddings(msgspec.Struct, tag_field="ev", tag="embeddings"):
    id: str
    count: int
    dimensions: int
    data: str
    usage: PromptUsage
    timing: ComputeTiming
    encoding: str = "float32le_base64"


class Scores(msgspec.Struct, tag_field="ev", tag="scores"):
    id: str
    scores: list[float]
    usage: PromptUsage
    timing: ComputeTiming


class Word(msgspec.Struct):
    start: float
    end: float
    text: str


class Segment(msgspec.Struct):
    start: float
    end: float
    text: str
    words: list[Word] | None = None


class Transcript(msgspec.Struct, tag_field="ev", tag="transcript"):
    id: str
    text: str
    language: str | None
    duration_s: float
    segments: list[Segment]
    timing: ComputeTiming


class AudioUsage(msgspec.Struct):
    audio_seconds: float


class TranscriptReady(msgspec.Struct, tag_field="ev", tag="transcript_ready"):
    id: str
    sample_rate: int
    delay_ms: int
    incremental: bool
    max_pending_seconds: float


class TranscriptDelta(msgspec.Struct, tag_field="ev", tag="transcript_delta"):
    id: str
    turn: int
    text: str


class TranscriptTurn(msgspec.Struct, tag_field="ev", tag="transcript_turn"):
    id: str
    turn: int
    text: str
    language: str | None
    duration_s: float
    usage: AudioUsage
    revised: bool = False


class TranscriptEnd(msgspec.Struct, tag_field="ev", tag="transcript_end"):
    id: str
    turns: int
    usage: AudioUsage
    timing: ComputeTiming
    uncommitted_audio_seconds: float = 0.0


class AudioStart(msgspec.Struct, tag_field="ev", tag="audio_start"):
    id: str
    path: str
    sample_rate: int
    channels: int = 1
    sample_format: str = "pcm_s16le"


class AudioChunk(msgspec.Struct, tag_field="ev", tag="audio_chunk"):
    id: str
    seq: int
    offset: int
    length: int
    samples: int


class AudioEnd(msgspec.Struct, tag_field="ev", tag="audio_end"):
    id: str
    path: str
    format: str
    sample_rate: int
    samples: int
    bytes: int
    duration_s: float
    chars: int
    timing: ComputeTiming
    rtf: float


class OverlapSpan(msgspec.Struct):
    start: float
    end: float


class OverlapReport(msgspec.Struct):
    """The overlap gate: `detected` is the verdict (None: audio too short or silent to judge);
    the rest is what it was based on."""

    detected: bool | None
    basis: str
    segments: list[OverlapSpan]
    overlap_seconds: float
    both_active_seconds: float
    median_correlation: float | None


class SeparatedSource(msgspec.Struct):
    speaker: int
    path: str
    samples: int
    bytes: int
    rms: float
    active_seconds: float


class Separated(msgspec.Struct, tag_field="ev", tag="separated"):
    id: str
    sources: list[SeparatedSource]
    sample_rate: int
    format: str
    duration_s: float
    gain: float
    overlap: OverlapReport
    usage: AudioUsage
    timing: ComputeTiming


class ImageProgress(msgspec.Struct, tag_field="ev", tag="image_progress"):
    id: str
    image: int
    step: int
    steps: int


class ImageFile(msgspec.Struct):
    path: str
    width: int
    height: int
    seed: int
    bytes: int


class Images(msgspec.Struct, tag_field="ev", tag="images"):
    id: str
    images: list[ImageFile]
    timing: ComputeTiming


class Cancelled(msgspec.Struct, tag_field="ev", tag="cancelled"):
    id: str


ModalityEvent = (
    Embeddings
    | Scores
    | Transcript
    | TranscriptReady
    | TranscriptDelta
    | TranscriptTurn
    | TranscriptEnd
    | AudioStart
    | AudioChunk
    | AudioEnd
    | Separated
    | ImageProgress
    | Images
    | Cancelled
)

"""Typed messages and frame codec of the gateway <-> engine protocol (docs/wire-protocol.md)."""

from __future__ import annotations

import socket
import struct
from typing import Any, Final

import msgspec

from silica_engine.modalities.frames import (
    AudioChunk,
    AudioEnd,
    AudioStart,
    Cancelled,
    Embed,
    Embeddings,
    GenerateImage,
    ImageProgress,
    Images,
    Rerank,
    Scores,
    Speak,
    Transcribe,
    Transcript,
)

PROTOCOL_VERSION: Final = 1
MAX_FRAME_BYTES: Final = 64 * 1024 * 1024
_LENGTH = struct.Struct(">I")


class ProtocolError(Exception):
    """The peer sent a frame that violates the protocol."""


class ConnectionClosed(Exception):
    """The peer closed the connection."""


# --- gateway -> engine -------------------------------------------------------------------------


class Sampling(msgspec.Struct, omit_defaults=True):
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    seed: int | None = None


class JsonSchemaFormat(msgspec.Struct, omit_defaults=True):
    """OpenAI `response_format.json_schema`."""

    schema: dict[str, Any] | bool
    name: str | None = None
    description: str | None = None
    strict: bool | None = None


class ResponseFormat(msgspec.Struct, omit_defaults=True):
    """OpenAI `response_format`: `text`, `json_object` or `json_schema`."""

    type: str
    json_schema: JsonSchemaFormat | None = None


class GrammarSpec(msgspec.Struct):
    """A grammar the output must follow: `gbnf` (llama.cpp), `lark` (llguidance) or `regex`."""

    syntax: str
    source: str


class Generate(msgspec.Struct, tag_field="op", tag="generate"):
    id: str
    kind: str
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: ResponseFormat | None = None
    grammar: GrammarSpec | None = None
    prompt: str | list[int] | None = None
    max_tokens: int | None = None
    sampling: Sampling | None = None
    stop: list[str] | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    chat_template_kwargs: dict[str, Any] | None = None
    add_generation_prompt: bool = True
    continue_final_message: bool = False
    echo: bool = False
    priority: int = 0


class Cancel(msgspec.Struct, tag_field="op", tag="cancel"):
    id: str


class Tokenize(msgspec.Struct, tag_field="op", tag="tokenize"):
    id: str
    text: str | None = None
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    add_special_tokens: bool = True
    add_generation_prompt: bool = True
    chat_template_kwargs: dict[str, Any] | None = None


class Detokenize(msgspec.Struct, tag_field="op", tag="detokenize"):
    id: str
    tokens: list[int]


class Shutdown(msgspec.Struct, tag_field="op", tag="shutdown"):
    pass


Op = (
    Generate
    | Cancel
    | Tokenize
    | Detokenize
    | Shutdown
    | Embed
    | Rerank
    | Transcribe
    | Speak
    | GenerateImage
)

# --- engine -> gateway -------------------------------------------------------------------------


class ModelInfo(msgspec.Struct):
    path: str
    max_model_len: int
    model_bytes: int
    kv_bytes_per_token: int
    vocab_size: int
    has_chat_template: bool
    has_thinking: bool
    has_tool_calling: bool
    kind: str = "chat"
    capabilities: dict[str, Any] | None = None
    state_bytes_per_seq: int = 0


class Limits(msgspec.Struct):
    memory_limit_bytes: int
    kv_budget_bytes: int
    max_num_seqs: int
    max_lanes: int
    hard_limit_bytes: int = 0
    swap_limit_bytes: int = 0
    # The kernel's footprint limit of this process. It equals `hard_limit_bytes` for an engine
    # started with its model; a standby-loaded engine keeps the ceiling it was spawned under,
    # which is at or above the limit the engine polices for this model.
    kernel_ceiling_bytes: int = 0


class Ready(msgspec.Struct, tag_field="ev", tag="ready"):
    engine_version: str
    mlx_version: str
    mlx_lm_version: str
    model: ModelInfo
    limits: Limits
    load_ms: float
    protocol: int = PROTOCOL_VERSION
    # Where load_ms went, in milliseconds per stage (config, weights, tokenizer, probe, ...).
    load_breakdown_ms: dict[str, float] = {}


class Standby(msgspec.Struct, tag_field="ev", tag="standby"):
    """First frame of an engine started with `--standby`: warm, no model yet, waiting for `load`."""

    engine_version: str
    imports_ms: float
    protocol: int = PROTOCOL_VERSION


class Refused(msgspec.Struct, tag_field="ev", tag="refused"):
    """A standby declined a `load` and is still waiting: try another model or a cold engine."""

    reason: str


class Accepted(msgspec.Struct, tag_field="ev", tag="accepted"):
    id: str
    prompt_tokens: int
    image_tokens: int | None = None


class RequestError(msgspec.Struct, tag_field="ev", tag="error"):
    id: str
    code: str
    status: int
    message: str


class Usage(msgspec.Struct):
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int


class Timing(msgspec.Struct):
    queue_ms: float
    prefill_ms: float
    decode_ms: float


class ToolCall(msgspec.Struct):
    name: str
    arguments: str


class TopLogprob(msgspec.Struct):
    t: str
    id: int
    l: float  # noqa: E741 - wire field name


class TokenLogprob(msgspec.Struct, omit_defaults=True):
    t: str
    id: int
    l: float  # noqa: E741 - wire field name
    top: list[TopLogprob] | None = None


class DeltaError(msgspec.Struct):
    code: str
    message: str


class Delta(msgspec.Struct, omit_defaults=True):
    id: str
    c: str = "content"
    t: str = ""
    n: int = 0
    lp: list[TokenLogprob] | None = None
    fin: str | None = None
    usage: Usage | None = None
    timing: Timing | None = None
    tool_calls: list[ToolCall] | None = None
    err: DeltaError | None = None


class Step(msgspec.Struct, tag_field="ev", tag="step"):
    d: list[Delta]


class Result(msgspec.Struct, tag_field="ev", tag="result", omit_defaults=True):
    id: str
    tokens: list[int] | None = None
    count: int | None = None
    max_model_len: int | None = None
    text: str | None = None


class Stats(msgspec.Struct, tag_field="ev", tag="stats"):
    running: int = 0
    waiting: int = 0
    lanes: int = 0
    kv_used_bytes: int = 0
    kv_budget_bytes: int = 0
    active_memory_bytes: int = 0
    peak_memory_bytes: int = 0
    mlx_cache_bytes: int = 0
    footprint_bytes: int = 0
    swapped_bytes: int = 0
    prefix_ram_bytes: int = 0
    prefix_ram_entries: int = 0
    prefix_disk_bytes: int = 0
    prefix_disk_entries: int = 0
    prefix_queries_total: int = 0
    prefix_hits_total: int = 0
    prefix_cached_tokens_total: int = 0
    spills_total: int = 0
    disk_loads_total: int = 0
    preemptions_total: int = 0
    prompt_tokens_total: int = 0
    generation_tokens_total: int = 0
    steps_total: int = 0
    last_step_ms: float = 0.0
    draft_tokens_total: int = 0
    draft_accepted_total: int = 0
    draft_passes_total: int = 0
    modality: dict[str, Any] | None = None


class Bye(msgspec.Struct, tag_field="ev", tag="bye"):
    pass


class Fatal(msgspec.Struct, tag_field="ev", tag="fatal"):
    message: str


Event = (
    Ready
    | Standby
    | Refused
    | Accepted
    | RequestError
    | Step
    | Result
    | Stats
    | Bye
    | Fatal
    | Embeddings
    | Scores
    | Transcript
    | AudioStart
    | AudioChunk
    | AudioEnd
    | ImageProgress
    | Images
    | Cancelled
)

_encoder = msgspec.json.Encoder()
_op_decoder = msgspec.json.Decoder(Op)
_event_decoder = msgspec.json.Decoder(Event)


def encode_frame(message: msgspec.Struct) -> bytes:
    payload = _encoder.encode(message)
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame of {len(payload)} bytes exceeds {MAX_FRAME_BYTES}")
    return _LENGTH.pack(len(payload)) + payload


def decode_op(payload: bytes) -> Op:
    try:
        return _op_decoder.decode(payload)
    except msgspec.MsgspecError as exc:
        raise ProtocolError(f"invalid op: {exc}") from exc


def decode_event(payload: bytes) -> Event:
    try:
        return _event_decoder.decode(payload)
    except msgspec.MsgspecError as exc:
        raise ProtocolError(f"invalid event: {exc}") from exc


def peek_id(payload: bytes) -> str | None:
    """Best-effort extraction of the request id from a frame that failed validation."""
    try:
        raw = msgspec.json.decode(payload)
    except msgspec.MsgspecError:
        return None
    if not isinstance(raw, dict):
        return None
    request_id = raw.get("id")
    return request_id if isinstance(request_id, str) else None


def _read_exact(conn: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = conn.recv(size - len(chunks))
        if not chunk:
            raise ConnectionClosed
        chunks += chunk
    return bytes(chunks)


def read_frame(conn: socket.socket) -> bytes:
    (length,) = _LENGTH.unpack(_read_exact(conn, _LENGTH.size))
    if length > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame of {length} bytes exceeds {MAX_FRAME_BYTES}")
    return _read_exact(conn, length)

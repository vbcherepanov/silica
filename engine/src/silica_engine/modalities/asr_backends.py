"""Speech-to-text backends: MLX (Parakeet, Nemotron, Whisper), whisper.cpp and CTranslate2.

Every backend takes decoded mono float32 samples at its own sample rate and returns one
`Transcription`. Optional libraries are imported inside the loaders, never at module import.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.asr import (
    TASK_TRANSCRIBE,
    TASK_TRANSLATE,
    AsrFeatures,
    AsrRequest,
    Transcription,
)
from silica_engine.modalities.capabilities import CPU, GPU, MLX
from silica_engine.modalities.frames import Segment, Word

WHISPER_RATE: Final = 16000
CTRANSLATE2_BEAM_SIZE: Final = 5  # faster-whisper's own default, kept explicit
CHUNK_SECONDS: Final = 60.0
CHUNK_OVERLAP_SECONDS: Final = 3.0
# Whisper retries a window at up to six temperatures when its text compresses better than this.
# The reference value of 2.4 also trips on correct speech that repeats itself (2.4 to 2.5 for
# repeated sentences), and every retry then returns the same text; a looping decoder reaches 8 and
# more, so 3.5 still catches it.
MLX_COMPRESSION_RATIO_LIMIT: Final = 3.5
WHISPER_CPP: Final = "whisper.cpp"
CTRANSLATE2: Final = "ctranslate2"
CT2_COMPUTE_TYPE: Final = "int8"
LANGUAGE_TAG: Final = re.compile(r"\s*<[a-z]{2,3}(?:-[A-Za-z]{2,4})?>")
SENTENCE_END: Final = re.compile("[.!?\u3002\uff01\uff1f]$")
MAX_WORDS_PER_SEGMENT: Final = 40
WORD_BOUNDARY: Final = ("▁", " ")
# Two-letter codes of Whisper's 99 languages, in the model's own order.
WHISPER_LANGUAGES: Final = (
    "en",
    "zh",
    "de",
    "es",
    "ru",
    "ko",
    "fr",
    "ja",
    "pt",
    "tr",
    "pl",
    "ca",
    "nl",
    "ar",
    "sv",
    "it",
    "id",
    "hi",
    "fi",
    "vi",
    "he",
    "uk",
    "el",
    "ms",
    "cs",
    "ro",
    "da",
    "hu",
    "ta",
    "no",
    "th",
    "ur",
    "hr",
    "bg",
    "lt",
    "la",
    "mi",
    "ml",
    "cy",
    "sk",
    "te",
    "fa",
    "lv",
    "bn",
    "sr",
    "az",
    "sl",
    "kn",
    "et",
    "mk",
    "br",
    "eu",
    "is",
    "hy",
    "ne",
    "mn",
    "bs",
    "kk",
    "sq",
    "sw",
    "gl",
    "mr",
    "pa",
    "si",
    "km",
    "sn",
    "yo",
    "so",
    "af",
    "oc",
    "ka",
    "be",
    "tg",
    "sd",
    "gu",
    "am",
    "yi",
    "lo",
    "uz",
    "fo",
    "ht",
    "ps",
    "tk",
    "nn",
    "mt",
    "sa",
    "lb",
    "my",
    "bo",
    "tl",
    "mg",
    "as",
    "tt",
    "haw",
    "ln",
    "ha",
    "ba",
    "jw",
    "su",
)
Checkpoint = Callable[[], None]
LANGUAGE_CODE_LEN: Final = 2


def nemotron_prompt_keys(config: dict[str, Any]) -> dict[str, str]:
    """ISO 639-1 code to the model's language prompt key (`en` -> `en`, `th` -> `th-TH`)."""
    keys: dict[str, str] = {}
    for key in config.get("prompt", {}).get("prompt_dictionary", {}):
        code = key.split("-")[0].lower()
        if len(code) == LANGUAGE_CODE_LEN and (code not in keys or key.lower() == code):
            keys[code] = key
    return keys


def _silence(samples: int, rate: int) -> NDArray[np.float32]:
    return np.zeros(samples * rate, dtype=np.float32)


def words_from_tokens(tokens: Iterable[Any]) -> list[Word]:
    """Merge sub-word tokens (text, start, end) into words; a leading marker starts a word."""
    words: list[Word] = []
    current: list[Any] = []

    def flush() -> None:
        if current:
            text = "".join(t.text for t in current).replace("▁", " ").strip()
            if text and not LANGUAGE_TAG.fullmatch(text):
                words.append(Word(float(current[0].start), float(current[-1].end), text))
            current.clear()

    for token in tokens:
        if current and str(token.text).startswith(WORD_BOUNDARY):
            flush()
        current.append(token)
    flush()
    return words


def segments_from_words(words: list[Word]) -> list[Segment]:
    """Group words into sentence-sized segments (for backends that only report words)."""
    segments: list[Segment] = []
    group: list[Word] = []
    for word in words:
        group.append(word)
        if SENTENCE_END.search(word.text) or len(group) >= MAX_WORDS_PER_SEGMENT:
            segments.append(_segment(group))
            group = []
    if group:
        segments.append(_segment(group))
    return segments


def _segment(words: list[Word]) -> Segment:
    return Segment(words[0].start, words[-1].end, " ".join(w.text for w in words), words)


# --- MLX transducers (Parakeet, Nemotron) -------------------------------------------------------


def parakeet_features(sample_rate: int, languages: tuple[str, ...]) -> AsrFeatures:
    return AsrFeatures(
        name=MLX,
        device=GPU,
        sample_rate=sample_rate,
        languages=languages,
        language_detection=len(languages) > 1,
        timestamps=True,
        word_timestamps=True,
        tasks=(TASK_TRANSCRIBE,),
        prompt=False,
    )


def nemotron_features(sample_rate: int, languages: tuple[str, ...]) -> AsrFeatures:
    return AsrFeatures(
        name=MLX,
        device=GPU,
        sample_rate=sample_rate,
        languages=languages,
        language_detection=True,
        timestamps=True,
        word_timestamps=True,
        tasks=(TASK_TRANSCRIBE,),
        prompt=False,
    )


def whisper_features(backend: str, device: str) -> AsrFeatures:
    return AsrFeatures(
        name=backend,
        device=device,
        sample_rate=WHISPER_RATE,
        languages=WHISPER_LANGUAGES,
        language_detection=True,
        timestamps=True,
        word_timestamps=True,
        tasks=(TASK_TRANSCRIBE, TASK_TRANSLATE),
        prompt=True,
    )


class ParakeetBackend:
    """Parakeet TDT: chunks of 60 s with 3 s overlap; the model detects the language.

    The model cannot be told which language to expect, and does not report the one it used. The
    transcript's `language` is therefore the declared one: the request's language (already
    checked against the served set), else the model's only language, else None (several
    languages and none declared: nothing is known).
    """

    def __init__(self, model: Any, languages: tuple[str, ...]) -> None:
        self._model = model
        self._only_language = languages[0] if len(languages) == 1 else None
        self.features = parakeet_features(int(model.preprocessor_config.sample_rate), languages)

    def warm_up(self) -> None:
        import mlx.core as mx  # noqa: PLC0415

        self._model.generate(mx.zeros(self.features.sample_rate), chunk_duration=CHUNK_SECONDS)

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Checkpoint
    ) -> Transcription:
        import mlx.core as mx  # noqa: PLC0415

        result = self._model.generate(
            mx.array(audio),
            chunk_duration=CHUNK_SECONDS,
            overlap_duration=CHUNK_OVERLAP_SECONDS,
            chunk_callback=lambda *_: checkpoint(),
        )
        language = request.language or self._only_language
        return Transcription(str(result.text), language, _aligned_segments(result, request))


def _clean(text: str) -> str:
    """Nemotron can end a transcript with its own language tag, e.g. `<sl-SI>`."""
    return LANGUAGE_TAG.sub("", str(text)).strip()


def _aligned_segments(result: Any, request: AsrRequest) -> list[Segment]:
    if not request.timestamps:
        return []
    segments: list[Segment] = []
    for sentence in result.sentences:
        words = words_from_tokens(sentence.tokens) if request.word_timestamps else None
        segments.append(
            Segment(float(sentence.start), float(sentence.end), _clean(sentence.text), words)
        )
    return segments


class NemotronBackend:
    """Nemotron streaming FastConformer-RNNT, driven chunk by chunk; language by prompt key."""

    def __init__(self, model: Any, prompt_keys: dict[str, str], default_language: str) -> None:
        self._model = model
        self._keys = prompt_keys
        self._default = default_language
        self.features = nemotron_features(
            int(model.preprocessor_config.sample_rate), tuple(sorted(prompt_keys))
        )

    @property
    def model(self) -> Any:
        return self._model

    @property
    def prompt_keys(self) -> dict[str, str]:
        return self._keys

    @property
    def default_language(self) -> str:
        return self._default

    def warm_up(self) -> None:
        import mlx.core as mx  # noqa: PLC0415

        for _ in self._model.stream_generate(mx.zeros(self.features.sample_rate)):
            pass

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Checkpoint
    ) -> Transcription:
        import mlx.core as mx  # noqa: PLC0415

        key = self._keys.get(request.language, self._default) if request.language else None
        result: Any = None
        for chunk in self._model.stream_generate(mx.array(audio), language=key):
            checkpoint()
            result = chunk
        if result is None:
            return Transcription("", None, [])
        return Transcription(_clean(result.text), None, _aligned_segments(result, request))


# --- MLX Whisper --------------------------------------------------------------------------------


class MlxWhisperBackend:
    """Whisper on MLX through mlx-audio; windows of 30 s, cancellable between windows.

    Windows are decoded without the previous text as context (as whisper.cpp does with
    `no_context`): on speech that repeats itself the context makes the decoder loop, and every
    looping window then re-decodes up to six times at rising temperatures, which is slow and
    random. The first window still gets the request's prompt. The compression-ratio limit that
    triggers those retries is raised so that repeated but correct speech does not trigger them.
    """

    def __init__(self, model: Any) -> None:
        os.environ.setdefault("TQDM_DISABLE", "1")
        self._model = model
        self.features = whisper_features(MLX, GPU)

    def warm_up(self) -> None:
        self._model.generate(_silence(1, WHISPER_RATE), language="en")

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Checkpoint
    ) -> Transcription:
        import mlx.core as mx  # noqa: PLC0415

        model = self._model
        original = model.decode

        def decode(*args: Any, **kwargs: Any) -> Any:
            checkpoint()
            return original(*args, **kwargs)

        object.__setattr__(model, "decode", decode)
        try:
            result = model.generate(
                mx.array(audio),
                language=request.language,
                task=request.task,
                initial_prompt=request.prompt,
                word_timestamps=request.word_timestamps,
                return_timestamps=True,
                condition_on_previous_text=False,
                compression_ratio_threshold=MLX_COMPRESSION_RATIO_LIMIT,
            )
        finally:
            object.__delattr__(model, "decode")
        segments = [
            Segment(
                float(s["start"]),
                float(s["end"]),
                str(s["text"]).strip(),
                _mlx_words(s) if request.word_timestamps else None,
            )
            for s in (result.segments or [])
        ]
        return Transcription(
            str(result.text), result.language, segments if request.timestamps else []
        )


def _mlx_words(segment: dict[str, Any]) -> list[Word]:
    return [
        Word(float(w["start"]), float(w["end"]), str(w["word"]).strip())
        for w in segment.get("words", [])
        if str(w["word"]).strip()
    ]


# --- whisper.cpp --------------------------------------------------------------------------------

CENTISECONDS: Final = 100.0


class WhisperCppBackend:
    """ggml Whisper through whisper.cpp with Metal; cancellation through its abort callback."""

    def __init__(self, model: Any, lang_id: Callable[[Any], str]) -> None:
        self._model = model
        self._lang_of = lang_id
        self.features = whisper_features(WHISPER_CPP, GPU)

    def warm_up(self) -> None:
        self._model.transcribe(_silence(1, WHISPER_RATE), language="en")

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Checkpoint
    ) -> Transcription:
        cancelled = False

        def abort() -> bool:
            nonlocal cancelled
            try:
                checkpoint()
            except BaseException:  # noqa: BLE001 - re-raised below, outside the C callback
                cancelled = True
            return cancelled

        options: dict[str, Any] = {
            "language": request.language or "auto",
            "translate": request.task == TASK_TRANSLATE,
            "initial_prompt": request.prompt or "",
            "token_timestamps": request.word_timestamps,
            "max_len": 1 if request.word_timestamps else 0,
            "split_on_word": request.word_timestamps,
        }
        segments = self._model.transcribe(audio, abort_callback=abort, **options)
        if cancelled:
            checkpoint()
        language = request.language or self._lang_of(self._model)
        if request.word_timestamps:
            words = [
                Word(s.t0 / CENTISECONDS, s.t1 / CENTISECONDS, s.text.strip())
                for s in segments
                if s.text.strip()
            ]
            result = segments_from_words(words)
            text = " ".join(w.text for w in words)
        else:
            result = [
                Segment(s.t0 / CENTISECONDS, s.t1 / CENTISECONDS, s.text.strip()) for s in segments
            ]
            text = " ".join(s.text.strip() for s in segments)
        return Transcription(text, language, result if request.timestamps else [])


# --- CTranslate2 (faster-whisper) ---------------------------------------------------------------


class FasterWhisperBackend:
    """CTranslate2 Whisper on the CPU; the segment generator is polled for cancellation."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.features = whisper_features(CTRANSLATE2, CPU)

    def warm_up(self) -> None:
        segments, _ = self._model.transcribe(_silence(1, WHISPER_RATE), language="en")
        for _ in segments:
            pass

    def transcribe(
        self, audio: NDArray[np.float32], request: AsrRequest, checkpoint: Checkpoint
    ) -> Transcription:
        segments, info = self._model.transcribe(
            audio,
            language=request.language,
            task=request.task,
            initial_prompt=request.prompt,
            word_timestamps=request.word_timestamps,
            beam_size=CTRANSLATE2_BEAM_SIZE,
        )
        parts: list[Segment] = []
        texts: list[str] = []
        for segment in segments:
            checkpoint()
            texts.append(str(segment.text).strip())
            words = (
                [
                    Word(float(w.start), float(w.end), str(w.word).strip())
                    for w in (segment.words or [])
                    if str(w.word).strip()
                ]
                if request.word_timestamps
                else None
            )
            parts.append(Segment(float(segment.start), float(segment.end), texts[-1], words))
        return Transcription(
            " ".join(t for t in texts if t),
            str(info.language) if info.language else request.language,
            parts if request.timestamps else [],
        )


__all__ = [
    "FasterWhisperBackend",
    "MlxWhisperBackend",
    "NemotronBackend",
    "ParakeetBackend",
    "WhisperCppBackend",
    "segments_from_words",
    "words_from_tokens",
]

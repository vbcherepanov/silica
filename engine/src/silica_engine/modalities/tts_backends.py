"""Text-to-speech backends over mlx-audio models: Kokoro, Qwen3-TTS and Chatterbox."""

from __future__ import annotations

import contextlib
import re
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from silica_engine.modalities.errors import InvalidRequest, UnsupportedLanguage
from silica_engine.modalities.tts import (
    REFERENCE_IGNORED,
    REFERENCE_REQUIRED,
    Reference,
    VoiceCloning,
)

# Kokoro voices are named <lang><gender>_<name>; the first letter picks the G2P pipeline.
_KOKORO_LANGS: Final = {
    "en": "a",
    "en-us": "a",
    "en-gb": "b",
    "es": "e",
    "fr": "f",
    "hi": "h",
    "it": "i",
    "pt": "p",
    "pt-br": "p",
    "ja": "j",
    "zh": "z",
}
_KOKORO_VOICE_DEFAULT_LANG: Final = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr",
    "h": "hi",
    "i": "it",
    "p": "pt-br",
    "j": "ja",
    "z": "zh",
}
KOKORO_DEFAULT_VOICE: Final = "af_heart"
KOKORO_SPEED_RANGE: Final = (0.5, 2.0)
KOKORO_LANGUAGES: Final = ("en", "en-gb", "es", "fr", "hi", "it", "pt", "ja", "zh")
KOKORO_SAMPLE_RATE: Final = 24000
# Kokoro letters whose text processor needs an optional package, and the module that proves it.
KOKORO_LETTER_MODULES: Final = {"j": "pyopenjtalk", "z": "jieba"}
MAX_PIECE_CHARS: Final = 300
CLONE_CACHE_SIZE: Final = 8
FIRST_SEGMENT_CHARS: Final = 40
FIRST_CLAUSE_MIN_CHARS: Final = 12
FIRST_CLAUSE_MAX_CHARS: Final = 90
CLAUSE_MARK: Final = re.compile("[,;:\u2014\u3001\uff0c\uff1b](?=\\s)|[,;:\u3001\uff0c\uff1b]$")
SENTENCE_SPLIT: Final = re.compile("(?<=[.!?\u3002\uff01\uff1f])\\s+")


def kokoro_voices(
    voices_dir: Path, available: Callable[[str], bool] | None = None
) -> tuple[str, ...]:
    """Voice packs in the folder whose language has a text processor installed."""
    usable = available or _letter_available
    return tuple(
        sorted(
            path.stem
            for path in voices_dir.glob("*.safetensors")
            if path.stem[:1] in _KOKORO_VOICE_DEFAULT_LANG and usable(path.stem[:1])
        )
    )


def _letter_available(letter: str) -> bool:
    import importlib.util  # noqa: PLC0415

    module = KOKORO_LETTER_MODULES.get(letter)
    return module is None or importlib.util.find_spec(module) is not None


def kokoro_default_voice(voices: tuple[str, ...]) -> str:
    return KOKORO_DEFAULT_VOICE if KOKORO_DEFAULT_VOICE in voices else voices[0]


def kokoro_voices_by_language(voices: tuple[str, ...]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for voice in voices:
        grouped.setdefault(_KOKORO_VOICE_DEFAULT_LANG[voice[0]], []).append(voice)
    return grouped


def _drain(pieces: Iterator[Any]) -> Iterator[NDArray[np.float32]]:
    """Audio arrays of an mlx-audio generator; its progress prints go to stderr, not stdout."""
    while True:
        with contextlib.redirect_stdout(sys.stderr):
            result = next(pieces, None)
        if result is None:
            return
        yield np.asarray(result.audio, dtype=np.float32).reshape(-1)


def segments(
    text: str, limit: int = MAX_PIECE_CHARS, first: int = FIRST_SEGMENT_CHARS
) -> list[str]:
    """Pieces to synthesise one after another: sentences, the first one kept short.

    Each piece is delivered as soon as it is decoded, so the first one decides the time to the
    first audio. A sentence longer than `limit` is cut at clause marks (then at spaces); the
    first sentence, when longer than `first` characters, is cut at its first clause mark that
    leaves at least 12 characters (so the first audio does not wait for the whole sentence).
    """
    out: list[str] = []
    for sentence in SENTENCE_SPLIT.split(text.strip()):
        if sentence:
            out.extend(_cut(sentence, limit))
    if out and len(out[0]) > first:
        head = _first_clause(out[0])
        if head is not None:
            out[0:1] = [out[0][:head].strip(), out[0][head:].strip()]
    return out


def _first_clause(sentence: str) -> int | None:
    """End of the first clause that is long enough to be spoken on its own, if there is one."""
    for mark in CLAUSE_MARK.finditer(sentence[:FIRST_CLAUSE_MAX_CHARS]):
        if mark.end() >= FIRST_CLAUSE_MIN_CHARS:
            return mark.end()
    return None


def _cut(sentence: str, limit: int) -> list[str]:
    pieces: list[str] = []
    rest = sentence
    while len(rest) > limit:
        window = rest[: limit + 1]
        marks = [m.end() for m in CLAUSE_MARK.finditer(window)]
        cut = marks[-1] if marks else window.rfind(" ") + 1 or limit
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return pieces


_G2P_BUILT: dict[str, Any] = {}
_G2P_LOCK = threading.Lock()
_G2P_ENGLISH_LETTERS: Final = "ab"


def prebuild_g2p(letter: str = "a") -> None:
    """Build the English text-to-phoneme stage of Kokoro ahead of the model.

    It takes about a second (pronunciation lexicons, spaCy) and does not depend on the weights,
    so a standby engine or the loader can do it while the weights are read. The first request
    for that language then adopts it instead of building its own; one that arrives while it is
    being built waits for it, which is never longer than building it afresh.
    """
    if letter not in _G2P_ENGLISH_LETTERS:
        return
    with _G2P_LOCK:
        if letter in _G2P_BUILT:
            return
        from mlx_audio.tts.models.kokoro import pipeline  # noqa: PLC0415

        en = pipeline._get_misaki_en()
        british = letter == "b"
        try:
            fallback = pipeline._get_misaki_espeak().EspeakFallback(british=british)
        except Exception:  # noqa: BLE001 - the library's rule: out-of-vocabulary words are skipped
            fallback = None
        _G2P_BUILT[letter] = en.G2P(trf=False, british=british, fallback=fallback, unk="")


@contextlib.contextmanager
def _adopting_prebuilt_g2p(letter: str) -> Iterator[None]:
    """While Kokoro's pipeline for `letter` is created, hand it the prebuilt G2P if there is one."""
    with _G2P_LOCK:
        built = _G2P_BUILT.get(letter)
        if built is None:
            yield
            return
        from mlx_audio.tts.models.kokoro import pipeline  # noqa: PLC0415

        en = pipeline._get_misaki_en()
        original = en.G2P
        en.G2P = lambda *args, **kwargs: built
        try:
            yield
        finally:
            en.G2P = original


class KokoroBackend:
    """Kokoro-82M: 82M parameters, voices per language, speed control, no cloning."""

    languages: tuple[str, ...] = KOKORO_LANGUAGES
    speed_range: tuple[float, float] = KOKORO_SPEED_RANGE
    instructions = False
    voice_cloning: VoiceCloning | None = None

    def __init__(self, model: Any, voices_dir: Path) -> None:
        self._model = model
        self.sample_rate = int(model.sample_rate)
        self.voices = kokoro_voices(voices_dir)
        if not self.voices:
            raise ValueError(f"no usable Kokoro voices in {voices_dir}")
        self.default_voice = kokoro_default_voice(self.voices)
        self.voices_by_language = kokoro_voices_by_language(self.voices)

    def resolve_language(self, language: str | None, voice: str) -> str:
        if language is None:
            return voice[0]
        code = _KOKORO_LANGS.get(language.strip().lower().replace("_", "-"))
        if code is None or not _letter_available(code):
            raise UnsupportedLanguage(
                f"language {language!r} is not served; supported: {', '.join(self.languages)}"
            )
        return code

    def _ensure_pipeline(self, language: str) -> None:
        pipelines = getattr(self._model, "_pipelines", None)
        if pipelines is None or language in pipelines:
            return
        with _adopting_prebuilt_g2p(language), contextlib.redirect_stdout(sys.stderr):
            self._model._get_pipeline(language)

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        language: str,
        *,
        instruct: str | None = None,
        reference: Reference | None = None,
    ) -> Iterator[NDArray[np.floating[Any]]]:
        self._ensure_pipeline(language)
        for piece in segments(text):
            generated = self._model.generate(piece, voice=voice, speed=speed, lang_code=language)
            yield from _drain(iter(generated))


_QWEN3_LANGS: Final = {
    "zh": "chinese",
    "en": "english",
    "de": "german",
    "it": "italian",
    "pt": "portuguese",
    "es": "spanish",
    "ja": "japanese",
    "ko": "korean",
    "fr": "french",
    "ru": "russian",
}
QWEN3_AUTO_LANGUAGE: Final = "auto"
QWEN3_SPEED_RANGE: Final = (1.0, 1.0)  # mlx-audio does not implement speed for this model
QWEN3_DEFAULT_VOICE: Final = "ryan"
QWEN3_LANGUAGES: Final = tuple(_QWEN3_LANGS)
QWEN3_CUSTOM_VOICE: Final = "custom_voice"
QWEN3_BASE: Final = "base"
QWEN3_STREAM_INTERVAL_S: Final = 0.5
QWEN3_MODEL_TYPES: Final = (QWEN3_CUSTOM_VOICE, QWEN3_BASE)


def qwen3_default_voice(voices: tuple[str, ...]) -> str:
    return QWEN3_DEFAULT_VOICE if QWEN3_DEFAULT_VOICE in voices else voices[0]


class Qwen3TtsBackend:
    """Qwen3-TTS in its two served variants.

    CustomVoice: named speakers and a free-text style instruction. Base: no preset speakers;
    every request clones the voice of a reference recording given with its transcript.
    """

    speed_range: tuple[float, float] = QWEN3_SPEED_RANGE
    languages: tuple[str, ...] = QWEN3_LANGUAGES

    def __init__(self, model: Any, variant: str) -> None:
        if variant not in QWEN3_MODEL_TYPES:
            raise ValueError(f"unsupported Qwen3-TTS variant {variant!r}")
        self._model = model
        self._variant = variant
        self.sample_rate = int(model.sample_rate)
        self.voices_by_language: dict[str, list[str]] = {}
        if variant == QWEN3_CUSTOM_VOICE:
            self.voices = tuple(sorted(str(v).lower() for v in model.get_supported_speakers()))
            if not self.voices:
                raise ValueError("this Qwen3-TTS CustomVoice model has no preset speakers")
            self.default_voice = qwen3_default_voice(self.voices)
            self.instructions = True
            self.voice_cloning: VoiceCloning | None = None
        else:
            self.voices = ()
            self.default_voice = ""
            self.instructions = False
            self.voice_cloning = VoiceCloning(REFERENCE_REQUIRED, reference_required=True)

    def resolve_language(self, language: str | None, voice: str) -> str:
        if language is None:
            return QWEN3_AUTO_LANGUAGE
        name = _QWEN3_LANGS.get(language.strip().lower().split("-")[0])
        if name is None:
            raise UnsupportedLanguage(
                f"language {language!r} is not served; supported: {', '.join(self.languages)}"
            )
        return name

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        language: str,
        *,
        instruct: str | None = None,
        reference: Reference | None = None,
    ) -> Iterator[NDArray[np.floating[Any]]]:
        import mlx.core as mx  # noqa: PLC0415

        options: dict[str, Any] = {
            "lang_code": language,
            "stream": True,
            "streaming_interval": QWEN3_STREAM_INTERVAL_S,
        }
        if reference is not None:
            options["ref_audio"] = mx.array(reference.samples)
            options["ref_text"] = reference.text
        else:
            options["voice"] = voice
            if instruct:
                options["instruct"] = instruct
        # One generation per sentence: the talker's cache and the decoder's activations grow with
        # the length of a single call (a 4096-character call peaked at 12 GiB), and each call
        # hands its audio over in windows of QWEN3_STREAM_INTERVAL_S as the codec decodes it.
        for piece in segments(text):
            yield from _drain(iter(self._model.generate(text=piece, **options)))


CHATTERBOX_LANGUAGES: Final = (
    "ar",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fr",
    "he",
    "hi",
    "it",
    "ja",
    "ko",
    "ms",
    "nl",
    "no",
    "pl",
    "pt",
    "ru",
    "sv",
    "sw",
    "tr",
    "zh",
)
CHATTERBOX_SPEED_RANGE: Final = (1.0, 1.0)


class ChatterboxBackend:
    """Chatterbox multilingual: no preset voices, every request carries a reference recording."""

    speed_range: tuple[float, float] = CHATTERBOX_SPEED_RANGE
    languages: tuple[str, ...] = CHATTERBOX_LANGUAGES
    instructions = False

    def __init__(self, model: Any) -> None:
        self._model = model
        self.sample_rate = int(model.sample_rate)
        self.voices: tuple[str, ...] = ()
        self.default_voice = ""
        self.voices_by_language: dict[str, list[str]] = {}
        self.voice_cloning: VoiceCloning | None = VoiceCloning(
            REFERENCE_IGNORED, reference_required=True
        )
        self._conditionals: OrderedDict[str, Any] = OrderedDict()

    def resolve_language(self, language: str | None, voice: str) -> str:
        if language is None:
            return "en"
        code = language.strip().lower().replace("_", "-").split("-")[0]
        if code not in self.languages:
            raise UnsupportedLanguage(
                f"language {language!r} is not served; supported: {', '.join(self.languages)}"
            )
        return code

    def _conditioning(self, reference: Reference) -> Any:
        """The speaker conditioning of a sample, analysed once and kept for the last few."""
        import mlx.core as mx  # noqa: PLC0415

        cached = self._conditionals.get(reference.key)
        if cached is not None:
            self._conditionals.move_to_end(reference.key)
            return cached
        with contextlib.redirect_stdout(sys.stderr):
            conds = self._model.prepare_conditionals(mx.array(reference.samples), self.sample_rate)
        self._conditionals[reference.key] = conds
        while len(self._conditionals) > CLONE_CACHE_SIZE:
            self._conditionals.popitem(last=False)
        return conds

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        language: str,
        *,
        instruct: str | None = None,
        reference: Reference | None = None,
    ) -> Iterator[NDArray[np.floating[Any]]]:
        if reference is None:
            raise InvalidRequest("this model needs reference_audio on every request")
        conds = self._conditioning(reference)
        for piece in segments(text):
            generated = self._model.generate(text=piece, conds=conds, lang_code=language)
            yield from _drain(iter(generated))


KUGEL_LANGUAGES: Final = (
    "bg",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fr",
    "hr",
    "hu",
    "it",
    "nl",
    "no",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sr",
    "sv",
    "tr",
    "uk",
)
KUGEL_VOICE: Final = "default"
KUGEL_SPEED_RANGE: Final = (1.0, 1.0)
KUGEL_PIECE_CHARS: Final = 200


class KugelAudioBackend:
    """KugelAudio-0 (7B autoregressive + diffusion): one built-in voice, 23 European languages."""

    speed_range: tuple[float, float] = KUGEL_SPEED_RANGE
    languages: tuple[str, ...] = KUGEL_LANGUAGES
    instructions = False
    voice_cloning: VoiceCloning | None = None

    def __init__(self, model: Any) -> None:
        self._model = model
        self.sample_rate = int(model.sample_rate)
        self.voices: tuple[str, ...] = (KUGEL_VOICE,)
        self.default_voice = KUGEL_VOICE
        self.voices_by_language: dict[str, list[str]] = {}

    def resolve_language(self, language: str | None, voice: str) -> str:
        if language is None:
            return "auto"
        code = language.strip().lower().replace("_", "-").split("-")[0]
        if code not in self.languages:
            raise UnsupportedLanguage(
                f"language {language!r} is not served; supported: {', '.join(self.languages)}"
            )
        return code

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        language: str,
        *,
        instruct: str | None = None,
        reference: Reference | None = None,
    ) -> Iterator[NDArray[np.floating[Any]]]:
        for piece in segments(text, KUGEL_PIECE_CHARS):
            yield from _drain(iter(self._model.generate(text=piece, verbose=False)))

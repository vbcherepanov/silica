"""Request-level errors of the non-chat kinds; codes and statuses follow the wire protocol."""

from __future__ import annotations

from http import HTTPStatus

from silica_engine.errors import InvalidRequest, RequestRejected


class UnsupportedModality(RequestRejected):
    code = "unsupported_modality"
    status = HTTPStatus.BAD_REQUEST


class UnsupportedFeature(RequestRejected):
    code = "unsupported_feature"
    status = HTTPStatus.BAD_REQUEST


class TooManyItems(RequestRejected):
    code = "too_many_items"
    status = HTTPStatus.BAD_REQUEST


class InputTooLong(RequestRejected):
    code = "input_too_long"
    status = HTTPStatus.BAD_REQUEST


class TooManyImages(RequestRejected):
    code = "too_many_images"
    status = HTTPStatus.BAD_REQUEST


class ImageTooLarge(RequestRejected):
    code = "image_too_large"
    status = HTTPStatus.CONTENT_TOO_LARGE


class AudioTooLarge(RequestRejected):
    code = "audio_too_large"
    status = HTTPStatus.CONTENT_TOO_LARGE


class VideoTooLarge(RequestRejected):
    code = "video_too_large"
    status = HTTPStatus.CONTENT_TOO_LARGE


class AudioTooLong(RequestRejected):
    code = "audio_too_long"
    status = HTTPStatus.BAD_REQUEST


class UnsupportedMedia(RequestRejected):
    code = "unsupported_media"
    status = HTTPStatus.UNSUPPORTED_MEDIA_TYPE


class InvalidMedia(RequestRejected):
    code = "invalid_media"
    status = HTTPStatus.BAD_REQUEST


class UnsupportedLanguage(RequestRejected):
    code = "unsupported_language"
    status = HTTPStatus.BAD_REQUEST


class UnknownVoice(RequestRejected):
    code = "unknown_voice"
    status = HTTPStatus.BAD_REQUEST


__all__ = [
    "AudioTooLarge",
    "AudioTooLong",
    "ImageTooLarge",
    "InputTooLong",
    "InvalidMedia",
    "InvalidRequest",
    "TooManyImages",
    "TooManyItems",
    "UnknownVoice",
    "UnsupportedFeature",
    "UnsupportedLanguage",
    "UnsupportedMedia",
    "UnsupportedModality",
]

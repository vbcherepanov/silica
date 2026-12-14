"""Request-level domain errors. They map one-to-one onto wire `error` events."""

from __future__ import annotations

from http import HTTPStatus


class RequestRejected(Exception):
    code = "internal"
    status = HTTPStatus.INTERNAL_SERVER_ERROR

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidRequest(RequestRejected):
    code = "invalid_request"
    status = HTTPStatus.BAD_REQUEST


class TemplateError(RequestRejected):
    code = "template_error"
    status = HTTPStatus.BAD_REQUEST


class ContextLengthExceeded(RequestRejected):
    code = "context_length_exceeded"
    status = HTTPStatus.BAD_REQUEST


class InsufficientMemory(RequestRejected):
    code = "insufficient_memory"
    status = HTTPStatus.BAD_REQUEST


class Overloaded(RequestRejected):
    code = "overloaded"
    status = HTTPStatus.SERVICE_UNAVAILABLE


class ShuttingDown(RequestRejected):
    code = "shutting_down"
    status = HTTPStatus.SERVICE_UNAVAILABLE

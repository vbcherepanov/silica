"""A small HTTP client for llama-server on a Unix socket (standard library only)."""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

CONNECT_TIMEOUT_S: Final = 10.0
REQUEST_TIMEOUT_S: Final = 30.0
SSE_DATA: Final = b"data: "
SSE_DONE: Final = b"[DONE]"


class ServerError(Exception):
    """llama-server answered with an error status."""

    def __init__(self, status: int, message: str, kind: str = "") -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message
        self.kind = kind


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float | None) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = str(path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._path)
        self.sock = sock


def _error(response: http.client.HTTPResponse) -> ServerError:
    raw = response.read()
    try:
        body = json.loads(raw)
        detail = body.get("error", body) if isinstance(body, dict) else body
    except ValueError:
        detail = raw.decode("utf-8", "replace")
    if isinstance(detail, dict):
        return ServerError(
            response.status, str(detail.get("message", detail)), str(detail.get("type", ""))
        )
    return ServerError(response.status, str(detail))


class LlamaClient:
    """One connection per call: llama-server serves each from its own thread."""

    def __init__(self, socket_path: Path) -> None:
        self._path = socket_path

    def get(self, route: str) -> dict[str, Any]:
        connection = _UnixConnection(self._path, REQUEST_TIMEOUT_S)
        try:
            connection.request("GET", route)
            response = connection.getresponse()
            if response.status != http.client.OK:
                raise _error(response)
            body = json.loads(response.read())
        finally:
            connection.close()
        return body if isinstance(body, dict) else {}

    def post(
        self, route: str, payload: dict[str, Any], timeout: float | None = REQUEST_TIMEOUT_S
    ) -> dict[str, Any]:
        connection = _UnixConnection(self._path, timeout)
        try:
            connection.request(
                "POST", route, json.dumps(payload), {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            if response.status != http.client.OK:
                raise _error(response)
            body = json.loads(response.read())
        finally:
            connection.close()
        return body if isinstance(body, dict) else {}

    def stream(
        self,
        route: str,
        payload: dict[str, Any],
        on_connect: Callable[[Stream], None] | None = None,
    ) -> Stream:
        """Open a server-sent-event stream; `Stream.close()` aborts it on the server.

        `on_connect` gets the stream as soon as the socket is connected, before the request
        waits for response headers (llama-server answers only once a slot is free), so that
        `abort()` can end the wait; the blocked call then raises `OSError` or `HTTPException`.
        """
        connection = _UnixConnection(self._path, None)
        stream = Stream(connection)
        try:
            connection.connect()
            if on_connect is not None:
                on_connect(stream)
            connection.request(
                "POST", route, json.dumps(payload), {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            if response.status != http.client.OK:
                raise _error(response)
        except BaseException:
            connection.close()
            raise
        stream.attach(response)
        return stream


class Stream:
    def __init__(
        self, connection: _UnixConnection, response: http.client.HTTPResponse | None = None
    ) -> None:
        self._connection = connection
        self._response = response

    def attach(self, response: http.client.HTTPResponse) -> None:
        self._response = response

    def events(self) -> Iterator[dict[str, Any]]:
        """Decoded `data:` payloads up to the end of the stream."""
        response = self._response
        if response is None:
            return
        while True:
            line = response.readline()
            if not line:
                return
            line = line.strip()
            if not line.startswith(SSE_DATA):
                continue
            payload = line[len(SSE_DATA) :]
            if payload == SSE_DONE:
                return
            decoded = json.loads(payload)
            if isinstance(decoded, dict):
                yield decoded

    def abort(self) -> None:
        """End the stream from another thread: the blocked reader sees the end of the data.

        Only the socket is shut down; the reading thread closes the connection itself, so
        no file object is closed underneath it.
        """
        sock = self._connection.sock
        if sock is not None:
            with contextlib.suppress(OSError):  # already closed by the peer
                sock.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        """Release the connection; call it from the thread that reads the stream."""
        self.abort()
        self._connection.close()

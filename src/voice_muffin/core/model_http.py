# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Credential-free GETs. Always restart redirect chains at a pinned URL."""

from __future__ import annotations

import queue
import re
import ssl
import threading
from typing import Any, Self
from urllib import request
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit

from .model_catalog import PORTS


class ProtocolError(ValueError):
    pass


class _ManualRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def strong(etag: str | None) -> bool:
    return bool(etag and re.fullmatch(r'"[!#-~\x80-\xff]*"', etag))


class Client:
    def __init__(self, *, fixture: bool = False):
        self.fixture = fixture
        self.opener = request.build_opener(
            request.ProxyHandler({}), _ManualRedirect(),
            request.HTTPSHandler(context=ssl.create_default_context()),
        )

    def get(self, url: str, offset: int = 0, validator: str = "") -> Any:
        headers = {"Accept-Encoding": "identity", "Cache-Control": "no-cache, no-store"}
        if offset:
            headers.update({"Range": f"bytes={offset}-", "If-Range": validator})
        redirects: list[int] = []
        while True:
            parsed = urlsplit(url)
            local = (self.fixture and parsed.scheme == "http"
                     and parsed.netloc in {f"127.0.0.1:{p}" for p in PORTS})
            if (parsed.scheme != "https" and not local) or not parsed.hostname or "@" in parsed.netloc:
                raise ProtocolError("disallowed delivery URL")
            try:
                reply = self.opener.open(request.Request(url, headers=headers), timeout=15)
            except HTTPError as exc:
                reply = exc
            if reply.status not in (301, 302, 303, 307, 308):
                reply.redirects = redirects
                reply.host_name = parsed.hostname
                return reply
            with reply:
                location = reply.headers.get("Location")
                if local or not location or len(redirects) >= 5:
                    raise ProtocolError(f"disallowed redirect status={reply.status}")
                url = urljoin(url, location)
                if urlsplit(url).scheme != "https":
                    raise ProtocolError("insecure redirect")
                redirects.append(reply.status)


class InterruptibleClient(Client):
    """Only the disposable network reader may outlive cancellation, never a file writer."""

    def __init__(self, cancel: threading.Event, *, fixture: bool = False):
        super().__init__(fixture=fixture)
        self.cancel = cancel

    def get(self, url: str, offset: int = 0, validator: str = "") -> Any:
        return _Response(self, url, offset, validator)


class _Response:
    def __init__(self, client: InterruptibleClient, url: str, offset: int, validator: str):
        self.cancel = client.cancel
        self.requests: queue.Queue[int] = queue.Queue()
        self.answers: queue.Queue[Any] = queue.Queue()

        def pump() -> None:
            try:
                with Client.get(client, url, offset, validator) as reply:
                    self.answers.put((reply.status, reply.headers))
                    while size := self.requests.get():
                        self.answers.put(reply.read(size))
            except Exception as exc:  # noqa: BLE001 - propagate transport failures.
                self.answers.put(exc)

        threading.Thread(target=pump, daemon=True).start()
        self.status, self.headers = self._receive()

    def _receive(self) -> Any:
        while not self.cancel.is_set():
            try:
                result = self.answers.get(timeout=0.05)
            except queue.Empty:
                continue
            if isinstance(result, Exception):
                raise result
            return result
        self.requests.put(0)
        from .model_transfer import Stop
        raise Stop("cancelled")

    def read(self, size: int) -> bytes:
        self.requests.put(size)
        return self._receive()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.requests.put(0)


def valid_range(response: Any, offset: int, size: int, validator: str) -> bool:
    headers = response.headers
    # A range response has one validator and exactly one interval.
    if hasattr(headers, "get_all") and any(len(headers.get_all(name, [])) != 1 for name in
                                           ("ETag", "Content-Length", "Content-Range")):
        return False
    return bool(
        offset and strong(validator) and headers.get("ETag") == validator
        and headers.get("Content-Range") == f"bytes {offset}-{size-1}/{size}"
        and headers.get("Content-Length") == str(size - offset)
        and not headers.get("Content-Type", "").startswith("multipart/")
        and headers.get("Content-Encoding", "identity") == "identity"
    )

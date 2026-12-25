"""One HTTP call to Reef with the standard library: the request every client module of this package sends.

``send`` is the single place that opens a connection, so each module refuses the same way (``ReefClientError``) and
reads the answer the same way. ``urllib`` honors the proxy variables of the environment (``HTTPS_PROXY``,
``NO_PROXY``).
"""

from __future__ import annotations

import json
import time
import urllib.parse
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from reef_client.errors import ReefClientError, is_transient
from reef_client.headers import USER_AGENT


def bearer(token: str | None) -> dict[str, str]:
    """The ``Authorization`` header of ``token``, or no header without one."""
    return {"Authorization": f"Bearer {token}"} if token else {}


def quote(value: str) -> str:
    """``value`` as one path segment."""
    return urllib.parse.quote(value, safe="")


def with_query(path: str, **query: str | int | None) -> str:
    """``path`` with each value of ``query`` that is not None."""
    given = urllib.parse.urlencode({name: value for name, value in query.items() if value is not None})
    return f"{path}?{given}" if given else path


def merged_headers(own: Mapping[str, str], extra: Mapping[str, str] | None) -> dict[str, str]:
    """``own`` with each header of ``extra`` that ``own`` does not name, whatever its case."""
    headers = dict(own)
    covered = {name.lower() for name in headers}
    headers.update({name: value for name, value in (extra or {}).items() if name.lower() not in covered})
    return headers


def send(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    body: Mapping[str, Any] | None = None,
    timeout_s: float,
) -> tuple[bytes, dict[str, str]]:
    """Send one request and return the answer's bytes and its headers, their names in lower case.

    ``body`` goes as JSON with its ``Content-Type``, and the request names this package as its ``User-Agent``
    (``reef_client.headers.USER_AGENT``) unless ``headers`` name another. An answer of 400 or more raises ``ReefClientError``, and so
    does a redirect that the client does not follow (``reef_client._redirects.SameOriginRedirects``); a connection
    that fails raises the ``OSError`` of ``urllib``. ``ValueError`` for an address that is not ``http`` or
    ``https``: ``urllib`` would open a file or an FTP address too.
    """
    response, answered = open_answer(method, url, headers=headers, body=body, timeout_s=timeout_s)
    with response:
        return response.read(), answered


class OpenAnswer:
    """The answer of ``open_answer``: what a caller reads of a response, and a ``close`` that leaves the connection
    for the next call when the answer was read to its end (``reef_client._redirects.settle``)."""

    def __init__(self, response: Any) -> None:
        self.response = response
        self.closed = False

    def read(self, size: int | None = None) -> bytes:
        return self.response.read(size)

    def read1(self, size: int = -1) -> bytes:
        return self.response.read1(size)

    def drain(self, within_s: float = 0.05, limit: int = 65536) -> None:
        """Read what is left of the body when it comes at once, so that ``close`` can keep the connection.

        For a reader that stops at the last thing it needs, such as the ``[DONE]`` of a stream: the end of the body
        nearly always arrived with it, unread. The read waits ``within_s`` seconds and takes ``limit`` bytes at
        most; a body that has more, or a sender that keeps the connection open without ending it, leaves the answer
        short of its end, and ``close`` then closes the connection as before."""
        sock = getattr(getattr(self.response, "kept_connection", None), "sock", None)
        if sock is None or self.closed:
            return
        try:
            before = sock.gettimeout()
            sock.settimeout(within_s)
            try:
                while limit > 0:
                    piece = self.response.read1(limit)
                    if not piece:
                        break
                    limit -= len(piece)
            finally:
                sock.settimeout(before)
        except Exception:  # a timeout, a body that is cut, a connection that is gone: the answer is not whole
            return

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            from reef_client._redirects import settle

            settle(self.response)

    def __enter__(self) -> OpenAnswer:
        return self

    def __exit__(self, *_error: object) -> None:
        self.close()


def open_answer(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    body: Mapping[str, Any] | None = None,
    timeout_s: float,
) -> tuple[OpenAnswer, dict[str, str]]:
    """``send`` up to the head of the answer: the open answer, whose body the caller reads and which it closes,
    and the headers. For an answer that is read as it arrives; it raises what ``send`` raises.

    The connection stays open for the next call to the same address when the answer was read to its end
    (``reef_client._redirects``), so a client that calls again pays no handshake."""
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"the address of Reef must start with http:// or https://, not {url!r}")
    sent = dict(headers)
    if not any(name.lower() == "user-agent" for name in sent):
        sent["User-Agent"] = USER_AGENT
    data = None
    if body is not None:
        sent.setdefault("Content-Type", "application/json")
        data = json.dumps(dict(body)).encode()
    # Imported at the first call: ``urllib.request`` brings in ``http.client``, ``email`` and ``ssl``, which more
    # than doubles the import of ``reef_client`` for a caller that sends nothing, such as a verifier.
    from urllib.error import HTTPError
    from urllib.request import Request

    from reef_client._redirects import opener, settle

    request = Request(url, data=data, headers=sent, method=method)
    try:
        response = opener().open(request, timeout=timeout_s)
    except HTTPError as exc:
        try:
            text = exc.read().decode(errors="replace")
        finally:
            # The connection of a refusal that was read whole is kept as any other. A refusal that ``urllib``
            # made without a response has none.
            if exc.fp is not None:
                settle(exc.fp)
                exc.close()  # the error holds its response as an open file of its own
        location = exc.headers.get("Location")
        if 300 <= exc.code < 400 and location:
            text = (
                f"redirected to {location}, which the client does not follow for a {method} or to another "
                "address: give the client the address that answers"
            )
        raise ReefClientError(exc.code, text, exc.headers.get("Content-Type")) from exc
    return OpenAnswer(response), {name.lower(): value for name, value in response.headers.items()}


#: The seconds for which a wait reads on while no read is answered, when it is told no other number.
OUTAGE_S = 600.0

Read = TypeVar("Read")


class Patience:
    """How a wait that reads again and again treats a read that fails.

    A wait for a training runs for hours, and Reef can restart in that time, or the network can drop a connection:
    the wait should not end on one read that fails. So a read that fails in a way that can pass (``is_transient``)
    counts as no news, for as long as the reads have failed for less than ``outage_s`` seconds in a row. Two failures
    still end the wait at once: one before any read was answered, since nothing shows yet that the address and the
    token are right, and one that will not pass, such as a 404.

    ``read`` runs one read and returns its value, or None for a failure that the wait sits out; ``error`` is then
    that failure, and None again after the next read that is answered.
    """

    def __init__(self, outage_s: float) -> None:
        if outage_s < 0:
            raise ValueError("outage_s must be non-negative")
        self.outage_s = outage_s
        self.answered = False
        self.failing_since: float | None = None
        self.error: Exception | None = None

    def read(self, read: Callable[[], Read]) -> Read | None:
        try:
            value = read()
        except Exception as error:
            now = time.monotonic()
            since = now if self.failing_since is None else self.failing_since
            if not self.answered or not is_transient(error) or now - since >= self.outage_s:
                raise
            self.failing_since, self.error = since, error
            return None
        self.answered, self.failing_since, self.error = True, None, None
        return value

    def unanswered(self) -> str:
        """What a wait that ends while its reads fail adds to its own message."""
        return f"; Reef has not answered for {time.monotonic() - (self.failing_since or 0):.0f} s: {self.error}"


def json_answer(body: bytes) -> Any:
    """The JSON value of an answer's ``body``; an empty body is an empty object.

    ``ReefClientError`` with status 200 for a body that is not JSON: something else than Reef answered, such as a
    proxy with a page of its own, and a caller that handles a refusal of Reef handles that too.
    """
    if not body:
        return {}
    try:
        return json.loads(body)
    except (ValueError, RecursionError):  # not JSON, not UTF-8, or nested too deep
        text = body[:200].decode(errors="replace")
        raise ReefClientError(200, f"the answer is not JSON, so it is not Reef's: {text}", "text/plain") from None

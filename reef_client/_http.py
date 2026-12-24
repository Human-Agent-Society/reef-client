"""One HTTP call to Reef with the standard library: the request every client module of this package sends.

``send`` is the single place that opens a connection, so each module refuses the same way (``ReefClientError``) and
reads the answer the same way. ``urllib`` honors the proxy variables of the environment (``HTTPS_PROXY``,
``NO_PROXY``).
"""

from __future__ import annotations

import functools
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from reef_client.errors import ReefClientError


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


class SameOriginRedirects(urllib.request.HTTPRedirectHandler):
    """Follow the redirect of a read to the same origin only, and never send a request with a body again.

    ``urllib`` follows a redirect to any host with every header of the request, the bearer token too, and sends a
    redirected POST again as a GET without its body. So a redirect of Reef, or of something in front of it, would
    hand the token to another host, and a report would come back as the answer of a read. Here a GET or a HEAD
    follows a redirect whose scheme, host and port are those of the request; any other redirect is the answer, which
    ``send`` raises as ``ReefClientError`` with the address that Reef named.
    """

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        try:
            same_origin = origin(newurl) == origin(req.full_url)
        except ValueError:  # an address with a port that is no number
            same_origin = False
        if req.get_method() not in ("GET", "HEAD") or not same_origin:
            raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def origin(url: str) -> tuple[str, str | None, int | None]:
    """The scheme, the host and the port of ``url``, with the port that its scheme implies when it names none."""
    parts = urllib.parse.urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)


@functools.lru_cache(maxsize=1)
def opener() -> urllib.request.OpenerDirector:
    """The opener of every call, made at the first one: it reads the proxy variables of the environment then, as
    ``urllib.request.urlopen`` does."""
    return urllib.request.build_opener(SameOriginRedirects())


def send(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    body: Mapping[str, Any] | None = None,
    timeout_s: float,
) -> tuple[bytes, dict[str, str]]:
    """Send one request and return the answer's bytes and its headers, their names in lower case.

    ``body`` goes as JSON with its ``Content-Type``. An answer of 400 or more raises ``ReefClientError``, and so
    does a redirect that the client does not follow (``SameOriginRedirects``); a connection that fails raises the
    ``OSError`` of ``urllib``. ``ValueError`` for an address that is not ``http`` or ``https``: ``urllib`` would
    open a file or an FTP address too.
    """
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"the address of Reef must start with http:// or https://, not {url!r}")
    sent = dict(headers)
    data = None
    if body is not None:
        sent.setdefault("Content-Type", "application/json")
        data = json.dumps(dict(body)).encode()
    request = urllib.request.Request(url, data=data, headers=sent, method=method)
    try:
        with opener().open(request, timeout=timeout_s) as response:
            return response.read(), {name.lower(): value for name, value in response.headers.items()}
    except urllib.error.HTTPError as exc:
        with exc:
            text = exc.read().decode(errors="replace")
            location = exc.headers.get("Location")
            if 300 <= exc.code < 400 and location:
                text = (
                    f"redirected to {location}, which the client does not follow for a {method} or to another "
                    "address: give the client the address that answers"
                )
            raise ReefClientError(exc.code, text, exc.headers.get("Content-Type")) from exc


def json_answer(body: bytes) -> Any:
    """The JSON value of an answer's ``body``; an empty body is an empty object."""
    return json.loads(body) if body else {}

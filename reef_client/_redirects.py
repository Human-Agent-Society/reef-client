"""The opener of ``reef_client._http.send``: ``urllib`` with the redirect rule of this package.

A module of its own so that ``_http`` imports ``urllib.request`` only when a call is sent.
"""

from __future__ import annotations

import functools
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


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


class HTTPSAtFirstUse(urllib.request.BaseHandler):
    """The ``HTTPSHandler`` of ``urllib``, made at the first https request.

    From Python 3.12 making one reads the certificates of the machine, some milliseconds that a process which only
    calls a Reef over http, as on one machine, spends for nothing. A proxy over https for an http address comes
    through here too.
    """

    def __init__(self) -> None:
        self.handler: urllib.request.HTTPSHandler | None = None

    def made(self) -> urllib.request.HTTPSHandler:
        if self.handler is None:
            if not hasattr(urllib.request, "HTTPSHandler"):  # a Python built without ssl
                raise urllib.error.URLError("this Python has no ssl module, so it cannot call an https address")
            handler = urllib.request.HTTPSHandler()
            handler.add_parent(self.parent)
            self.handler = handler
        return self.handler

    def https_request(self, request: urllib.request.Request) -> urllib.request.Request:
        return self.made().https_request(request)

    def https_open(self, request: urllib.request.Request) -> Any:
        return self.made().https_open(request)


@functools.lru_cache(maxsize=1)
def opener() -> urllib.request.OpenerDirector:
    """The opener of every call, made at the first one: it reads the proxy variables of the environment then, as
    ``urllib.request.urlopen`` does.

    Its handlers are those of ``urllib.request.build_opener`` for http and https, with ``SameOriginRedirects`` for
    the redirects and ``HTTPSAtFirstUse`` for https. Those of files, FTP and ``data:`` are left out: ``send``
    refuses such an address.
    """
    director = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        SameOriginRedirects(),
        urllib.request.HTTPErrorProcessor(),
        HTTPSAtFirstUse(),
    ):
        director.add_handler(handler)
    return director


def origin(url: str) -> tuple[str, str | None, int | None]:
    """The scheme, the host and the port of ``url``, with the port that its scheme implies when it names none."""
    parts = urllib.parse.urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)

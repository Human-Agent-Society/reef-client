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


@functools.lru_cache(maxsize=1)
def opener() -> urllib.request.OpenerDirector:
    """The opener of every call, made at the first one: it reads the proxy variables of the environment then, as
    ``urllib.request.urlopen`` does."""
    return urllib.request.build_opener(SameOriginRedirects())


def origin(url: str) -> tuple[str, str | None, int | None]:
    """The scheme, the host and the port of ``url``, with the port that its scheme implies when it names none."""
    parts = urllib.parse.urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)

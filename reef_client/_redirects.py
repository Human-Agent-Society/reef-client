"""The opener of ``reef_client._http.send``: ``urllib`` with the redirect rule of this package, and with
connections that stay open between two calls.

``urllib`` opens a connection for each request and closes it: a TCP handshake, and a TLS one for an https Reef,
before every call of a client. ``kept_open`` sends a request as ``urllib`` does, on a connection of ``POOL`` when
one waits (``reef_client.upstream``), and the caller gives the connection back with ``settle`` once it has read the
answer. A request that goes through a proxy is sent as ``urllib`` sends it, on a connection of its own.

A module of its own so that ``_http`` imports ``urllib.request`` only when a call is sent.
"""

from __future__ import annotations

import functools
import http.client
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any, NoReturn

from reef_client.upstream import UpstreamPool, WholeHeadResponse, ask, at_its_end
from reef_client.upstream import settle as settle_connection

#: The connections to Reef that wait for the next call of this process, whichever client makes it.
POOL = UpstreamPool()


def kept_open(request: urllib.request.Request, scheme: str, **connection_arguments: Any) -> http.client.HTTPResponse:
    """What ``AbstractHTTPHandler.do_open`` does for a request without a proxy, on a kept connection when one
    waits and without ``Connection: close``. The response has its connection as ``kept_connection``, for
    ``settle``."""
    if not request.host:
        raise urllib.error.URLError("no host given")
    made = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    # Not connected yet, and never when a connection waits: it reads the host and the port as ``urllib`` does.
    fresh = made(request.host, timeout=request.timeout, **connection_arguments)
    headers = dict(request.unredirected_hdrs)
    headers.update(request.headers)
    headers = {name.title(): value for name, value in headers.items()}

    def connect() -> http.client.HTTPConnection:
        fresh.connect()
        return fresh

    def send(connection: http.client.HTTPConnection) -> None:
        connection.request(
            request.get_method(),
            request.selector,
            request.data,
            headers,
            encode_chunked=request.has_header("Transfer-encoding"),
        )

    try:
        connection, response = ask(
            POOL,
            (scheme, fresh.host, fresh.port),
            request.get_method(),
            request.timeout,
            connect=connect,
            send=send,
            receive=http.client.HTTPConnection.getresponse,
        )
    except Exception as error:
        raise_failure(error)
    answer: Any = response
    answer.url = request.get_full_url()
    answer.msg = response.reason  # where the callers of ``urllib`` read the reason
    answer.kept_connection = connection
    return response


@functools.cache
def failure_class(kind: Any) -> Any:
    """The ``URLError`` that is a ``kind``, a class of exceptions, too, under its name."""

    def reduce(self: Any) -> tuple[Any, ...]:  # the class is in no module, where ``pickle`` would look for it
        return url_error, (self.reason,)

    return type(kind.__name__, (urllib.error.URLError, kind), {"__reduce__": reduce, "__module__": kind.__module__})


def url_error(error: Exception) -> Exception:
    """The ``URLError`` for ``error``, which is its ``reason``: an instance of the class of ``error`` too, with its
    attributes."""
    original: Any = type(error)
    kind = failure_class(original)
    failure: Any = kind.__new__(kind)
    failure.__dict__.update(error.__dict__)
    failure.args, failure.reason = (error,), error  # as ``URLError`` has them
    if isinstance(error, OSError):
        failure.errno, failure.strerror = error.errno, error.strerror
    return failure


def raise_failure(error: Exception) -> NoReturn:
    """Raise ``error``, which ended a call, as the ``URLError`` that the callers of this package handle.

    ``urllib`` raises a ``URLError`` only until it has sent the request. An answer that does not come, is cut, or is
    not HTTP raises what ``http.client`` and the socket raise. ``url_error`` makes one that an ``except`` of either
    handles. Any other error is raised as it is, and so is ``InvalidURL``, which is a mistake in the address.
    """
    if isinstance(error, (OSError, http.client.HTTPException)) and not isinstance(
        error, (urllib.error.URLError, http.client.InvalidURL)
    ):
        raise url_error(error) from error
    raise error


def settle(response: Any) -> None:
    """Close ``response``, and leave its connection in ``POOL`` when the answer was read to its end and Reef keeps
    the connection; close the connection otherwise, since the rest of the answer is still on it. Nothing more for
    a response that came another way, through a proxy, and for one that was settled before."""
    whole = at_its_end(response)  # asked before the close, after which every response says so
    response.close()
    connection = getattr(response, "kept_connection", None)
    if connection is not None:
        response.kept_connection = None
        if whole:
            settle_connection(POOL, connection, response)
        else:
            connection.close()


def checks_heads(made: Callable[..., http.client.HTTPConnection]) -> Callable[..., http.client.HTTPConnection]:
    """``made``, which makes a connection, with ``WholeHeadResponse`` for its responses."""

    def connection(*args: Any, **settings: Any) -> http.client.HTTPConnection:
        fresh = made(*args, **settings)
        fresh.response_class = WholeHeadResponse
        return fresh

    return connection


class KeptHTTP(urllib.request.HTTPHandler):
    """The ``HTTPHandler`` of ``urllib``, with ``kept_open`` for a request that goes straight to its host."""

    def do_open(self, http_class: Any, req: urllib.request.Request, **settings: Any) -> Any:
        return super().do_open(checks_heads(http_class), req, **settings)

    def http_open(self, req: urllib.request.Request) -> Any:
        if req.has_proxy():
            return super().http_open(req)
        return kept_open(req, "http")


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
        # The redirect is followed on the connection that brought it, once its body is read.
        fp.read()
        settle(fp)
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

            class Handler(urllib.request.HTTPSHandler):
                def do_open(self, http_class: Any, req: urllib.request.Request, **settings: Any) -> Any:
                    return super().do_open(checks_heads(http_class), req, **settings)

            handler = Handler()
            handler.add_parent(self.parent)
            self.handler = handler
        return self.handler

    def https_request(self, request: urllib.request.Request) -> urllib.request.Request:
        return self.made().https_request(request)

    def https_open(self, request: urllib.request.Request) -> Any:
        handler = self.made()
        if request.has_proxy() or getattr(request, "_tunnel_host", None):
            return handler.https_open(request)
        # The context of the handler, which it makes once; before Python 3.12 it has none, and each connection
        # makes its own, as ``urllib`` has it there.
        context = getattr(handler, "_context", None)
        return kept_open(request, "https", **({} if context is None else {"context": context}))


@functools.lru_cache(maxsize=1)
def opener() -> urllib.request.OpenerDirector:
    """The opener of every call, made at the first one: it reads the proxy variables of the environment then, as
    ``urllib.request.urlopen`` does.

    Its handlers are those of ``urllib.request.build_opener`` for http and https, with ``SameOriginRedirects`` for
    the redirects, and ``KeptHTTP`` and ``HTTPSAtFirstUse`` for connections that are kept. Those of files, FTP and ``data:`` are left out: ``send``
    refuses such an address.
    """
    director = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        KeptHTTP(),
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

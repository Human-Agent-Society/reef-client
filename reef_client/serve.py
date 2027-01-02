"""Serve mode: a local sidecar that agents treat as their model endpoint.

Agents point their OpenAI-compatible ``base_url`` here and stay
reef-oblivious; the sidecar owns the bookkeeping scenarios otherwise
re-implement per example (see ``examples/openclawrl/personal/stamp_proxy.py``
for the hand-rolled version this subsumes):

* **Session stamping** — the harness declares the session boundary out of
  band; the sidecar stamps it onto forwarded calls matching a predicate.
* **Trajectory capture** — chat completions are recorded (request, response,
  reef receipt) into a bounded in-memory store, drainable over HTTP.
* **SSE in both directions** — upstream streams pass through chunk by chunk
  while an accumulator rebuilds the completion for capture; with
  ``force_non_stream`` the upstream call is buffered and the completion is
  re-synthesized as a stream for clients that asked for one.

* **A heartbeat, when asked for** — with ``--heartbeat SECONDS`` a stream that
  has been silent that long gets an SSE comment between its events, so a proxy
  that closes an idle connection keeps it open while the engine pauses.
* **A client that stops reading is let go** — one that takes no byte of its
  answer for ``--send-timeout SECONDS`` (60 by default) counts as gone: the
  sidecar reads the rest of the upstream's answer, captures the call, and
  frees its thread, where it would otherwise wait for as long as the
  client's connection stays open.
* **A stop that lets calls finish** — on SIGTERM the server takes no new
  connection and answers the calls in progress, for ``--stop-grace SECONDS``
  at most (30 by default), before the process ends.
* **One connection to the upstream for many calls** — a call takes the
  connection that the call before left open, so it costs no TCP or TLS
  handshake; one that has waited ``--upstream-idle SECONDS`` (30 by default)
  is closed. With 0, each call opens its own.

    python -m reef_client.serve --listen 29100 --upstream http://127.0.0.1:29000

Control endpoints (never forwarded):

    POST   /_session {"id": "..."}   declare one global session boundary
                                     (legacy mode: bare paths ride it;
                                     sequential sessions only)
    POST   /_sessions {"id": "..."}  create an addressable session: the
                                     response ``url`` (a ``/s/{id}`` prefix)
                                     is the agent's base_url root, so
                                     concurrent sessions self-identify by
                                     path and never share state
    GET    /_sessions                list addressable session ids
    DELETE /_sessions/{id}           close a session
    GET    /_captures                snapshot captured turns as JSON, with
                                     ``dropped``, the turns that the store's
                                     bounds removed (``--capture-bytes``)
    GET    /_sessions/{id}/captures  snapshot one session's turns
    DELETE /_captures                clear the capture store

Everything else is forwarded to upstream. A ``/s/{id}/...`` path has the
prefix stripped before forwarding, and the stamped session is the routed id.
With no prefix the stamped session is the globally declared one, so agents
whose base_url is fixed (e.g. a static config file) keep working unchanged.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import re
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from reef_client.relay import (
    CLIENT_GONE,
    Exchange,
    HOP_BY_HOP,
    LAST_CHUNK,
    RECEIPT_HEADER,
    Relay,
    SSE_HEAD,
    UPSTREAM_ERRORS,
    end_to_end_headers,
)
from reef_client.relay import _HOP_BY_HOP as _HOP_BY_HOP
from reef_client.upstream import UpstreamPool
from reef_client.capture import (
    CaptureStore,
    CapturedTurn,
)

SESSION_PREFIX = "/s/"
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9._~-]+")

#: The paths of the control endpoints, with those below ``/_sessions/``: serve mode answers them and forwards the rest.
#: The size of a chunk of a request body: 1 to 20 hex digits, the bound that h11 sets.
_CHUNK_SIZE_RE = re.compile(rb"[0-9A-Fa-f]{1,20}")
#: The longest line of a chunked body, a size or a trailer, and the most trailers: the bounds of ``http.server`` for
#: a request's own lines and headers.
_MAX_LINE = 65536
_MAX_TRAILERS = 100

CONTROL_PATHS = frozenset({"/_session", "/_sessions", "/_captures"})


def has_tools(body: dict[str, Any] | None) -> bool:
    """Main-loop heuristic: agent-loop calls carry tool definitions; harness
    side tasks (title generation, compression summaries, ...) share the
    endpoint but must not register as turns."""
    return body is not None and "tools" in body


def stamp_every_post(body: dict[str, Any] | None, method: str) -> bool:
    """The default ``ServeConfig.stamp_when``: every POST."""
    return method == "POST"


def stamp_tool_calls(body: dict[str, Any] | None, method: str) -> bool:
    """``ServeConfig.stamp_when`` for the calls of the agent's main loop alone (``has_tools``)."""
    return method == "POST" and has_tools(body)


class SessionRegistry:
    """Addressable sessions: each registered id owns a ``/s/{id}`` URL prefix."""

    def __init__(self) -> None:
        self._created: dict[str, float] = {}
        self._lock = threading.Lock()

    def create(self, session_id: str) -> None:
        with self._lock:
            self._created.setdefault(session_id, time.time())

    def __contains__(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._created

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._created.pop(session_id, None) is not None

    def list(self) -> list[str]:
        with self._lock:
            return sorted(self._created)


@dataclass
class ServeConfig:
    upstream: str
    listen_host: str = "127.0.0.1"
    listen_port: int = 29100
    # Session stamping: when a session is declared, stamp this header onto
    # forwarded calls for which ``stamp_when(body, method)`` is true.
    session_header: str | None = None
    stamp_when: Callable[[dict[str, Any] | None, str], bool] = stamp_every_post
    # Static headers added to every forwarded call (client-sent values win):
    # e.g. reef's x-reef-scenario / authorization when fronting reef directly.
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    # Static headers that REPLACE client-sent values. OpenAI-compatible
    # clients always send their own ``Authorization: Bearer <api_key>``, so a
    # shim that owns the upstream's auth must override, never setdefault.
    override_headers: Mapping[str, str] = field(default_factory=dict)
    # Buffer upstream calls (strip stream/stream_options) and re-synthesize
    # SSE for streaming clients — required when the upstream needs the
    # complete response for capture (e.g. reef's training block).
    force_non_stream: bool = False
    # The routes whose calls are captured, matched without the query: ``/v1/messages?beta=true`` is ``/v1/messages``.
    capture_paths: tuple[str, ...] = ("/v1/chat/completions",)
    capture_limit: int = 10000
    # The bytes of requests and responses that the capture store keeps, oldest dropped first
    # (``CaptureStore``, ``max_bytes``); None bounds the store by ``capture_limit`` alone.
    capture_bytes: int | None = None
    timeout_s: float = 7200.0
    # Seconds of silence after which a stream gets a comment (``reef_client.relay.HEARTBEAT``), so a proxy between
    # the agent and the sidecar that closes an idle connection keeps a stream open while the engine pauses. None
    # sends none.
    heartbeat_s: float | None = None
    # The seconds in which a client must take some of its answer (``Relay``, ``send_timeout_s``), or it counts as
    # gone; None waits without limit.
    send_timeout_s: float | None = 60.0
    # The seconds that a connection to the upstream waits for the next call before it is closed
    # (``reef_client.upstream.UpstreamPool``); None opens a connection for each call. Keep it below the time after
    # which the upstream closes a connection that waits.
    upstream_idle_s: float | None = 30.0
    # The seconds that ``run`` waits, once it is told to stop, for the requests in progress to be answered.
    stop_grace_s: float = 30.0

    def __post_init__(self) -> None:
        if not self.upstream:
            raise ValueError("upstream must be non-empty")
        if self.heartbeat_s is not None and self.heartbeat_s <= 0:
            raise ValueError("heartbeat_s must be positive")
        if self.send_timeout_s is not None and self.send_timeout_s <= 0:
            raise ValueError("send_timeout_s must be positive")
        if self.capture_bytes is not None and self.capture_bytes <= 0:
            raise ValueError("capture_bytes must be positive")
        if self.stop_grace_s < 0:
            raise ValueError("stop_grace_s must be non-negative")
        if self.upstream_idle_s is not None and self.upstream_idle_s <= 0:
            raise ValueError("upstream_idle_s must be positive")
        if urlsplit(self.upstream).scheme not in ("http", "https"):
            raise ValueError(f"upstream must be an http or https URL, got {self.upstream!r}")


@dataclass
class ServeState:
    """What the requests of one serve-mode server share.

    ``upstream_root`` is the root of every forwarded route, without a trailing slash: the upstream's own path is
    part of it, so ``http://host/prefix`` gets ``/prefix/v1/...``. ``session_id`` is the session that ``POST
    /_session`` declared, empty before; ``lock`` guards it. ``registry`` holds the addressable sessions. ``pool``
    holds the connections to the upstream between two calls, and is None when each call opens its own.
    ``in_progress`` counts the requests that are being answered, for a server that stops (``wait_until_idle``).
    """

    config: ServeConfig
    store: CaptureStore
    upstream_root: str
    registry: SessionRegistry = field(default_factory=SessionRegistry)
    session_id: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)
    pool: UpstreamPool | None = None
    in_progress: int = 0
    idle: threading.Condition = field(default_factory=threading.Condition)

    @contextlib.contextmanager
    def answering(self) -> Iterator[None]:
        """Count one request as in progress for as long as the block runs."""
        with self.idle:
            self.in_progress += 1
        try:
            yield
        finally:
            with self.idle:
                self.in_progress -= 1
                if not self.in_progress:
                    self.idle.notify_all()

    def wait_until_idle(self, timeout_s: float) -> bool:
        """Wait until no request is in progress, ``timeout_s`` seconds at most; whether none is."""
        with self.idle:
            return self.idle.wait_for(lambda: not self.in_progress, timeout_s)

    def declare(self, session_id: str) -> None:
        with self.lock:
            self.session_id = session_id

    def declared(self) -> str:
        with self.lock:
            return self.session_id


class RequestRefusedError(Exception):
    """A request that the sidecar refuses itself, with the status and the message of its answer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class ServeHandler(BaseHTTPRequestHandler):
    """The request handler of serve mode: the control endpoints, and the relay of every other request.

    ``state`` is shared by the requests of one server; ``build_handler`` makes the subclass that holds it.
    """

    protocol_version = "HTTP/1.1"
    #: Each event of a stream goes out when it is written. Without this a small write waits for the client to
    #: acknowledge the one before, which a client on another host delays by up to 40 ms: the events of a stream
    #: then arrive late and in clumps.
    disable_nagle_algorithm = True
    state: ServeState
    #: Whether the request at hand had its body read.
    body_read = False

    def log_message(self, format: str, *args: Any) -> None:  # quiet
        pass

    # -- requests ----------------------------------------------------------------------------------------------------

    def do_POST(self) -> None:
        self.handle_request()

    def do_GET(self) -> None:
        self.handle_request()

    def do_DELETE(self) -> None:
        self.handle_request()

    def do_PUT(self) -> None:
        self.handle_request()

    def do_PATCH(self) -> None:
        self.handle_request()

    def do_HEAD(self) -> None:
        self.handle_request()

    def do_OPTIONS(self) -> None:
        self.handle_request()

    def handle_request(self) -> None:
        """Answer a control endpoint, else forward the request; a ``RequestRefusedError`` is the answer of either."""
        with self.state.answering():
            self.answer_request()

    def answer_request(self) -> None:
        split = urlsplit(self.path)
        self.body_read = False
        try:
            if not split.path.startswith("/"):
                # ``OPTIONS *`` asks about the server, not about a route: there is no path to forward.
                raise RequestRefusedError(400, f"the request must name a path, not {self.path!r}")
            if split.path in CONTROL_PATHS or split.path.startswith("/_sessions/"):
                self.control(split.path)
            else:
                self.forward(split.path, split.query)
            if not self.body_read and self.has_body():
                # A control endpoint that takes no body got one. Its bytes are still on the connection, where
                # the next request would start with them.
                self.close_connection = True
        except RequestRefusedError as refusal:
            # The body may be unread, so the connection cannot take another request: the answer says so.
            body = json.dumps({"error": {"message": refusal.message}}).encode()
            relay = Relay(self)
            relay.send_head(
                refusal.status, [("Content-Type", "application/json"), ("Connection", "close")], length=len(body)
            )
            relay.write(body)

    def has_body(self) -> bool:
        """Whether the request says that it has a body."""
        return self.headers.get("Content-Length", "0").strip() != "0" or "Transfer-Encoding" in self.headers

    def read_body(self) -> bytes | None:
        """The request body, or None without one; ``RequestRefusedError`` for one that the sidecar cannot read.

        A body comes by its ``Content-Length``, or in chunks (``Transfer-Encoding: chunked``), which wins when a
        request names both. The upstream gets either with its length.
        """
        self.body_read = True
        coding = self.headers.get("Transfer-Encoding")
        if coding is not None:
            if coding.strip().lower() != "chunked" or len(self.headers.get_all("Transfer-Encoding", ())) > 1:
                raise RequestRefusedError(501, f"reef-client serve reads a chunked body, not {coding!r}")
            if "Content-Length" in self.headers:
                # Two readers could disagree on where such a request ends: no other request follows it here.
                self.close_connection = True
            return self.read_chunked() or None
        declared = self.headers.get("Content-Length", "0")
        if not declared.isdecimal():
            raise RequestRefusedError(400, f"Content-Length must be a number, not {declared!r}")
        return self.read_exactly(int(declared)) if int(declared) else None

    def read_exactly(self, length: int) -> bytes:
        """The next ``length`` bytes of the request; ``RequestRefusedError`` for a client that sends fewer.

        They are read a megabyte at a time, so a length that no body has costs no memory, and a body that its client
        cut short is refused here and not forwarded as if it were whole.
        """
        pieces: list[bytes] = []
        while length:
            piece = self.rfile.read(min(length, 1024 * 1024))
            if not piece:
                raise RequestRefusedError(400, "the request body ended before the length that it named")
            pieces.append(piece)
            length -= len(piece)
        return b"".join(pieces)

    def read_chunked(self) -> bytes:
        """The bytes of a chunked request body, read to the end of its trailers, which are dropped;
        ``RequestRefusedError`` for a body that is not chunks, or that ends early. The rules are those of h11."""
        chunks: list[bytes] = []
        while True:
            # A chunk starts with its size in hex, then an extension that no reader needs, then CRLF.
            size = self.rfile.readline(_MAX_LINE + 1).split(b";", 1)[0].strip(b" \t\r\n")
            if not _CHUNK_SIZE_RE.fullmatch(size):
                raise RequestRefusedError(400, "the chunked body has a chunk without a size")
            length = int(size, 16)
            if not length:
                break
            chunks.append(self.read_exactly(length))
            if self.rfile.read(2) != b"\r\n":
                raise RequestRefusedError(400, "the chunked body has a chunk that is longer than it says")
        for _ in range(_MAX_TRAILERS + 1):
            line = self.rfile.readline(_MAX_LINE + 1)
            if line in (b"\r\n", b"\n"):
                return b"".join(chunks)
            if not line or len(line) > _MAX_LINE:
                break
        raise RequestRefusedError(400, "the chunked body does not end as a chunked body does")

    def read_object(self) -> dict[str, Any]:
        """The JSON object of the body of a control request, empty without a body; ``RequestRefusedError`` for another
        body."""
        try:
            body = json.loads(self.read_body() or b"{}")
        except (ValueError, RecursionError) as exc:  # not JSON, not UTF-8, or nested too deep
            raise RequestRefusedError(400, "the body must be a JSON object") from exc
        if not isinstance(body, dict):
            raise RequestRefusedError(400, "the body must be a JSON object")
        return body

    # -- the control endpoints ---------------------------------------------------------------------------------------

    def control(self, path: str) -> None:
        state, reply = self.state, Relay(self).reply_json
        route = (self.command, path)
        if route == ("POST", "/_session"):
            state.declare(str(self.read_object().get("id", "")))
            reply(200, {"ok": True, "id": state.declared()})
        elif route == ("POST", "/_sessions"):
            session_id = str(self.read_object().get("id", "")).strip()
            if not _SESSION_ID_RE.fullmatch(session_id):
                raise RequestRefusedError(400, "id must match [A-Za-z0-9._~-]+")
            state.registry.create(session_id)
            host = self.headers.get("Host", f"{state.config.listen_host}:{state.config.listen_port}")
            session_path = f"{SESSION_PREFIX}{session_id}"
            reply(200, {"id": session_id, "path": session_path, "url": f"http://{host}{session_path}"})
        elif route == ("GET", "/_sessions"):
            reply(200, {"sessions": state.registry.list()})
        elif route == ("GET", "/_captures"):
            # ``dropped`` counts the turns that the store's bounds removed: a reader that sees more than 0 has
            # not seen every call.
            reply(200, {"turns": state.store.snapshot(), "dropped": state.store.dropped})
        elif route == ("DELETE", "/_captures"):
            reply(200, {"cleared": state.store.clear()})
        elif self.command == "GET" and path.startswith("/_sessions/") and path.endswith("/captures"):
            reply(200, {"turns": state.store.snapshot(path[len("/_sessions/") : -len("/captures")])})
        elif self.command == "DELETE" and path.startswith("/_sessions/"):
            session_id = path[len("/_sessions/") :]
            if not state.registry.delete(session_id):
                raise RequestRefusedError(404, f"unknown session {session_id!r}")
            reply(200, {"deleted": session_id})
        else:
            raise RequestRefusedError(404, "unknown control endpoint")

    # -- the relay ---------------------------------------------------------------------------------------------------

    def upstream_headers(self, session_id: str, body_json: dict[str, Any] | None) -> tuple[dict[str, str], str]:
        """The headers of the forwarded request, and the session that they carry, empty when they carry none.

        They are the request's own without those of its connection, then the session header when the call is one to
        stamp, then the ``extra_headers`` that the request does not name, then the ``override_headers`` in place of
        the request's. A name is the same name in any case, and a name that the request repeats keeps all its
        values. The upstream is asked for no compression unless an override says otherwise, and gets no ``Expect``,
        which the sidecar has answered.
        """
        config = self.state.config
        # By name in lower case: a header is the same header in any case. A name that the request repeats keeps each
        # of its values, joined as RFC 9110 (5.3) joins the lines of one field; a dict of the lines would keep the
        # last alone. A value that the name already has is not joined again: a client that sets ``Content-Type``
        # twice means one type, and ``application/json, application/json`` is none.
        lines: dict[str, tuple[str, list[str]]] = {}
        for name, value in end_to_end_headers(self.headers.items()):
            values = lines.setdefault(name.lower(), (name, []))[1]
            if value not in values:
                values.append(value)
        named = {
            lower: (
                name,
                ("; " if lower == "cookie" else ", ").join(value for value in values if value or len(values) == 1),
            )
            for lower, (name, values) in lines.items()
        }
        stamped = ""
        if session_id and config.session_header and config.stamp_when(body_json, self.command):
            named.setdefault(config.session_header.lower(), (config.session_header, session_id))
            stamped = session_id
        for name, value in config.extra_headers.items():
            named.setdefault(name.lower(), (name, value))
        # The relay reads the answer to capture it and to write it again as a stream, so the upstream must not
        # compress it, unless the operator's ``override_headers`` say otherwise. The client's own Accept-Encoding asks
        # for what http.client would pass on unread.
        overridden = {name.lower() for name in config.override_headers}
        # ``Expect: 100-continue`` is answered here: ``http.server`` told the client to send its body, and the body
        # goes upstream with the request. Passed on, it lets an upstream refuse (417) a body that is already sent.
        headers = {
            name: value
            for lower, (name, value) in named.items()
            if lower not in overridden and lower not in ("accept-encoding", "expect")
        }
        if "accept-encoding" not in overridden:
            headers["Accept-Encoding"] = "identity"
        headers.update(config.override_headers)
        return headers, stamped

    def forward(self, path: str, query: str) -> None:
        """Forward the request on ``path`` to the upstream, stamped with its session, and capture a model call."""
        state, config = self.state, self.state.config
        routed: str | None = None
        if path.startswith(SESSION_PREFIX):
            # ``/s/{id}/...``: the session is the routed one, and the upstream gets the path without the prefix.
            routed, _, remainder = path[len(SESSION_PREFIX) :].partition("/")
            path = "/" + remainder
            if routed and routed not in state.registry:
                raise RequestRefusedError(404, f"unknown session {routed!r}; POST /_sessions first")
        forward_path = f"{path}?{query}" if query else path

        raw = self.read_body()
        body_json: dict[str, Any] | None = None
        if raw:
            # Not JSON, not UTF-8, or nested deeper than the reader goes: forwarded as it is.
            with contextlib.suppress(ValueError, RecursionError):
                decoded = json.loads(raw)
                body_json = decoded if isinstance(decoded, dict) else None

        client_stream = bool(body_json and body_json.get("stream") is True)
        stream_options = body_json.get("stream_options") if body_json else None
        include_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))

        forward_body = raw
        if body_json is not None and config.force_non_stream:
            stripped = {key: value for key, value in body_json.items() if key not in ("stream", "stream_options")}
            forward_body = json.dumps(stripped).encode()

        headers, stamped = self.upstream_headers(routed or state.declared(), body_json)
        if forward_body is not None:
            headers["Content-Length"] = str(len(forward_body))

        # A call is captured when its route is one to capture and its body is a JSON object.
        captured = path in config.capture_paths and body_json is not None

        def capture(exchange: Exchange) -> None:
            # The capture is in the store before the agent has its whole answer: a harness that reads the
            # captures when its agent returns finds the last call.
            state.store.add(
                CapturedTurn(
                    session_id=stamped,
                    path=forward_path,
                    status=exchange.status,
                    request=body_json,
                    response=exchange.response,
                    receipt=exchange.receipt,
                    client_stream=client_stream,
                    duration_s=exchange.duration_s,
                )
            )

        # A stream of a call that is not captured goes through unread: nothing would use what it adds up to.
        Relay(
            self,
            timeout_s=config.timeout_s,
            heartbeat_s=config.heartbeat_s,
            read_streams=captured,
            send_timeout_s=config.send_timeout_s,
            pool=state.pool,
        ).forward(
            self.command,
            state.upstream_root + forward_path,
            forward_body,
            headers,
            client_stream=client_stream,
            include_usage=include_usage,
            on_exchange=capture if captured else None,
        )


def build_handler(config: ServeConfig, store: CaptureStore) -> type[BaseHTTPRequestHandler]:
    """The handler class of a serve-mode server of ``config`` that captures into ``store``."""
    parsed = urlsplit(config.upstream)
    pool = UpstreamPool(idle_s=config.upstream_idle_s) if config.upstream_idle_s is not None else None
    state = ServeState(config, store, f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}", pool=pool)
    return type("Handler", (ServeHandler,), {"state": state})


def is_loopback(host: str) -> bool:
    """Whether ``host``, the address that the server listens on, takes connections of this machine alone."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ServeServer(ThreadingHTTPServer):
    """The server of serve mode. An agent harness opens many connections at once, and the default backlog of 5
    refuses the ones that arrive while the accept loop is busy."""

    request_queue_size = 128

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that leaves, such as one that resets a connection it kept, is an ordinary event, not an error."""
        if not isinstance(sys.exc_info()[1], CLIENT_GONE):
            super().handle_error(request, client_address)

    def server_close(self) -> None:
        super().server_close()
        state = getattr(self.RequestHandlerClass, "state", None)
        if state is not None and state.pool is not None:
            state.pool.close()


def run(config: ServeConfig, store: CaptureStore | None = None) -> None:
    store = store or CaptureStore(config.capture_limit, config.capture_bytes)
    with ServeServer((config.listen_host, config.listen_port), build_handler(config, store)) as server:
        print(
            f"reef-client serve listening on {config.listen_host}:{config.listen_port} -> {config.upstream}",
            flush=True,
        )
        if not is_loopback(config.listen_host):
            # The control endpoints take no credential, and the captures hold every prompt and reply.
            print(
                f"reef-client serve: {config.listen_host} is not a loopback address, so any host that reaches it "
                "can read the captures and declare sessions",
                file=sys.stderr,
                flush=True,
            )
        serve_until_stopped(server, config.stop_grace_s)


def serve_until_stopped(server: ThreadingHTTPServer, grace_s: float) -> None:
    """Serve until Ctrl-C or SIGTERM, then let the requests in progress finish, ``grace_s`` seconds at most.

    SIGTERM is how a container and a supervisor stop a process. Its default ends the process at once, in the middle
    of every answer that is on its way to an agent. Here the server takes no new connection from then on, and the
    calls that an agent already waits for are answered before the process ends, as other servers have it
    (uvicorn's graceful shutdown). A second SIGTERM ends the process as the first did before. The handler of
    before is back when this returns. Off the main thread, where no handler can be set, only Ctrl-C stops it.
    """
    state: ServeState | None = getattr(server.RequestHandlerClass, "state", None)
    stopping = threading.Event()

    def stop(_number: int, _frame: object) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)  # a second one ends the process at once
        stopping.set()
        # ``shutdown`` waits for the loop of ``serve_forever``, which this very thread runs.
        threading.Thread(target=server.shutdown, daemon=True).start()

    before = None
    on_main_thread = threading.current_thread() is threading.main_thread()
    if on_main_thread:
        before = signal.signal(signal.SIGTERM, stop)
    try:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return
        if stopping.is_set() and state is not None and not state.wait_until_idle(grace_s):
            print(
                f"reef-client serve: {state.in_progress} calls were still in progress {grace_s:g} s after the stop",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if on_main_thread:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if before is None else before)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="reef-client serve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--listen", type=int, default=29100)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--upstream", default="http://127.0.0.1:29000")
    parser.add_argument("--session-header", default=None, help="header stamped with the declared session id")
    parser.add_argument(
        "--stamp-tools-only",
        action="store_true",
        help="stamp only main agent-loop calls (requests carrying tool definitions)",
    )
    parser.add_argument("--force-non-stream", action="store_true", help="buffer upstream; synthesize SSE for clients")
    parser.add_argument("--no-capture", action="store_true", help="disable trajectory capture")
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument(
        "--heartbeat",
        type=float,
        default=None,
        metavar="SECONDS",
        help="write a comment into a stream that has been silent this long, so a proxy does not close it as idle",
    )
    parser.add_argument(
        "--send-timeout",
        type=float,
        default=60.0,
        metavar="SECONDS",
        help="count a client as gone when it takes no byte of its answer for this long (default 60); 0 waits "
        "without limit",
    )
    parser.add_argument(
        "--capture-bytes",
        type=int,
        default=None,
        metavar="BYTES",
        help="keep no more than this many bytes of captured requests and responses, dropping the oldest turns "
        "(default: the last 10000 turns, whatever their size)",
    )
    parser.add_argument(
        "--stop-grace",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="when told to stop (SIGTERM), wait this long for the calls in progress to be answered (default 30)",
    )
    parser.add_argument(
        "--upstream-idle",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="keep a connection to the upstream this long for the next call (default 30); keep it below the time "
        "after which the upstream closes a waiting connection; 0 opens a connection for each call",
    )
    args = parser.parse_args(argv)

    try:
        config = ServeConfig(
            upstream=args.upstream,
            listen_host=args.host,
            listen_port=args.listen,
            session_header=args.session_header,
            force_non_stream=args.force_non_stream,
            capture_paths=() if args.no_capture else ("/v1/chat/completions",),
            timeout_s=args.timeout,
            heartbeat_s=args.heartbeat,
            send_timeout_s=args.send_timeout or None,
            upstream_idle_s=args.upstream_idle or None,
            capture_bytes=args.capture_bytes,
            stop_grace_s=args.stop_grace,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.stamp_tools_only:
        config.stamp_when = stamp_tool_calls
    run(config)


__all__ = [
    "CONTROL_PATHS",
    "HOP_BY_HOP",
    "LAST_CHUNK",
    "RECEIPT_HEADER",
    "SESSION_PREFIX",
    "SSE_HEAD",
    "UPSTREAM_ERRORS",
    "CaptureStore",
    "CapturedTurn",
    "Exchange",
    "Relay",
    "RequestRefusedError",
    "ServeConfig",
    "ServeHandler",
    "ServeServer",
    "ServeState",
    "SessionRegistry",
    "build_handler",
    "end_to_end_headers",
    "has_tools",
    "main",
    "run",
    "stamp_every_post",
    "stamp_tool_calls",
]


if __name__ == "__main__":
    main(sys.argv[1:])

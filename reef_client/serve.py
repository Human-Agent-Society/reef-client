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
    GET    /_captures                snapshot captured turns as JSON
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
import http.client
import json
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from reef_client.sse import SSEAccumulator, synthesize_sse_events

#: The headers of one connection, which a relay never passes on (RFC 9110, section 7.6.1), with the two that it
#: writes itself: ``Host`` and ``Content-Length``, which it computes for the body it sends.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_HOP_BY_HOP = HOP_BY_HOP  # the name before 0.20

RECEIPT_HEADER = "x-reef-agent-record-id"

SESSION_PREFIX = "/s/"
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9._~-]+")

#: The paths of the control endpoints, with those below ``/_sessions/``: serve mode answers them and forwards the rest.
CONTROL_PATHS = frozenset({"/_session", "/_sessions", "/_captures"})
#: The head of a Server-Sent Events response that the relay writes itself.
SSE_HEAD = (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"))
#: The chunk that ends a chunked body.
LAST_CHUNK = b"0\r\n\r\n"
#: What a failed connection to the upstream raises, on the request or while its answer is read.
UPSTREAM_ERRORS = (OSError, http.client.HTTPException)


def end_to_end_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """``headers`` without those of one connection: :data:`HOP_BY_HOP` and each name that a ``Connection`` header
    lists, as RFC 9110 has a relay remove them."""
    pairs = list(headers)
    listed = {
        token.strip().lower() for name, value in pairs if name.lower() == "connection" for token in value.split(",")
    }
    return [(name, value) for name, value in pairs if name.lower() not in HOP_BY_HOP and name.lower() not in listed]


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


@dataclass
class CapturedTurn:
    session_id: str
    path: str
    status: int
    request: dict[str, Any] | None
    response: dict[str, Any] | None
    receipt: str | None
    client_stream: bool
    duration_s: float
    at: float = field(default_factory=time.time)


class CaptureStore:
    """Thread-safe bounded store of captured turns."""

    def __init__(self, limit: int = 10000) -> None:
        self._turns: deque[CapturedTurn] = deque(maxlen=limit)
        self._lock = threading.Lock()

    def add(self, turn: CapturedTurn) -> None:
        with self._lock:
            self._turns.append(turn)

    def snapshot(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Each kept turn as a dict of its fields, oldest first; with ``session_id``, the turns of that session.

        The lock is held only to copy the list of turns, so a long snapshot never holds a capture back. Each dict
        is new, and its ``request`` and ``response`` are the kept objects: read them, do not change them.
        """
        with self._lock:
            turns = list(self._turns)
        return [dict(vars(turn)) for turn in turns if session_id is None or turn.session_id == session_id]

    def clear(self) -> int:
        with self._lock:
            count = len(self._turns)
            self._turns.clear()
            return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)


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
class Exchange:
    """One forwarded call and what the upstream answered.

    ``status`` is the upstream's HTTP status, or 502 when the upstream did not answer or stopped in the middle of a
    stream; ``error`` then says why, and is None otherwise. ``response`` is the JSON value of a buffered answer, an
    object or another value such as the string of a refusal, or the answer that a stream adds up to
    (``SSEAccumulator``); None for a body that is not JSON. For a stream that stopped, it is what the events before
    the stop add up to. ``body`` is the raw body of a buffered answer, and empty
    for a stream. ``receipt`` is the upstream's ``RECEIPT_HEADER``, from the header or from the stream. ``headers``
    are the upstream's response headers with lower-case names. ``duration_s`` is the time from the request to the
    end of the answer.
    """

    status: int
    response: Any
    receipt: str | None
    duration_s: float
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    error: str | None = None


class Relay:
    """Forwards one request of ``client`` to an upstream and relays the answer to it.

    One ``Relay`` serves one request. ``timeout_s`` bounds the upstream connection. With ``early_sse_head``, a client
    that asked for a stream gets the SSE response head before the upstream is contacted (``begin_sse``); a failure
    after that travels as an SSE error event. Without it, the client gets the upstream's own status and head.
    ``client_gone`` is set once a write to the client fails: the relay then drains the upstream in silence, so the
    exchange is still whole. ``sse_head_sent`` is set once the SSE head is committed.

    ``reef_client.serve`` uses it for every forwarded call. A server with its own routes, headers and upstream URL
    (a gateway that holds the provider key, for example) calls ``forward`` from its handler and gets the same
    streaming, the same tolerance of a client that goes away, and the whole answer as an ``Exchange``.

    The relay reads the answer as the upstream sends it, so ask the upstream for no compression
    (``Accept-Encoding: identity``): a compressed answer reaches the client whole, but the exchange cannot read it.
    """

    def __init__(self, client: BaseHTTPRequestHandler, *, timeout_s: float = 7200.0, early_sse_head: bool = True):
        self.client = client
        self.timeout_s = timeout_s
        self.early_sse_head = early_sse_head
        self.client_gone = False
        self.sse_head_sent = False

    def send_head(self, status: int, headers: Iterable[tuple[str, str]], *, length: int | None = None) -> None:
        """Write the response head: ``status``, ``headers``, and the length of the body, or chunked without one."""
        self.client.send_response(status)
        for name, value in headers:
            self.client.send_header(name, value)
        if length is None:
            self.client.send_header("Transfer-Encoding", "chunked")
        else:
            self.client.send_header("Content-Length", str(length))
        try:
            self.client.end_headers()
        except ConnectionError:
            self.client_gone = True

    def reply_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_head(status, [("Content-Type", "application/json")], length=len(body))
        self.write(body)

    def reply_error(self, status: int, message: str) -> None:
        with contextlib.suppress(Exception):
            self.reply_json(status, {"error": {"message": message}})

    def write(self, data: bytes) -> bool:
        """Write to the agent, tolerating an agent that has gone away.

        A client that times out, is killed, or simply stops reading is an
        ordinary event for a sidecar, not a fault: the exchange upstream
        already happened and its capture is what the harness came for.
        Letting the write raise loses that capture and prints a traceback
        for something nobody can act on, so the disconnect is recorded and
        the relay is allowed to finish.
        """
        if self.client_gone:
            return False
        try:
            self.client.wfile.write(data)
            return True
        except ConnectionError:
            self.client_gone = True
            return False

    def write_chunk(self, data: bytes) -> None:
        if self.write(b"%X\r\n%b\r\n" % (len(data), data)):
            with contextlib.suppress(ConnectionError):
                self.client.wfile.flush()

    def begin_sse(self) -> None:
        """Commit the SSE response head before reef has answered.

        Agents often sit behind a transparent egress proxy whose deadline
        for a response head is seconds (harbor's gost sidecar: 15s), while
        reef legitimately stalls for minutes — a weight publish pauses the
        engine mid-update. A streaming client asked for SSE, so the head
        carries no information worth waiting for; sending it immediately
        makes the head latency a property of this process, not of GPU
        load. The price: the receipt header cannot ride a streamed reply
        (it is not known yet) — it stays available in the capture.
        """
        self.send_head(200, SSE_HEAD)
        with contextlib.suppress(ConnectionError):
            self.client.wfile.flush()
        self.sse_head_sent = True

    def stream_error(self, message: str, status: int = 502) -> None:
        """After the head is committed, an error is an event, not a status.

        An OpenAI-style client parses the error payload and raises — a far
        better failure than the cut socket it would otherwise see.
        """
        event = {"error": {"message": message, "type": "reef_client_serve", "code": status}}
        self.write_chunk(f"data: {json.dumps(event)}\n\n".encode())
        self.write(LAST_CHUNK)

    def write_synthesized(self, completion: dict[str, Any], include_usage: bool, receipt: str | None) -> None:
        """Write the buffered ``completion`` as the events of a stream, and end the body."""
        for event in synthesize_sse_events(completion, include_usage=include_usage, agent_record_id=receipt):
            self.write_chunk(event.encode())
        self.write(LAST_CHUNK)

    def forward(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
        *,
        client_stream: bool = False,
        include_usage: bool = False,
        on_exchange: Callable[[Exchange], None] | None = None,
    ) -> Exchange:
        """Send ``body`` to ``url`` with ``headers``, relay the answer to the client, and return the exchange.

        ``url`` is the whole address of the upstream route, with its path and query. ``client_stream`` says that the
        client asked for a stream, and ``include_usage`` that it asked for the usage in it; both matter only when
        the upstream answers a buffered completion to such a client, which then gets it as a stream.

        ``on_exchange`` gets the exchange of an upstream that answered, before the client gets the end of the
        answer: the whole body of a buffered answer, or the last chunk of a stream. So a client that acts on its
        answer finds what ``on_exchange`` kept, a capture for example. It is not called when the upstream did not
        answer, or stopped in the middle of a stream: the exchange then has its ``error``.
        """
        parsed = urlsplit(url)
        target = parsed.path or "/"
        if parsed.query:
            target += f"?{parsed.query}"
        # The head goes out before reef is even contacted: from here on
        # nothing between the agent and this process can time the response
        # head out, no matter how long the engine stalls.
        if client_stream and self.early_sse_head:
            self.begin_sse()

        started = time.monotonic()
        conn: http.client.HTTPConnection | None = None
        try:
            # The upstream's own scheme: an https upstream (the API platform) over a plain connection is
            # answered with a redirect and an empty body, which the agent sees as an empty completion.
            connect = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            conn = connect(parsed.hostname or "", parsed.port, timeout=self.timeout_s)
            conn.request(method, target, body=body, headers=dict(headers))
            response = conn.getresponse()
        except Exception as exc:
            message = f"reef-client serve: {exc}"
            if self.sse_head_sent:
                self.stream_error(message)
            else:
                self.reply_error(502, message)
            if conn is not None:
                conn.close()
            return Exchange(502, None, None, time.monotonic() - started, error=message)

        try:
            return self.relay(response, client_stream, include_usage, started, on_exchange)
        finally:
            conn.close()

    def relay(
        self,
        response: http.client.HTTPResponse,
        client_stream: bool,
        include_usage: bool,
        started: float,
        on_exchange: Callable[[Exchange], None] | None,
    ) -> Exchange:
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        receipt = response_headers.get(RECEIPT_HEADER)

        if "text/event-stream" in response_headers.get("content-type", ""):
            accumulator, failure = self.relay_stream(response)
            receipt = accumulator.agent_record_id or receipt
            duration_s = time.monotonic() - started
            if failure is not None:
                # The client has the head and some events: the failure is one more event, as for a head sent early.
                self.stream_error(failure)
                return Exchange(502, accumulator.completion, receipt, duration_s, response_headers, error=failure)
            exchange = Exchange(response.status, accumulator.completion, receipt, duration_s, response_headers)
            if on_exchange is not None:
                on_exchange(exchange)
            self.write(LAST_CHUNK)
            return exchange

        try:
            payload = response.read()
        except UPSTREAM_ERRORS as exc:
            message = f"reef-client serve: the upstream stopped in its answer: {exc!r}"
            if self.sse_head_sent:
                self.stream_error(message)
            else:
                self.reply_error(502, message)
            return Exchange(502, None, receipt, time.monotonic() - started, response_headers, error=message)
        completion: Any = None
        with contextlib.suppress(ValueError):  # not JSON, or not UTF-8
            completion = json.loads(payload)
        exchange = Exchange(
            response.status, completion, receipt, time.monotonic() - started, response_headers, payload
        )
        if on_exchange is not None:
            on_exchange(exchange)

        if self.sse_head_sent:
            # The head is committed: an upstream failure becomes an error
            # event, a buffered completion is re-synthesized as SSE.
            if response.status >= 400 or not isinstance(completion, dict):
                detail = payload.decode("utf-8", "replace")[:2048] or "empty upstream response"
                self.stream_error(detail, status=response.status)
            else:
                self.write_synthesized(completion, include_usage, receipt)
            return exchange

        if not client_stream or response.status >= 400 or not self.early_sse_head:
            # Buffered relay; upstream errors keep their status verbatim.
            self.send_head(response.status, end_to_end_headers(response.getheaders()), length=len(payload))
            self.write(payload)
            return exchange

        # The client asked for a stream but the upstream answered a
        # buffered completion (force_non_stream): re-synthesize SSE.
        if not isinstance(completion, dict):
            self.reply_error(502, "reef-client serve: upstream returned non-JSON for a streaming request")
            return exchange
        self.send_head(200, SSE_HEAD)
        self.write_synthesized(completion, include_usage, receipt)
        return exchange

    def relay_stream(self, response: http.client.HTTPResponse) -> tuple[SSEAccumulator, str | None]:
        """Pass the upstream's stream to the client chunk by chunk; the accumulator that read it, and why the
        upstream stopped before the end of its stream, or None for a whole stream."""
        if not self.sse_head_sent:
            self.send_head(response.status, end_to_end_headers(response.getheaders()))

        accumulator = SSEAccumulator()
        failure = None
        while True:
            try:
                # read1 returns what has arrived, so a streamed reply reaches the agent as it is written.
                chunk = response.read1(16384)
            except UPSTREAM_ERRORS as exc:
                failure = f"reef-client serve: the upstream stopped in its stream: {exc!r}"
                break
            if not chunk:
                break
            accumulator.feed(chunk)
            self.write_chunk(chunk)
        accumulator.finish()
        return accumulator, failure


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
    timeout_s: float = 7200.0

    def __post_init__(self) -> None:
        if not self.upstream:
            raise ValueError("upstream must be non-empty")
        if urlsplit(self.upstream).scheme not in ("http", "https"):
            raise ValueError(f"upstream must be an http or https URL, got {self.upstream!r}")


@dataclass
class ServeState:
    """What the requests of one serve-mode server share.

    ``upstream_root`` is the root of every forwarded route, without a trailing slash: the upstream's own path is
    part of it, so ``http://host/prefix`` gets ``/prefix/v1/...``. ``session_id`` is the session that ``POST
    /_session`` declared, empty before; ``lock`` guards it. ``registry`` holds the addressable sessions.
    """

    config: ServeConfig
    store: CaptureStore
    upstream_root: str
    registry: SessionRegistry = field(default_factory=SessionRegistry)
    session_id: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)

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
    state: ServeState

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

    def handle_request(self) -> None:
        """Answer a control endpoint, else forward the request; a ``RequestRefusedError`` is the answer of either."""
        split = urlsplit(self.path)
        try:
            if split.path in CONTROL_PATHS or split.path.startswith("/_sessions/"):
                self.control(split.path)
            else:
                self.forward(split.path, split.query)
        except RequestRefusedError as refusal:
            # The body may be unread, so the connection cannot take another request: the answer says so.
            body = json.dumps({"error": {"message": refusal.message}}).encode()
            relay = Relay(self)
            relay.send_head(
                refusal.status, [("Content-Type", "application/json"), ("Connection", "close")], length=len(body)
            )
            relay.write(body)

    def read_body(self) -> bytes | None:
        """The request body, or None without one; ``RequestRefusedError`` for a length that the sidecar cannot read."""
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            raise RequestRefusedError(411, "reef-client serve reads a body by its Content-Length, not chunked")
        declared = self.headers.get("Content-Length", "0")
        if not declared.isdecimal():
            raise RequestRefusedError(400, f"Content-Length must be a number, not {declared!r}")
        return self.rfile.read(int(declared)) if int(declared) else None

    def read_object(self) -> dict[str, Any]:
        """The JSON object of the body of a control request, empty without a body; ``RequestRefusedError`` for another
        body."""
        try:
            body = json.loads(self.read_body() or b"{}")
        except ValueError as exc:  # not JSON, or not UTF-8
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
            reply(200, {"turns": state.store.snapshot()})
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
            with contextlib.suppress(ValueError):  # not JSON, or not UTF-8: forwarded as it is
                decoded = json.loads(raw)
                body_json = decoded if isinstance(decoded, dict) else None

        client_stream = bool(body_json and body_json.get("stream") is True)
        stream_options = body_json.get("stream_options") if body_json else None
        include_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))

        forward_body = raw
        if body_json is not None and config.force_non_stream:
            stripped = {key: value for key, value in body_json.items() if key not in ("stream", "stream_options")}
            forward_body = json.dumps(stripped).encode()

        session_id = routed or state.declared()
        headers = dict(end_to_end_headers(self.headers.items()))
        stamped = ""
        if session_id and config.session_header and config.stamp_when(body_json, self.command):
            headers.setdefault(config.session_header, session_id)
            stamped = session_id
        for name, value in config.extra_headers.items():
            headers.setdefault(name, value)
        # The relay reads the answer to capture it and to write it again as a stream, so the upstream must not
        # compress it, unless the operator's ``override_headers`` say otherwise. The client's own Accept-Encoding asks
        # for what http.client would pass on unread.
        overridden = {name.lower() for name in config.override_headers}
        headers = {
            name: value
            for name, value in headers.items()
            if name.lower() not in overridden and name.lower() != "accept-encoding"
        }
        if "accept-encoding" not in overridden:
            headers["Accept-Encoding"] = "identity"
        headers.update(config.override_headers)
        if forward_body is not None:
            headers["Content-Length"] = str(len(forward_body))

        def capture(exchange: Exchange) -> None:
            # The capture is in the store before the agent has its whole answer: a harness that reads the
            # captures when its agent returns finds the last call.
            if path in config.capture_paths and body_json is not None:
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

        Relay(self, timeout_s=config.timeout_s).forward(
            self.command,
            state.upstream_root + forward_path,
            forward_body,
            headers,
            client_stream=client_stream,
            include_usage=include_usage,
            on_exchange=capture,
        )


def build_handler(config: ServeConfig, store: CaptureStore) -> type[BaseHTTPRequestHandler]:
    """The handler class of a serve-mode server of ``config`` that captures into ``store``."""
    parsed = urlsplit(config.upstream)
    state = ServeState(config, store, f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}")
    return type("Handler", (ServeHandler,), {"state": state})


class ServeServer(ThreadingHTTPServer):
    """The server of serve mode. An agent harness opens many connections at once, and the default backlog of 5
    refuses the ones that arrive while the accept loop is busy."""

    request_queue_size = 128


def run(config: ServeConfig, store: CaptureStore | None = None) -> None:
    store = store or CaptureStore(config.capture_limit)
    with ServeServer((config.listen_host, config.listen_port), build_handler(config, store)) as server:
        print(
            f"reef-client serve listening on {config.listen_host}:{config.listen_port} -> {config.upstream}",
            flush=True,
        )
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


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
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.stamp_tools_only:
        config.stamp_when = stamp_tool_calls
    run(config)


if __name__ == "__main__":
    main(sys.argv[1:])

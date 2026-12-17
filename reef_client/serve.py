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
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from reef_client.sse import SSEAccumulator, synthesize_sse_events

_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",  # always recomputed for the forwarded body
}

RECEIPT_HEADER = "x-reef-agent-record-id"

SESSION_PREFIX = "/s/"
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9._~-]+")


def has_tools(body: dict[str, Any] | None) -> bool:
    """Main-loop heuristic: agent-loop calls carry tool definitions; harness
    side tasks (title generation, compression summaries, ...) share the
    endpoint but must not register as turns."""
    return bool(body) and "tools" in body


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
        with self._lock:
            return [asdict(turn) for turn in self._turns if session_id is None or turn.session_id == session_id]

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

    ``status`` is the upstream's HTTP status, or 502 when the upstream did not answer; ``error`` then says why, and
    is None otherwise. ``response`` is the JSON body of a buffered answer, or the answer that a stream adds up to
    (``SSEAccumulator``); None for a body that is not JSON. ``body`` is the raw body of a buffered answer, and empty
    for a stream. ``receipt`` is the upstream's ``RECEIPT_HEADER``, from the header or from the stream. ``headers``
    are the upstream's response headers with lower-case names. ``duration_s`` is the time from the request to the
    end of the answer.
    """

    status: int
    response: dict[str, Any] | None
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
    """

    def __init__(self, client: BaseHTTPRequestHandler, *, timeout_s: float = 7200.0, early_sse_head: bool = True):
        self.client = client
        self.timeout_s = timeout_s
        self.early_sse_head = early_sse_head
        self.client_gone = False
        self.sse_head_sent = False

    def reply_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.client.send_response(status)
        self.client.send_header("Content-Type", "application/json")
        self.client.send_header("Content-Length", str(len(body)))
        self.client.end_headers()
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
        except (BrokenPipeError, ConnectionResetError):
            self.client_gone = True
            return False

    def write_chunk(self, data: bytes) -> None:
        if self.write(f"{len(data):X}\r\n".encode() + data + b"\r\n"):
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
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
        self.client.send_response(200)
        self.client.send_header("Content-Type", "text/event-stream")
        self.client.send_header("Cache-Control", "no-cache")
        self.client.send_header("Transfer-Encoding", "chunked")
        self.client.end_headers()
        self.client.wfile.flush()
        self.sse_head_sent = True

    def stream_error(self, message: str, status: int = 502) -> None:
        """After the head is committed, an error is an event, not a status.

        An OpenAI-style client parses the error payload and raises — a far
        better failure than the cut socket it would otherwise see.
        """
        event = {"error": {"message": message, "type": "reef_client_serve", "code": status}}
        self.write_chunk(f"data: {json.dumps(event)}\n\n".encode())
        self.write(b"0\r\n\r\n")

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
        answer.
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

        # The upstream's own scheme: an https upstream (the API platform) over a plain connection is
        # answered with a redirect and an empty body, which the agent sees as an empty completion.
        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                parsed.hostname, parsed.port, timeout=self.timeout_s
            )
        else:
            conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=self.timeout_s)
        started = time.monotonic()
        try:
            conn.request(method, target, body=body, headers=dict(headers))
            response = conn.getresponse()
        except Exception as exc:
            message = f"reef-client serve: {exc}"
            if self.sse_head_sent:
                self.stream_error(message)
            else:
                self.reply_error(502, message)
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
            accumulator = self.relay_stream(response)
            receipt = accumulator.agent_record_id or receipt
            exchange = Exchange(
                response.status, accumulator.completion, receipt, time.monotonic() - started, response_headers
            )
            if on_exchange is not None:
                on_exchange(exchange)
            self.write(b"0\r\n\r\n")
            return exchange

        payload = response.read()
        completion: dict[str, Any] | None = None
        try:
            completion = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            completion = None
        if not isinstance(completion, dict):
            completion = None
        exchange = Exchange(
            response.status, completion, receipt, time.monotonic() - started, response_headers, payload
        )
        if on_exchange is not None:
            on_exchange(exchange)

        if self.sse_head_sent:
            # The head is committed: an upstream failure becomes an error
            # event, a buffered completion is re-synthesized as SSE.
            if response.status >= 400 or completion is None:
                detail = payload.decode("utf-8", "replace")[:2048] or "empty upstream response"
                self.stream_error(detail, status=response.status)
                return exchange
            for event in synthesize_sse_events(completion, include_usage=include_usage, agent_record_id=receipt):
                self.write_chunk(event.encode())
            self.write(b"0\r\n\r\n")
            return exchange

        if not client_stream or response.status >= 400 or not self.early_sse_head:
            # Buffered relay; upstream errors keep their status verbatim.
            self.client.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() in _HOP_BY_HOP:
                    continue
                self.client.send_header(key, value)
            self.client.send_header("Content-Length", str(len(payload)))
            self.client.end_headers()
            self.write(payload)
            return exchange

        # The client asked for a stream but the upstream answered a
        # buffered completion (force_non_stream): re-synthesize SSE.
        if completion is None:
            self.reply_error(502, "reef-client serve: upstream returned non-JSON for a streaming request")
            return exchange
        self.client.send_response(200)
        self.client.send_header("Content-Type", "text/event-stream")
        self.client.send_header("Cache-Control", "no-cache")
        self.client.send_header("Transfer-Encoding", "chunked")
        self.client.end_headers()
        for event in synthesize_sse_events(completion, include_usage=include_usage, agent_record_id=receipt):
            self.write_chunk(event.encode())
        self.write(b"0\r\n\r\n")
        return exchange

    def relay_stream(self, response: http.client.HTTPResponse) -> SSEAccumulator:
        if not self.sse_head_sent:
            self.client.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() in _HOP_BY_HOP:
                    continue
                self.client.send_header(key, value)
            self.client.send_header("Transfer-Encoding", "chunked")
            self.client.end_headers()

        accumulator = SSEAccumulator()
        while True:
            # read1 returns what has arrived, so a streamed reply reaches the agent as it is written.
            chunk = response.read1(16384)
            if not chunk:
                break
            accumulator.feed(chunk)
            self.write_chunk(chunk)
        accumulator.finish()
        return accumulator


@dataclass
class ServeConfig:
    upstream: str
    listen_host: str = "127.0.0.1"
    listen_port: int = 29100
    # Session stamping: when a session is declared, stamp this header onto
    # forwarded calls for which ``stamp_when(body, method)`` is true.
    session_header: str | None = None
    stamp_when: Callable[[dict[str, Any] | None, str], bool] = lambda body, method: method == "POST"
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


def build_handler(config: ServeConfig, store: CaptureStore) -> type[BaseHTTPRequestHandler]:
    parsed = urlsplit(config.upstream)
    # The upstream's path is the root of every forwarded route: ``http://host/prefix`` gets ``/prefix/v1/...``.
    upstream_root = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
    state: dict[str, str] = {"session_id": ""}
    registry = SessionRegistry()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            pass

        def _reply_json(self, status: int, payload: dict[str, Any]) -> None:
            Relay(self).reply_json(status, payload)

        def _route(self) -> tuple[str, str | None]:
            """Split the request target into (forward_path, routed session id)."""
            split = urlsplit(self.path)
            path = split.path
            session_id = None
            if path.startswith(SESSION_PREFIX):
                session_id, _, remainder = path[len(SESSION_PREFIX) :].partition("/")
                path = "/" + remainder
            if split.query:
                path += f"?{split.query}"
            return path, session_id or None

        def _dispatch(self) -> None:
            forward_path, routed = self._route()
            if routed is not None and routed not in registry:
                self._send_error_json(404, f"unknown session {routed!r}; POST /_sessions first")
                return
            self._forward(forward_path, routed)

        def do_POST(self) -> None:
            if self.path == "/_session":
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                with lock:
                    state["session_id"] = str(body.get("id", ""))
                self._reply_json(200, {"ok": True, "id": state["session_id"]})
                return
            if self.path == "/_sessions":
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                session_id = str(body.get("id", "")).strip()
                if not _SESSION_ID_RE.fullmatch(session_id):
                    self._reply_json(400, {"error": {"message": "id must match [A-Za-z0-9._~-]+"}})
                    return
                registry.create(session_id)
                host = self.headers.get("Host", f"{config.listen_host}:{config.listen_port}")
                path = f"{SESSION_PREFIX}{session_id}"
                self._reply_json(200, {"id": session_id, "path": path, "url": f"http://{host}{path}"})
                return
            self._dispatch()

        def do_GET(self) -> None:
            if self.path == "/_captures":
                self._reply_json(200, {"turns": store.snapshot()})
                return
            if self.path == "/_sessions":
                self._reply_json(200, {"sessions": registry.list()})
                return
            if self.path.startswith("/_sessions/") and self.path.endswith("/captures"):
                session_id = self.path[len("/_sessions/") : -len("/captures")]
                self._reply_json(200, {"turns": store.snapshot(session_id)})
                return
            self._dispatch()

        def do_DELETE(self) -> None:
            if self.path == "/_captures":
                self._reply_json(200, {"cleared": store.clear()})
                return
            if self.path.startswith("/_sessions/"):
                session_id = self.path[len("/_sessions/") :]
                if registry.delete(session_id):
                    self._reply_json(200, {"deleted": session_id})
                else:
                    self._reply_json(404, {"error": {"message": f"unknown session {session_id!r}"}})
                return
            self._send_error_json(404, "unknown control endpoint")

        def _send_error_json(self, status: int, message: str) -> None:
            Relay(self).reply_error(status, message)

        def _forward(self, forward_path: str, routed_session: str | None) -> None:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else None
            body_json: dict[str, Any] | None = None
            if raw:
                try:
                    body_json = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    body_json = None

            client_stream = bool(body_json and body_json.get("stream") is True)
            include_usage = bool(body_json and (body_json.get("stream_options") or {}).get("include_usage"))

            forward_body = raw
            if body_json is not None and config.force_non_stream:
                stripped = {key: value for key, value in body_json.items() if key not in ("stream", "stream_options")}
                forward_body = json.dumps(stripped).encode()

            headers = {key: value for key, value in self.headers.items() if key.lower() not in _HOP_BY_HOP}
            with lock:
                declared = state["session_id"]
            session_id = routed_session if routed_session is not None else declared
            stamped = ""
            if session_id and config.session_header and config.stamp_when(body_json, self.command):
                headers.setdefault(config.session_header, session_id)
                stamped = session_id
            for name, value in config.extra_headers.items():
                headers.setdefault(name, value)
            if config.override_headers:
                headers = {
                    name: value
                    for name, value in headers.items()
                    if name.lower() not in {key.lower() for key in config.override_headers}
                }
                headers.update(config.override_headers)
            if forward_body is not None:
                headers["Content-Length"] = str(len(forward_body))

            def capture(exchange: Exchange) -> None:
                # The capture is in the store before the agent has its whole answer: a harness that reads the
                # captures when its agent returns finds the last call.
                if urlsplit(forward_path).path in config.capture_paths and body_json is not None:
                    store.add(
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
                upstream_root + forward_path,
                forward_body,
                headers,
                client_stream=client_stream,
                include_usage=include_usage,
                on_exchange=capture,
            )

    return Handler


def run(config: ServeConfig, store: CaptureStore | None = None) -> None:
    store = store or CaptureStore(config.capture_limit)
    server = ThreadingHTTPServer((config.listen_host, config.listen_port), build_handler(config, store))
    print(
        f"reef-client serve listening on {config.listen_host}:{config.listen_port} -> {config.upstream}",
        flush=True,
    )
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()

    stamp_when = None
    if args.stamp_tools_only:
        stamp_when = lambda body, method: method == "POST" and has_tools(body)  # noqa: E731
    config = ServeConfig(
        upstream=args.upstream,
        listen_host=args.host,
        listen_port=args.listen,
        session_header=args.session_header,
        **({"stamp_when": stamp_when} if stamp_when else {}),
        force_non_stream=args.force_non_stream,
        capture_paths=() if args.no_capture else ("/v1/chat/completions",),
        timeout_s=args.timeout,
    )
    run(config)


if __name__ == "__main__":
    main()

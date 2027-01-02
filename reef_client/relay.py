"""Forward one HTTP request to an upstream and relay its answer: the engine of serve mode, usable alone.

A server with its own routes, headers and upstream URL, such as a gateway that holds the provider key, calls
``Relay.forward`` from its handler. It gets the streaming, the tolerance of a client that goes away, and the whole
answer as an ``Exchange``, without the sessions, the captures or the command line of ``reef_client.serve``.
"""

from __future__ import annotations

import contextlib
import functools
import http.client
import json
import re
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from reef_client.headers import RECEIPT
from reef_client.sse import SSEAccumulator, message_events, response_events, synthesize_sse_events
from reef_client.upstream import UpstreamPool, ask, at_its_end, settle

if TYPE_CHECKING:
    import ssl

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

RECEIPT_HEADER = RECEIPT
#: The head of a Server-Sent Events response that the relay writes itself. ``X-Accel-Buffering`` asks an nginx
#: between the relay and the agent to pass each event on as it arrives; other proxies ignore it.
SSE_HEAD = (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("X-Accel-Buffering", "no"))
#: The comment that a relay with ``heartbeat_s`` writes into a stream that has been silent: a reader of Server-Sent
#: Events ignores a line that starts with a colon, and a proxy in between sees bytes.
HEARTBEAT = b": ping\n\n"
#: The chunk that ends a chunked body.
LAST_CHUNK = b"0\r\n\r\n"
#: What a failed connection to the upstream raises, on the request or while its answer is read.
UPSTREAM_ERRORS = (OSError, http.client.HTTPException)
#: What a write to a client that is gone raises: its connection is closed or reset, or with ``send_timeout_s`` it
#: took nothing for that long.
CLIENT_GONE = (ConnectionError, TimeoutError)
#: The bytes of one write to a client under ``send_timeout_s``.
SEND_PIECE = 65536


def end_to_end_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """``headers`` without those of one connection: :data:`HOP_BY_HOP` and each name that a ``Connection`` header
    lists, as RFC 9110 has a relay remove them."""
    pairs = list(headers)
    listed = {
        token.strip().lower() for name, value in pairs if name.lower() == "connection" for token in value.split(",")
    }
    return [(name, value) for name, value in pairs if name.lower() not in HOP_BY_HOP and name.lower() not in listed]


class UnreadStream(SSEAccumulator):
    """The accumulator of a stream that nobody will read: it follows where each event ends, which the relay needs
    to place an error event or a heartbeat, and reads no JSON. Its ``completion`` stays None.

    Reading and folding each event is most of what a relayed stream costs the relay, and a call that is not
    captured pays it for nothing.
    """

    def read_frame(self, frame: bytes) -> None:
        pass


#: The most bytes of one read of a stream, and the longest line of a chunked body: a size, or a trailer.
READ_SIZE = 65536
_CHUNK_SIZE = re.compile(rb"[ \t]*([0-9A-Fa-f]{1,20})[ \t]*(?:;[^\r\n]*)?\r?\n")


class ChunkedBody:
    """The chunked body of ``response``, in pieces that each hold all that one read of the connection brought.

    ``HTTPResponse.read1`` gives one chunk for each call, and an engine writes each event as a chunk. A relay that
    fell behind then reads, and writes, once for each event that already waits. Here they go on together.

    Values: ``rest`` is a part of a size line or of a trailer, whose end has not come. ``left`` counts the bytes that
    the current chunk still has, with the CRLF after them: the last two are that CRLF. ``in_trailers`` is true after
    the chunk of no bytes. ``failure`` is what is wrong with the body, raised once the bytes before it were read.
    """

    def __init__(self, response: http.client.HTTPResponse) -> None:
        self.response = response
        self.rest = b""
        self.left = 0
        self.in_trailers = False
        self.failure: http.client.HTTPException | None = None

    def read(self) -> bytes:
        """The bytes of the body that came, or none after its end. ``HTTPException`` for a body that is not chunks,
        or that ends early."""
        while not self.response.isclosed():
            if self.failure is not None:
                raise self.failure
            data = self.response.fp.read1(READ_SIZE)
            if not data:
                if not self.in_trailers:
                    raise http.client.IncompleteRead(b"")
                # Some servers close after the last chunk without the empty line: ``HTTPResponse`` takes it as whole.
                self.response._close_conn()  # type: ignore[attr-defined]
                break
            pieces: list[bytes] = []
            try:
                self.decode(self.rest + data if self.rest else data, pieces)
            except http.client.HTTPException as exc:
                self.failure = exc  # after the bytes that came before it
            if pieces:
                return pieces[0] if len(pieces) == 1 else b"".join(pieces)
        return b""

    def decode(self, data: bytes, pieces: list[bytes]) -> None:
        """Add to ``pieces`` the bytes of the body in ``data``, which follows what was decoded before."""
        at, end = 0, len(data)
        self.rest = b""
        while at < end:
            left = self.left
            if left:
                stop = at + left
                if left > 2:
                    pieces.append(data[at : stop - 2])
                if stop > end:
                    self.left = stop - end
                    # The first of the two bytes after the chunk may be here and the second still to come.
                    self.check_line_end(data[max(stop - 2, at) : end], 2 - min(left, 2))
                    return
                if data[stop - 2 : stop] != b"\r\n":
                    self.check_line_end(data[max(stop - 2, at) : stop], 2 - min(left, 2))
                self.left = 0
                at = stop
                continue
            if self.in_trailers:
                line_end = data.find(b"\n", at)
                if line_end < 0:
                    break
                if data[at : line_end + 1] in (b"\r\n", b"\n"):
                    # As ``HTTPResponse`` does at the end of a body: its connection can take the next request.
                    self.response._close_conn()  # type: ignore[attr-defined]
                    return
                at = line_end + 1
                continue
            size = _CHUNK_SIZE.match(data, at)
            if size is None:
                if b"\n" in data[at:]:
                    raise http.client.HTTPException(f"a chunk without a size: {data[at : at + 20]!r}")
                break
            at = size.end()
            length = int(size[1], 16)
            self.left = length + 2 if length else 0
            self.in_trailers = not length
        if end - at > READ_SIZE:
            raise http.client.LineTooLong("chunk size")
        self.rest = data[at:]

    @staticmethod
    def check_line_end(found: bytes, start: int) -> None:
        """Raise unless ``found`` is what CRLF has from ``start`` on."""
        if b"\r\n"[start : start + len(found)] != found:
            raise http.client.HTTPException("a chunk is longer than it says")


#: The seconds without traffic before the first probe of an upstream connection, and between two probes.
KEEP_ALIVE_S = 60
#: The probes without an answer after which the connection counts as lost.
KEEP_ALIVE_PROBES = 5


def keep_alive(sock: socket.socket) -> None:
    """Have the system probe the upstream connection while no byte moves on it.

    A model can think for minutes before the first byte of its answer. What sits between the relay and the upstream,
    a NAT or a load balancer, forgets a connection that is silent for that long, and the answer then never arrives:
    the relay would wait its whole timeout, two hours by default, for it. A probe each minute keeps the connection
    known, and an upstream that answers no probe is a connection error after some minutes. Where the system lacks
    an option, the connection keeps the system's own timing.
    """
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # macOS names the idle time TCP_KEEPALIVE.
        idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None)
        for option, value in (
            (idle, KEEP_ALIVE_S),
            (getattr(socket, "TCP_KEEPINTVL", None), KEEP_ALIVE_S),
            (getattr(socket, "TCP_KEEPCNT", None), KEEP_ALIVE_PROBES),
        ):
            if option is not None:
                sock.setsockopt(socket.IPPROTO_TCP, option, value)


@functools.lru_cache(maxsize=1)
def tls_context() -> ssl.SSLContext:
    """The TLS settings of every https upstream connection, made at the first one: those that ``http.client`` makes
    for a connection given none, which reads the certificates of the machine again for each call."""
    import ssl  # here, so a Python built without it still relays to an http upstream

    context = ssl.create_default_context()
    context.set_alpn_protocols(["http/1.1"])
    if context.post_handshake_auth is not None:
        context.post_handshake_auth = True
    return context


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

    With ``heartbeat_s``, a stream that has sent the client nothing for that many seconds gets the comment
    ``HEARTBEAT``, again and again until the upstream writes: a proxy between the agent and the relay that closes an
    idle connection then keeps a stream open while an engine pauses. The comment goes out between two events only,
    never inside one, and never after the end of the body. Without ``heartbeat_s`` the relay writes none.

    ``read_streams=False`` is for a caller that will not read the exchange of a streamed answer: the relay then
    passes the stream on without reading its events, the ``response`` of the exchange is None, and its ``receipt`` is
    the one of the response header alone. A buffered answer is read either way.

    With ``send_timeout_s``, a client that takes less than ``SEND_PIECE`` bytes of an answer in that many seconds
    counts as gone, for the time of ``forward``: a client that stops reading in the middle of a long answer, a stopped process for example,
    otherwise holds the relay, its thread and the upstream's answer for as long as its connection stays open, and
    the exchange never comes. Without it, a write waits for the client without limit.

    With ``pool``, an ``UpstreamPool`` that the relays of one server share, the relay takes a connection that an
    earlier call left open, and leaves its own there once the answer is read to its end: a call then costs no
    handshake with the upstream. The upstream may have closed such a connection. A request that it did not take
    whole goes out again on a new connection; one that it may have taken does so only when its method allows a
    second request (``reef_client.upstream.REPLAYABLE``), and otherwise the call fails as for any upstream that
    stops. Without ``pool``, each call has a connection of its own.
    """

    def __init__(
        self,
        client: BaseHTTPRequestHandler,
        *,
        timeout_s: float = 7200.0,
        early_sse_head: bool = True,
        heartbeat_s: float | None = None,
        read_streams: bool = True,
        send_timeout_s: float | None = None,
        pool: UpstreamPool | None = None,
    ):
        if heartbeat_s is not None and heartbeat_s <= 0:
            raise ValueError("heartbeat_s must be positive")
        if send_timeout_s is not None and send_timeout_s <= 0:
            raise ValueError("send_timeout_s must be positive")
        self.client = client
        self.timeout_s = timeout_s
        self.early_sse_head = early_sse_head
        self.heartbeat_s = heartbeat_s
        self.read_streams = read_streams
        self.send_timeout_s = send_timeout_s
        self.pool = pool
        # The connection of the call at hand, until it is closed or left in the pool.
        self.upstream_connection: http.client.HTTPConnection | None = None
        self.client_gone = False
        self.sse_head_sent = False
        self.stream_path = ""
        # The heartbeat writes from a thread of its own. ``writing`` makes each write to the client whole, and
        # guards the three values below: when the client last got bytes, whether its stream stands between two
        # events, and whether the body is over.
        self.writing = threading.RLock()
        self.last_write = time.monotonic()
        self.between_events = False
        self.body_ended = threading.Event()
        # Whether the client reads chunks (``send_head``).
        self.takes_chunks = True

    def send_head(self, status: int, headers: Iterable[tuple[str, str]], *, length: int | None = None) -> None:
        """Write the response head: ``status``, ``headers``, and the length of the body, or chunked without one (to
        a client of HTTP/1.0, which reads no chunks, the body then ends with the connection).

        ``Server`` and ``Date`` are the upstream's when ``headers`` hold them, and this server's own otherwise: an
        answer has one of each. The answer to a HEAD has the head of the answer to a GET, and ``write`` then writes
        no byte of its body.
        """
        self.takes_chunks = self.client.request_version != "HTTP/1.0"
        headers = list(headers)
        given = {name.lower() for name, _ in headers}
        self.client.log_request(status)
        self.client.send_response_only(status)
        if "server" not in given:
            self.client.send_header("Server", self.client.version_string())
        if "date" not in given:
            self.client.send_header("Date", self.client.date_time_string())
        for name, value in headers:
            self.client.send_header(name, value)
        if status < 200 or status in (204, 304):
            pass  # an answer that never has a body says nothing about one (RFC 9110, 8.6)
        elif length is not None:
            self.client.send_header("Content-Length", str(length))
        elif self.takes_chunks:
            self.client.send_header("Transfer-Encoding", "chunked")
        else:
            self.client.send_header("Connection", "close")  # which also sets ``close_connection``
        try:
            self.client.end_headers()
        except CLIENT_GONE:
            self.lose_client()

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
        with self.writing:
            if self.client_gone:
                return False
            if self.client.command == "HEAD":
                return True  # the answer to a HEAD ends with its head
            try:
                if self.send_timeout_s is None:
                    self.client.wfile.write(data)
                else:
                    # The timeout of a connection bounds a whole write, so a long answer goes out in pieces: a
                    # client that reads slowly is not one that is gone.
                    view = memoryview(data)
                    for start in range(0, len(view), SEND_PIECE):
                        self.client.wfile.write(view[start : start + SEND_PIECE])
            except CLIENT_GONE:
                self.lose_client()
                return False
            self.last_write = time.monotonic()
            return True

    def lose_client(self) -> None:
        """Record that the client is gone. A write that it did not take whole leaves its connection in the middle of
        an answer, so the connection takes no other request."""
        self.client_gone = True
        self.client.close_connection = True

    @contextlib.contextmanager
    def bounded_writes(self) -> Iterator[None]:
        """Give each write to the client ``send_timeout_s``, and the connection its own timeout back at the end: the
        wait for the client's next request is not a write."""
        if self.send_timeout_s is None:
            yield
            return
        connection = self.client.connection
        before = connection.gettimeout()
        connection.settimeout(self.send_timeout_s)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):  # the connection is closed
                connection.settimeout(before)

    def write_chunk(self, data: bytes, *, between_events: bool | None = None) -> None:
        """Write ``data`` as one chunk of a chunked body. ``between_events`` says whether the stream stands between
        two events after it, when the caller knows: the heartbeat writes only there."""
        with self.writing:
            if self.write(b"%X\r\n%b\r\n" % (len(data), data) if self.takes_chunks else data):
                try:  # noqa: SIM105 - ``contextlib.suppress`` costs more than the rest of this for each event
                    self.client.wfile.flush()
                except CLIENT_GONE:
                    pass
            if between_events is not None:
                self.between_events = between_events

    def end_body(self) -> None:
        """Write the chunk that ends the body; no heartbeat follows it, so the connection is clean for the next
        request."""
        with self.writing:
            self.body_ended.set()
            if self.takes_chunks:
                self.write(LAST_CHUNK)

    def start_heartbeat(self) -> None:
        """Start the heartbeat of a stream whose head the client has, when the relay has a ``heartbeat_s``."""
        with self.writing:
            self.between_events = True
            self.last_write = time.monotonic()
        if self.heartbeat_s is not None:
            threading.Thread(target=self.beat, name="reef-client-heartbeat", daemon=True).start()

    def beat(self) -> None:
        """Write ``HEARTBEAT`` whenever the stream has been silent for ``heartbeat_s`` and stands between two
        events, until the body ends or the client is gone."""
        interval = self.heartbeat_s or 0.0
        while True:
            with self.writing:
                silent_s = time.monotonic() - self.last_write
            # Sleep until the stream will have been silent for the interval. When it already has, and the last
            # look wrote nothing (the upstream stopped inside an event), look again a whole interval later: the
            # thread never spins while it has nothing to write.
            if self.body_ended.wait(interval - silent_s if silent_s < interval else interval):
                return
            with self.writing:
                if self.body_ended.is_set() or self.client_gone:
                    return
                if self.between_events and time.monotonic() - self.last_write >= interval:
                    self.write_chunk(HEARTBEAT)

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
        with contextlib.suppress(*CLIENT_GONE):
            self.client.wfile.flush()
        self.sse_head_sent = True
        self.start_heartbeat()

    def stream_error(self, message: str, status: int = 502, *, upstream_error: Any = None) -> None:
        """After the head is committed, report the failure in the route's stream dialect."""
        error = {"message": message, "type": "reef_client_serve", "code": status}
        event: dict[str, Any] = {"error": error}
        prefix = ""
        if self.stream_path.endswith(("/v1/messages", "/v1/responses")):
            if isinstance(upstream_error, dict) and isinstance(upstream_error.get("message"), str):
                message = upstream_error["message"][:2048] or message
                error["message"] = message
                for key in ("type", "code"):
                    if isinstance(upstream_error.get(key), str):
                        error[key] = upstream_error[key][:128]
            if self.stream_path.endswith("/v1/messages"):
                event = {"type": "error", "error": {"type": error["type"], "message": message}}
            else:
                # Codex reads the terminal response. Keep the top-level error for OpenAI SDKs that raise on it.
                failure = {"code": str(error["code"]), "message": message}
                response = {"object": "response", "status": "failed", "error": failure, "output": []}
                event.update(type="response.failed", response=response)
            prefix = f"event: {event['type']}\n"
        self.write_chunk(f"{prefix}data: {json.dumps(event)}\n\n".encode())
        self.end_body()

    def write_synthesized(self, completion: dict[str, Any], include_usage: bool, receipt: str | None) -> None:
        """Write the buffered ``completion`` as the events of a stream, and end the body."""
        events: Iterable[str]
        if self.stream_path.endswith("/v1/messages"):
            events = message_events(completion, receipt)
        elif self.stream_path.endswith("/v1/responses"):
            events = response_events(completion, receipt)
        else:
            events = synthesize_sse_events(completion, include_usage=include_usage, agent_record_id=receipt)
        for event in events:
            self.write_chunk(event.encode())
        self.end_body()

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
        client asked for a stream, and ``include_usage`` that it asked for the usage in it. With ``early_sse_head``
        such a client has its SSE head before the upstream answers, so a buffered completion reaches it as the
        events of a stream; without it, the client gets the upstream's own answer, buffered or streamed.

        ``on_exchange`` gets the exchange of an upstream that answered, before the client gets the end of the
        answer: the whole body of a buffered answer, or the last chunk of a stream. So a client that acts on its
        answer finds what ``on_exchange`` kept, a capture for example. It is not called when the upstream did not
        answer, or stopped in the middle of a stream: the exchange then has its ``error``.
        """
        with self.bounded_writes():
            return self.forward_once(method, url, body, headers, client_stream, include_usage, on_exchange)

    def forward_once(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
        client_stream: bool,
        include_usage: bool,
        on_exchange: Callable[[Exchange], None] | None,
    ) -> Exchange:
        """``forward``, whose text says what it does, without the bound on the writes."""
        parsed = urlsplit(url)
        self.stream_path = parsed.path.rstrip("/")
        target = parsed.path or "/"
        if parsed.query:
            target += f"?{parsed.query}"
        # The head goes out before reef is even contacted: from here on
        # nothing between the agent and this process can time the response
        # head out, no matter how long the engine stalls.
        if client_stream and self.early_sse_head:
            self.begin_sse()

        started = time.monotonic()
        try:
            conn, response = self.ask(parsed.scheme, parsed.hostname or "", parsed.port, method, target, body, headers)
        except Exception as exc:
            message = f"reef-client serve: {exc}"
            if self.sse_head_sent:
                self.stream_error(message)
            else:
                self.reply_error(502, message)
            self.body_ended.set()
            return Exchange(502, None, None, time.monotonic() - started, error=message)

        self.upstream_connection = conn
        try:
            return self.relay(response, client_stream, include_usage, started, on_exchange)
        finally:
            # Whatever ended the relay, an error of ``on_exchange`` too, the heartbeat ends with it, and so does a
            # connection that ``keep_upstream`` did not keep.
            self.body_ended.set()
            if self.upstream_connection is not None:
                self.upstream_connection.close()
                self.upstream_connection = None

    def keep_upstream(self, response: http.client.HTTPResponse) -> None:
        """Leave the upstream connection in the pool once ``response`` is read to its end, unless the upstream
        closes it. The relay does so before the client has the end of its answer, so the client's next call finds
        the connection there."""
        # Without a pool, and with an answer that is not at its end, the connection stays the relay's to close.
        if self.pool is not None and self.upstream_connection is not None and at_its_end(response):
            settle(self.pool, self.upstream_connection, response)
            self.upstream_connection = None

    def connect(self, scheme: str, host: str, port: int | None) -> http.client.HTTPConnection:
        """A new connection to the upstream, which the system probes while it is silent."""
        # The upstream's own scheme: an https upstream (the API platform) over a plain connection is
        # answered with a redirect and an empty body, which the agent sees as an empty completion.
        conn: http.client.HTTPConnection
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=self.timeout_s, context=tls_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
        try:
            conn.connect()
            keep_alive(conn.sock)
        except BaseException:
            conn.close()
            raise
        return conn

    def ask(
        self,
        scheme: str,
        host: str,
        port: int | None,
        method: str,
        target: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        """Send the request and read the head of its answer: the connection, which the caller closes or gives to
        the pool, and the response. A connection that fails here is closed."""
        default = 443 if scheme == "https" else 80

        def send(conn: http.client.HTTPConnection) -> None:
            conn.request(method, target, body=body, headers=dict(headers))

        return ask(
            self.pool,
            (scheme, host, port or default),
            method,
            self.timeout_s,
            connect=lambda: self.connect(scheme, host, port),
            send=send,
            receive=self.head_of,
        )

    @staticmethod
    def head_of(conn: http.client.HTTPConnection) -> http.client.HTTPResponse:
        response = conn.getresponse()
        if response.status < 200:
            # ``http.client`` reads past a 100 alone, and gives any other interim answer, such as 103 Early
            # Hints, as the whole answer: the client would then wait for one that never comes.
            raise http.client.HTTPException(
                f"the upstream answered {response.status}, an interim answer that the relay cannot read past"
            )
        return response

    def relay(
        self,
        response: http.client.HTTPResponse,
        client_stream: bool,
        include_usage: bool,
        started: float,
        on_exchange: Callable[[Exchange], None] | None,
    ) -> Exchange:
        """Relay the upstream's ``response`` to the client and return the exchange: the second half of ``forward``,
        which has sent the early SSE head when the client is to get one. ``client_stream`` decides nothing here,
        since that head says it all; it stays for the callers that pass it."""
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
            self.keep_upstream(response)
            exchange = Exchange(response.status, accumulator.completion, receipt, duration_s, response_headers)
            if on_exchange is not None:
                on_exchange(exchange)
            self.end_body()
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
        self.keep_upstream(response)
        completion: Any = None
        with contextlib.suppress(ValueError, RecursionError):  # not JSON, not UTF-8, or nested too deep
            completion = json.loads(payload)
        exchange = Exchange(
            response.status, completion, receipt, time.monotonic() - started, response_headers, payload
        )
        if on_exchange is not None:
            on_exchange(exchange)

        if self.sse_head_sent:
            # The head is committed: an upstream failure becomes an error
            # event, a buffered completion is re-synthesized as SSE.
            error = completion.get("error") if isinstance(completion, dict) else None
            # A response that failed is an answer of its protocol, with its ID and the error that it names.
            failed_response = (
                self.stream_path.endswith("/v1/responses")
                and isinstance(completion, dict)
                and completion.get("object") == "response"
            )
            if (
                response.status >= 400
                or not isinstance(completion, dict)
                or (isinstance(error, dict) and not failed_response)
            ):
                detail = payload.decode("utf-8", "replace")[:2048] or "empty upstream response"
                self.stream_error(
                    detail, status=response.status if response.status >= 400 else 502, upstream_error=error
                )
            else:
                self.write_synthesized(completion, include_usage, receipt)
            return exchange

        # No head went out early, so the client gets the upstream's own status and body: a refusal keeps its status,
        # and a client that asked for a stream without ``early_sse_head`` gets the buffered answer as the upstream
        # wrote it.
        length: int | None = len(payload)
        if self.client.command == "HEAD" and not payload:
            # The upstream sent no body, and said how long the one of a GET is, or that it has no length.
            declared = response_headers.get("content-length", "")
            length = int(declared) if declared.isdecimal() else None
        self.send_head(response.status, end_to_end_headers(response.getheaders()), length=length)
        self.write(payload)
        return exchange

    def relay_stream(self, response: http.client.HTTPResponse) -> tuple[SSEAccumulator, str | None]:
        """Pass the upstream's stream to the client chunk by chunk; the accumulator that read it, and why the
        upstream stopped before the end of its stream, or None for a whole stream."""
        if not self.sse_head_sent:
            self.send_head(response.status, end_to_end_headers(response.getheaders()))
            self.start_heartbeat()

        accumulator = SSEAccumulator() if self.read_streams else UnreadStream()
        failure = None
        # Each read returns what has arrived, so a streamed reply reaches the agent as it is written. The answer to a
        # HEAD names a framing and has no body.
        is_chunked = response.chunked and self.client.command != "HEAD"
        read = ChunkedBody(response).read if is_chunked else functools.partial(response.read1, READ_SIZE)
        while True:
            try:
                chunk = read()
            except UPSTREAM_ERRORS as exc:
                failure = f"reef-client serve: the upstream stopped in its stream: {exc!r}"
                if accumulator.decoder.buffer:
                    # The client has the start of an event: end it, so the error is an event of its own and not
                    # more text of a line that no reader can parse.
                    self.write_chunk(b"\n\n", between_events=True)
                break
            if not chunk:
                break
            with self.writing:
                # The client gets the events before the relay reads them.
                self.write_chunk(chunk)
                accumulator.feed(chunk)
                # The decoder holds the bytes of an event that has not ended: a heartbeat there would be text of it.
                self.between_events = not accumulator.decoder.buffer
        accumulator.finish()
        return accumulator, failure


__all__ = [
    "CLIENT_GONE",
    "HEARTBEAT",
    "HOP_BY_HOP",
    "KEEP_ALIVE_PROBES",
    "KEEP_ALIVE_S",
    "LAST_CHUNK",
    "RECEIPT_HEADER",
    "SEND_PIECE",
    "SSE_HEAD",
    "UPSTREAM_ERRORS",
    "Exchange",
    "Relay",
    "UnreadStream",
    "UpstreamPool",
    "end_to_end_headers",
    "keep_alive",
    "tls_context",
]

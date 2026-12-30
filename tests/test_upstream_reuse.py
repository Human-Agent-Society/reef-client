"""A relay with a pool sends many calls on one upstream connection, and survives an upstream that closes it.

Without a pool each call pays a TCP handshake, and a TLS one for an https upstream. A kept connection is one that
the upstream may close at any time: the next call must still be answered, and a call that the upstream may have
taken is never sent twice.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client import upstream
from reef_client.relay import Relay
from reef_client.serve import CaptureStore, ServeConfig, ServeServer, build_handler, main
from reef_client.upstream import UpstreamPool, announced_idle_s, has_input

COMPLETION = {"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}
EVENTS = (
    b'data: {"id": "c1", "choices": [{"index": 0, "delta": {"content": "hi"}}]}\n\n',
    b"data: [DONE]\n\n",
)


class Upstream(BaseHTTPRequestHandler):
    """Counts its connections and its requests. ``/v1/once`` closes after its answer without saying so;
    ``/v1/close`` says so; ``/v1/drop-next`` answers, then reads the next request of the connection and closes
    without an answer, as an upstream does that closes while that request is on its way."""

    protocol_version = "HTTP/1.1"
    connections = 0
    connection_lock = threading.Lock()
    requests: list[tuple[str, str]] = []
    drop_next = False

    def log_message(self, *_args: Any) -> None:
        pass

    def setup(self) -> None:
        super().setup()
        with self.connection_lock:
            type(self).connections += 1

    def answer(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.drop_next:
            # The request arrived whole, and the connection ends without an answer.
            type(self).requests.append((self.command, self.path + " (dropped)"))
            self.close_connection = True
            return
        type(self).requests.append((self.command, self.path))
        if self.path == "/v1/stream" or (body and json.loads(body).get("stream")):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for event in EVENTS:
                self.wfile.write(b"%X\r\n%b\r\n" % (len(event), event))
            self.wfile.write(b"0\r\n\r\n")
            return
        payload = json.dumps(COMPLETION).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if self.path == "/v1/close":
            self.send_header("Connection", "close")
        if self.path.startswith("/v1/keep/"):
            self.send_header("Keep-Alive", f"timeout={self.path.rsplit('/', 1)[1]}, max=100")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)
        if self.path == "/v1/once":
            self.close_connection = True
        if self.path == "/v1/drop-next":
            self.drop_next = True

    do_POST = do_GET = do_HEAD = answer


class Sidecar:
    def __init__(self, **config: Any) -> None:
        Upstream.connections = 0
        Upstream.requests = []
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.store = CaptureStore()
        self.config = ServeConfig(
            upstream=f"http://127.0.0.1:{self.upstream.server_address[1]}", listen_port=0, **config
        )
        self.server = ServeServer(("127.0.0.1", 0), build_handler(self.config, self.store))
        for each in (self.upstream, self.server):
            threading.Thread(target=each.serve_forever, daemon=True).start()
        self.pool: UpstreamPool | None = self.server.RequestHandlerClass.state.pool  # type: ignore[attr-defined]

    def call(self, method: str = "POST", path: str = "/v1/chat/completions", **body: Any) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        try:
            payload = json.dumps({"model": "m", **body}).encode() if method == "POST" else None
            connection.request(method, path, body=payload, headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()


@pytest.fixture
def plain_sidecar() -> Iterator[Sidecar]:
    made = Sidecar()
    try:
        yield made
    finally:
        made.close()


@pytest.fixture
def sidecar(plain_sidecar: Sidecar, monkeypatch: pytest.MonkeyPatch) -> Sidecar:
    # Exercise the pool with real HTTP sockets even where the system normally keeps only HTTPS.
    if not hasattr(socket, "TCP_QUICKACK"):
        monkeypatch.setattr(upstream, "keeps", lambda scheme: scheme in ("http", "https"))
    return plain_sidecar


def wait_for(condition: Any, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true"
        time.sleep(0.005)


def test_calls_one_after_another_share_one_upstream_connection(sidecar: Sidecar) -> None:
    for _ in range(5):
        assert sidecar.call() == (200, json.dumps(COMPLETION).encode())
    assert Upstream.connections == 1
    assert len(Upstream.requests) == 5


def test_a_stream_that_was_read_to_its_end_leaves_its_connection(sidecar: Sidecar) -> None:
    for _ in range(3):
        status, body = sidecar.call(stream=True)
        assert status == 200 and body.endswith(b"data: [DONE]\n\n")
    assert sidecar.call() == (200, json.dumps(COMPLETION).encode())
    assert sidecar.call("HEAD")[0] == 200 and sidecar.call("GET", "/v1/models")[0] == 200
    assert Upstream.connections == 1


def test_calls_at_the_same_time_have_a_connection_each_and_leave_them_all(sidecar: Sidecar) -> None:
    statuses: list[int] = []
    threads = [threading.Thread(target=lambda: statuses.append(sidecar.call()[0])) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert statuses == [200] * 6
    opened = Upstream.connections
    assert 1 <= opened <= 6 and sidecar.pool is not None and len(sidecar.pool) == opened
    for _ in range(4):
        assert sidecar.call()[0] == 200
    assert Upstream.connections == opened


def test_without_quick_ack_the_relay_opens_a_plain_connection_per_call(
    plain_sidecar: Sidecar, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upstream, "QUICK_ACK", None)
    for _ in range(3):
        assert plain_sidecar.call()[0] == 200
    assert Upstream.connections == 3
    assert plain_sidecar.pool is not None and len(plain_sidecar.pool) == 0


def test_without_a_pool_each_call_opens_its_own_connection() -> None:
    sidecar = Sidecar(upstream_idle_s=None)
    try:
        assert sidecar.pool is None
        for _ in range(3):
            assert sidecar.call()[0] == 200
        assert Upstream.connections == 3
    finally:
        sidecar.close()


def test_a_connection_that_the_upstream_says_it_closes_is_not_kept(sidecar: Sidecar) -> None:
    assert sidecar.call("POST", "/v1/close")[0] == 200
    assert sidecar.pool is not None and len(sidecar.pool) == 0
    assert sidecar.call()[0] == 200
    assert Upstream.connections == 2


def test_a_kept_connection_that_the_upstream_closed_is_not_used(sidecar: Sidecar) -> None:
    """The upstream closes after its answer without a word, as one does whose own wait ran out. The close has
    arrived by the next call, which opens a connection and is answered."""
    assert sidecar.call("POST", "/v1/once")[0] == 200
    assert sidecar.pool is not None and len(sidecar.pool) == 1
    kept = sidecar.pool.waiting[0][2]
    wait_for(lambda: has_input(kept.sock))
    assert sidecar.call() == (200, json.dumps(COMPLETION).encode())
    assert Upstream.connections == 2
    assert [path for _, path in Upstream.requests] == ["/v1/once", "/v1/chat/completions"]


def test_a_post_that_a_closing_upstream_may_have_taken_is_not_sent_twice(sidecar: Sidecar) -> None:
    assert sidecar.call("POST", "/v1/drop-next")[0] == 200
    status, body = sidecar.call()
    assert status == 502
    assert "was not sent again" in json.loads(body)["error"]["message"]
    assert [path for _, path in Upstream.requests] == ["/v1/drop-next", "/v1/chat/completions (dropped)"]
    # The connection is gone, and the call after it is answered on a new one.
    assert sidecar.call()[0] == 200
    assert Upstream.connections == 2


def test_a_get_that_a_closing_upstream_dropped_is_sent_again(sidecar: Sidecar) -> None:
    assert sidecar.call("POST", "/v1/drop-next")[0] == 200
    assert sidecar.call("GET", "/v1/models") == (200, json.dumps(COMPLETION).encode())
    assert Upstream.requests[1:] == [("GET", "/v1/models (dropped)"), ("GET", "/v1/models")]


def test_a_stream_whose_head_went_out_early_ends_with_an_error_event_when_the_kept_connection_drops(
    sidecar: Sidecar,
) -> None:
    assert sidecar.call("POST", "/v1/drop-next")[0] == 200
    status, body = sidecar.call(stream=True)
    assert status == 200 and b"was not sent again" in body
    assert len(Upstream.requests) == 2


def test_a_stream_that_the_upstream_cut_does_not_leave_its_connection() -> None:
    class Cut(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"%X\r\n%b\r\n" % (len(EVENTS[0]), EVENTS[0]) + b"FF\r\ndata: {")
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Cut)
    config = ServeConfig(upstream=f"http://127.0.0.1:{upstream.server_address[1]}", listen_port=0)
    server = ServeServer(("127.0.0.1", 0), build_handler(config, CaptureStore()))
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, daemon=True).start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("POST", "/v1/chat/completions", body=b'{"stream": true}')
        assert b"the upstream stopped in its stream" in connection.getresponse().read()
        connection.close()
        assert len(server.RequestHandlerClass.state.pool) == 0  # type: ignore[attr-defined]
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_closing_the_server_closes_the_connections_that_wait(sidecar: Sidecar) -> None:
    assert sidecar.call()[0] == 200
    assert sidecar.pool is not None
    kept = sidecar.pool.waiting[0][2]
    sidecar.server.shutdown()
    sidecar.server.server_close()
    assert kept.sock is None and len(sidecar.pool) == 0
    sidecar.pool.give(http.client.HTTPConnection("127.0.0.1", 1))  # one without a connection is not kept
    assert len(sidecar.pool) == 0


# -- the pool alone ----------------------------------------------------------------------------------------------------


@pytest.fixture
def listener() -> Iterator[socket.socket]:
    with socket.create_server(("127.0.0.1", 0)) as server:
        yield server


#: Both ends of each connection that ``connected`` made in the test at hand, for ``no_open_ends`` to close.
ENDS: list[http.client.HTTPConnection | socket.socket] = []


@pytest.fixture(autouse=True)
def no_open_ends() -> Iterator[None]:
    yield
    while ENDS:
        ENDS.pop().close()


def connected(listener: socket.socket) -> tuple[http.client.HTTPConnection, socket.socket]:
    connection = http.client.HTTPConnection("127.0.0.1", listener.getsockname()[1], timeout=5)
    connection.connect()
    peer = listener.accept()[0]
    ENDS.extend((connection, peer))
    return connection, peer


def test_the_pool_gives_the_connection_that_waited_the_shortest_time(listener: socket.socket) -> None:
    pool = UpstreamPool()
    port = listener.getsockname()[1]
    first, _a = connected(listener)
    second, _b = connected(listener)
    pool.give(first)
    pool.give(second)
    assert pool.take("http", "127.0.0.1", port) is second
    assert pool.take("http", "127.0.0.1", port) is first
    assert pool.take("http", "127.0.0.1", port) is None


def test_the_pool_gives_a_connection_to_its_own_upstream_alone(listener: socket.socket) -> None:
    pool = UpstreamPool()
    port = listener.getsockname()[1]
    connection, _peer = connected(listener)
    pool.give(connection)
    assert pool.take("https", "127.0.0.1", port) is None
    assert pool.take("http", "localhost", port) is None
    assert pool.take("http", "127.0.0.1", port + 1) is None
    assert pool.take("http", "127.0.0.1", port) is connection


def test_the_pool_closes_a_connection_that_waited_too_long(listener: socket.socket) -> None:
    pool = UpstreamPool(idle_s=0.05)
    connection, _peer = connected(listener)
    pool.give(connection)
    time.sleep(0.08)
    assert pool.take("http", "127.0.0.1", listener.getsockname()[1]) is None
    assert connection.sock is None


def test_the_pool_closes_the_one_that_waited_longest_for_one_more(listener: socket.socket) -> None:
    pool = UpstreamPool(max_idle=2)
    connections = [connected(listener) for _ in range(3)]
    for connection, _peer in connections:
        pool.give(connection)
    assert len(pool) == 2
    assert connections[0][0].sock is None and connections[1][0].sock is not None


def test_the_pool_gives_no_connection_that_has_something_to_read(listener: socket.socket) -> None:
    pool = UpstreamPool()
    port = listener.getsockname()[1]
    closed, peer = connected(listener)
    peer.close()
    talking, other = connected(listener)
    other.sendall(b"HTTP/1.1 408 Request Timeout\r\n\r\n")
    wait_for(lambda: has_input(closed.sock) and has_input(talking.sock))
    pool.give(closed)
    pool.give(talking)
    assert pool.take("http", "127.0.0.1", port) is None
    assert closed.sock is None and talking.sock is None and len(pool) == 0


def test_the_pool_refuses_settings_that_keep_nothing() -> None:
    with pytest.raises(ValueError, match="max_idle"):
        UpstreamPool(max_idle=0)
    with pytest.raises(ValueError, match="idle_s"):
        UpstreamPool(idle_s=0)
    with pytest.raises(ValueError, match="upstream_idle_s"):
        ServeConfig(upstream="http://127.0.0.1:1", upstream_idle_s=0)


def test_a_request_that_a_kept_connection_did_not_take_goes_out_again(sidecar: Sidecar) -> None:
    """The write of the request fails, so the upstream has no whole request: a POST goes out on a new connection."""
    assert sidecar.call()[0] == 200
    assert sidecar.pool is not None
    kept = sidecar.pool.waiting[0][2]

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise BrokenPipeError("the upstream is gone")

    kept.request = broken  # type: ignore[method-assign]
    assert sidecar.call() == (200, json.dumps(COMPLETION).encode())
    assert kept.sock is None
    assert [path for _, path in Upstream.requests] == ["/v1/chat/completions"] * 2


def test_the_command_line_takes_the_time_and_zero_for_none(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[ServeConfig] = []
    monkeypatch.setattr("reef_client.serve.run", seen.append)
    main(["--upstream", "http://127.0.0.1:1"])
    main(["--upstream", "http://127.0.0.1:1", "--upstream-idle", "5"])
    main(["--upstream", "http://127.0.0.1:1", "--upstream-idle", "0"])
    assert [config.upstream_idle_s for config in seen] == [30.0, 5.0, None]


def test_a_relay_without_a_pool_is_the_one_before() -> None:
    assert Relay.__init__.__kwdefaults__["pool"] is None


@pytest.mark.parametrize(
    ("header", "seconds"),
    [
        ("timeout=5", 4.0),
        ("timeout=5, max=100", 4.0),
        ("max=100, timeout = 75", 74.0),
        ('Timeout="20"', 19.0),
        ("timeout=1", 0.0),
        ("timeout=0", 0.0),
        ("max=100", None),
        ("read_timeout=5x", None),
        ("timeout=soon", None),
        ("", None),
        (None, None),
    ],
)
def test_the_time_that_an_upstream_names_for_a_waiting_connection(header: str | None, seconds: float | None) -> None:
    assert announced_idle_s(header) == seconds


def test_a_connection_waits_no_longer_than_its_upstream_keeps_it(sidecar: Sidecar) -> None:
    assert sidecar.pool is not None
    before = time.perf_counter()
    assert sidecar.call("POST", "/v1/keep/5")[0] == 200
    until = sidecar.pool.waiting[0][0]
    assert 3.9 <= until - before <= 4.5  # a second less than the upstream said, and not the pool's 30
    assert sidecar.call("POST", "/v1/keep/600")[0] == 200
    assert Upstream.connections == 1
    assert sidecar.pool.waiting[0][0] - time.perf_counter() <= 30.0  # never longer than the pool's own time
    # An upstream that keeps a connection for a second keeps it for no time that a call can count on.
    assert sidecar.call("POST", "/v1/keep/1")[0] == 200
    assert len(sidecar.pool) == 0

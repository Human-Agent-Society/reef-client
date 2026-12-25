"""A client that stops reading its answer is let go, and one that reads slowly is not.

Without a bound a write waits for as long as the client's connection stays open: the relay, its thread and the
upstream's answer wait with it, and the call is never captured.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reef_client.serve import CaptureStore, ServeConfig, build_handler

EVENT = b"data: " + json.dumps({"id": "c", "choices": [{"index": 0, "delta": {"content": "x" * 4000}}]}).encode()
EVENTS = 500  # 2 MB: many times what the buffers of the connection hold
BIG = {"id": "c", "choices": [{"index": 0, "message": {"role": "assistant", "content": "y" * 1_200_000}}]}
REQUEST = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
#: The bound of the sidecar here: long enough that a loaded machine does not cut a client that reads.
BOUND_S = 0.5


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        if self.path == "/v1/big":
            body = json.dumps(BIG).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for _ in range(EVENTS):
            self.wfile.write(EVENT + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True


@pytest.fixture
def sidecar() -> Iterator[tuple[int, CaptureStore]]:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    store = CaptureStore()
    config = ServeConfig(
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        capture_paths=("/v1/chat/completions", "/v1/big"),
        send_timeout_s=BOUND_S,
    )

    class SmallBuffer(build_handler(config, store)):  # type: ignore[misc]
        """The sidecar with a small send buffer, which the system then keeps: a write waits for the client's reads,
        where a large buffer would take a whole answer at once."""

        def setup(self) -> None:
            super().setup()
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)

    server = ThreadingHTTPServer(("127.0.0.1", 0), SmallBuffer)
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield server.server_address[1], store
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def post(port: int, path: str, body: bytes = REQUEST) -> socket.socket:
    raw = socket.socket()
    raw.settimeout(10)
    # A small buffer, set before the connection so the system keeps it: the sidecar's writes then wait for the reads.
    raw.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
    raw.connect(("127.0.0.1", port))
    head = f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    raw.sendall(head.encode() + body)
    return raw


def test_a_client_that_stops_reading_is_let_go_and_its_call_is_captured(sidecar) -> None:
    port, store = sidecar
    with post(port, "/v1/chat/completions") as raw:
        assert raw.recv(4096).startswith(b"HTTP/1.1 200 ")
        # The client reads no more and keeps its connection open.
        deadline = time.monotonic() + 10
        while not len(store) and time.monotonic() < deadline:
            time.sleep(0.02)
        turns = store.snapshot()
    assert len(turns) == 1 and turns[0]["status"] == 200
    assert len(turns[0]["response"]["choices"][0]["message"]["content"]) == 4000 * EVENTS


def test_a_client_that_reads_slowly_gets_its_whole_answer(sidecar) -> None:
    """The bound is on a piece of the answer, not on the answer: this one takes several times the bound."""
    port, _ = sidecar
    started = time.monotonic()
    with post(port, "/v1/big", b'{"model": "m"}') as raw:
        answer = b""
        while b"\r\n\r\n" not in answer or len(answer.split(b"\r\n\r\n", 1)[1]) < 1_200_000:
            piece = raw.recv(65536)
            assert piece, "the sidecar cut a client that was reading"
            answer += piece
            time.sleep(0.05)
    assert time.monotonic() - started > BOUND_S
    assert json.loads(answer.split(b"\r\n\r\n", 1)[1]) == BIG


def test_the_wait_for_the_next_request_has_no_bound(sidecar) -> None:
    """The bound is on the writes of an answer: a connection that is idle for longer between two calls stays open."""
    port, _ = sidecar
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        for call in range(2):
            connection.request("POST", "/v1/big", body=b'{"model": "m"}', headers={"Content-Type": "application/json"})
            assert json.loads(connection.getresponse().read()) == BIG
            if call == 0:
                sock = connection.sock
                time.sleep(1.5 * BOUND_S)
        assert connection.sock is sock  # the second call went over the connection of the first
    finally:
        connection.close()


def test_a_bound_must_be_positive() -> None:
    with pytest.raises(ValueError, match="send_timeout_s"):
        ServeConfig(upstream="http://127.0.0.1:9", send_timeout_s=0)

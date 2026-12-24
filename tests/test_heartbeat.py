"""With ``heartbeat_s``, a stream that is silent gets a comment between its events, and nothing else changes.

An engine can pause for minutes while a weight publish runs. A proxy between the agent and the sidecar that closes
an idle connection then cuts the stream, though its head went out early. The comment keeps bytes on the wire.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reef_client.provider_protocol import fold_stream, stream_events
from reef_client.relay import HEARTBEAT, Relay
from reef_client.serve import CaptureStore, ServeConfig, build_handler

CHUNKS = [
    {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hel"}}]},
    {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
]
EVENTS = [f"data: {json.dumps(chunk)}\n\n".encode() for chunk in CHUNKS] + [b"data: [DONE]\n\n"]
COMPLETION = fold_stream(CHUNKS)
PAUSE_S = 0.3
BEAT_S = 0.04


class _Upstream(BaseHTTPRequestHandler):
    """``/v1/slow`` waits and then streams; ``/v1/split`` stops in the middle of an event for a while;
    ``/v1/buffered`` waits and then answers a completion."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def chunk(self, data: bytes) -> None:
        self.wfile.write(b"%X\r\n%b\r\n" % (len(data), data))
        self.wfile.flush()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/v1/buffered":
            time.sleep(PAUSE_S)
            body = json.dumps(COMPLETION).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/slow":
            time.sleep(PAUSE_S)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if self.path == "/v1/split":
            half = len(EVENTS[0]) // 2
            self.chunk(EVENTS[0][:half])
            time.sleep(PAUSE_S)
            self.chunk(EVENTS[0][half:])
            time.sleep(PAUSE_S)
            self.chunk(b"".join(EVENTS[1:]))
        else:
            for event in EVENTS:
                self.chunk(event)
        self.wfile.write(b"0\r\n\r\n")


@pytest.fixture
def servers() -> Iterator[tuple[int, int, CaptureStore]]:
    """The ports of a sidecar with a heartbeat and of one without, on one upstream, and the store of the first."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    address = f"http://127.0.0.1:{upstream.server_address[1]}"
    paths = ("/v1/slow", "/v1/split", "/v1/buffered")
    store = CaptureStore()
    beating = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        build_handler(ServeConfig(upstream=address, listen_port=0, capture_paths=paths, heartbeat_s=BEAT_S), store),
    )
    silent = ThreadingHTTPServer(
        ("127.0.0.1", 0), build_handler(ServeConfig(upstream=address, listen_port=0), CaptureStore())
    )
    started = [upstream, beating, silent]
    for server in started:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield beating.server_address[1], silent.server_address[1], store
    finally:
        for server in started:
            server.shutdown()
            server.server_close()


def stream(connection: http.client.HTTPConnection, path: str, stream: bool = True) -> bytes:
    connection.request("POST", path, body=json.dumps({"messages": [], "stream": stream}).encode())
    response = connection.getresponse()
    assert response.status == 200
    return response.read()


def test_a_silent_stream_gets_comments_and_the_same_events(servers) -> None:
    beating, silent, store = servers
    connection = http.client.HTTPConnection("127.0.0.1", beating, timeout=10)
    try:
        body = stream(connection, "/v1/slow")
        # The upstream said nothing for PAUSE_S: several comments came first, then the events as it wrote them.
        assert body.count(HEARTBEAT) >= 3
        assert body.startswith(HEARTBEAT) and body.replace(HEARTBEAT, b"") == b"".join(EVENTS)
        assert fold_stream(stream_events([body])) == COMPLETION
        # The capture is the reply, without the comments, and the connection takes the next request cleanly.
        assert store.snapshot()[-1]["response"] == COMPLETION
        assert stream(connection, "/v1/slow").replace(HEARTBEAT, b"") == b"".join(EVENTS)
    finally:
        connection.close()
    quiet = http.client.HTTPConnection("127.0.0.1", silent, timeout=10)
    try:
        assert stream(quiet, "/v1/slow") == b"".join(EVENTS)
    finally:
        quiet.close()


def test_no_comment_goes_into_an_event_that_the_upstream_has_not_ended(servers) -> None:
    beating, _, _ = servers
    connection = http.client.HTTPConnection("127.0.0.1", beating, timeout=10)
    try:
        body = stream(connection, "/v1/split")
    finally:
        connection.close()
    # The upstream stopped for PAUSE_S inside the first event and again after it. Comments came in the second
    # pause only: the first event is whole, and every byte beside the comments is the upstream's.
    assert EVENTS[0] in body and body.count(HEARTBEAT) >= 3
    assert body.replace(HEARTBEAT, b"") == b"".join(EVENTS)


def test_a_buffered_answer_behind_an_early_head_gets_comments_until_it_arrives(servers) -> None:
    beating, _, _ = servers
    connection = http.client.HTTPConnection("127.0.0.1", beating, timeout=10)
    try:
        body = stream(connection, "/v1/buffered")
        assert body.startswith(HEARTBEAT) and body.count(HEARTBEAT) >= 3
        assert body.rstrip().endswith(b"data: [DONE]")
        assert fold_stream(stream_events([body]))["choices"][0]["message"]["content"] == "hello"
        # A client that asked for no stream gets the answer as it is: a comment belongs to a stream.
        assert json.loads(stream(connection, "/v1/buffered", stream=False)) == COMPLETION
    finally:
        connection.close()


def test_a_heartbeat_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        ServeConfig(upstream="http://127.0.0.1:1", heartbeat_s=0)
    with pytest.raises(ValueError, match="positive"):
        Relay(None, heartbeat_s=-1)  # type: ignore[arg-type]


def test_the_heartbeat_sleeps_a_whole_interval_while_the_upstream_is_inside_an_event() -> None:
    class Ended:
        """Stands in for the event that ends the body: it records each wait and ends the second one."""

        def __init__(self) -> None:
            self.waits: list[float] = []

        def wait(self, timeout: float) -> bool:
            self.waits.append(timeout)
            return len(self.waits) == 2

        def is_set(self) -> bool:
            return False

    relay = Relay(None, heartbeat_s=5.0)  # type: ignore[arg-type]
    relay.body_ended = Ended()  # type: ignore[assignment]
    # Silent for far longer than the interval, and not between two events: nothing to write, and no short sleep.
    relay.last_write = time.monotonic() - 60
    relay.between_events = False
    relay.beat()
    assert relay.body_ended.waits == [5.0, 5.0]

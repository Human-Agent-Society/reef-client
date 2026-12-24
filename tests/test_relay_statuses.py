"""The relay answers a HEAD without a body, and passes on an answer that has none as HTTP frames it.

The upstream here writes its bytes by hand, so each test names the exact answer that the relay reads.
"""

from __future__ import annotations

import re
import socket
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer

import pytest

from reef_client.serve import CaptureStore, ServeConfig, build_handler

ANSWERS = {
    "HEAD /sized": b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 17\r\n\r\n",
    "HEAD /chunked": b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
    "GET /204": b"HTTP/1.1 204 No Content\r\nX-Kept: 1\r\n\r\n",
    "GET /304": b'HTTP/1.1 304 Not Modified\r\nETag: "x"\r\n\r\n',
    "GET /103": (
        b"HTTP/1.1 103 Early Hints\r\nLink: </x>\r\n\r\n"
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
    ),
    "OPTIONS /v1/models": b"HTTP/1.1 200 OK\r\nAllow: GET, OPTIONS\r\nContent-Length: 0\r\n\r\n",
    "GET /sized": b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
}


def answer(connection: socket.socket) -> None:
    with connection:
        request = b""
        while b"\r\n\r\n" not in request:
            more = connection.recv(65536)
            if not more:
                return
            request += more
        method, path = request.split(b" ", 2)[:2]
        connection.sendall(ANSWERS[f"{method.decode()} {path.decode()}"])
        # The relay closes first; a relay that waited for more would be cut here, late.
        connection.settimeout(5)
        connection.recv(1)


@pytest.fixture
def port() -> Iterator[int]:
    listener = socket.create_server(("127.0.0.1", 0))

    def accept() -> None:
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=answer, args=(connection,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    config = ServeConfig(upstream=f"http://127.0.0.1:{listener.getsockname()[1]}", listen_port=0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, CaptureStore()))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        listener.close()


def exchange(port: int, *requests: str) -> bytes:
    """What the sidecar writes for ``requests``, sent on one connection, without the headers that change."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        for request in requests:
            raw.sendall(f"{request} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
        raw.sendall(b"GET /_sessions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        answer = b""
        while more := raw.recv(65536):
            answer += more
    return re.sub(rb"(Date|Server): [^\r]*\r\n", b"", answer)


SESSIONS = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"


def test_a_head_has_the_head_of_the_get_and_no_body(port: int) -> None:
    """The next request on the connection is read as a request: no byte of a body came before its answer."""
    answer = exchange(port, "HEAD /sized", "HEAD /chunked")
    sized = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 17\r\n\r\n"
    chunked = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
    assert answer.startswith(sized + chunked + SESSIONS)


def test_an_answer_that_never_has_a_body_names_no_length(port: int) -> None:
    answer = exchange(port, "GET /204", "GET /304", "GET /sized")
    assert answer.startswith(
        b"HTTP/1.1 204 No Content\r\nX-Kept: 1\r\n\r\n"
        b'HTTP/1.1 304 Not Modified\r\nETag: "x"\r\n\r\n'
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}" + SESSIONS
    )


def test_an_options_request_is_relayed(port: int) -> None:
    answer = exchange(port, "OPTIONS /v1/models")
    assert answer.startswith(b"HTTP/1.1 200 OK\r\nAllow: GET, OPTIONS\r\nContent-Length: 0\r\n\r\n" + SESSIONS)


def test_an_interim_answer_that_the_relay_cannot_read_past_is_a_502(port: int) -> None:
    """Not the interim answer as the whole one, after which the client waits for an answer that never comes."""
    answer = exchange(port, "GET /103")
    assert answer.startswith(b"HTTP/1.1 502 Bad Gateway\r\n") and b"answered 103" in answer and SESSIONS in answer


def test_a_request_that_names_no_path_is_a_400(port: int) -> None:
    """``OPTIONS *`` has no path to add to the upstream's: it is refused, not forwarded to a path that nobody named."""
    answer = exchange(port, "OPTIONS *")
    assert answer.startswith(b"HTTP/1.1 400 ") and b"must name a path" in answer
    assert answer.count(b"HTTP/1.1 ") == 1  # the refusal closes the connection

"""An answer that is cut inside its head is a failed call, and not a whole answer without a body."""

from __future__ import annotations

import http.client
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from reef_client import ReefClient, _redirects
from reef_client.relay import UPSTREAM_ERRORS
from reef_client.upstream import UpstreamPool, WholeHeadResponse, ask, settle

HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n"
ANSWER = HEAD + b'{"records": [1]}'[:15]


@contextmanager
def cut_after(*lengths: int) -> Iterator[int]:
    """A server whose connections answer ``ANSWER`` up to each of ``lengths``, and then close; with its port."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        for length in lengths:
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(ANSWER[:length])

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        thread.join(5)
        listener.close()


@pytest.mark.parametrize("proxied", [False, True])
def test_no_cut_of_the_head_reads_as_an_answer(proxied: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    lengths = range(len(HEAD))
    with cut_after(*lengths) as port:
        if proxied:
            for name in ("http_proxy", "HTTP_PROXY"):
                monkeypatch.setenv(name, f"http://127.0.0.1:{port}")
            for name in ("no_proxy", "NO_PROXY"):
                monkeypatch.delenv(name, raising=False)
        _redirects.opener.cache_clear()  # it reads the variables once
        try:
            for _ in lengths:
                with pytest.raises(UPSTREAM_ERRORS):
                    ReefClient(f"http://127.0.0.1:{port}").get("/reef/scenarios")
        finally:
            _redirects.opener.cache_clear()


def test_a_read_whose_head_is_cut_on_a_kept_connection_is_sent_again() -> None:
    """A connection that closes in the head of its answer is one that the pool could not know to be gone."""
    ours, theirs = socket.socketpair()
    kept = http.client.HTTPConnection("127.0.0.1", 1)
    kept.sock, kept.response_class = ours, WholeHeadResponse
    pool = UpstreamPool()
    pool.waiting.append((float("inf"), ("http", "127.0.0.1", 1), kept))

    def answer() -> None:
        theirs.recv(65536)
        theirs.sendall(HEAD[:30])
        theirs.close()

    thread = threading.Thread(target=answer)
    thread.start()
    with cut_after(len(ANSWER)) as port:
        connection, response = ask(
            pool,
            ("http", "127.0.0.1", 1),
            "GET",
            5,
            connect=lambda: http.client.HTTPConnection("127.0.0.1", port),
            send=lambda sent: sent.request("GET", "/"),
            receive=http.client.HTTPConnection.getresponse,
        )
        assert response.read() == ANSWER[len(HEAD) :]
        response.close()
        settle(None, connection, response)
    thread.join(5)

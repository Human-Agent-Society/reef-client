"""The client keeps its connection to Reef for the next call, and survives a Reef that closes it.

``urllib`` opens a connection for each request: a TCP handshake, and a TLS one for an https Reef, before every
call. The client now sends on a kept connection when one waits. A kept connection is one that Reef may close at any
time: a read is then sent again, and a call that Reef may have taken is never sent twice.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from reef_client import ReefClient, ReefClientError, _redirects, upstream

STATUS = {"artifact_id": "a1", "state": "ready", "error": None}
CHUNK = {"id": "c1", "choices": [{"index": 0, "delta": {"content": "hi"}}]}


class Reef(BaseHTTPRequestHandler):
    """Counts its connections. ``/drop-next`` answers, then drops the next request of the connection unanswered;
    ``/once`` closes after its answer without saying so; ``/moved`` redirects to a read on the same origin."""

    protocol_version = "HTTP/1.1"
    connections = 0
    requests: list[tuple[str, str]] = []
    drop_next = False
    held = threading.Event()

    def log_message(self, *_args: Any) -> None:
        pass

    def setup(self) -> None:
        super().setup()
        type(self).connections += 1

    def answer(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.drop_next:
            type(self).requests.append((self.command, self.path + " (dropped)"))
            self.close_connection = True
            return
        type(self).requests.append((self.command, self.path))
        status, kind, payload = 200, "application/json", json.dumps(STATUS).encode()
        if self.path.endswith("/moved"):
            self.send_response(307)
            self.send_header("Location", "/reef/scenarios/s/inference/status")
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"moved")
            return
        if self.path.endswith("/missing"):
            status, payload = 404, b'{"error": {"code": "scenario_not_found", "message": "no such scenario"}}'
        elif body and json.loads(body).get("stream"):
            kind = "text/event-stream"
            count = json.loads(body).get("events", 2)
            payload = (f"data: {json.dumps(CHUNK)}\n\n" * count + "data: [DONE]\n\n").encode()
            after = json.loads(body).get("after")
            if after is not None:
                # As Reef sends a stream: in chunks, with the end of the body after the ``[DONE]``. ``after`` is what
                # the stub does there: it ends the body at once, sends more first, or holds the connection open.
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"%X\r\n%b\r\n" % (len(payload), payload))
                if after == "more":
                    self.wfile.write(b"%X\r\n%b\r\n" % (100000, b": " + b"x" * 99996 + b"\n\n"))
                if after == "open":
                    self.wfile.flush()
                    type(self).held.wait(10)
                self.wfile.write(b"0\r\n\r\n")
                return
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("x-reef-agent-record-id", "rec-1")
        self.end_headers()
        self.wfile.write(payload)
        if self.path.endswith("/once"):
            self.close_connection = True
        if self.path.endswith("/drop-next"):
            self.drop_next = True

    do_GET = do_POST = answer


@pytest.fixture
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The opener reads the proxy variables once: these tests call their stub directly, whatever the machine has."""
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    _redirects.opener.cache_clear()
    yield
    _redirects.opener.cache_clear()


@pytest.fixture
def reef(no_proxy: None) -> Iterator[ReefClient]:
    if not upstream.keeps("http"):
        pytest.skip("this system keeps no plain connection")
    Reef.connections, Reef.requests = 0, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Reef)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield ReefClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=5)
    finally:
        server.shutdown()
        server.server_close()


def paths() -> list[str]:
    return [path.rsplit("/", 1)[1] for _, path in Reef.requests]


def test_the_calls_of_a_client_share_one_connection(reef: ReefClient) -> None:
    for _ in range(3):
        assert reef.inference_status("s") == STATUS
        assert reef.post("/v1/chat/completions", "s", {"model": "m"})[0] == STATUS
    assert Reef.connections == 1 and len(Reef.requests) == 6
    # A second client of the same Reef finds the connection too: the pool is the process's.
    assert ReefClient(reef.service_url, timeout_s=5).inference_status("s") == STATUS
    assert Reef.connections == 1


def test_a_refusal_and_a_followed_redirect_leave_the_connection(reef: ReefClient) -> None:
    with pytest.raises(ReefClientError) as raised:
        reef.get("/reef/scenarios/s/missing")
    assert (raised.value.status, raised.value.code) == (404, "scenario_not_found")
    assert reef.get("/reef/scenarios/s/moved") == STATUS
    assert reef.inference_status("s") == STATUS
    assert Reef.connections == 1 and paths() == ["missing", "moved", "status", "status"]


def test_a_redirect_that_is_not_followed_is_the_refusal_it_was(reef: ReefClient) -> None:
    with pytest.raises(ReefClientError, match="redirected to /reef/scenarios/s/inference/status") as raised:
        reef.post("/reef/scenarios/s/moved", "s", {})
    assert raised.value.status == 307
    assert reef.inference_status("s") == STATUS and Reef.connections == 1


def test_a_connection_that_reef_closed_is_not_used(reef: ReefClient) -> None:
    assert reef.get("/reef/scenarios/s/once") == STATUS
    kept = _redirects.POOL.waiting[0][2]
    deadline = time.monotonic() + 5
    while not upstream.has_input(kept.sock):
        assert time.monotonic() < deadline
        time.sleep(0.005)
    assert reef.post("/v1/chat/completions", "s", {"model": "m"})[0] == STATUS
    assert Reef.connections == 2 and paths() == ["once", "completions"]


def test_a_read_that_a_closing_reef_dropped_is_sent_again(reef: ReefClient) -> None:
    assert reef.get("/reef/scenarios/s/drop-next") == STATUS
    assert reef.inference_status("s") == STATUS
    assert paths() == ["drop-next", "status (dropped)", "status"] and Reef.connections == 2


def test_a_call_that_a_closing_reef_may_have_taken_is_not_sent_twice(reef: ReefClient) -> None:
    assert reef.get("/reef/scenarios/s/drop-next") == STATUS
    with pytest.raises(urllib.error.URLError, match="was not sent again") as raised:
        reef.report("s", {"score": 1.0})
    assert isinstance(raised.value.reason, ConnectionError)
    assert paths() == ["drop-next", "report (dropped)"]
    # The failure is one that a wait sits out, and the next call has a new connection.
    from reef_client.errors import is_transient

    assert is_transient(raised.value)
    assert reef.inference_status("s") == STATUS and Reef.connections == 2


def test_a_stream_read_to_its_end_leaves_the_connection_and_one_left_early_does_not(reef: ReefClient) -> None:
    with reef.inference_stream("s", "/v1/chat/completions", {"model": "m"}) as stream:
        assert list(stream) == [CHUNK, CHUNK]
    assert len(_redirects.POOL) == 1
    assert reef.inference_status("s") == STATUS and Reef.connections == 1
    # A long stream that is left after its first event: the rest of the answer is still on the connection, so it is
    # closed and not kept, and the next call opens one.
    with reef.inference_stream("s", "/v1/chat/completions", {"model": "m", "events": 20000}) as stream:
        assert next(stream) == CHUNK
    assert stream.closed and len(_redirects.POOL) == 0
    assert reef.inference_status("s") == STATUS and Reef.connections == 2
    # A short one that was read whole in its first piece is at its end, though the caller left it early.
    with reef.inference_stream("s", "/v1/chat/completions", {"model": "m"}) as stream:
        assert next(stream) == CHUNK
    assert len(_redirects.POOL) == 1 and reef.inference_status("s") == STATUS and Reef.connections == 2


def test_each_call_waits_for_its_own_timeout_on_a_kept_connection(reef: ReefClient) -> None:
    assert reef.inference_status("s") == STATUS
    kept = _redirects.POOL.waiting[0][2]
    assert kept.sock.gettimeout() == 5
    assert ReefClient(reef.service_url, timeout_s=1.5).inference_status("s") == STATUS
    assert _redirects.POOL.waiting[0][2] is kept and kept.sock.gettimeout() == 1.5


def test_many_threads_call_at_once(reef: ReefClient) -> None:
    failures: list[BaseException] = []

    def work() -> None:
        try:
            for _ in range(25):
                assert reef.inference_status("s") == STATUS
                assert reef.post("/v1/chat/completions", "s", {"model": "m"})[0] == STATUS
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == [] and len(Reef.requests) == 400
    assert 1 <= Reef.connections <= 8


def test_a_plain_connection_is_not_kept_where_the_system_cannot_ask_for_quick_acknowledgements(
    reef: ReefClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upstream, "QUICK_ACK", None)
    assert not upstream.keeps("http") and upstream.keeps("https")
    for _ in range(3):
        assert reef.inference_status("s") == STATUS
    assert Reef.connections == 3 and len(_redirects.POOL) == 0


@pytest.mark.skipif(upstream.QUICK_ACK is None, reason="this system has no TCP_QUICKACK")
def test_a_server_that_writes_its_answer_in_two_writes_does_not_cost_a_kept_connection_40_ms(reef: ReefClient) -> None:
    """The stub writes head and body apart with Nagle's algorithm on, as ``http.server`` does. Without
    ``expect_answer`` each call on the kept connection takes 40 ms and more."""
    reef.inference_status("s")
    times = []
    for _ in range(15):
        start = time.perf_counter()
        reef.inference_status("s")
        times.append(time.perf_counter() - start)
    assert Reef.connections == 1
    assert sorted(times)[len(times) // 2] < 0.02


def test_a_call_through_a_proxy_has_a_connection_of_its_own(monkeypatch: pytest.MonkeyPatch, no_proxy: None) -> None:
    Reef.connections, Reef.requests = 0, []
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Reef)  # it answers the request that names the whole address
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy.server_address[1]}")
    _redirects.opener.cache_clear()
    try:
        client = ReefClient("http://reef.invalid:9", timeout_s=5)
        for _ in range(2):
            assert client.inference_status("s") == STATUS
        assert Reef.connections == 2 and len(_redirects.POOL) == 0
        assert Reef.requests[0][1].startswith("http://reef.invalid:9/reef/scenarios/s/")
    finally:
        proxy.shutdown()
        proxy.server_close()


@pytest.fixture(scope="module")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    if shutil.which("openssl") is None:
        pytest.skip("no openssl to make a certificate with")
    folder = tmp_path_factory.mktemp("tls")
    key, cert = folder / "key.pem", folder / "cert.pem"
    command = ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost"]
    made = subprocess.run(
        [*command, "-addext", "subjectAltName=DNS:localhost", "-keyout", str(key), "-out", str(cert)],
        capture_output=True,
        check=False,
    )
    if made.returncode != 0:
        pytest.skip("openssl made no certificate")
    return key, cert


def test_an_https_reef_is_called_on_one_connection_whose_certificate_is_checked(
    certificate: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, no_proxy: None
) -> None:
    key, cert = certificate
    Reef.connections, Reef.requests = 0, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Reef)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        # A certificate that the machine does not know is refused, as before.
        with pytest.raises(urllib.error.URLError) as refused:
            ReefClient(f"https://localhost:{port}", timeout_s=5).inference_status("s")
        assert isinstance(refused.value.reason, ssl.SSLCertVerificationError)
        monkeypatch.setenv("SSL_CERT_FILE", str(cert))
        _redirects.opener.cache_clear()
        client = ReefClient(f"https://localhost:{port}", timeout_s=5)
        Reef.connections = 0
        for _ in range(3):
            assert client.inference_status("s") == STATUS
            assert client.post("/v1/chat/completions", "s", {"model": "m"})[0] == STATUS
        assert Reef.connections == 1
        kept = _redirects.POOL.waiting[0][2]
        assert isinstance(kept, http.client.HTTPSConnection) and isinstance(kept.sock, ssl.SSLSocket)
        # The name is checked too: the same server under another name is refused.
        with pytest.raises(urllib.error.URLError):
            ReefClient(f"https://127.0.0.1:{port}", timeout_s=5).inference_status("s")
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_the_child_of_a_fork_starts_with_no_kept_connection(reef: ReefClient) -> None:
    """Two processes that wrote to one connection would each read the answers of the other."""
    assert reef.inference_status("s") == STATUS
    assert len(_redirects.POOL) == 1
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            kept = len(_redirects.POOL)
            answer = reef.inference_status("s")
            os.write(write_end, json.dumps([kept, answer == STATUS]).encode())
        finally:
            os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end, "rb") as pipe:
        seen = json.loads(pipe.read())
    os.waitpid(child, 0)
    assert seen == [0, True]
    # The parent still has its connection, and it still works.
    assert len(_redirects.POOL) == 1
    assert reef.inference_status("s") == STATUS
    assert Reef.connections == 2  # the parent's, and the one that the child opened


def test_a_pool_that_is_cleared_keeps_what_comes_back_and_a_closed_one_does_not() -> None:
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]

        def connected() -> http.client.HTTPConnection:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.connect()
            return connection

        pool = upstream.UpstreamPool()
        first = connected()
        pool.give(first)
        pool.clear()
        assert first.sock is None and len(pool) == 0
        second = connected()
        pool.give(second)
        assert len(pool) == 1
        pool.close()
        third = connected()
        pool.give(third)
        assert second.sock is None and third.sock is None and len(pool) == 0


def test_a_chunked_stream_that_was_read_to_its_done_leaves_the_connection(reef: ReefClient) -> None:
    """Reef ends the body right after the ``[DONE]``, where the reader of the events has stopped. The stream reads
    that end, so the next call has the connection."""
    for _ in range(3):
        with reef.inference_stream("s", "/v1/chat/completions", {"model": "m", "after": "end"}) as stream:
            assert list(stream) == [CHUNK, CHUNK]
        assert stream.done and len(_redirects.POOL) == 1
    assert reef.inference_status("s") == STATUS and Reef.connections == 1


def test_a_stream_whose_sender_holds_the_connection_open_ends_at_done_and_keeps_none(reef: ReefClient) -> None:
    Reef.held.clear()
    try:
        start = time.perf_counter()
        with reef.inference_stream("s", "/v1/chat/completions", {"model": "m", "after": "open"}) as stream:
            assert list(stream) == [CHUNK, CHUNK]
        # The stream waited a moment for the end of the body, not the client's five seconds.
        assert time.perf_counter() - start < 2 and stream.closed
        assert len(_redirects.POOL) == 0
    finally:
        Reef.held.set()
    assert reef.inference_status("s") == STATUS and Reef.connections == 2


def test_a_stream_with_much_after_its_done_keeps_no_connection(reef: ReefClient) -> None:
    with reef.inference_stream("s", "/v1/chat/completions", {"model": "m", "after": "more"}) as stream:
        assert list(stream) == [CHUNK, CHUNK]
    assert len(_redirects.POOL) == 0
    assert reef.inference_status("s") == STATUS and Reef.connections == 2

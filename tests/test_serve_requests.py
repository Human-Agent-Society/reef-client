"""Serve mode answers a request that it cannot read, and relays one that an upstream answers badly.

A sidecar sits between an agent and its model for hours: a request that it refuses gets a status, never a dropped
connection, and an upstream that stops in the middle of its stream ends the agent's stream with an error event.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reef_client.provider_protocol import fold_stream, stream_events
from reef_client.serve import CapturedTurn, CaptureStore, ServeConfig, build_handler, end_to_end_headers

COMPLETION = {"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}


class _Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list[tuple[str, str, dict[str, str], bytes]] = []

    def log_message(self, *_args):
        pass

    def answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        _Upstream.seen.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if self.path in ("/v1/cut", "/v1/cut-unread"):
            # A stream that ends inside an event and inside a chunk: the head, one whole event and the start of the
            # next in one chunk, then half of a chunk and a close.
            event = b'data: {"id": "c1", "choices": [{"index": 0, "delta": {"content": "par"}}]}\n\ndata: {"id": "c1", "cho'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"%X\r\n%b\r\n" % (len(event), event) + b"FF\r\ndata: {")
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        if self.path in ("/v1/messages?beta=true", "/v1/messages?wrapped=true"):
            payload = b'{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}'
            self.send_response(429 if self.path.endswith("beta=true") else 200)
        elif self.path == "/v1/messages":
            payload = json.dumps(MESSAGE).encode()
            self.send_response(200)
        elif self.path == "/v1/responses":
            payload = b"unsupported field"
            self.send_response(400)
        elif self.path == "/v1/responses?good=true":
            payload = json.dumps(RESPONSE).encode()
            self.send_response(200)
        elif self.path == "/v1/responses?failed=true":
            payload = json.dumps(FAILED_RESPONSE).encode()
            self.send_response(200)
            self.send_header("x-reef-agent-record-id", "record-1")
        else:
            payload = json.dumps(COMPLETION).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_POST = do_DELETE = do_PUT = do_GET = answer


@pytest.fixture
def proxy() -> Iterator[tuple[int, CaptureStore]]:
    _Upstream.seen.clear()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    store = CaptureStore()
    config = ServeConfig(
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        listen_port=0,
        capture_paths=("/v1/chat/completions", "/v1/cut"),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, store))
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield server.server_address[1], store
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def call(port: int, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b"\xff\xfe"])
def test_a_control_request_with_a_bad_body_is_a_400_and_the_server_lives(proxy, body: bytes) -> None:
    port, _ = proxy
    for path in ("/_session", "/_sessions"):
        status, answer = call(port, "POST", path, body)
        assert status == 400 and "JSON object" in json.loads(answer)["error"]["message"]
    assert call(port, "POST", "/_sessions", b'{"id": "s1"}')[0] == 200


def test_a_content_length_that_is_no_number_is_a_400(proxy) -> None:
    port, _ = proxy
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        raw.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: many\r\n\r\n")
        assert raw.recv(65536).startswith(b"HTTP/1.1 400 ")


def test_a_json_body_that_is_no_object_is_forwarded_as_it_is(proxy) -> None:
    port, store = proxy
    status, answer = call(port, "POST", "/v1/chat/completions", b"[1, 2]", {"Content-Type": "application/json"})
    assert (status, json.loads(answer)) == (200, COMPLETION)
    assert _Upstream.seen[-1][3] == b"[1, 2]"
    # No request object, so no turn.
    assert len(store) == 0


def test_the_upstream_is_asked_for_no_compression_and_gets_no_header_of_the_connection(proxy) -> None:
    port, store = proxy
    headers = {
        "Content-Type": "application/json",
        "Accept-Encoding": "gzip, deflate",
        "Connection": "keep-alive, X-Hop",
        "X-Hop": "this connection only",
        "Trailer": "X-Checksum",
        "X-Kept": "yes",
    }
    assert call(port, "POST", "/v1/chat/completions", b'{"messages": []}', headers)[0] == 200
    sent = _Upstream.seen[-1][2]
    # The relay reads the answer to capture it: a compressed one would be a capture without a response.
    assert sent["accept-encoding"] == "identity"
    assert "x-hop" not in sent and "trailer" not in sent
    assert sent["x-kept"] == "yes"
    assert store.snapshot()[0]["response"] == COMPLETION


def test_end_to_end_headers_drop_what_the_connection_header_lists() -> None:
    headers = [
        ("Connection", "close, X-One"),
        ("connection", "x-two"),
        ("X-One", "1"),
        ("X-Two", "2"),
        ("X-Three", "3"),
    ]
    assert end_to_end_headers(headers) == [("X-Three", "3")]
    assert end_to_end_headers([("Content-Type", "a"), ("Keep-Alive", "1"), ("Trailer", "t")]) == [
        ("Content-Type", "a")
    ]


def test_every_method_is_forwarded_and_a_control_path_takes_a_query(proxy) -> None:
    port, _ = proxy
    for method in ("DELETE", "PUT", "GET"):
        assert call(port, method, "/v1/files/f1")[0] == 200
        assert _Upstream.seen[-1][:2] == (method, "/v1/files/f1")
    status, answer = call(port, "GET", "/_captures?since=0")
    assert (status, json.loads(answer)) == (200, {"turns": [], "dropped": 0})
    # A control path answers only its own methods, and any other path is the upstream's, also one that starts alike.
    assert call(port, "PUT", "/_captures")[0] == 404
    assert call(port, "DELETE", "/_sessions/nobody")[0] == 404
    assert call(port, "GET", "/_health")[0] == 200
    assert _Upstream.seen[-1][:2] == ("GET", "/_health")


def test_an_upstream_that_stops_in_its_stream_ends_the_clients_stream_with_an_error_event(proxy) -> None:
    port, store = proxy
    for stream in (True, False):
        request = json.dumps({"messages": [], "stream": stream}).encode()
        status, answer = call(port, "POST", "/v1/cut", request, {"Content-Type": "application/json"})
        # The body is whole chunked encoding: the event that arrived, then the error, then the last chunk.
        assert status == 200
        assert b'"content": "par"' in answer
        assert b"reef_client_serve" in answer and b"stopped in its stream" in answer
        # The error is an event of its own, after the event that the upstream left unfinished: a reader that skips
        # the half event still reads the error.
        events = list(stream_events([answer]))
        assert [event.get("id") for event in events[:-1]] == ["c1"]
        assert events[-1]["error"]["type"] == "reef_client_serve"
    # A reply that stopped is no turn: the harness never reads half an answer as a whole one.
    assert len(store) == 0
    # The server answers the next call.
    assert call(port, "POST", "/v1/chat/completions", b'{"messages": []}')[0] == 200


def test_a_snapshot_copies_each_turn_and_a_capture_does_not_wait_for_it() -> None:
    store = CaptureStore(limit=2)
    for index in range(3):
        store.add(CapturedTurn(f"s{index % 2}", "/v1/chat/completions", 200, {"n": index}, None, None, False, 0.1))
    turns = store.snapshot()
    assert [turn["request"] for turn in turns] == [{"n": 1}, {"n": 2}]
    assert list(turns[0]) == [
        "session_id",
        "path",
        "status",
        "request",
        "response",
        "receipt",
        "client_stream",
        "duration_s",
        "at",
    ]
    turns[0]["status"] = 500
    assert store.snapshot()[0]["status"] == 200
    assert [turn["request"] for turn in store.snapshot("s0")] == [{"n": 2}]
    assert json.loads(json.dumps(turns))[1]["session_id"] == "s0"


def test_an_override_of_accept_encoding_is_the_only_one_the_upstream_gets() -> None:
    _Upstream.seen.clear()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    config = ServeConfig(
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        listen_port=0,
        override_headers={"accept-encoding": "br", "Authorization": "Bearer owner"},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, CaptureStore()))
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        headers = {"Accept-Encoding": "gzip", "authorization": "Bearer agent"}
        assert call(server.server_address[1], "POST", "/v1/chat/completions", b"{}", headers)[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()
    sent = _Upstream.seen[-1][2]
    assert (sent["accept-encoding"], sent["authorization"]) == ("br", "Bearer owner")


def test_only_a_loopback_address_keeps_the_captures_on_this_machine() -> None:
    from reef_client.serve import is_loopback

    assert all(is_loopback(host) for host in ("127.0.0.1", "127.8.0.1", "::1", "localhost"))
    assert not any(is_loopback(host) for host in ("0.0.0.0", "::", "10.0.0.5", "reef.example.com", ""))


def test_a_stream_head_asks_a_proxy_in_between_not_to_hold_the_events(proxy) -> None:
    port, _ = proxy
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("POST", "/v1/chat/completions", body=b'{"messages": [], "stream": true}')
        response = connection.getresponse()
        head = (
            response.getheader("Content-Type"),
            response.getheader("Cache-Control"),
            response.getheader("X-Accel-Buffering"),
        )
        assert head == ("text/event-stream", "no-cache", "no")
        assert response.read().rstrip().endswith(b"data: [DONE]")
    finally:
        connection.close()


def test_an_answer_has_one_server_and_one_date_header(proxy) -> None:
    port, _ = proxy
    requests = (
        ("POST", "/v1/chat/completions", b"{}"),
        ("POST", "/v1/cut", b'{"stream": true}'),
        ("GET", "/_captures", None),
    )
    for method, path, body in requests:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.request(method, path, body=body)
            response = connection.getresponse()
            response.read()
            names = [name.lower() for name, _ in response.getheaders()]
            # A relayed answer keeps the upstream's two, and an answer of the sidecar itself has its own.
            assert (names.count("server"), names.count("date")) == (1, 1), path
        finally:
            connection.close()


def test_a_control_request_with_a_body_that_nobody_reads_ends_its_connection(proxy) -> None:
    port, _ = proxy
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        # ``GET /_captures`` takes no body. Its bytes would be the start of the next request on the connection.
        raw.sendall(b"GET /_captures HTTP/1.1\r\nHost: x\r\nContent-Length: 18\r\n\r\nGET /_sessions HTT")
        answer = b""
        while chunk := raw.recv(65536):
            answer += chunk
    # One answer, then the sidecar closed the connection: the loop above ended.
    assert answer.startswith(b"HTTP/1.1 200 ") and answer.count(b"HTTP/1.1 ") == 1


def test_a_stream_that_is_not_captured_goes_through_unread_and_still_ends_cleanly(proxy, monkeypatch) -> None:
    from reef_client import stream_fold

    port, store = proxy
    folded: list[object] = []
    add = stream_fold.StreamFold.add
    monkeypatch.setattr(stream_fold.StreamFold, "add", lambda self, event: (folded.append(event), add(self, event))[1])
    request = json.dumps({"messages": [], "stream": True}).encode()
    # ``/v1/cut-unread`` is no captured route: the relay reads none of its events, and still knows where they end,
    # so the error of the cut stream is an event of its own.
    status, answer = call(port, "POST", "/v1/cut-unread", request)
    events = list(stream_events([answer]))
    assert status == 200 and [event.get("id") for event in events[:-1]] == ["c1"]
    assert events[-1]["error"]["type"] == "reef_client_serve"
    assert folded == [] and len(store) == 0
    # The captured route reads its events as before.
    call(port, "POST", "/v1/cut", request)
    assert len(folded) == 1


def test_a_relay_that_reads_no_streams_gives_an_exchange_without_a_response() -> None:
    from reef_client.relay import UnreadStream

    unread = UnreadStream()
    unread.feed(b'data: {"id": "c1", "choices": []}\n\ndata: {"id"')
    assert unread.completion is None and unread.agent_record_id is None
    # It still follows the events: the bytes of the one that has not ended.
    assert bytes(unread.decoder.buffer) == b'data: {"id"'


def test_a_connection_sends_each_write_at_once() -> None:
    """Each event of a stream leaves when it is written: no small write waits for the client to acknowledge the one
    before it, which a client on another host delays by tens of milliseconds."""
    seen: list[int] = []

    class Handler(build_handler(ServeConfig(upstream="http://127.0.0.1:9"), CaptureStore())):  # type: ignore[misc]
        def setup(self) -> None:
            super().setup()
            seen.append(self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", "/_sessions")
        assert connection.getresponse().read()
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
    assert seen and seen[0] != 0


def test_the_upstream_connection_is_probed_while_it_is_silent(proxy, monkeypatch) -> None:
    """A model thinks for minutes before its first byte: the system probes the connection each minute, so nothing on
    the way forgets it, and an upstream that is gone is an error after minutes and not after the whole timeout."""
    from reef_client import relay

    port, _ = proxy
    probed: list[tuple[int, ...]] = []
    keep_alive = relay.keep_alive
    TIMINGS = ("TCP_KEEPIDLE", "TCP_KEEPINTVL", "TCP_KEEPCNT")

    def recorded(sock: socket.socket) -> None:
        keep_alive(sock)
        options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE)]
        options += [(socket.IPPROTO_TCP, getattr(socket, name)) for name in TIMINGS if hasattr(socket, name)]
        probed.append(tuple(sock.getsockopt(level, option) for level, option in options))

    monkeypatch.setattr(relay, "keep_alive", recorded)
    assert call(port, "POST", "/v1/chat/completions", b'{"model": "m"}')[0] == 200
    assert len(probed) == 1 and probed[0][0] != 0
    if all(hasattr(socket, name) for name in TIMINGS):
        assert probed[0][1:] == (relay.KEEP_ALIVE_S, relay.KEEP_ALIVE_S, relay.KEEP_ALIVE_PROBES)


def test_a_system_that_refuses_the_probes_still_relays() -> None:
    from reef_client import relay

    class Refusing:
        def setsockopt(self, *_args: object) -> None:
            raise OSError("not supported")

    relay.keep_alive(Refusing())  # type: ignore[arg-type]


REQUEST = b'{"model": "m", "messages": []}'


def raw_exchange(port: int, request: bytes) -> bytes:
    """What the sidecar writes for ``request``, sent whole by a client that then sends no more."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        raw.sendall(request)
        raw.shutdown(socket.SHUT_WR)
        answer = b""
        while more := raw.recv(65536):
            answer += more
    return answer


def chunked_request(body: bytes, extra: bytes = b"") -> bytes:
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n" + extra + b"\r\n"
    return head + body


def test_a_chunked_request_body_reaches_the_upstream_with_its_length(proxy) -> None:
    """A client that does not know the length of its body sends it in chunks, which every HTTP/1.1 server reads."""
    port, store = proxy
    body = (
        b"5;note=ignored\r\n"
        + REQUEST[:5]
        + b"\r\n%x\r\n" % len(REQUEST[5:])
        + REQUEST[5:]
        + b"\r\n0\r\nX-Trailer: 1\r\n\r\n"
    )
    answer = raw_exchange(port, chunked_request(body) + b"GET /_sessions HTTP/1.1\r\nHost: x\r\n\r\n")
    # The next request on the connection is read after the trailers.
    assert answer.count(b"HTTP/1.1 200 ") == 2
    method, path, headers, sent = _Upstream.seen[-1]
    assert (method, path, sent) == ("POST", "/v1/chat/completions", REQUEST)
    assert headers["content-length"] == str(len(REQUEST)) and "transfer-encoding" not in headers
    assert store.snapshot()[0]["request"] == json.loads(REQUEST)


def test_a_request_with_both_lengths_is_read_by_its_chunks_and_ends_the_connection(proxy) -> None:
    port, _ = proxy
    body = b"%X\r\n%b\r\n0\r\n\r\n" % (len(REQUEST), REQUEST)
    request = chunked_request(body, b"Content-Length: 3\r\n") + b"GET /_sessions HTTP/1.1\r\nHost: x\r\n\r\n"
    answer = raw_exchange(port, request)
    assert answer.count(b"HTTP/1.1 ") == 1 and answer.startswith(b"HTTP/1.1 200 ")
    assert _Upstream.seen[-1][3] == REQUEST


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"zz\r\nabc\r\n0\r\n\r\n", 400),
        (b"-3\r\nabc\r\n0\r\n\r\n", 400),
        (b"\r\nabc\r\n0\r\n\r\n", 400),
        (b"FF\r\nabc\r\n0\r\n\r\n", 400),
        (b"3\r\nabcdef\r\n0\r\n\r\n", 400),
        (b"FFFFFFFFFFFFFFFFFFFF\r\nabc", 400),
        (b"3\r\nabc\r\n", 400),
        (b"3\r\nabc\r\n0\r\nX-Trailer: never ends", 400),
    ],
)
def test_a_body_that_is_not_chunks_is_a_400_and_nothing_is_forwarded(proxy, body: bytes, status: int) -> None:
    port, _ = proxy
    answer = raw_exchange(port, chunked_request(body))
    assert answer.startswith(b"HTTP/1.1 %d " % status) and b"Connection: close" in answer
    assert _Upstream.seen == []


def test_a_transfer_coding_other_than_chunked_is_a_501(proxy) -> None:
    port, _ = proxy
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n"
    assert raw_exchange(port, head).startswith(b"HTTP/1.1 501 ")
    assert _Upstream.seen == []


@pytest.mark.parametrize("declared", [b"100", b"99999999999999999999"])
def test_a_body_shorter_than_its_length_is_a_400_and_not_forwarded_cut(proxy, declared: bytes) -> None:
    """A client that left in the middle of its body, or a length that no body has: the upstream gets no part of it,
    and the length costs no memory."""
    port, _ = proxy
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " + declared + b"\r\n\r\n"
    answer = raw_exchange(port, head + REQUEST)
    assert answer.startswith(b"HTTP/1.1 400 ") and b"ended before the length" in answer
    assert _Upstream.seen == []


def test_an_expectation_is_answered_here_and_not_passed_on(proxy) -> None:
    """A client that asks before it sends a large body (curl does) is told to continue by the sidecar. The upstream
    then gets the body with the request, so it is not asked the question that is already answered: one that refuses
    it would refuse a body that is on its way."""
    port, _ = proxy
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: %d\r\n\r\n"
        raw.sendall(head % len(REQUEST))
        assert raw.recv(65536).startswith(b"HTTP/1.1 100 Continue\r\n")
        raw.sendall(REQUEST)
        assert raw.recv(65536).startswith(b"HTTP/1.1 200 ")
    headers, sent = _Upstream.seen[-1][2:]
    assert "expect" not in headers and sent == REQUEST


def test_a_header_that_the_request_repeats_keeps_all_its_values(proxy) -> None:
    """Two lines of one name are one field with two values (RFC 9110, 5.3): the upstream gets both, not the last."""
    port, _ = proxy
    extra = {
        "X-Beta": "one",
        "x-beta": "two",
        "X-BETA": "one",
        "Cookie": "a=1",
        "cookie": "b=2",
        "X-Once": "only",
        # A client that sets one type twice means one type: joined, it would be no type at all.
        "Content-Type": "application/json",
        "content-type": "application/json",
        "X-Empty": "",
        "x-empty": "then a value",
        "X-Blank": "",
    }
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest("POST", "/v1/chat/completions")
        for name, value in [*extra.items(), ("Content-Length", str(len(REQUEST)))]:
            connection.putheader(name, value)
        connection.endheaders(REQUEST)
        assert connection.getresponse().status == 200
    finally:
        connection.close()
    headers = _Upstream.seen[-1][2]
    assert (headers["x-beta"], headers["cookie"], headers["x-once"]) == ("one, two", "a=1; b=2", "only")
    assert (headers["content-type"], headers["x-empty"], headers["x-blank"]) == (
        "application/json",
        "then a value",
        "",
    )


def test_a_header_that_the_request_names_in_another_case_is_not_added_again() -> None:
    """``extra_headers`` and the session header are for a request that names none: the request's own stays alone,
    however it spells the name, and the upstream never gets two values to choose from."""
    _Upstream.seen.clear()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    config = ServeConfig(
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        session_header="X-Session-Id",
        extra_headers={"X-Team": "default", "X-Added": "yes"},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, CaptureStore()))
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        port = server.server_address[1]
        assert call(port, "POST", "/_session", b'{"id": "declared"}')[0] == 200
        own = {"x-session-id": "mine", "x-team": "ours", "Content-Type": "application/json"}
        assert call(port, "POST", "/v1/chat/completions", REQUEST, own)[0] == 200
        assert call(port, "POST", "/v1/chat/completions", REQUEST, {"Content-Type": "application/json"})[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()
    first, second = (seen[2] for seen in _Upstream.seen[-2:])
    assert (first["x-session-id"], first["x-team"], first["x-added"]) == ("mine", "ours", "yes")
    assert (second["x-session-id"], second["x-team"], second["x-added"]) == ("declared", "default", "yes")


@pytest.mark.parametrize("query", ["beta=true", "wrapped=true"])
def test_streamed_messages_refusal(proxy, query) -> None:
    port, _ = proxy
    request = b'{"stream": true}'
    status, body = call(port, "POST", f"/v1/messages?{query}", request)
    assert status == 200 and body.startswith(b"event: error\n")
    assert list(stream_events([body])) == [
        {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    ]


def test_streamed_responses_refusal(proxy) -> None:
    port, _ = proxy
    status, body = call(port, "POST", "/v1/responses", b'{"stream": true}')
    assert status == 200 and body.startswith(b"event: response.failed\n")
    (event,) = stream_events([body])
    assert event["type"] == "response.failed"
    assert event["response"]["status"] == "failed"
    assert event["response"]["error"]["message"] == "unsupported field"
    assert event["error"]["message"] == "unsupported field"


MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [
        {"type": "text", "text": "Hello"},
        {"type": "tool_use", "id": "t", "name": "lookup", "input": {"city": "Paris"}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 5},
}


def test_buffered_message_streams_text_and_tool_input(proxy) -> None:
    port, _ = proxy
    status, body = call(port, "POST", "/v1/messages", b'{"stream":true}')
    assert status == 200 and body.startswith(b"event: message_start\n")
    assert b"event: message_stop\n" in body
    events = list(stream_events([body]))
    assert [e["delta"] for e in events if e["type"] == "content_block_delta"] == [
        {"type": "text_delta", "text": "Hello"},
        {"type": "input_json_delta", "partial_json": json.dumps({"city": "Paris"})},
    ]
    assert fold_stream(events) == MESSAGE


RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "status": "completed",
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "four", "annotations": []}],
        }
    ],
}


def test_a_buffered_response_streams_as_responses_events(proxy) -> None:
    """Codex and the SDKs read nothing of the chat chunks that it was before."""
    port, _ = proxy
    status, body = call(port, "POST", "/v1/responses?good=true", b'{"stream":true}')
    assert status == 200 and body.startswith(b"event: response.created\n")
    events = list(stream_events([body]))
    assert [e["delta"] for e in events if e["type"] == "response.output_text.delta"] == ["four"]
    assert events[-1]["type"] == "response.completed"
    assert fold_stream(events) == RESPONSE


FAILED_RESPONSE = {**RESPONSE, "status": "failed", "error": {"code": "server_error", "message": "broke"}}


def test_a_buffered_response_that_failed_keeps_its_id_its_error_and_its_receipt(proxy) -> None:
    port, _ = proxy
    _, body = call(port, "POST", "/v1/responses?failed=true", b'{"stream":true}')
    events = list(stream_events([body]))
    assert [events[0]["type"], events[-1]["type"]] == ["response.created", "response.failed"]
    assert events[0]["response"]["error"] is None
    assert events[-1]["response"] == FAILED_RESPONSE
    # The OpenAI SDKs raise for a top-level ``error``, where the same answer without streaming is a response.
    assert "error" not in events[-1]
    assert events[-1]["reef"] == {"agent_record_id": "record-1"}

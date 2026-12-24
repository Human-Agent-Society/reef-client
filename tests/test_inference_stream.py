"""``ReefClient.inference_stream``: the events of a streamed model call as they arrive, then the whole answer and the
receipt, with no provider SDK beside this package."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client import ReefClient, ReefClientError
from reef_client.inference_stream import InferenceStream


def chunk(content: str | None = None, **fields: Any) -> dict[str, Any]:
    delta = {} if content is None else {"content": content}
    return {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, **fields}]}


CHAT = [
    {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}}]},
    chunk("Hel"),
    chunk("lo"),
    chunk(finish_reason="stop"),
    {"id": "c1", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    {"id": "c1", "choices": [], "reef": {"agent_record_id": "rec-7"}},
]
MESSAGES = [
    ("message_start", {"message": {"id": "m1", "type": "message", "role": "assistant", "content": [], "usage": {}}}),
    ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),
    ("content_block_stop", {"index": 0}),
    ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
    ("message_stop", {}),
]


class Reef:
    """One model route. ``answer`` chooses what a call gets; ``gate`` holds the stream after its second event until
    the test sets it."""

    def __init__(self) -> None:
        self.answer = "chat"
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.gate: threading.Event | None = None
        self.after_done = threading.Event()


@pytest.fixture
def reef() -> Iterator[tuple[Reef, ReefClient]]:
    fake = Reef()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def event(self, text: str) -> None:
            data = text.encode()
            self.wfile.write(b"%X\r\n%b\r\n" % (len(data), data))
            self.wfile.flush()

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            if fake.answer in ("refusal", "json", "page"):
                status = 503 if fake.answer == "refusal" else 200
                payload = {
                    "refusal": {"error": {"code": "model_not_ready", "message": "starting", "retryable": True}},
                    "json": {
                        "id": "c9",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "all"}}],
                    },
                    "page": "<html>a proxy</html>",
                }[fake.answer]
                raw = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "text/html" if fake.answer == "page" else "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("x-reef-agent-record-id", "rec-header")
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if fake.answer == "messages":
                for name, fields in MESSAGES:
                    self.event(f"event: {name}\ndata: {json.dumps({'type': name, **fields})}\n\n")
            elif fake.answer == "error":
                self.event(f"data: {json.dumps(CHAT[1])}\n\n")
                failure = {"error": {"message": "the engine stopped", "type": "reef_client_serve", "code": 502}}
                self.event(f"data: {json.dumps(failure)}\n\n")
            else:
                for number, each in enumerate(CHAT):
                    if number == 2 and fake.gate is not None:
                        fake.gate.wait(10)
                    # Two events in one write, and one split over two: the reader must not go by writes.
                    text = f"data: {json.dumps(each)}\n\n"
                    self.event(text[:9])
                    self.event(text[9:])
                self.event(": a comment\n\ndata: [DONE]\n\n")
                if fake.answer == "open":
                    # A sender that keeps its connection open after the end holds no reader.
                    fake.after_done.wait(10)
                    return
            self.wfile.write(b"0\r\n\r\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.handle_error = lambda *_args: None  # type: ignore[method-assign]  # a client that left early
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield fake, ReefClient(f"http://127.0.0.1:{server.server_address[1]}", token="t0k", timeout_s=5)
    finally:
        fake.after_done.set()
        if fake.gate is not None:
            fake.gate.set()
        server.shutdown()
        server.server_close()


PAYLOAD = {"model": "active", "messages": [{"role": "user", "content": "hi"}]}


def test_a_stream_gives_its_events_then_the_answer_and_the_receipt(reef: tuple[Reef, ReefClient]) -> None:
    _fake, client = reef
    with client.inference_stream("s", "/v1/chat/completions", PAYLOAD) as stream:
        assert isinstance(stream, InferenceStream) and stream.completion is None
        events = list(stream)
    assert events == CHAT
    assert stream.done and stream.closed
    completion = stream.completion
    assert completion is not None
    assert completion["choices"][0]["message"] == {"role": "assistant", "content": "Hello"}
    assert completion["choices"][0]["finish_reason"] == "stop"
    assert stream.usage == CHAT[4]["usage"]
    assert stream.agent_record_id == "rec-7"
    assert stream.headers["content-type"].startswith("text/event-stream")


def test_the_call_goes_out_as_a_stream_with_the_headers_of_the_client(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    client.inference_stream("s/x", "/v1/chat/completions", {**PAYLOAD, "stream": False}).read_all()
    client.inference_stream("s", "/v1/chat/completions", PAYLOAD, extra_headers={"x-reef-session-key": "k"}).close()
    (path, headers, body), (_, more, _) = fake.requests
    assert path == "/v1/chat/completions" and body == {**PAYLOAD, "stream": True}
    assert headers["x-reef-scenario"] == "s/x" and headers["authorization"] == "Bearer t0k"
    assert headers["user-agent"].startswith("reef-client/") and more["x-reef-session-key"] == "k"
    assert PAYLOAD == {"model": "active", "messages": [{"role": "user", "content": "hi"}]}  # not changed


def test_an_event_arrives_before_the_stream_has_ended(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.gate = threading.Event()
    with client.inference_stream("s", "/v1/chat/completions", PAYLOAD) as stream:
        assert next(stream) == CHAT[0] and next(stream) == CHAT[1]
        completion = stream.completion
        assert completion is not None and completion["choices"][0]["message"]["content"] == "Hel"
        fake.gate.set()  # the server writes the rest only now
        assert list(stream) == CHAT[2:]


def test_a_stream_ends_at_done_though_the_sender_keeps_the_connection_open(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.answer = "open"
    stream = client.inference_stream("s", "/v1/chat/completions", PAYLOAD)
    assert stream.read_all() == stream.completion and stream.agent_record_id == "rec-7"
    assert stream.closed


def test_a_messages_stream_adds_up_to_a_message(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.answer = "messages"
    with client.inference_stream("s", "/v1/messages", {"model": "active", "max_tokens": 8, "messages": []}) as stream:
        kinds = [event["type"] for event in stream]
    assert kinds == [name for name, _ in MESSAGES]
    message = stream.completion
    assert message is not None and message["content"] == [{"type": "text", "text": "Hello"}]
    assert message["stop_reason"] == "end_turn" and stream.agent_record_id is None


def test_an_event_that_says_the_stream_failed_raises_after_the_events_before_it(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.answer = "error"
    stream = client.inference_stream("s", "/v1/chat/completions", PAYLOAD)
    assert next(stream) == CHAT[1]
    with pytest.raises(ReefClientError) as raised:
        next(stream)
    assert raised.value.status == 502 and raised.value.message == "the engine stopped"
    assert raised.value.code == "reef_client_serve"
    assert stream.closed and list(stream) == []
    completion = stream.completion
    assert completion is not None and completion["error"]["message"] == "the engine stopped"


def test_a_refusal_raises_at_the_call(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.answer = "refusal"
    with pytest.raises(ReefClientError) as raised:
        client.inference_stream("s", "/v1/chat/completions", PAYLOAD)
    assert (raised.value.status, raised.value.code, raised.value.retryable) == (503, "model_not_ready", True)


def test_a_route_that_answers_one_body_gives_no_events_and_that_body(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.answer = "json"
    with client.inference_stream("s", "/v1/chat/completions", PAYLOAD) as stream:
        assert list(stream) == []
    completion = stream.completion
    assert completion is not None and completion["choices"][0]["message"]["content"] == "all"
    assert stream.agent_record_id == "rec-header" and stream.usage is None
    fake.answer = "page"
    with pytest.raises(ReefClientError, match="neither a stream nor a JSON object"):
        client.inference_stream("s", "/v1/chat/completions", PAYLOAD).read_all()


def test_a_stream_that_is_left_early_closes_its_connection(reef: tuple[Reef, ReefClient]) -> None:
    fake, client = reef
    fake.gate = threading.Event()
    with client.inference_stream("s", "/v1/chat/completions", PAYLOAD) as stream:
        assert next(stream) == CHAT[0]
    assert stream.closed and stream.response.closed
    assert list(stream) == []  # a closed stream gives no more, and does not wait for the server
    stream.close()  # a second close is nothing


def test_a_stream_that_was_cut_raises() -> None:
    import http.client
    import socket

    class Cut(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = f"data: {json.dumps(CHAT[1])}\n\n".encode()
            self.wfile.write(b"%X\r\n%b\r\n" % (len(data), data) + b"FF\r\ndata: {")
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Cut)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = ReefClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=5)
        stream = client.inference_stream("s", "/v1/chat/completions", PAYLOAD)
        assert next(stream) == CHAT[1]
        with pytest.raises((http.client.HTTPException, OSError)):
            next(stream)
        assert stream.closed
    finally:
        server.shutdown()
        server.server_close()


def test_a_client_that_never_streams_loads_no_fold() -> None:
    import subprocess
    import sys

    code = (
        "import sys, reef_client.client\n"
        "assert 'reef_client.stream_fold' not in sys.modules and 'reef_client.inference_stream' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

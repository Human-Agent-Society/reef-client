"""What another process sends can be JSON that is not what its dialect says, or nested deeper than the reader goes.

Such an event, answer or request costs its own content. It never costs the stream, the answer or the relay: the
client is in the middle of a call, and the call is still worth its capture.
"""

from __future__ import annotations

import copy
import json
import random
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client import ReefClient, ReefClientError
from reef_client.provider_protocol import StreamFold, frame_payloads, response_events, stream_events
from reef_client.serve import CaptureStore, ServeConfig, build_handler
from reef_client.sse import SSEAccumulator, synthesize_sse_events

#: JSON that ``json.loads`` gives up on with ``RecursionError``, which is no ``ValueError``.
DEEP = b"[" * 200_000
GOOD = b'data: {"id": "c", "choices": [{"index": 0, "delta": {"content": "hi"}}]}\n\n'

CHAT = {
    "id": "c",
    "model": "m",
    "created": 1,
    "choices": [
        {
            "index": 0,
            "delta": {
                "role": "assistant",
                "content": "a",
                "reasoning_details": [{"index": 0, "text": "t"}],
                "tool_calls": [{"index": 0, "id": "t1", "function": {"name": "f", "arguments": "{"}}],
            },
            "logprobs": {"content": [{"token": "a"}]},
        }
    ],
    "usage": {"prompt_tokens": 1},
}
MESSAGES = [
    {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": [{"type": "text", "text": ""}]}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "input": {}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a": 1}'}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hi", "citation": {"x": 1}}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end"}, "usage": {"output_tokens": 2}},
]
RESPONSES = [
    {"type": "response.created", "response": {"id": "r", "status": "in_progress"}},
    {"type": "response.output_text.delta", "delta": "hi"},
    {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", "role": "assistant"}},
]
COMPLETION = {
    "id": "c",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "hi",
                "tool_calls": [{"id": "t", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1},
}
WRONG: list[Any] = [None, 0, 2.5, True, "x", "", [], [1], ["x"], {}, {"a": 1}, [None], [[]], {"index": "z"}]


def places(value: Any, at: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """The path of each value below ``value``."""
    if isinstance(value, dict):
        for name, item in value.items():
            yield (*at, name)
            yield from places(item, (*at, name))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield (*at, index)
            yield from places(item, (*at, index))


def with_a_wrong_value(value: Any, rng: random.Random) -> Any:
    """A copy of ``value`` with a value of another type at one or two of its places."""
    value = copy.deepcopy(value)
    for _ in range(rng.randint(1, 2)):
        path = rng.choice(list(places(value)))
        node = value
        try:
            for step in path[:-1]:
                node = node[step]
            node[path[-1]] = copy.deepcopy(rng.choice(WRONG))
        except (KeyError, IndexError, TypeError):  # the first wrong value took this place away
            continue
    return value


def test_a_fold_reads_events_with_values_of_another_type() -> None:
    """Every event below is JSON. Each has a value of a type that its dialect does not have at that place, such as a
    number for the list of choices: the fold raised ``TypeError`` or ``AttributeError`` for most of them."""
    rng = random.Random(7)
    for _ in range(3000):
        stream = rng.choice([[CHAT, CHAT], MESSAGES, RESPONSES])
        fold = StreamFold()
        for event in stream:
            changed = with_a_wrong_value(event, rng) if rng.random() < 0.6 else event
            if isinstance(changed, dict):
                fold.add(changed)
        json.dumps(fold.response)


def test_a_buffered_answer_that_is_no_completion_still_gives_the_events_of_a_stream() -> None:
    rng = random.Random(8)
    for _ in range(3000):
        answer = with_a_wrong_value(COMPLETION, rng)
        if not isinstance(answer, dict):
            continue
        events = synthesize_sse_events(answer, include_usage=True, agent_record_id="r")
        assert events[-1] == "data: [DONE]\n\n"
        accumulator = SSEAccumulator()
        accumulator.feed("".join(events).encode())
        accumulator.finish()
        assert accumulator.done and accumulator.agent_record_id == "r"


def test_a_well_formed_stream_folds_as_before() -> None:
    """What the fold now reads leniently changes nothing for a stream that is what its dialect says."""
    fold = StreamFold()
    for event in [CHAT, CHAT, {**CHAT, "choices": [{"index": 1, "delta": {"content": "b"}}]}]:
        fold.add(event)
    response = fold.response
    assert response is not None
    first, second = response["choices"]
    assert (first["index"], first["message"]["content"], second["message"]["content"]) == (0, "aa", "b")
    assert first["message"]["tool_calls"] == [
        {"id": "t1", "type": "function", "function": {"name": "ff", "arguments": "{{"}}
    ]
    assert first["logprobs"] == {"content": [{"token": "a"}, {"token": "a"}]}


def test_an_index_that_is_text_stays_an_index_and_arguments_sent_as_an_object_become_their_text() -> None:
    fold = StreamFold()
    fold.add({"choices": [{"index": "b", "delta": {"content": "second"}}, {"index": "a", "delta": {"content": "x"}}]})
    fold.add(
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"function": {"name": "f", "arguments": {"q": 1}}}]}}]}
    )
    response = fold.response
    assert response is not None
    assert [choice["index"] for choice in response["choices"]] == [0, "a", "b"]
    assert response["choices"][0]["message"]["tool_calls"][0]["function"] == {"name": "f", "arguments": '{"q": 1}'}


def test_json_nested_too_deep_is_text_that_is_not_json() -> None:
    assert list(stream_events([b"data: " + DEEP + b"\n\n", GOOD])) == [json.loads(GOOD[6:])]
    assert frame_payloads(b"data: " + DEEP[:50_000] + b"\ndata: {}\n\n")[-1] == "{}"
    assert response_events("{" + '"a": {' * 100_000) == []
    block = StreamFold.with_tool_input({"type": "tool_use", "input": {}}, ['{"a": ' * 100_000])
    assert "input" not in block and block["partial_json"].startswith('{"a": ')
    error = ReefClientError(500, DEEP.decode())
    assert (error.status, error.code) == (500, None)


#: Levels of nesting that ``json.loads`` does not read. Python 3.14 bounds them by the size of the stack: with one of
#: 16 MB, it can read 100,000.
LEVELS = 500_000
#: An event that ends a Responses stream, as a line of the data of another event.
INNER = b'{"type": "response.completed"}'


def as_data(*lines: bytes) -> bytes:
    """One SSE event whose data has ``lines``."""
    return b"".join(b"data: " + line + b"\n" for line in lines) + b"\n"


@pytest.mark.parametrize(
    "lines",
    [
        # Python converts an integer of 4300 digits and refuses one of 4301.
        (b"[" + b"9" * 4300 + b",", INNER, b"]"),
        (b"[" + b"9" * 4301 + b",", INNER, b"]"),
        (b"[" + b"9" * 50_000 + b",", INNER, b"]"),
        (b'{"n": -' + b"9" * 5000 + b",", b'"event":', INNER, b"}"),
        (b"[" * LEVELS, INNER, b"]" * LEVELS),
        # In an array: an object that some stack lets Python read would be an event itself.
        (b"[" + b'{"a":' * LEVELS + b"[", INNER, b"]" + b"}" * LEVELS + b"]"),
        (b"[" * LEVELS + b'"]\\"[",', INNER, b"]" * LEVELS),
        (b"", b"[" * LEVELS, INNER, b"]" * LEVELS + b" ", b""),
    ],
    ids=[
        "4300 digits",
        "4301 digits",
        "50000 digits",
        "object",
        "deep array",
        "deep objects",
        "bracket in a string",
        "empty lines around a deep array",
    ],
)
def test_a_line_inside_one_json_value_that_python_does_not_read_is_no_event(lines: tuple[bytes, ...]) -> None:
    frame = as_data(*lines)
    assert frame_payloads(frame) == [b"\n".join(lines).decode()]
    assert list(stream_events([frame, GOOD])) == [json.loads(GOOD[6:])]


@pytest.mark.parametrize(
    "lines",
    [
        (b'{"n": ' + b"9" * 5000 + b"}", INNER),
        (b"[" + b"9" * 5000 + b"]", INNER),
        (b"[" * LEVELS + b"]" * LEVELS, INNER),
        (b"[" * LEVELS, INNER),
        (b"[" * LEVELS, INNER, b"}" * LEVELS),
        (b"[" * LEVELS + b'"', INNER, b'"' + b"]" * LEVELS),
        (b"[" * LEVELS + b'"\\', b'",', INNER, b"]" * LEVELS),
        (b"[" * LEVELS + b"]" * LEVELS + b" {", INNER, b"}"),
        (b"[" * LEVELS, INNER, b"]" * LEVELS + b" x"),
    ],
    ids=[
        "long integer",
        "long integer in an array",
        "deep value",
        "deep and open",
        "closed by other brackets",
        "string",
        "line end after a backslash in a string",
        "second value after the deep one",
        "text after the deep value",
    ],
)
def test_values_on_their_own_lines_are_read_line_by_line_beside_one_that_python_does_not_read(
    lines: tuple[bytes, ...],
) -> None:
    frame = as_data(*lines)
    assert frame_payloads(frame) == [line.decode() for line in lines]
    assert list(stream_events([frame])) == [json.loads(INNER)]


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        if self.path == "/v1/stream":
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            odd = b'data: {"type": [], "choices": [{"index": [], "delta": {"tool_calls": [4]}}, 7]}\n\n'
            self.wfile.write(b"data: " + DEEP + b"\n\n" + odd + GOOD + b"data: [DONE]\n\n")
            self.close_connection = True
            return
        body = {"/v1/deep": DEEP, "/v1/odd": b'{"choices": [5, {"message": "x"}]}'}.get(self.path, b"{}")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST


@pytest.fixture
def sidecar() -> Iterator[tuple[int, CaptureStore, int]]:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    store = CaptureStore()
    paths = ("/v1/stream", "/v1/deep", "/v1/odd", "/v1/plain")
    config = ServeConfig(upstream=f"http://127.0.0.1:{upstream.server_address[1]}", capture_paths=paths)
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, store))
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield server.server_address[1], store, upstream.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def post(port: int, path: str, body: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        head = f"POST {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {len(body)}\r\n\r\n"
        raw.sendall(head.encode() + body)
        answer = b""
        while more := raw.recv(65536):
            answer += more
    return answer


def test_the_relay_passes_on_what_it_cannot_read(sidecar) -> None:
    """Each of these raised ``RecursionError`` in the relay: the client lost its connection, or the end of its
    stream."""
    port, store, _ = sidecar
    # A request body that is no JSON the sidecar reads goes upstream as it is.
    assert post(port, "/v1/plain", DEEP).startswith(b"HTTP/1.1 200 ")
    # A buffered answer goes to the client whole.
    answer = post(port, "/v1/deep", b"{}")
    assert answer.startswith(b"HTTP/1.1 200 ") and answer.endswith(DEEP)
    # A stream goes on after the event, to its end, and the events that do parse are its capture.
    answer = post(port, "/v1/stream", b'{"stream": true}')
    assert answer.endswith(b"data: [DONE]\n\n\r\n0\r\n\r\n")
    # An answer that is JSON and no completion, for a client that asked for a stream: the stream ends as one does.
    assert post(port, "/v1/odd", b'{"stream": true}').endswith(b"data: [DONE]\n\n\r\n0\r\n\r\n")
    turns = {turn["path"]: turn["response"] for turn in store.snapshot()}
    assert turns["/v1/deep"] is None and turns["/v1/odd"] == {"choices": [5, {"message": "x"}]}
    assert turns["/v1/stream"]["choices"][0]["message"]["content"] == "hi"


def test_a_control_request_and_a_client_call_refuse_json_nested_too_deep(sidecar) -> None:
    port, _, upstream = sidecar
    assert post(port, "/_sessions", DEEP).startswith(b"HTTP/1.1 400 ")
    with pytest.raises(ReefClientError, match="not JSON"):
        ReefClient(f"http://127.0.0.1:{upstream}").get("/v1/deep")

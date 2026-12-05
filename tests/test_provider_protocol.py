"""The fold of a streamed reply and the routes that Reef and reef-client share (``reef_client.provider_protocol``)."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from reef_client.provider_protocol import fold_stream, stream_events
from reef_client.serve import CaptureStore, ServeConfig, build_handler
from reef_client.sse import SSEAccumulator


def chunk(delta: dict[str, object], **choice: object) -> dict[str, object]:
    return {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": None, **choice}]}


def test_a_chat_stream_folds_its_tool_calls() -> None:
    response = fold_stream(
        [
            chunk({"role": "assistant", "tool_calls": [{"index": 0, "id": "t1", "type": "function",
                                                         "function": {"name": "add", "arguments": "{\"a\""}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": ": 2}"}}]}, finish_reason="tool_calls"),
        ]
    )

    assert response is not None
    assert response["choices"][0]["message"]["tool_calls"] == [
        {"id": "t1", "type": "function", "function": {"name": "add", "arguments": "{\"a\": 2}"}}
    ]
    assert response["choices"][0]["finish_reason"] == "tool_calls"


def test_reasoning_details_fragments_join_by_index() -> None:
    response = fold_stream(
        [
            chunk({"reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "think "}]}),
            chunk({"reasoning_details": [{"index": 0, "text": "more", "signature": "s"}]}),
        ]
    )

    assert response is not None
    assert response["choices"][0]["message"]["reasoning_details"] == [
        {"index": 0, "type": "reasoning.text", "text": "think more", "signature": "s"}
    ]


def test_the_receipt_is_read_from_the_last_event_of_each_dialect() -> None:
    receipt = {"reef": {"agent_record_id": "r1"}}
    streams = {
        "messages": [{"type": "message_start", "message": {"id": "m1", "content": []}}, {"type": "message_stop", **receipt}],
        "responses": [{"type": "response.completed", "response": {"id": "resp_1", "output": []}, **receipt}],
        "chat": [chunk({"content": "x"}), {"id": "c1", "choices": [], **receipt}],
    }
    for name, events in streams.items():
        accumulator = SSEAccumulator()
        accumulator.feed(b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events))
        accumulator.finish()

        assert accumulator.agent_record_id == "r1", name


def test_tool_input_that_does_not_parse_stays_as_partial_json() -> None:
    response = fold_stream(
        [
            {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "input": {}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"a\": "}},
        ]
    )

    assert response is not None
    assert response["content"] == [{"type": "tool_use", "id": "t1", "partial_json": "{\"a\": "}]


def test_a_responses_stream_without_a_terminal_event_keeps_its_finished_items_and_text() -> None:
    item = {"type": "function_call", "name": "add", "arguments": "{}"}
    response = fold_stream(
        [
            {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "output": []}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.output_text.delta", "delta": "partial"},
        ]
    )

    assert response == {
        "id": "resp_1",
        "status": "in_progress",
        "output": [item, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "partial"}]}],
    }


OVERLOADED = {"type": "overloaded_error", "message": "busy"}


def test_an_error_event_after_the_terminal_event_reaches_the_response_of_each_api() -> None:
    chat = fold_stream([chunk({"role": "assistant", "content": "hi"}, finish_reason="stop"), {"error": OVERLOADED}])
    message = fold_stream(
        [
            {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "error", "error": OVERLOADED},
        ]
    )
    response = fold_stream(
        [
            {"type": "response.completed", "response": {"object": "response", "status": "completed", "error": None}},
            {"type": "error", "code": "server_error", "message": "busy", "sequence_number": 3},
        ]
    )

    assert chat is not None and chat["choices"][0]["finish_reason"] == "stop" and chat["error"] == OVERLOADED
    assert message is not None and message["stop_reason"] == "end_turn" and message["error"] == OVERLOADED
    assert response is not None and response["status"] == "completed"
    assert response["error"] == {"code": "server_error", "message": "busy", "sequence_number": 3}


def test_a_chat_error_chunk_keeps_its_choices_and_usage() -> None:
    # OpenRouter ends a stream that fails midway with a chunk that has both an error and a choice.
    response = fold_stream(
        [
            chunk({"role": "assistant", "content": "hi"}),
            {**chunk({"content": ""}, finish_reason="error"), "error": OVERLOADED, "usage": {"prompt_tokens": 3}},
        ]
    )

    assert response is not None and response["error"] == OVERLOADED and response["usage"] == {"prompt_tokens": 3}
    assert response["choices"][0]["message"]["content"] == "hi"
    assert response["choices"][0]["finish_reason"] == "error"


def test_a_stream_without_an_error_event_has_no_error() -> None:
    response = fold_stream([chunk({"role": "assistant", "content": "hi"}, finish_reason="stop")])

    assert response is not None and "error" not in response


def test_an_error_chunk_alone_is_the_response() -> None:
    assert fold_stream([{"error": OVERLOADED}]) == {"error": OVERLOADED}


def test_stream_events_stops_at_done() -> None:
    body = b'data: {"a": 1}\n\ndata: [DONE]\n\ndata: {"b": 2}\n\n'

    assert list(stream_events([body])) == [{"a": 1}]


class AnthropicStreamUpstream(BaseHTTPRequestHandler):
    """Answers every call with an Anthropic Messages stream that ends with Reef's receipt."""

    protocol_version = "HTTP/1.1"
    events = (
        {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "message_stop", "reef": {"agent_record_id": "r1"}},
    )

    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in self.events)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_serve_captures_a_call_on_a_route_with_a_query() -> None:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), AnthropicStreamUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    store = CaptureStore()
    config = ServeConfig(
        upstream=f"http://127.0.0.1:{upstream.server_port}", listen_port=0, capture_paths=("/v1/messages",)
    )
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, store))
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{proxy.server_port}/v1/messages?beta=true",
            data=json.dumps({"model": "m", "stream": True, "messages": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
    finally:
        proxy.shutdown()
        upstream.shutdown()

    [turn] = store.snapshot()
    assert turn["path"] == "/v1/messages?beta=true"
    assert turn["receipt"] == "r1"
    assert turn["response"]["content"] == [{"type": "text", "text": "hi"}]

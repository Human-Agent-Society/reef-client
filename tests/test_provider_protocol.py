"""The fold of a streamed reply and the routes that Reef and reef-client share (``reef_client.provider_protocol``)."""

from __future__ import annotations

import copy
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reef_client.provider_protocol import StreamFold, fold_stream, stream_events
from reef_client.serve import CaptureStore, ServeConfig, build_handler
from reef_client.sse import SSEAccumulator


def chunk(delta: dict[str, object], **choice: object) -> dict[str, object]:
    return {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": None, **choice}]}


def test_an_object_delta_field_adds_up_its_parts() -> None:
    audio = [
        chunk({"role": "assistant", "content": None, "audio": {"id": "audio_1", "transcript": "Hel"}}),
        chunk({"audio": {"id": "audio_1", "transcript": "lo"}}),
        chunk({"audio": {"data": "AAAA"}}),
        chunk({"audio": {"data": "BBBB"}}),
        chunk({"audio": {"expires_at": 1700000000}}),
        chunk({}, finish_reason="stop"),
    ]
    function_call = [
        chunk({"role": "assistant", "content": None, "function_call": {"name": "get_", "arguments": ""}}),
        chunk({"function_call": {"name": "weather", "arguments": '{"city":'}}),
        chunk({"function_call": {"arguments": '"Paris"}'}}),
        chunk({}, finish_reason="function_call"),
    ]

    audio_response = fold_stream(audio)
    call_response = fold_stream(function_call)

    assert audio_response is not None and call_response is not None
    assert audio_response["choices"][0]["message"] == {
        "role": "assistant",
        "content": "",
        "audio": {"id": "audio_1", "transcript": "Hello", "data": "AAAABBBB", "expires_at": 1700000000},
    }
    assert call_response["choices"][0]["message"] == {
        "role": "assistant",
        "content": "",
        "function_call": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
    }


def test_a_chat_stream_folds_its_tool_calls() -> None:
    response = fold_stream(
        [
            chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"index": 0, "id": "t1", "type": "function", "function": {"name": "add", "arguments": '{"a"'}}
                    ],
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": ": 2}"}}]}, finish_reason="tool_calls"),
        ]
    )

    assert response is not None
    assert response["choices"][0]["message"]["tool_calls"] == [
        {"id": "t1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2}'}}
    ]
    assert response["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("index", [{}, {"index": None}, {"index": 0}], ids=["missing", "null", "zero"])
@pytest.mark.parametrize("together", [False, True])
def test_parallel_calls_with_one_index_keep_their_own_names_and_arguments(
    index: dict[str, object], together: bool
) -> None:
    first = {"id": "b", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}}
    second = {"id": "a", "type": "function", "function": {"name": "time", "arguments": '{"tz":"UTC"}'}}
    calls = [{**first, **index}, {**second, **index}]
    groups = [calls] if together else [[call] for call in calls]

    response = fold_stream(chunk({"tool_calls": group}) for group in groups)

    assert response is not None
    assert response["choices"][0]["message"]["tool_calls"] == [first, second]


def test_deltas_with_a_repeated_id_rejoin_the_call_and_those_without_one_follow_the_index() -> None:
    response = fold_stream(
        [
            chunk({"tool_calls": [{"index": "x", "id": "end", "function": {"name": "last", "arguments": "{}"}}]}),
            chunk({"tool_calls": [{"id": "b", "function": {"name": "one", "arguments": "{"}}]}),
            chunk({"tool_calls": [{"id": "a", "function": {"name": "two", "arguments": '{"n":'}}]}),
            chunk({"tool_calls": [{"index": 1, "id": "next", "function": {"name": "three", "arguments": "{}"}}]}),
            chunk({"tool_calls": [{"id": "a", "function": {"arguments": "2}"}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}),
        ]
    )

    assert response is not None
    assert response["choices"][0]["message"]["tool_calls"] == [
        {"id": "b", "type": "function", "function": {"name": "one", "arguments": "{}"}},
        {"id": "a", "type": "function", "function": {"name": "two", "arguments": '{"n":2}'}},
        {"id": "next", "type": "function", "function": {"name": "three", "arguments": "{}"}},
        {"id": "end", "type": "function", "function": {"name": "last", "arguments": "{}"}},
    ]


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


def token_chunk(token_id: int) -> dict[str, object]:
    """One chunk of a reply with every field that adds up, and a reasoning detail that joins no other."""
    delta = {
        "reasoning_content": "word ",
        "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "word "}, {"type": "reasoning.other"}],
    }
    return chunk(delta, token_ids=[token_id], logprobs={"content": [{"token": "word ", "logprob": -0.5}]})


def test_a_response_and_the_events_stay_as_they_were_when_the_stream_goes_on() -> None:
    events = [token_chunk(token_id) for token_id in range(3)]
    sent = copy.deepcopy(events)
    fold = StreamFold()
    fold.add(events[0])
    fold.add(events[1])
    early = fold.response
    kept = copy.deepcopy(early)

    fold.add(events[2])

    assert early == kept
    assert events == sent
    assert fold.response is not None
    assert fold.response["choices"][0]["token_ids"] == [0, 1, 2]


def test_the_citations_of_a_block_add_up_in_a_list_of_the_fold() -> None:
    def block_delta(delta: dict[str, object]) -> dict[str, object]:
        return {"type": "content_block_delta", "index": 0, "delta": delta}

    for started in ([], None):
        events = [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "citations": started}},
            block_delta({"type": "citations_delta", "citation": {"cited_text": "a"}}),
            block_delta({"type": "citations_delta", "citations": [{"cited_text": "b"}]}),
            block_delta({"type": "citations_delta", "citation": {"cited_text": "c"}}),
        ]
        sent = copy.deepcopy(events)
        fold = StreamFold()
        for event in events[:2]:
            fold.add(event)
        early = fold.response
        for event in events[2:]:
            fold.add(event)

        assert early is not None and early["content"][0]["citations"] == [{"cited_text": "a"}]
        assert events == sent
        response = fold.response
        assert response is not None
        assert [citation["cited_text"] for citation in response["content"][0]["citations"]] == ["a", "b", "c"]


def test_a_read_in_the_middle_of_a_tool_input_does_not_cut_it() -> None:
    def input_delta(text: str) -> dict[str, object]:
        return {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": text}}

    tool = {"type": "tool_use", "id": "t1", "name": "read"}
    fold = StreamFold()
    fold.add({"type": "content_block_start", "index": 0, "content_block": {**tool, "input": {}}})
    fold.add(input_delta('{"path":'))
    early = fold.response
    fold.add(input_delta(' "a"}'))
    whole = fold.response
    fold.add({"type": "content_block_stop", "index": 0})

    assert early is not None and early["content"] == [{**tool, "partial_json": '{"path":'}]
    assert whole is not None and whole["content"] == [{**tool, "input": {"path": "a"}}]
    assert fold.response == whole


def test_a_long_reply_folds_in_time_of_its_length() -> None:
    chunk_count = 60_000
    events = [token_chunk(token_id) for token_id in range(chunk_count)]
    started = time.process_time()

    response = fold_stream(events)

    # About 0.3 seconds. A fold that copies or searches the reply so far at each chunk takes many times longer.
    assert time.process_time() - started < 5
    assert response is not None
    choice = response["choices"][0]
    assert choice["token_ids"] == list(range(chunk_count))
    assert len(choice["logprobs"]["content"]) == chunk_count
    assert choice["message"]["reasoning_content"] == "word " * chunk_count
    assert choice["message"]["reasoning_details"][0]["text"] == "word " * chunk_count


def test_the_receipt_is_read_from_the_last_event_of_each_dialect() -> None:
    receipt = {"reef": {"agent_record_id": "r1"}}
    streams = {
        "messages": [
            {"type": "message_start", "message": {"id": "m1", "content": []}},
            {"type": "message_stop", **receipt},
        ],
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
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "t1", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"a": '},
            },
        ]
    )

    assert response is not None
    assert response["content"] == [{"type": "tool_use", "id": "t1", "partial_json": '{"a": '}]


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
        "output": [
            item,
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "partial"}]},
        ],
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
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()

    [turn] = store.snapshot()
    assert turn["path"] == "/v1/messages?beta=true"
    assert turn["receipt"] == "r1"
    assert turn["response"]["content"] == [{"type": "text", "text": "hi"}]


def test_the_usage_of_each_dialect_is_read_and_a_number_that_is_no_count_is_none() -> None:
    from reef_client.provider_protocol import usage_of

    assert usage_of({"usage": {"prompt_tokens": 3, "completion_tokens": 5}}) == {"input_tokens": 3, "output_tokens": 5}
    assert usage_of({"usage": {"input_tokens": 3.0}}) == {"input_tokens": 3, "output_tokens": 0}
    assert usage_of({"usage": None}) is None and usage_of([]) is None and usage_of({"usage": {"other": 1}}) is None
    # Python reads NaN and Infinity as JSON numbers: they are no count, and they raised from ``int``.
    assert usage_of(json.loads('{"usage": {"prompt_tokens": NaN, "completion_tokens": Infinity}}')) is None
    assert usage_of({"usage": {"prompt_tokens": True, "output_tokens": 2}}) == {"input_tokens": 0, "output_tokens": 2}

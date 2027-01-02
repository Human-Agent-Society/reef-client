"""A buffered Responses or Messages reply as the stream of its protocol, and streamed content that is a list."""

from __future__ import annotations

import json
from typing import Any

import pytest

from reef_client.sse import SSEAccumulator, message_events, response_events
from reef_client.stream_fold import fold_stream


def read(events: Any) -> list[dict[str, Any]]:
    """The events' data, each of which repeats the name of its event."""
    decoded = []
    for text in events:
        name, data = text.removesuffix("\n\n").split("\n")
        decoded.append(json.loads(data.removeprefix("data: ")))
        assert name == f"event: {decoded[-1]['type']}"
    return decoded


def accumulated(events: Any) -> SSEAccumulator:
    accumulator = SSEAccumulator()
    accumulator.feed("".join(events).encode())
    accumulator.finish()
    return accumulator


TEXT = {
    "type": "output_text",
    "text": "four",
    "annotations": [{"type": "file_path", "file_id": "f", "index": 0}],
    "logprobs": [{"token": "four", "logprob": -0.5, "bytes": [1], "top_logprobs": []}],
}
RESPONSE: dict[str, Any] = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "m",
    "output": [
        {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "sum"}],
            "content": [{"type": "reasoning_text", "text": "2+2"}],
            "encrypted_content": "blob",
        },
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [TEXT, {"type": "refusal", "refusal": "no"}],
        },
        {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "add",
            "arguments": '{"a": 2}',
            "status": "completed",
        },
        {"id": "ws_1", "type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "q"}},
    ],
    "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
}


def test_a_response_streams_the_events_of_its_protocol_in_order() -> None:
    events = read(response_events(RESPONSE, "record-1"))
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert [(event["type"].removeprefix("response."), event.get("delta")) for event in events] == [
        ("created", None),
        ("output_item.added", None),
        ("reasoning_summary_part.added", None),
        ("reasoning_summary_text.delta", "sum"),
        ("reasoning_summary_text.done", None),
        ("reasoning_summary_part.done", None),
        ("content_part.added", None),
        ("reasoning_text.delta", "2+2"),
        ("reasoning_text.done", None),
        ("content_part.done", None),
        ("output_item.done", None),
        ("output_item.added", None),
        ("content_part.added", None),
        ("output_text.delta", "four"),
        ("output_text.done", None),
        ("output_text.annotation.added", None),
        ("content_part.done", None),
        ("content_part.added", None),
        ("refusal.delta", "no"),
        ("refusal.done", None),
        ("content_part.done", None),
        ("output_item.done", None),
        ("output_item.added", None),
        ("function_call_arguments.delta", '{"a": 2}'),
        ("function_call_arguments.done", None),
        ("output_item.done", None),
        ("output_item.added", None),
        ("output_item.done", None),
        ("completed", None),
    ]
    assert events[0]["response"] == {**RESPONSE, "status": "in_progress", "output": [], "usage": None}
    assert events[13] == {
        "type": "response.output_text.delta",
        "sequence_number": 13,
        "output_index": 1,
        "item_id": "msg_1",
        "content_index": 0,
        "delta": "four",
        "logprobs": TEXT["logprobs"],
    }
    # What a delta brings is not in the start too, where a client that adds the two up would have it twice.
    assert events[12]["part"] == {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
    assert events[22]["item"] == {**RESPONSE["output"][2], "arguments": "", "status": "in_progress"}
    assert [event["item"] for event in events if event["type"] == "response.output_item.done"] == RESPONSE["output"]
    assert events[-1]["response"] == RESPONSE


@pytest.mark.parametrize(
    ("status", "last"),
    [
        ("incomplete", "response.incomplete"),
        ("failed", "response.failed"),
        ("queued", "response.queued"),
        (None, "response.completed"),
    ],
)
def test_the_status_of_a_response_names_its_last_event(status: str | None, last: str) -> None:
    response = {**RESPONSE, "status": status, "incomplete_details": {"reason": "max_output_tokens"}}
    events = list(response_events(response, "record-1"))
    first, *_, final = read(events)
    assert first["response"]["incomplete_details"] is None
    assert final["type"] == last
    accumulator = accumulated(events)
    assert accumulator.completion == response
    assert accumulator.agent_record_id == "record-1"


def test_a_message_sends_its_thinking_signature_and_citations_as_deltas() -> None:
    citation = {"type": "char_location", "cited_text": "x", "document_index": 0}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "2+2 is 4", "signature": "SIG"},
            {"type": "thinking", "thinking": "", "signature": "HIDDEN"},
            {"type": "redacted_thinking", "data": "blob"},
            {"type": "text", "text": "four", "citations": [citation]},
            {"type": "tool_use", "id": "t", "name": "add", "input": {"a": 2}},
        ],
        "stop_reason": "refusal",
        "stop_sequence": None,
        "stop_details": {"type": "refusal"},
        "context_management": {"applied_edits": []},
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }
    events = list(message_events(message, "record-1"))
    decoded = read(events)
    assert [event["content_block"] for event in decoded if event["type"] == "content_block_start"] == [
        {"type": "thinking", "thinking": "", "signature": ""},
        {"type": "thinking", "thinking": "", "signature": ""},
        {"type": "redacted_thinking", "data": "blob"},
        {"type": "text", "text": "", "citations": []},
        {"type": "tool_use", "id": "t", "name": "add", "input": {}},
    ]
    assert [(event["index"], event["delta"]) for event in decoded if event["type"] == "content_block_delta"] == [
        (0, {"type": "thinking_delta", "thinking": "2+2 is 4"}),
        (0, {"type": "signature_delta", "signature": "SIG"}),
        (1, {"type": "signature_delta", "signature": "HIDDEN"}),
        (3, {"type": "text_delta", "text": "four"}),
        (3, {"type": "citations_delta", "citation": citation}),
        (4, {"type": "input_json_delta", "partial_json": '{"a": 2}'}),
    ]
    assert decoded[0]["message"]["stop_details"] is None
    assert decoded[-2]["delta"] == {
        "stop_reason": "refusal",
        "stop_sequence": None,
        "stop_details": {"type": "refusal"},
    }
    accumulator = accumulated(events)
    assert accumulator.completion == message
    assert accumulator.agent_record_id == "record-1"


def content_of(*pieces: Any) -> Any:
    response = fold_stream([{"choices": [{"index": 0, "delta": {"content": piece}}]} for piece in pieces])
    assert response is not None
    return response["choices"][0]["message"]["content"]


def test_streamed_lists_of_content_parts_add_up() -> None:
    """Mistral's reasoning models think in lists of parts and then answer in text."""

    def thinking(text: str) -> list[dict[str, Any]]:
        return [{"type": "thinking", "thinking": [{"type": "text", "text": text}]}]

    assert content_of("", thinking("2+"), thinking("2"), "fo", "ur") == [
        {"type": "thinking", "thinking": [{"type": "text", "text": "2+2"}]},
        {"type": "text", "text": "four"},
    ]
    # The parts of one delta stay apart, as do parts of another type and values that are no parts.
    image = {"type": "image_url", "image_url": "u"}
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, image, image, 3, {"type": "text"}]
    assert content_of(parts) == parts
    assert content_of([image], [image], []) == [image, image]
    assert content_of("a", None, "b") == "ab"

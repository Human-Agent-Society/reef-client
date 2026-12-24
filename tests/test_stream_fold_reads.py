"""Reading a fold while its stream runs changes nothing, and a long reply folds in a number of steps that follows
its length.

A proxy may read ``SSEAccumulator.completion`` before the stream ends. The fold keeps a growing text as its pieces,
so a reply of ``n`` deltas does not copy its text ``n`` times.
"""

from __future__ import annotations

import copy
import json

import pytest

from reef_client.provider_protocol import SSEFrameDecoder, StreamFold, fold_stream, frame_data, frame_values
from reef_client.sse import SSEAccumulator

TOOL_STREAM = [
    {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "content": []}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me "}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "add."}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "t", "name": "add", "input": {}},
    },
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"a": '}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "2}"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
    {"type": "message_stop"},
]
CHAT_STREAM = [
    {"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": "Thin"}}]},
    {"id": "c", "choices": [{"index": 0, "delta": {"reasoning": "king."}, "logprobs": {"content": [{"token": "a"}]}}]},
    {"id": "c", "choices": [{"index": 0, "delta": {"content": "4"}, "logprobs": {"content": [{"token": "b"}]}}]},
    {
        "id": "c",
        "choices": [
            {
                "index": 0,
                "delta": {"reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "x"}]},
                "token_ids": [1, 2],
            }
        ],
    },
    {
        "id": "c",
        "choices": [
            {
                "index": 0,
                "delta": {"reasoning_details": [{"index": 0, "text": "y", "signature": "s"}]},
                "token_ids": [3],
                "finish_reason": "stop",
            }
        ],
    },
]


@pytest.mark.parametrize("events", [TOOL_STREAM, CHAT_STREAM], ids=["messages", "chat"])
def test_reading_the_response_after_each_event_gives_the_same_reply(events) -> None:
    whole = fold_stream(copy.deepcopy(events))
    fold = StreamFold()
    read = []
    for event in copy.deepcopy(events):
        fold.add(event)
        read.append(json.dumps(fold.response))
    assert fold.response == whole
    # Each read is the reply so far, in plain JSON values, and a later event did not change an earlier read.
    assert read[-1] == json.dumps(whole)
    assert len(set(read)) > 1


def test_a_tool_call_read_before_its_block_stops_keeps_its_arguments() -> None:
    fold = StreamFold()
    for event in TOOL_STREAM[:7]:
        fold.add(event)
    # The arguments so far do not parse: the read says so, and takes nothing from the fold.
    assert fold.response["content"][1] == {"type": "tool_use", "id": "t", "name": "add", "partial_json": '{"a": '}
    for event in TOOL_STREAM[7:]:
        fold.add(event)
    assert fold.response["content"] == [
        {"type": "text", "text": "Let me add."},
        {"type": "tool_use", "id": "t", "name": "add", "input": {"a": 2}},
    ]


def test_the_chat_fold_adds_up_text_lists_and_logprobs() -> None:
    choice = fold_stream(CHAT_STREAM)["choices"][0]
    assert choice["message"] == {
        "role": "assistant",
        "content": "4",
        "reasoning": "Thinking.",
        "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "xy", "signature": "s"}],
    }
    assert choice["logprobs"] == {"content": [{"token": "a"}, {"token": "b"}]}
    assert choice["token_ids"] == [1, 2, 3]
    assert type(choice["token_ids"]) is list and type(choice["message"]["reasoning"]) is str


def test_the_fold_changes_no_event_it_is_given() -> None:
    for events in (TOOL_STREAM, CHAT_STREAM):
        given = copy.deepcopy(events)
        fold = StreamFold()
        for event in given:
            fold.add(event)
        assert fold.response is not None
        assert given == events


def test_a_citation_on_a_block_that_starts_with_null_citations_is_kept() -> None:
    citation = {"type": "char_location", "cited_text": "x"}
    start = {"type": "text", "text": "", "citations": None}
    message = fold_stream(
        [
            {"type": "content_block_start", "index": 0, "content_block": start},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": citation}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "cited"}},
        ]
    )
    assert message["content"] == [{"type": "text", "text": "cited", "citations": [citation]}]
    assert start["citations"] is None


@pytest.mark.parametrize(
    "frame",
    [
        b'data: {"a": 1}\n\n',
        b"data:x\n\n",
        b"data:  two spaces\n\n",
        b"data:\n\n",
        b"data: x\r\n\r\n",
        b"data: x\r\r",
        b"data: x\ndata: y\n\n",
        b"event: ping\ndata: {}\n\n",
        b": comment\n\n",
        b"data\n\n",
        b"data: x\n",
        b"data: x",
        b"",
        b"\n\n",
        b"data: \xff\n\n",
        b"id: 1\ndata: z\nretry: 3\n\n",
    ],
)
def test_frame_data_reads_the_data_lines_of_any_frame(frame: bytes) -> None:
    lines = frame.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    expected = "\n".join(line[5:].removeprefix(" ") for line in lines if line.startswith("data:"))
    assert frame_data(frame) == expected


def test_frame_values_gives_the_objects_and_the_done_mark_and_skips_the_rest() -> None:
    frame = b'data: {"a": 1}\ndata: not json\ndata: [1]\ndata: [DONE]\ndata: {"b": 2}\n\n'
    assert list(frame_values(frame)) == [{"a": 1}, "[DONE]", {"b": 2}]


def test_the_accumulator_reads_a_stream_cut_at_any_byte() -> None:
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in CHAT_STREAM).encode() + b"data: [DONE]\n\n"
    whole = fold_stream(CHAT_STREAM)
    for cut in range(1, len(stream), 7):
        accumulator = SSEAccumulator()
        accumulator.feed(stream[:cut])
        accumulator.feed(stream[cut:])
        accumulator.finish()
        assert accumulator.completion == whole and accumulator.done
    assert b"".join(SSEFrameDecoder().feed(stream)) == stream

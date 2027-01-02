"""A relayed stream is the upstream's stream, however its bytes arrive, and its capture is the fold of its events.

``ChunkedBody`` reads what ``http.client`` reads, in fewer pieces, and ``TextRun`` takes the events of a run without
reading each: both are checked here against the plain way, over streams of every dialect cut at random places.
"""

from __future__ import annotations

import http.client
import io
import json
import random
from itertools import pairwise
from typing import Any

import pytest

from reef_client import sse
from reef_client.relay import ChunkedBody
from reef_client.sse import SSEAccumulator
from reef_client.sse_frames import SSEFrameDecoder, frame_values
from reef_client.stream_fold import StreamFold

TEXTS = ["", " word", "\n", 'say "hi"\\', "é", "\U0001f600", "\ud83d", "\ude00", "\x7f", "</s>", "1", "\u2028"]


class Pieces(io.RawIOBase):
    """A connection whose reads give ``pieces`` one at a time."""

    def __init__(self, pieces: list[bytes]) -> None:
        self.pieces = pieces

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        if not self.pieces:
            return 0
        piece = self.pieces.pop(0)
        count = min(len(buffer), len(piece))
        buffer[:count] = piece[:count]
        if piece[count:]:
            self.pieces.insert(0, piece[count:])
        return count


class Connection:
    def __init__(self, pieces: list[bytes]) -> None:
        self.pieces = pieces

    def makefile(self, *_args: object) -> io.BufferedReader:
        return io.BufferedReader(Pieces(self.pieces))


def cut(data: bytes, choose: random.Random) -> list[bytes]:
    edges = sorted({0, len(data), *(choose.randrange(len(data) + 1) for _ in range(choose.choice([0, 1, 4, 60])))})
    return [data[start:end] for start, end in pairwise(edges)]


def answer(body: bytes, choose: random.Random) -> http.client.HTTPResponse:
    wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + body
    response = http.client.HTTPResponse(Connection(cut(wire, choose)), method="POST")  # type: ignore[arg-type]
    response.begin()
    return response


def read_all(read: Any) -> tuple[bytes, bool]:
    """What ``read`` gives until its end, and whether it ended without an error."""
    pieces = []
    try:
        while piece := read():
            pieces.append(piece)
    except http.client.HTTPException:
        return b"".join(pieces), False
    return b"".join(pieces), True


def test_a_chunked_body_reads_as_http_client_reads_it_wherever_it_is_cut() -> None:
    for seed in range(3000):
        choose = random.Random(seed)
        chunks = [choose.randbytes(choose.choice([1, 2, 30, 300])) for _ in range(choose.randrange(6))]
        extension = choose.choice([b"", b";name=value", b" "])
        size = choose.choice([b"%x", b"%X", b"00%x"])
        body = b"".join(size % len(chunk) + extension + b"\r\n" + chunk + b"\r\n" for chunk in chunks)
        body += b"0\r\n" + choose.choice([b"", b"X-Trailer: 1\r\n", b"A: 1\r\nB: 2\r\n"]) + b"\r\n"
        if choose.random() < 0.3:
            body = body[: choose.randrange(len(body))]
        ours, plain = answer(body, choose), answer(body, choose)
        got = read_all(ChunkedBody(ours).read)
        expected = read_all(lambda plain=plain: plain.read1(16384))
        if body.rpartition(b"\n")[2].startswith(b"0"):
            # The connection closed inside a size that starts with 0. ``http.client`` takes that for the last chunk.
            expected = expected[0], False
        assert got == expected, seed
        assert ours.isclosed() == got[1], seed
        ours.close()
        plain.close()


@pytest.mark.parametrize(
    "body",
    [b"5\r\nhello\r\nzz\r\nhi\r\n", b"5\r\nhello\r\n\r\n", b"5\r\nhello\r\n-1\r\nhi\r\n", b"5\r\nhello!!0\r\n\r\n"],
)
def test_the_bytes_before_a_broken_chunk_are_read_and_then_the_error(body: bytes) -> None:
    for seed in range(20):
        response = answer(body, random.Random(seed))
        assert read_all(ChunkedBody(response).read) == (b"hello", False)
        response.close()


def chat_event(choose: random.Random, shape: int, number: int) -> dict[str, Any]:
    text = choose.choice(TEXTS)
    call = {"index": shape % 2, "function": {"arguments": text}}
    delta: dict[str, Any] = [
        {"content": text},
        {"content": text},
        {"role": "assistant", "content": text, "reasoning": None, "tool_calls": []},
        {"reasoning": text, "content": ""},
        {"reasoning": text, "content": choose.choice(TEXTS)},
        {"tool_calls": [call]},
        {"tool_calls": [{**call, "id": choose.choice(["a", "b"]), "type": "function", "extra": {"x": number}}]},
        {"tool_calls": [{**call, "function": {"name": "f", "arguments": text}}]},
        {"tool_calls": [call, {**call, "index": 5}]},
        {"audio": {"data": text}},
        {"content": [text]},
        {"reasoning_details": [{"index": 0, "text": text}]},
        {"function_call": {"arguments": text}},
    ][shape]
    event = {"id": "c", "model": "m", "created": 1, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    extra = choose.choice([0] * 120 + [1, 2, 3, 4, 5, 6])
    if extra == 1:
        event["usage"] = {"completion_tokens": number}
    elif extra == 2:
        event["choices"][0]["token_ids"] = [number]
    elif extra == 3:
        event["choices"][0]["finish_reason"] = "stop"
    elif extra == 4:
        event["error"] = {"message": text}
    elif extra == 5:
        event["reef"] = {"agent_record_id": f"r{number}"}
    elif extra == 6:
        # The name and the text of the delta stand in the event twice.
        event = {"content": text, **event, "x": {"content": text, "arguments": text}}
    return event


def message_event(choose: random.Random, shape: int, number: int) -> dict[str, Any]:
    text, index = choose.choice(TEXTS), shape % 3
    delta = [
        {"type": "text_delta", "text": text},
        {"type": "thinking_delta", "thinking": text},
        {"type": "input_json_delta", "partial_json": text},
        {"type": "signature_delta", "signature": text},
        {"type": "text_delta", "text": text, "other": text},
    ]
    if shape < 5:
        return {"type": "content_block_delta", "index": index, "delta": delta[shape]}
    block = choose.choice([{"type": "text", "text": text}, {"type": "tool_use", "id": "t", "name": "f", "input": {}}])
    return [
        {"type": "content_block_start", "index": index, "content_block": block},
        {"type": "content_block_stop", "index": index},
        {"type": "message_start", "message": {"type": "message", "role": "assistant", "content": []}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": number}},
        {"type": "ping"},
        {"type": "error", "error": {"message": text}},
        {"type": "message_stop", "reef": {"agent_record_id": "r"}},
    ][shape % 7]


def response_event(choose: random.Random, shape: int, number: int) -> dict[str, Any]:
    text = choose.choice(TEXTS)
    kind = ["output_text", "output_text", "function_call_arguments", "reasoning_text"][shape % 4]
    event = {"type": f"response.{kind}.delta", "sequence_number": number, "item_id": "i", "delta": text}
    if shape % 3 == 0:
        event = {"type": f"response.{kind}.delta", "delta": text, "logprobs": [], "sequence_number": number}
    item = {"type": choose.choice(["message", "function_call"]), "role": "assistant", "content": [text]}
    return [
        *[event] * 8,
        {"type": "response.output_item.done", "output_index": number % 3, "item": item},
        {"type": "response.created", "response": {"object": "response", "id": "r", "status": "in_progress"}},
        {"type": "response.completed", "response": {"object": "response", "status": "completed", "output": [item]}},
        {"type": "error", "message": text},
        {**event, "response": {"object": "response", "id": text}},
    ][shape]


def stream(choose: random.Random) -> bytes:
    """A stream of runs of events that are alike, with others between them, as a server of any dialect writes it."""
    make = choose.choice([chat_event, message_event, response_event])
    spaced = choose.choice([(",", ":"), (", ", ": "), (",", " : ")])
    raw = choose.random() < 0.5
    end = choose.choice([b"\n\n", b"\n\n", b"\r\n\r\n", b"\r\r"])
    frames = []
    number = 0
    for _ in range(choose.randrange(1, 9)):
        shape = choose.randrange(13)
        for _ in range(choose.choice([1, 2, 30])):
            number += 1
            event = make(choose, shape, number)
            data = json.dumps(event, ensure_ascii=not raw, separators=spaced).encode("utf-8", "surrogatepass")
            name = f"event: {event['type']}\n".encode() if "type" in event else b""
            frames.append(name + choose.choice([b"data: "] * 9 + [b"data:"]) + data + end)
    for _ in range(choose.choice([0, 0, 1, 3])):
        broken = choose.choice(
            [b"data: {\n\n", b": ping\n\n", b"data: [1]\n\n", b"data: [DONE]\n\n", b"\n", b"data: 1\ndata: 2\n\n"]
        )
        frames.insert(choose.randrange(len(frames) + 1), broken)
    whole = b"".join(frames)
    return whole[: choose.randrange(len(whole))] if choose.random() < 0.3 else whole


def test_a_stream_gives_the_fold_of_its_events_whatever_runs_they_make(monkeypatch: pytest.MonkeyPatch) -> None:
    taken = 0
    take = sse.TextRun.take

    def counted(run: sse.TextRun, frame: bytes) -> bool:
        nonlocal taken
        is_taken = take(run, frame)
        taken += is_taken
        return is_taken

    monkeypatch.setattr(sse.TextRun, "take", counted)
    for seed in range(3000):
        choose = random.Random(seed)
        data = stream(choose)
        decoder, plain, done = SSEFrameDecoder(), StreamFold(), False
        for frame in (*decoder.feed(data), decoder.finish()):
            for value in frame_values(frame):
                if isinstance(value, str):
                    done = True
                else:
                    plain.add(value)
        accumulator = SSEAccumulator()
        for piece in cut(data, choose):
            accumulator.feed(piece)
            if choose.random() < 0.05:
                assert accumulator.completion is None or accumulator.completion  # a read changes nothing
        accumulator.finish()
        # ``repr`` tells 1 from true, and keeps the order of the fields.
        got = (accumulator.completion, accumulator.agent_record_id, accumulator.usage, accumulator.done)
        assert repr(got) == repr((plain.response, plain.agent_record_id, plain.usage, done)), seed
    assert taken > 15_000


def test_a_subclass_still_gets_each_event() -> None:
    class Counting(SSEAccumulator):
        seen = 0

        def _apply_chunk(self, chunk: dict[str, Any]) -> None:
            self.seen += 1
            super()._apply_chunk(chunk)

    accumulator = Counting()
    for _ in range(5):
        accumulator.feed(b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\n')
    completion = accumulator.completion
    assert accumulator.seen == 5
    assert completion is not None and completion["choices"][0]["message"]["content"] == "aaaaa"

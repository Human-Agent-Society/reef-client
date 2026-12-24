"""The frame decoder and the frame reader have a short way for what nearly every chunk of a model stream is. It
gives what the long way gives, for any bytes."""

from __future__ import annotations

import json
import random

import pytest

from reef_client.sse_frames import SSEFrameDecoder, frame_values

PIECES = [b"\n", b"\n", b"\n\n", b"\n\n\n", b"\r", b"\r\n", b"data: x", b"a", b": c", b"data:", b" ", b"event: e\n"]


def decoded(chunks: list[bytes]) -> tuple[list[bytes], tuple[tuple[bytes, ...], bytes]]:
    decoder = SSEFrameDecoder()
    frames = [frame for chunk in chunks for frame in decoder.feed(chunk)]
    return frames, decoder.finalize()


def test_a_stream_in_any_chunks_gives_the_frames_of_its_bytes_fed_one_by_one() -> None:
    """A chunk of one byte goes through the decoder's steps alone, so the bytes fed one by one are the long way."""
    rng = random.Random(4)
    for _ in range(4000):
        only_lf = rng.random() < 0.6
        choices = [piece for piece in PIECES if not (only_lf and b"\r" in piece)]
        data = b"".join(rng.choice(choices) for _ in range(rng.randint(0, 14)))
        cuts = sorted(rng.sample(range(len(data) + 1), min(len(data), rng.randint(0, 4))))
        chunks = [data[start:end] for start, end in zip([0, *cuts], [*cuts, len(data)], strict=True)]
        assert decoded(chunks) == decoded([bytes([byte]) for byte in data]), (data, chunks)
        frames, (last, rest) = decoded(chunks)
        assert b"".join(frames) + b"".join(last) + rest == data


def test_a_chunk_of_many_events_and_the_start_of_one_more() -> None:
    events = [b"data: %d\n\n" % number for number in range(50)]
    decoder = SSEFrameDecoder()
    assert list(decoder.feed(b"".join(events) + b"data: par")) == events
    assert (bytes(decoder.buffer), decoder.after_line_end) == (b"data: par", False)
    # The next chunk ends that event by the steps, and its other events go the short way again.
    assert list(decoder.feed(b"tial\n\n" + b"".join(events[:3]) + b"data: x\n")) == [b"data: partial\n\n", *events[:3]]
    assert (bytes(decoder.buffer), decoder.after_line_end) == (b"data: x\n", True)
    assert list(decoder.feed(b"\n")) == [b"data: x\n\n"]


@pytest.mark.parametrize(
    "payload",
    [
        '{"a": 1}',
        ' {"a": 1}',
        '{"a": 1} ',
        '{"a": 1}\t',
        '{"a": 1} x',
        '{"a": 1}{"b": 2}',
        "",
        " ",
        "x",
        "[1]",
        "1",
        "NaN",
    ],
)
def test_a_payload_is_read_as_json_loads_reads_it(payload: str) -> None:
    """The scanner alone reads a payload that is one value from end to end; any other payload is ``json.loads``'s:
    blanks around the value are read, and text after it is no JSON."""
    try:
        value = json.loads(payload)
    except ValueError:
        value = None
    expected = [value] if isinstance(value, dict) else []
    assert list(frame_values(f"data: {payload}\n\n".encode())) == expected


def test_a_payload_with_a_byte_order_mark_is_no_json() -> None:
    assert list(frame_values('data: \ufeff{"a": 1}\n\n'.encode())) == []


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_the_frames_are_bytes_whatever_holds_the_chunk(kind) -> None:
    decoder = SSEFrameDecoder()
    frames = decoder.feed(kind(b"data: 1\n\ndata: 2\r\n\r\ndata: 3\n\ndata: par"))
    assert frames == (b"data: 1\n\n", b"data: 2\r\n\r\n", b"data: 3\n\n")
    assert all(type(frame) is bytes for frame in frames) and decoder.finish() == b"data: par"

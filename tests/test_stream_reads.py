"""``ChunkedBody`` reads what ``http.client`` reads, in fewer pieces, wherever the body is cut."""

from __future__ import annotations

import http.client
import io
import random
from itertools import pairwise
from typing import Any

import pytest

from reef_client.relay import ChunkedBody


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

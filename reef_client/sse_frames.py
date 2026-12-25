"""Server-Sent Events framing: split a byte stream into event frames and read the JSON events that they hold.

``SSEFrameDecoder`` splits an arbitrarily chunked stream into frames without changing a byte, ``frame_data`` and
``frame_payloads`` read one frame, and ``stream_events`` and ``response_events`` read the JSON events of a stream
or of a body. Nothing here knows a provider's dialect: ``reef_client.stream_fold`` folds the events.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from typing import Any

#: The data of the event that ends a Chat Completions stream.
SSE_DONE = "[DONE]"
#: What ``json.loads`` raises for text that it does not read: text that is no JSON, and JSON nested deeper than
#: the reader goes, which is a ``RecursionError`` and no ``ValueError``. A reader of what another process sent
#: catches both, so that such text costs its own content and nothing else.
NOT_JSON = (ValueError, RecursionError)
#: The scanner of ``json.loads``: the value at the start of a text, and where it ends.
SCAN = json.JSONDecoder().raw_decode
#: The characters that decide where an array, an object or a string of JSON text begins and ends, and the line end.
STRUCTURE = re.compile(r'["\\\[\]{}\n]')


class SSEFrameDecoder:
    """Split an arbitrarily chunked Server-Sent Events byte stream into frames without changing a byte.

    Values: a frame is the bytes of one event up to and including the empty
    line that ends it, where a line ends with CR, LF or CRLF as the SSE spec
    allows. ``buffer`` holds the bytes fed since the last frame was returned.
    ``after_line_end`` is true when the last byte of ``buffer`` ends a line;
    ``pending_cr`` is true when that byte is a CR that a following LF extends
    into CRLF; ``pending_frame`` is true when ``buffer`` is a whole frame that
    ends with such a CR, so the next byte decides whether an LF belongs to it.
    All three flags are false while ``buffer`` is empty.
    Purpose: a reader of a live stream feeds each chunk as it arrives and acts
    on each whole frame. The frames that :meth:`feed` returns, followed by the
    bytes that :meth:`finish` returns, are the fed bytes in their order.
    """

    CR = ord("\r")
    LF = ord("\n")
    #: A line-end byte. The bytes between two of them change the state in one step (``feed_run``).
    LINE_END = re.compile(rb"[\r\n]")

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.after_line_end = False
        self.pending_cr = False
        self.pending_frame = False

    def feed(self, chunk: bytes) -> tuple[bytes, ...]:
        """Append ``chunk`` and return the frames that it completed, in order.

        Only a line-end byte can end a frame, so the decoder steps byte by byte through the CR and LF bytes alone, and
        appends each run of other bytes at once: a stream of large events costs one step per line, not per byte.
        """
        frames: list[bytes] = []
        position = 0
        if chunk.__class__ is not bytes:
            # A ``bytearray`` or a ``memoryview``: the frames are ``bytes`` whatever the chunk is.
            chunk = bytes(chunk)
        if self.buffer:
            position = self.feed_steps(chunk, frames, to_frame_end=True)
        if position < len(chunk) and not self.buffer and chunk.find(b"\r", position) < 0:
            # Nearly every chunk of a model stream from here on: it stands at the start of an event, and its lines
            # end with LF alone. Then a frame ends at each empty line, and one search finds it, where the steps
            # take two for each event. What follows the last empty line is an event that has not ended.
            while (end := chunk.find(b"\n\n", position)) >= 0:
                frames.append(chunk[position : end + 2])
                position = end + 2
        if position < len(chunk):
            self.feed_steps(chunk[position:] if position else chunk, frames)
        return tuple(frames)

    def feed_steps(self, chunk: bytes, frames: list[bytes], *, to_frame_end: bool = False) -> int:
        """Append ``chunk`` step by step through its CR and LF bytes, adding to ``frames`` each frame that it ends;
        the number of bytes taken. With ``to_frame_end``, it stops after the byte that leaves the decoder empty,
        which is the end of the event that ``buffer`` held; else it takes the whole chunk."""
        position = 0
        for line_end in self.LINE_END.finditer(chunk):
            if line_end.start() > position:
                self.feed_run(chunk[position : line_end.start()], frames)
            self.feed_line_end(chunk[line_end.start()], frames)
            position = line_end.end()
            if to_frame_end and not self.buffer:
                return position
        if position < len(chunk):
            self.feed_run(chunk[position:], frames)
        return len(chunk)

    def feed_run(self, run: bytes, frames: list[bytes]) -> None:
        """Append ``run``, one or more bytes that are neither CR nor LF, adding to ``frames`` a frame that it ends.

        The first byte of the run ends a frame held back by a trailing CR, because it is not the LF of a CRLF. After
        the run, the last line has text, and no CR waits for an LF.
        """
        if self.pending_frame:
            frames.append(self.take_frame())
        self.buffer += run
        self.pending_cr = False
        self.after_line_end = False

    def feed_line_end(self, value: int, frames: list[bytes]) -> None:
        """Append ``value``, a CR or an LF byte, adding to ``frames`` the frame that it ends, if any."""
        # A CR that ends an empty line may still be the first byte of CRLF.
        # Delay that frame until the following byte makes the choice clear.
        if self.pending_frame:
            if value == self.LF:
                self.buffer.append(value)
                frames.append(self.take_frame())
                return
            frames.append(self.take_frame())

        self.buffer.append(value)
        if self.pending_cr:
            self.pending_cr = False
            if value == self.LF:
                return

        if value == self.CR:
            self.pending_frame = self.after_line_end
            self.after_line_end = True
            self.pending_cr = True
        elif self.after_line_end:
            frames.append(self.take_frame())
        else:
            self.after_line_end = True

    def finalize(self) -> tuple[tuple[bytes, ...], bytes]:
        """End the stream: the frame held back by a trailing CR, if any, and the bytes of an unfinished event.

        The decoder is empty afterwards.
        """
        frames = (bytes(self.buffer),) if self.pending_frame else ()
        remainder = b"" if frames else bytes(self.buffer)
        self.reset()
        return frames, remainder

    def finish(self) -> bytes:
        """Return every byte not already returned, including a final whole frame; the decoder is empty afterwards."""
        frames, remainder = self.finalize()
        return b"".join(frames) + remainder

    def take_frame(self) -> bytes:
        """Return ``buffer`` as one frame and empty the decoder."""
        frame = bytes(self.buffer)
        self.reset()
        return frame

    def reset(self) -> None:
        """Empty ``buffer`` and clear the line-end flags."""
        self.buffer = bytearray()
        self.after_line_end = False
        self.pending_cr = False
        self.pending_frame = False


def frame_data(frame: bytes) -> str:
    """The data of one SSE event ``frame``: the values of its ``data:`` lines, joined by LF.

    Each value loses one leading space. The result is empty when the frame has
    no ``data:`` line. The frame is read as UTF-8 with invalid bytes replaced,
    as the SSE spec reads a stream.
    """
    text = frame.decode("utf-8", errors="replace")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("data:") and text.endswith("\n\n") and text.count("\n") == 2:
        # The frame of nearly every event of a model stream: one ``data:`` line and the empty line.
        return text[6:-2] if text[5:6] == " " else text[5:-2]
    return "\n".join([line[5:].removeprefix(" ") for line in text.split("\n") if line.startswith("data:")])


def spans_its_lines(data: str) -> bool:
    """Whether ``data`` is one array or object by its brackets alone: it starts with a bracket, and the bracket that
    closes that one is its end. Blanks and empty lines around the value do not count, as in ``json.loads``.

    It reads no value, so it answers for text that is nested deeper than ``json.loads`` goes. A bracket in a string
    does not count, and a line end in a string says no: a JSON string holds none, not even after a backslash.
    """
    text = data.strip(" \t\n\r")
    if not text.startswith(("[", "{")):
        return False
    closers: list[str] = []
    in_string = False
    escaped = -1
    for match in STRUCTURE.finditer(text):
        at = match.start()
        character = text[at]
        if character == "\n":
            if in_string:
                return False
        elif at == escaped:
            continue
        elif in_string:
            if character == "\\":
                escaped = at + 1
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif character == "[":
            closers.append("]")
        elif character == "{":
            closers.append("}")
        elif character != "\\":
            if closers.pop() != character:
                return False
            if not closers:
                return at == len(text) - 1
    return False


def frame_payloads(frame: bytes) -> list[str]:
    """The payloads of one SSE event ``frame``: its data, or each line of its data when the data is not one JSON value.

    The data of an event is one JSON value, as the SSE spec reads it. A sender
    that leaves out the empty lines between events puts several values in one
    event, one on each data line, so data of several lines that is not one
    JSON value is read line by line. A payload may be :data:`SSE_DONE` or text
    that is not JSON; the caller decides what it skips.

    One JSON value that ``json.loads`` does not read stays one payload: a line
    inside it is no event. That is a value with an integer of more digits than
    Python converts, which the check reads as text, and a value nested deeper
    than the reader goes, which :func:`spans_its_lines` tells by its brackets.
    """
    data = frame_data(frame)
    if "\n" not in data:
        return [data]
    try:
        # The check needs no number, and Python refuses to convert an integer of very many digits.
        json.loads(data, parse_int=str)
    except ValueError:
        return data.split("\n")
    except RecursionError:
        return [data] if spans_its_lines(data) else data.split("\n")
    return [data]


def stream_events(chunks: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    """The JSON objects in the events of an SSE byte stream, in order, up to the ``[DONE]`` event.

    ``chunks`` are read one at a time, and no chunk is read after the one that
    ends the ``[DONE]`` event, so a sender that keeps the connection open
    after it does not hold the reader. :class:`SSEFrameDecoder` splits the
    chunks into events, and :func:`frame_payloads` reads the payloads of each
    event. A payload that is not JSON, and a value that is not an object, is
    skipped.
    """

    def frames() -> Iterator[bytes]:
        decoder = SSEFrameDecoder()
        for chunk in chunks:
            yield from decoder.feed(chunk)
        yield decoder.finish()

    for frame in frames():
        for value in frame_values(frame):
            if isinstance(value, str):
                return
            yield value


def frame_values(frame: bytes) -> Iterator[dict[str, Any] | str]:
    """What the payloads of one SSE event ``frame`` hold: each JSON object, and :data:`SSE_DONE` for the payload
    that ends a Chat Completions stream.

    A payload that is not JSON, and a value that is not an object, is skipped: a malformed event costs its own
    content, never the stream.
    """
    for payload in frame_payloads(frame):
        if payload == SSE_DONE:
            yield SSE_DONE
            continue
        try:
            # The scanner alone reads a payload that is one JSON value from its first character to its last, as
            # nearly every event is. ``json.loads`` does two more searches around it, for the blanks before and
            # after: it reads the payloads that have them, and says what is wrong with the others.
            value, end = SCAN(payload)
            if end != len(payload):
                value = json.loads(payload)
        except NOT_JSON:
            try:
                value = json.loads(payload)
            except NOT_JSON:
                continue
        if isinstance(value, dict):
            yield value


def response_events(body: str) -> list[dict[str, Any]]:
    """The JSON objects of a provider response body, streamed or not.

    A body that starts with ``{`` is one JSON object: the list holds it, or is
    empty when the body does not parse. Any other body is an SSE stream, read
    by :func:`stream_events`.
    """
    if body.lstrip().startswith("{"):
        try:
            return [json.loads(body)]
        except NOT_JSON:
            return []
    return list(stream_events([body.encode()]))


__all__ = [
    "NOT_JSON",
    "SSE_DONE",
    "SSEFrameDecoder",
    "frame_data",
    "frame_payloads",
    "frame_values",
    "response_events",
    "stream_events",
]

"""Read a run of stream events that differ in one text alone without reading each of them as JSON.

Nearly every event of a model stream is the event before it with another piece of text. ``TextRun`` finds where that
text stands in the bytes of an event, and takes each next event whose other bytes are the same by its text alone. The
fold then gets one event with the texts joined, which folds into the same response.
"""

from __future__ import annotations

import json
import re
from typing import Any

from reef_client.sse_frames import frame_values
from reef_client.stream_fold import text_of_delta

_PLAIN = rb'[^"\\\x00-\x1f]*'
_ESCAPE = (
    rb'\\(?:["\\/bfnrt]|u(?:[0-9abcefABCEF][0-9a-fA-F]|[dD][0-7])[0-9a-fA-F]{2}'
    rb"|u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})"
)
#: The inside of a JSON string, without half of a surrogate pair: next to the other half it would read as one
#: character, and in two events it is two.
TEXT = re.compile(_PLAIN + rb"(?:" + _ESCAPE + _PLAIN + rb")*")
#: The number of a Responses event in its stream, which no fold reads.
SEQUENCE = re.compile(rb'(?<="sequence_number":)( ?)(0|[1-9][0-9]{0,17})(?=[,}])')
NUMBER = re.compile(rb"0|[1-9][0-9]{0,17}")
#: The text that takes the place of an event's own to check that the right one was found.
MARK = "reef-client text"
#: After this many events in a row that no later event was like, a stream is taken to be one without runs.
MAX_UNUSED = 8


class TextRun:
    """The events of one stream that stand between two events of another shape.

    Values: ``head`` is what each event of the run starts with, and ``parts`` what follows it: a pattern, and the
    bytes after what the pattern matches. ``texts`` holds the text of each event that :meth:`take` took, as JSON
    writes it. ``unused`` counts the shapes since the last one that took an event.
    Purpose: ``SSEAccumulator`` gives each event to :meth:`take`. For one that it does not take, it folds
    :meth:`joined` first, then the event, and gives the event to :meth:`start`.
    """

    def __init__(self) -> None:
        self.head = b""
        self.parts: tuple[tuple[re.Pattern[bytes], bytes], ...] = ()
        self.texts: list[bytes] = []
        self.event: dict[str, Any] = {}
        self.place: tuple[dict[str, Any], str] = ({}, "")
        self.unused = 0

    def take(self, frame: bytes) -> bool:
        """Whether ``frame`` is an event of the run, whose text is then kept."""
        if not self.parts or not frame.startswith(self.head):
            return False
        at = len(self.head)
        text = b""
        for pattern, literal in self.parts:
            found = pattern.match(frame, at)
            if found is None or not frame.startswith(literal, found.end()):
                return False
            at = found.end() + len(literal)
            if pattern is TEXT:
                text = found[0]
        if at != len(frame):
            return False
        if not text.isascii():
            try:
                text.decode()
            except UnicodeDecodeError:
                return False  # half a character: joined with the other half it would be one
        self.texts.append(text)
        return True

    def joined(self) -> dict[str, Any] | None:
        """One event for all that :meth:`take` took since the last call, or None for none."""
        if not self.texts:
            return None
        holder, field = self.place
        holder[field] = json.loads(b'"%b"' % b"".join(self.texts))
        self.texts = []
        self.unused = 0
        return self.event

    def start(self, frame: bytes, event: dict[str, Any]) -> None:
        """Take ``event``, the one value of ``frame``, as the first of a run, when it has one text that adds up."""
        self.parts = ()
        if self.unused >= MAX_UNUSED:
            return
        place = text_of_delta(event)
        if place is None:
            return
        self.unused += 1
        holder, field = place
        key = b'"%b":' % field.encode()
        at = frame.find(key)
        if at < 0:
            return
        at += len(key)
        at += frame.startswith(b" ", at)
        found = TEXT.match(frame, at + 1)
        if frame[at : at + 1] != b'"' or found is None or frame[found.end() : found.end() + 1] != b'"':
            return
        head, tail = frame[: at + 1], frame[found.end() :]
        # The same field can stand elsewhere in the event too: only the text that the fold reads will do.
        holder[field] = MARK
        if list(frame_values(head + MARK.encode() + tail)) != [event]:
            return
        self.event, self.place = event, place
        self.head, self.parts = head, ((TEXT, tail),)
        if isinstance(event.get("type"), str) and event["type"].startswith("response."):
            self.leave_out_sequence(head, tail)

    def leave_out_sequence(self, head: bytes, tail: bytes) -> None:
        """Let the events of the run differ in their ``sequence_number`` too."""
        before, after = SEQUENCE.search(head), SEQUENCE.search(tail)
        if before is not None and after is None:
            self.head = head[: before.start(2)]
            self.parts = ((NUMBER, head[before.end(2) :]), (TEXT, tail))
        elif after is not None and before is None:
            self.parts = ((TEXT, tail[: after.start(2)]), (NUMBER, tail[after.end(2) :]))


__all__ = ["TextRun"]

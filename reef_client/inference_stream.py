"""A streamed model call: the events as they arrive, and the answer they add up to (``InferenceStream``).

``ReefClient.inference_stream`` returns one. A harness that streams then needs no provider SDK beside this package:
the events come as the JSON objects that the provider's protocol sends, and the stream ends with the response that
the same call returns without streaming, and with Reef's receipt for a report.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import TracebackType
from typing import Any

from reef_client.errors import ReefClientError
from reef_client.headers import RECEIPT
from reef_client.sse_frames import NOT_JSON, SSEFrameDecoder, frame_values
from reef_client.stream_fold import StreamFold

#: The bytes asked of the connection at once: ``read1`` returns what has arrived, up to this many.
READ_SIZE = 16384


def failure_of(event: dict[str, Any]) -> ReefClientError:
    """The error of an event that says the stream failed, with the status that the event names, or 502."""
    error = event.get("error")
    status = error.get("code") if isinstance(error, dict) else None
    if isinstance(status, bool) or not isinstance(status, int) or not 400 <= status <= 599:
        status = 502
    return ReefClientError(status, json.dumps(event), "application/json")


class InferenceStream:
    """The answer of a streamed model call. Iterate it for the events; it is its own context manager.

    Each item is one event of the stream as a JSON object: a chunk of a chat completion, or an event of the
    Responses or the Anthropic Messages protocol, as the route sends them. The ``[DONE]`` of a chat stream ends the
    iteration and is not an item. An event that says the stream failed (its ``type`` is ``error``, or it has a
    top-level ``error``) raises ``ReefClientError`` with the event as its body, after everything before it was
    given.

    While it is read and after, ``completion`` is the response that the events so far add up to, the one that the
    call returns without streaming (``reef_client.stream_fold.StreamFold``), or None before the first event;
    ``usage`` is the usage that the stream named. ``agent_record_id`` is Reef's receipt, the ID that a report
    references: the stream names it at its end, so read it after the iteration. ``headers`` are the response
    headers, their names in lower case.

    A route can answer a call that asked for a stream with one JSON body. The stream then has no events, and
    ``completion`` is that body.

    The stream is closed when the last event was read, at ``close``, and at the end of a ``with`` block: leave
    the block early, or call ``close``, to stop a call whose answer is no longer wanted. A stream that was read to
    its end leaves its connection for the next call of the client; one that was left early closes it. The client's
    ``timeout_s`` bounds each wait for more of the stream, not the stream as a whole.
    """

    def __init__(self, response: Any, headers: dict[str, str]) -> None:
        self.response = response
        self.headers = headers
        self.decoder = SSEFrameDecoder()
        self.fold = StreamFold()
        self.body: dict[str, Any] | None = None
        #: Whether the stream sent the ``[DONE]`` that ends a chat stream.
        self.done = False
        self.closed = False
        self.events = self.read()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self.events

    def __next__(self) -> dict[str, Any]:
        return next(self.events)

    def __enter__(self) -> InferenceStream:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the connection: an answer that was not read to its end is given up."""
        if not self.closed:
            self.closed = True
            self.response.close()

    def read(self) -> Iterator[dict[str, Any]]:
        try:
            if "text/event-stream" not in self.headers.get("content-type", ""):
                self.read_body()
                return
            while not self.done and not self.closed:
                chunk = self.response.read1(READ_SIZE)
                for frame in self.decoder.feed(chunk) if chunk else (self.decoder.finish(),):
                    yield from self.read_frame(frame)
                if not chunk:
                    break
            if self.done and not self.closed:
                # A chat stream is read up to its ``[DONE]``; the end of the body comes with it and is read here,
                # so the connection is kept for the next call.
                drain = getattr(self.response, "drain", None)
                if drain is not None:
                    drain()
        finally:
            self.close()

    def read_frame(self, frame: bytes) -> Iterator[dict[str, Any]]:
        for value in frame_values(frame):
            if self.done:
                return  # nothing counts after the ``[DONE]``
            if isinstance(value, str):
                self.done = True
                return
            self.fold.add(value)
            if value.get("type") == "error" or value.get("error") is not None:
                raise failure_of(value)
            yield value

    def read_body(self) -> None:
        """Read an answer that is one JSON body, where a stream was asked for."""
        raw = self.response.read()
        try:
            body = json.loads(raw)
        except NOT_JSON:
            body = None
        if not isinstance(body, dict):
            text = raw[:200].decode(errors="replace")
            raise ReefClientError(200, f"the answer is neither a stream nor a JSON object: {text}", "text/plain")
        self.body = body

    @property
    def completion(self) -> dict[str, Any] | None:
        return self.body if self.body is not None else self.fold.response

    @property
    def usage(self) -> dict[str, Any] | None:
        if self.body is not None:
            usage = self.body.get("usage")
            return usage if isinstance(usage, dict) else None
        return self.fold.usage

    @property
    def agent_record_id(self) -> str | None:
        return self.fold.agent_record_id or self.headers.get(RECEIPT)

    def read_all(self) -> dict[str, Any] | None:
        """Read the rest of the stream and return ``completion``: for a caller that wants the answer and not the
        events, from a route that only streams or after the events it wanted."""
        for _ in self.events:
            pass
        return self.completion


__all__ = ["READ_SIZE", "InferenceStream"]

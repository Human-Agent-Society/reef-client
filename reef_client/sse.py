"""Provider SSE helpers, shared by the serve mode and graders.

Two directions, both stdlib-only:

* ``synthesize_sse_events`` re-emits one buffered chat completion as
  ``chat.completion.chunk`` events. Training capture forces non-streaming
  upstream (the complete response is needed for trajectory capture), but
  streaming clients must still receive a protocol-valid stream.
* ``SSEAccumulator`` does the inverse: it consumes the bytes of a live stream
  and rebuilds the buffered response, with Reef's terminal ``agent_record_id``
  receipt, so a passthrough proxy can capture trajectories without delaying
  the client-facing stream. The rules of the fold are the ones of
  ``reef_client.stream_fold.StreamFold``, which Reef applies too.

Both directions carry every field of a message, not a list of known ones: a field that one of them dropped, such
as a reasoning model's ``reasoning``, never reached the agent, which then sent the model a history without it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import Any

from reef_client.sse_frames import SSEFrameDecoder, frame_values
from reef_client.stream_fold import (
    CHOICE_FIELDS,
    CHUNK_FIELDS,
    MESSAGE_EVENTS,
    StreamFold,
    added_up,
    object_of,
    objects,
)
from reef_client.text_runs import TextRun

#: The message fields that carry a model's reasoning text: vLLM writes ``reasoning``, and others ``reasoning_content``.
#: Both directions carry them as they carry any other field; the name stays for callers of 0.4.1.
REASONING_FIELDS = ("reasoning", "reasoning_content")
#: The message fields that ``synthesize_sse_events`` emits by their own rules; it emits every other field as it is.
MESSAGE_FIELDS = ("role", "content", "tool_calls")


def message_events(message: Mapping[str, Any], receipt: str | None) -> Iterator[str]:
    """Emit a buffered Messages reply, with one delta per text or tool input block."""

    def emit(kind: str, **fields: Any) -> str:
        data = json.dumps({"type": kind, **fields})
        return f"event: {kind}\ndata: {data}\n\n"

    start = dict(message)
    blocks = objects(start.pop("content", None))
    stop = {key: start.get(key) for key in ("stop_reason", "stop_sequence")}
    start.update(content=[], stop_reason=None, stop_sequence=None)
    yield emit("message_start", message=start)
    for index, content in enumerate(blocks):
        block = dict(content)
        delta = None
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            delta = {"type": "text_delta", "text": block["text"]}
            block["text"] = ""
        elif block.get("type") in ("tool_use", "server_tool_use") and isinstance(block.get("input"), dict):
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            block["input"] = {}
        yield emit("content_block_start", index=index, content_block=block)
        if delta is not None:
            yield emit("content_block_delta", index=index, delta=delta)
        yield emit("content_block_stop", index=index)
    yield emit("message_delta", delta=stop, usage=message.get("usage", {}))
    metadata = {"reef": {"agent_record_id": receipt}} if receipt is not None else {}
    yield emit("message_stop", **metadata)


def synthesize_sse_events(
    payload: Mapping[str, Any],
    *,
    include_usage: bool = False,
    agent_record_id: str | None = None,
) -> list[str]:
    """Re-emit one buffered chat completion as OpenAI stream events.

    Content and tool calls each arrive as a single delta. Each call carries
    its extra fields and those of its function. Every other field of the
    message that holds a value, such as ``reasoning`` or ``reasoning_content``,
    is a delta of its own before the content, under its own name. Every other
    field of a choice, such as ``logprobs`` or ``token_ids``, rides on the
    choice's closing chunk, and every other field of the completion, such as
    ``prompt_token_ids`` or a private ``training`` block, on a closing chunk of
    its own: ``SSEAccumulator`` rebuilds the whole completion from the stream.
    """
    base = {
        "id": payload.get("id", "chatcmpl-reef-client"),
        "object": "chat.completion.chunk",
        "created": payload.get("created", 0),
        "model": payload.get("model", ""),
    }
    events: list[str] = []

    def emit(**fields: Any) -> None:
        events.append(f"data: {json.dumps({**base, **fields}, ensure_ascii=False)}\n\n")

    def emit_delta(delta: dict[str, Any], index: int) -> None:
        emit(choices=[{"index": index, "delta": delta, "finish_reason": None}])

    # ``objects`` and ``object_of``: an answer that is JSON but not a chat completion, with another value where a
    # completion has a list or an object, gives the events of what it does hold.
    for index, choice in enumerate(objects(payload.get("choices"))):
        message = object_of(choice.get("message"))
        emit_delta({"role": message.get("role", "assistant")}, index)
        # Every field the stream has no rule for, under the upstream's own name: an agent that never receives a
        # reasoning model's thinking cannot send it back, and the model then reads a history of its own empty turns.
        for field, value in message.items():
            if field not in MESSAGE_FIELDS and value is not None and value != "":
                emit_delta({field: value}, index)
        content = message.get("content")
        if content:
            emit_delta({"content": content}, index)
        for call_index, call in enumerate(objects(message.get("tool_calls"))):
            function = object_of(call.get("function"))
            call_delta = {
                **call,
                "index": call_index,
                "id": call.get("id"),
                "type": call.get("type", "function"),
                "function": {**function, "name": function.get("name"), "arguments": function.get("arguments", "")},
            }
            emit_delta({"tool_calls": [call_delta]}, index)
        extra = {field: value for field, value in choice.items() if field not in ("index", "message", "finish_reason")}
        emit(choices=[{"index": index, "delta": {}, "finish_reason": choice.get("finish_reason", "stop"), **extra}])

    rest = {field: value for field, value in payload.items() if field not in CHUNK_FIELDS}
    if rest:
        emit(choices=[], **rest)
    if include_usage and payload.get("usage") is not None:
        emit(choices=[], usage=payload["usage"])
    if agent_record_id is not None:
        emit(choices=[], reef={"agent_record_id": agent_record_id})
    events.append("data: [DONE]\n\n")
    return events


class SSEAccumulator:
    """Rebuild the buffered response of a reply from the bytes of its Server-Sent Events stream.

    Feed raw response bytes as they arrive, then call ``finish``; ``completion`` is then the response that the
    request returns without streaming, in the stream's own dialect (Chat Completions, Responses or Anthropic
    Messages), and ``agent_record_id`` is Reef's receipt from the end of the stream. ``StreamFold`` of
    ``reef_client.stream_fold`` defines the fold. ``done`` is true once the stream sent ``[DONE]``.

    Each JSON event goes through ``_apply_chunk``, so a subclass can change an event before the fold reads it.
    """

    def __init__(self) -> None:
        self.decoder = SSEFrameDecoder()
        self.done = False
        self._fold = StreamFold()
        #: The events that wait to be folded as one. A subclass that reads each event gets each.
        self._run = TextRun() if type(self)._apply_chunk is SSEAccumulator._apply_chunk else None

    @property
    def fold(self) -> StreamFold:
        """The fold of every event so far."""
        event = self._run.joined() if self._run is not None else None
        if event is not None:
            self._fold.add(event)
        return self._fold

    def feed(self, data: bytes) -> None:
        for frame in self.decoder.feed(data):
            self.read_frame(frame)

    def finish(self) -> None:
        """Read the bytes of a last event that no empty line ended, once the response is exhausted."""
        self.read_frame(self.decoder.finish())

    def read_frame(self, frame: bytes) -> None:
        run = self._run
        if run is not None and run.take(frame):
            return
        # A malformed event costs its own content, never the stream (``frame_values``): the relay is mid-flight to
        # the client and the turn is still worth capturing from the events that do parse.
        values = list(frame_values(frame))
        for value in values:
            if isinstance(value, str):
                self.done = True
            else:
                self._apply_chunk(value)
        if run is not None and len(values) == 1 and isinstance(values[0], dict):
            run.start(frame, values[0])

    def _apply_chunk(self, chunk: dict[str, Any]) -> None:
        self.fold.add(chunk)

    @property
    def agent_record_id(self) -> str | None:
        return self.fold.agent_record_id

    @property
    def usage(self) -> dict[str, Any] | None:
        return self.fold.usage

    @property
    def completion(self) -> dict[str, Any] | None:
        """The accumulated response, or None if no event built one yet: a chat completion, an OpenAI response or
        an Anthropic message, as the stream was."""
        return self.fold.response


__all__ = [
    "CHOICE_FIELDS",
    "CHUNK_FIELDS",
    "MESSAGE_EVENTS",
    "MESSAGE_FIELDS",
    "REASONING_FIELDS",
    "SSEAccumulator",
    "added_up",
    "synthesize_sse_events",
]

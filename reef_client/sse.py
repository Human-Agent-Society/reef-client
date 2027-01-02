"""Provider SSE helpers, shared by the serve mode and graders.

Two directions, both stdlib-only:

* ``synthesize_sse_events`` re-emits one buffered chat completion as
  ``chat.completion.chunk`` events, ``response_events`` a Responses reply and
  ``message_events`` a Messages reply as the events of their protocols. Training capture forces non-streaming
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


def named_event(kind: str, fields: Mapping[str, Any]) -> str:
    """One event of a protocol that names its events: Messages and Responses."""
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"


def message_events(message: Mapping[str, Any], receipt: str | None) -> Iterator[str]:
    """Emit a buffered Messages reply: each text, thinking, signature, citation and tool input in one delta, after a
    ``content_block_start`` without it, and every other block whole in its start."""
    start = dict(message)
    blocks = objects(start.pop("content", None))
    stop = {key: start.get(key) for key in ("stop_reason", "stop_sequence")}
    # The SDKs replace these with what ``message_delta`` says, or with null when it does not name them.
    stop.update({key: start[key] for key in ("stop_details", "container") if key in start})
    ending = {"context_management": start.pop("context_management")} if "context_management" in start else {}
    start.update(dict.fromkeys(stop), content=[])
    yield named_event("message_start", {"message": start})
    for index, content in enumerate(blocks):
        block = dict(content)
        kind = block.get("type")
        deltas: list[dict[str, Any]] = []
        for field in {"text": ("text",), "thinking": ("thinking", "signature")}.get(str(kind), ()):
            if isinstance(block.get(field), str):
                if block[field]:
                    deltas.append({"type": f"{field}_delta", field: block[field]})
                block[field] = ""
        if kind == "text" and isinstance(block.get("citations"), list):
            deltas += [{"type": "citations_delta", "citation": citation} for citation in block["citations"]]
            block["citations"] = []
        elif kind in ("tool_use", "server_tool_use") and isinstance(block.get("input"), dict):
            deltas.append({"type": "input_json_delta", "partial_json": json.dumps(block["input"])})
            block["input"] = {}
        yield named_event("content_block_start", {"index": index, "content_block": block})
        for delta in deltas:
            yield named_event("content_block_delta", {"index": index, "delta": delta})
        yield named_event("content_block_stop", {"index": index})
    yield named_event("message_delta", {"delta": stop, "usage": message.get("usage", {}), **ending})
    yield named_event("message_stop", receipt_fields(receipt))


def receipt_fields(receipt: str | None) -> dict[str, Any]:
    """Reef's receipt as the fields of the event that ends a stream."""
    return {"reef": {"agent_record_id": receipt}} if receipt is not None else {}


#: The event that ends the stream of a response with this status; ``response.completed`` for any other status.
RESPONSE_ENDS = {
    "incomplete": "response.incomplete",
    "cancelled": "response.incomplete",
    "failed": "response.failed",
    # A background response, which the request does not wait for.
    "queued": "response.queued",
    "in_progress": "response.in_progress",
}
#: The text field of each item type that streams one, and the name of its events.
ITEM_TEXTS = {
    "function_call": ("arguments", "response.function_call_arguments"),
    "mcp_call": ("arguments", "response.mcp_call_arguments"),
    "custom_tool_call": ("input", "response.custom_tool_call_input"),
}
#: The same for each type of content part, and for the parts of a reasoning item's summary.
PART_TEXTS = {
    "output_text": ("text", "response.output_text"),
    "refusal": ("refusal", "response.refusal"),
    "reasoning_text": ("text", "response.reasoning_text"),
    "summary_text": ("text", "response.reasoning_summary_text"),
}


def response_events(response: Mapping[str, Any], receipt: str | None) -> Iterator[str]:
    """Emit a buffered Responses reply, with one delta per text, refusal, reasoning text or call input.

    An item and a part start without what their later events bring, and end as the reply has them. The last event
    holds the whole reply, and the receipt.
    """
    events = (
        ("response.created", {"response": unfinished_response(response)}),
        *(event for index, item in enumerate(objects(response.get("output"))) for event in item_events(index, item)),
        (RESPONSE_ENDS.get(str(response.get("status")), "response.completed"), {"response": response}),
    )
    last = len(events) - 1
    for number, (kind, fields) in enumerate(events):
        ending = receipt_fields(receipt) if number == last else {}
        yield named_event(kind, {"sequence_number": number, **fields, **ending})


def unfinished_response(response: Mapping[str, Any]) -> dict[str, Any]:
    """``response`` as it was before its first output."""
    start = {**response, "output": []}
    if start.get("status") != "queued":
        start["status"] = "in_progress"
    for field in ("completed_at", "error", "incomplete_details", "usage"):
        if field in start:
            start[field] = None
    return start


def item_events(index: int, item: Mapping[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """The events of the output item at ``index``, by their type and their other fields."""
    start = dict(item)
    if "status" in start:
        start["status"] = "in_progress"
    at = {"output_index": index, "item_id": item.get("id") or item.get("call_id") or ""}
    inner: list[tuple[str, dict[str, Any]]] = []
    if item.get("type") in ("message", "reasoning"):
        for field, part_kind, index_name in (
            ("summary", "response.reasoning_summary_part", "summary_index"),
            ("content", "response.content_part", "content_index"),
        ):
            if isinstance(item.get(field), list):
                start[field] = []
                for part_index, part in enumerate(objects(item[field])):
                    inner += part_events(part_kind, {**at, index_name: part_index}, part)
    elif item.get("type") in ITEM_TEXTS:
        field, name = ITEM_TEXTS[item["type"]]
        if isinstance(item.get(field), str):
            start[field] = ""
            inner += text_events(name, at, field, item[field])
    yield "response.output_item.added", {"output_index": index, "item": start}
    yield from inner
    yield "response.output_item.done", {"output_index": index, "item": item}


def part_events(name: str, at: Mapping[str, Any], part: Mapping[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """The events of one content or summary part, whose own events are ``name`` and whose place is ``at``."""
    start = dict(part)
    inner: list[tuple[str, dict[str, Any]]] = []
    field, text_name = PART_TEXTS.get(str(part.get("type")), ("", ""))
    if isinstance(part.get(field), str):
        start[field] = ""
        extra = {}
        if part["type"] == "output_text":
            extra["logprobs"] = part.get("logprobs") or []
            start.update({key: [] for key in ("annotations", "logprobs") if isinstance(part.get(key), list)})
        inner += text_events(text_name, at, field, part[field], extra)
        if part["type"] == "output_text":
            inner += [
                ("response.output_text.annotation.added", {**at, "annotation_index": number, "annotation": annotation})
                for number, annotation in enumerate(objects(part.get("annotations")))
            ]
    yield f"{name}.added", {**at, "part": start}
    yield from inner
    yield f"{name}.done", {**at, "part": part}


def text_events(
    name: str, at: Mapping[str, Any], field: str, text: str, extra: Mapping[str, Any] | None = None
) -> Iterator[tuple[str, dict[str, Any]]]:
    """The one delta of ``text``, unless it is empty, and its end, which names the text ``field``."""
    if text:
        yield f"{name}.delta", {**at, "delta": text, **(extra or {})}
    yield f"{name}.done", {**at, field: text, **(extra or {})}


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

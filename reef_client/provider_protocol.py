"""The provider wire protocol that Reef and reef-client share: one copy of each rule.

Reef reads and writes provider traffic in the provider's own format: OpenAI
Chat Completions, OpenAI Responses and Anthropic Messages. Reef's proxies,
model clients and recorders, and the capture proxy of reef-client, all apply
the rules of that format from this module:

- :data:`MODEL_CALL_ROUTES` names the routes of a model call, and
  :data:`ANTHROPIC_PATHS` the routes that take Anthropic's own headers.
- :func:`provider_headers` gives the credential and version headers of a provider route.
- :class:`SSEFrameDecoder` splits a Server-Sent Events byte stream into event
  frames without changing a byte, :func:`frame_data` reads one frame's data,
  and :func:`frame_payloads` reads the payloads that the data holds.
- :func:`stream_events` reads the JSON events of an SSE stream as it arrives,
  and :func:`response_events` reads the JSON objects of a body, streamed or not.
- :class:`StreamFold` turns the events of a streamed reply into the response
  object that the request returns without streaming, and keeps the receipt
  that Reef puts at the end of the stream.
- :func:`usage_of` reads the token counts of a response in any dialect.

The module imports only the standard library, so a harness and a model client
can use it without the ``reef`` package.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

#: The routes that make one model call, in each dialect: Chat Completions, Responses and Anthropic Messages.
#: A proxy matches the path of a request without its query: the Anthropic SDK posts ``/v1/messages?beta=true``.
MODEL_CALL_ROUTES = ("/v1/chat/completions", "/v1/responses", "/v1/messages")

#: The Anthropic Messages API version that Reef sends when its client names none.
ANTHROPIC_VERSION = "2023-06-01"

#: Routes that speak the Anthropic Messages API and take its native auth headers.
ANTHROPIC_PATHS = frozenset({"/v1/messages", "/v1/messages/count_tokens"})

#: The Anthropic request headers that a relay passes on from its client: the API version and the beta features.
ANTHROPIC_CLIENT_HEADERS = ("anthropic-version", "anthropic-beta")

#: The data of the event that ends a Chat Completions stream.
SSE_DONE = "[DONE]"

#: The event types of an Anthropic Messages stream.
MESSAGE_EVENTS = frozenset(
    {
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
        "ping",
    }
)
#: The Responses events that end a stream and carry the whole response.
RESPONSES_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed"})
#: The type of a content block that an Anthropic delta builds when the stream sent no ``content_block_start``.
BLOCK_TYPE_OF_DELTA = {"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "tool_use"}
#: The delta fields of a chat chunk that ``StreamFold`` adds up by their own rules; it keeps every other field.
FOLDED_DELTA_FIELDS = ("role", "content", "tool_calls", "reasoning_details")
#: The fields of an Anthropic ``message_delta`` event that ``StreamFold`` reads by their own rules; it sets every other.
MESSAGE_DELTA_FIELDS = ("type", "delta", "usage")
#: The chunk fields that ``StreamFold`` reads by their own rules; it keeps every other one, the last value wins.
CHUNK_FIELDS = ("id", "object", "created", "model", "choices", "usage", "reef")
#: The choice fields that ``StreamFold`` reads by their own rules.
CHOICE_FIELDS = ("index", "delta", "finish_reason")


def provider_headers(path: str, api_key: str | None) -> dict[str, str]:
    """The provider headers for a request on the route ``path``: the credential and the API version.

    An Anthropic route (:data:`ANTHROPIC_PATHS`) gets ``anthropic-version``,
    and the key as ``x-api-key`` when ``api_key`` is not empty. Any other route
    gets the key as a bearer ``Authorization`` header, and no header when
    ``api_key`` is empty.
    """
    if path in ANTHROPIC_PATHS:
        headers = {"x-api-key": api_key} if api_key else {}
        headers["anthropic-version"] = ANTHROPIC_VERSION
        return headers
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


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
        for line_end in self.LINE_END.finditer(chunk):
            if line_end.start() > position:
                self.feed_run(chunk[position : line_end.start()], frames)
            self.feed_line_end(chunk[line_end.start()], frames)
            position = line_end.end()
        if position < len(chunk):
            self.feed_run(chunk[position:], frames)
        return tuple(frames)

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


def frame_payloads(frame: bytes) -> list[str]:
    """The payloads of one SSE event ``frame``: its data, or each line of its data when the data is not one JSON value.

    The data of an event is one JSON value, as the SSE spec reads it. A sender
    that leaves out the empty lines between events puts several values in one
    event, one on each data line, so data of several lines that is not one
    JSON value is read line by line. A payload may be :data:`SSE_DONE` or text
    that is not JSON; the caller decides what it skips.
    """
    data = frame_data(frame)
    if "\n" not in data:
        return [data]
    try:
        json.loads(data)
    except json.JSONDecodeError:
        return data.split("\n")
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
            value = json.loads(payload)
        except json.JSONDecodeError:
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
        except json.JSONDecodeError:
            return []
    return list(stream_events([body.encode()]))


class StreamedField(ABC):
    """The value so far of one field that a stream sends in parts.

    Values: :meth:`add` takes the values of the field in order, and :attr:`value` is what they make together, by the
    rule of the subclass. A later :meth:`add` does not change a value that was read before.
    Purpose: :class:`StreamFold` keeps one for each field that adds up. :meth:`add` copies only what is new, so a
    reply of many chunks costs time in proportion to its length.
    """

    @abstractmethod
    def add(self, value: Any) -> None:
        """Add the next value of the field. The caller's ``value`` does not change."""

    @property
    @abstractmethod
    def value(self) -> Any:
        """What the values make together."""


class FieldSum(StreamedField):
    """A field without a rule of its own: text and lists add up, and any other value replaces the one before.

    Values: text adds up with text, and a list with a list. Any other pair keeps the later value only.
    :attr:`value` is None before the first one.
    Purpose: a fold keeps a field that it has no rule for as the stream sent it.
    """

    def __init__(self) -> None:
        #: ``str`` or ``list`` when ``parts`` holds text fragments or list items; None when it holds one other value.
        self.kind: type | None = None
        self.parts: list[Any] = [None]

    def add(self, value: Any) -> None:
        if isinstance(value, str):
            if self.kind is not str:
                self.kind, self.parts = str, []
            self.parts.append(value)
        elif isinstance(value, list):
            if self.kind is not list:
                self.kind, self.parts = list, []
            self.parts.extend(value)
        else:
            self.kind, self.parts = None, [value]

    @property
    def value(self) -> Any:
        if self.kind is str:
            return "".join(self.parts)
        if self.kind is list:
            return list(self.parts)
        return self.parts[0]


class LogprobsSum(StreamedField):
    """The ``logprobs`` of a streamed choice.

    Values: while each value is an object with a ``content`` list, the lists add up and each other key keeps its last
    value. A value without such a list, or the first one with it, replaces what was there, by the rule of
    :class:`FieldSum`.
    Purpose: a choice of a :class:`StreamFold` keeps its ``logprobs`` in one.
    """

    def __init__(self) -> None:
        #: The last value of each key, and the sum of the ``content`` lists, or None while the value is ``other``.
        self.fields: dict[str, Any] = {}
        self.content: FieldSum | None = None
        #: The sum of the values without a ``content`` list since the last one with it.
        self.other = FieldSum()

    def add(self, value: Any) -> None:
        if isinstance(value, dict) and isinstance(value.get("content"), list):
            if self.content is None:
                self.fields, self.content, self.other = {}, FieldSum(), FieldSum()
            self.fields.update(value)
            self.content.add(value["content"])
        else:
            self.content = None
            self.other.add(value)

    @property
    def value(self) -> Any:
        if self.content is None:
            return self.other.value
        return {**self.fields, "content": self.content.value}


def added_up(kept: Any, value: Any) -> Any:
    """``value`` added to ``kept``, the value so far of one field of a stream, by the rule of :class:`FieldSum`."""
    total = FieldSum()
    total.add(kept)
    total.add(value)
    return total.value


def add_to_field(fields: dict[str, Any], name: str, value: Any) -> None:
    """Add ``value`` to the field ``name`` of ``fields``. The field is a :class:`StreamedField` from then on: the one
    that it was, or a :class:`FieldSum` that starts with the value that it had."""
    total = fields.get(name)
    if not isinstance(total, StreamedField):
        kept, total = total, FieldSum()
        total.add(kept)
        fields[name] = total
    total.add(value)


def summed_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """``fields`` with the value of each :class:`StreamedField` in its place."""
    return {name: value.value if isinstance(value, StreamedField) else value for name, value in fields.items()}


class ReasoningDetails:
    """The ``reasoning_details`` of a streamed message: its fragments joined by index (or id).

    Values: ``details`` holds the joined details in the order of their first fragment. A detail that joined text is a
    dict with a :class:`FieldSum` for that text, so read the details from :attr:`value`. The ``text``, ``summary``,
    ``signature`` and ``data`` of the fragments of one detail add up. Each other field keeps its last value, and a
    null replaces no value. A fragment without an index and an id, or one that is not an object, stays a detail of
    its own.
    Purpose: a choice of a :class:`StreamFold` keeps its details in one, and :func:`merge_reasoning_details` joins two
    lists with it.
    """

    def __init__(self, details: Sequence[Any] = ()) -> None:
        self.details: list[Any] = [dict(detail) if isinstance(detail, Mapping) else detail for detail in details]

    def add(self, fragments: Sequence[Any]) -> None:
        """Join ``fragments``, the ``reasoning_details`` of one delta."""
        for fragment in fragments:
            if not isinstance(fragment, Mapping):
                self.details.append(fragment)
                continue
            key = "index" if fragment.get("index") is not None else "id" if fragment.get("id") is not None else None
            target = None
            if key is not None:
                target = next(
                    (item for item in self.details if isinstance(item, dict) and item.get(key) == fragment[key]), None
                )
            if target is None:
                self.details.append(dict(fragment))
                continue
            for name, value in fragment.items():
                if value is None and target.get(name) is not None:
                    continue
                if name in ("text", "summary", "signature", "data") and isinstance(value, str):
                    add_to_field(target, name, value)
                else:
                    target[name] = value

    @property
    def value(self) -> list[Any]:
        """The joined details."""
        return [summed_fields(detail) if isinstance(detail, dict) else detail for detail in self.details]


def merge_reasoning_details(details: list[Any], fragments: Sequence[Any]) -> None:
    """Join provider detail fragments into the list ``details`` by index or id (:class:`ReasoningDetails`). The list
    then holds new dicts, so the ones that it held before do not change."""
    joined = ReasoningDetails(details)
    joined.add(fragments)
    details[:] = joined.value


class StreamFold:
    """The response that the JSON events of one streamed reply fold into, in the reply's own dialect.

    Values: :meth:`add` takes the events of one reply in order, as
    :func:`stream_events` reads them. :attr:`response` is then the response
    object that the request returns without streaming, or None while no event
    builds one. :attr:`agent_record_id` is the receipt that Reef puts in the
    ``reef`` object of an event at the end of the stream: a metadata chunk
    before ``[DONE]``, ``message_stop``, or the Responses terminal event.
    Purpose: every reader that keeps a streamed reply (Reef's model clients
    and recorders, the capture proxy of reef-client) folds it by these rules.

    The fold keeps every field that the stream carries, not a list of known
    ones: a field that a fold drops, such as a reasoning model's ``reasoning``,
    never reaches the agent, which then sends the model a history without it.

    - **Chat Completions chunks.** Content and tool-call arguments add up by
      choice index and tool-call index. ``reasoning_details`` fragments join by
      their index or id (:class:`ReasoningDetails`). Every other delta
      field keeps its own name: text adds up, another value replaces the one
      before it. Each other field of a choice adds up the same way, lists too
      (``token_ids``), and ``logprobs.content`` adds up. Each other field of a
      chunk keeps its last value.
    - **OpenAI Responses events.** The response of the terminal event
      (``response.completed``, ``response.incomplete`` or ``response.failed``).
      A stream without one gives the last response object that it sent, with
      the output items that finished and, when no item is an assistant
      message, a message with the text deltas.
    - **Anthropic Messages events.** ``message_start`` gives the message. Each
      content block adds up its deltas. The ``input_json_delta`` text of a
      tool block becomes its ``input``; text that does not parse stays as the
      block's ``partial_json``, without an ``input``. ``message_delta`` sets
      the fields of its delta, adds its ``usage`` and sets each other field.
    - **Error events.** An event is an error event when its ``type`` is
      ``error`` (Anthropic Messages, OpenAI Responses) or it has a top-level
      ``error`` that is not null (the error chunk of a chat stream, which
      vLLM and SGLang send on every route). The fold keeps the last one. An
      event of type ``error`` folds nothing else. A chat chunk with an
      ``error`` still folds as a chunk, so that its ``choices`` and
      ``usage``, such as OpenRouter's ``finish_reason`` ``error``, stay. The
      response of a stream that gave nothing else is the error event. Any
      other response gets the top-level field ``error``: the ``error`` of
      the event, or, when it has none, the event's fields other than
      ``type``. A reader that sees ``error`` knows that the stream failed,
      even after its terminal event.
    """

    def __init__(self) -> None:
        self.agent_record_id: str | None = None
        self.error: dict[str, Any] | None = None
        # Chat Completions
        self.id = ""
        self.model = ""
        self.created = 0
        self.usage: dict[str, Any] | None = None
        self.extra: dict[str, Any] = {}
        #: Each choice by index. A field that adds up is a ``StreamedField`` in its ``fields`` and ``choice``.
        self.choices: dict[int, dict[str, Any]] = {}
        # Responses
        self.terminal_response: dict[str, Any] | None = None
        self.last_response: dict[str, Any] | None = None
        self.output_items: dict[int, dict[str, Any]] = {}
        self.output_text: list[str] = []
        # Anthropic Messages
        self.message: dict[str, Any] | None = None
        #: Each content block by index, with a ``StreamedField`` for a field that got a delta.
        self.blocks: dict[int, dict[str, Any]] = {}
        self.partial_json: dict[int, list[str]] = {}

    def add(self, event: Mapping[str, Any]) -> None:
        """Fold one event of the reply."""
        reef = event.get("reef")
        if isinstance(reef, Mapping) and isinstance(reef.get("agent_record_id"), str):
            self.agent_record_id = reef["agent_record_id"]
        kind = event.get("type")
        if kind == "error" or event.get("error") is not None:
            self.error = dict(event)
        if kind == "error":
            return
        if isinstance(kind, str) and kind.startswith("response."):
            self.add_responses_event(kind, event)
        elif kind in MESSAGE_EVENTS:
            self.add_message_event(kind, event)
        else:
            self.add_chat_chunk(event)

    def add_chat_chunk(self, chunk: Mapping[str, Any]) -> None:
        """Fold one ``chat.completion.chunk``."""
        self.id = chunk.get("id") or self.id
        self.model = chunk.get("model") or self.model
        self.created = chunk.get("created") or self.created
        if chunk.get("usage") is not None:
            self.usage = chunk["usage"]
        for field, value in chunk.items():
            if field not in CHUNK_FIELDS and value is not None:
                self.extra[field] = value
        for choice in chunk.get("choices") or []:
            index = choice.get("index", 0)
            slot = self.choices.setdefault(
                index,
                {
                    "role": None,
                    "content": [],
                    "tool_calls": {},
                    "reasoning_details": ReasoningDetails(),
                    "finish_reason": None,
                    "fields": {},
                    "choice": {},
                },
            )
            delta = choice.get("delta") or {}
            if delta.get("role"):
                slot["role"] = delta["role"]
            if isinstance(delta.get("content"), str):
                slot["content"].append(delta["content"])
            if isinstance(delta.get("reasoning_details"), list):
                slot["reasoning_details"].add(delta["reasoning_details"])
            for field, value in delta.items():
                if field in FOLDED_DELTA_FIELDS or value is None:
                    continue
                if value != "" or field in slot["fields"]:
                    add_to_field(slot["fields"], field, value)
            for field, value in choice.items():
                if field in CHOICE_FIELDS or value is None:
                    continue
                if field == "logprobs" and field not in slot["choice"]:
                    slot["choice"][field] = LogprobsSum()
                add_to_field(slot["choice"], field, value)
            for call in delta.get("tool_calls") or []:
                call_slot = slot["tool_calls"].setdefault(
                    call.get("index", 0), {"id": None, "type": None, "name": [], "arguments": []}
                )
                if call.get("id"):
                    call_slot["id"] = call["id"]
                if call.get("type"):
                    call_slot["type"] = call["type"]
                function = call.get("function") or {}
                if function.get("name"):
                    call_slot["name"].append(function["name"])
                if function.get("arguments"):
                    call_slot["arguments"].append(function["arguments"])
            if choice.get("finish_reason"):
                slot["finish_reason"] = choice["finish_reason"]

    def add_responses_event(self, kind: str, event: Mapping[str, Any]) -> None:
        """Fold one OpenAI Responses event."""
        if isinstance(event.get("response"), dict):
            if kind in RESPONSES_TERMINAL_EVENTS:
                self.terminal_response = event["response"]
            else:
                self.last_response = event["response"]
        elif kind == "response.output_text.delta" and isinstance(event.get("delta"), str):
            self.output_text.append(event["delta"])
        elif kind == "response.output_item.done" and isinstance(event.get("item"), dict):
            self.output_items[event.get("output_index", len(self.output_items))] = event["item"]

    def add_message_event(self, kind: str, event: Mapping[str, Any]) -> None:
        """Fold one Anthropic Messages event."""
        if kind == "message_start" and isinstance(event.get("message"), dict):
            self.message = dict(event["message"])
            for index, block in enumerate(self.message.get("content") or []):
                if isinstance(block, dict):
                    self.blocks[index] = dict(block)
            return
        if kind == "message_delta":
            message: dict[str, Any] = (
                self.message if self.message is not None else {"type": "message", "role": "assistant"}
            )
            self.message = message
            if isinstance(event.get("delta"), dict):
                message.update(event["delta"])
            if isinstance(event.get("usage"), dict):
                kept = message.get("usage")
                message["usage"] = {**(kept if isinstance(kept, dict) else {}), **event["usage"]}
            message.update(
                {
                    field: value
                    for field, value in event.items()
                    if field not in MESSAGE_DELTA_FIELDS and value is not None
                }
            )
            return
        index = event.get("index", 0)
        if not isinstance(index, int):
            return
        if kind == "content_block_start" and isinstance(event.get("content_block"), dict):
            self.blocks[index] = dict(event["content_block"])
        elif kind == "content_block_delta" and isinstance(event.get("delta"), dict):
            delta = event["delta"]
            block = self.blocks.setdefault(index, {"type": BLOCK_TYPE_OF_DELTA.get(delta.get("type"), "text")})
            for field, value in delta.items():
                if field == "type" or value is None:
                    continue
                if field == "partial_json" and isinstance(value, str):
                    self.partial_json.setdefault(index, []).append(value)
                elif field == "citation":
                    add_to_field(block, "citations", [value])
                else:
                    add_to_field(block, field, value)
        elif kind == "content_block_stop" and index in self.partial_json:
            self.finish_tool_input(index)

    def finish_tool_input(self, index: int) -> None:
        """Set the ``input`` of tool block ``index`` from its ``input_json_delta`` text (:meth:`with_tool_input`)."""
        self.blocks[index] = self.with_tool_input(self.blocks[index], self.partial_json.pop(index))

    @staticmethod
    def with_tool_input(block: Mapping[str, Any], parts: Sequence[str]) -> dict[str, Any]:
        """A copy of the tool block ``block`` with the ``input`` that the ``input_json_delta`` texts ``parts`` hold.

        Text that does not parse, such as the arguments of an interrupted
        stream, stays as the block's ``partial_json``, and the block loses the
        empty ``input`` placeholder of its ``content_block_start``.
        """
        text = "".join(parts)
        block = dict(block)
        try:
            block["input"] = json.loads(text) if text else {}
        except json.JSONDecodeError:
            block.pop("input", None)
            block["partial_json"] = text
        return block

    @property
    def response(self) -> dict[str, Any] | None:
        """The folded response, in the dialect of the events; None while no event builds one. After an error
        event, a response that the other events build carries the error as its top-level ``error``."""
        folded = self.folded_response()
        if folded is None or self.error is None or folded is self.error:
            return folded
        error = self.error.get("error")
        if error is None:
            error = {field: value for field, value in self.error.items() if field != "type"}
        return {**folded, "error": error}

    def folded_response(self) -> dict[str, Any] | None:
        """The response that the events other than error events build, or the last error event when they build
        none; None when no event arrived."""
        if self.terminal_response is not None:
            return self.terminal_response
        if self.last_response is not None or self.output_items or self.output_text:
            items = [self.output_items[index] for index in sorted(self.output_items)]
            if self.output_text and not any(
                item.get("type") == "message" and item.get("role") == "assistant" for item in items
            ):
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "".join(self.output_text)}],
                    }
                )
            base = self.last_response if self.last_response is not None else {"object": "response"}
            return {**base, "status": base.get("status", "incomplete"), "output": items}
        if self.message is not None or self.blocks:
            # The text of an unfinished tool block stays in the fold, so that a read does not cut its input in two.
            blocks = dict(self.blocks)
            for index, parts in self.partial_json.items():
                blocks[index] = self.with_tool_input(blocks[index], parts)
            base = self.message if self.message is not None else {"type": "message", "role": "assistant"}
            return {**base, "content": [summed_fields(blocks[index]) for index in sorted(blocks)]}
        if not self.choices and self.usage is None:
            return self.error
        choices = []
        for index in sorted(self.choices):
            slot = self.choices[index]
            message: dict[str, Any] = {"role": slot["role"] or "assistant", "content": "".join(slot["content"])}
            message.update({field: value for field, value in summed_fields(slot["fields"]).items() if value != ""})
            if slot["reasoning_details"].details:
                message["reasoning_details"] = slot["reasoning_details"].value
            if slot["tool_calls"]:
                message["tool_calls"] = [
                    {
                        "id": call_slot["id"],
                        "type": call_slot["type"] or "function",
                        "function": {"name": "".join(call_slot["name"]), "arguments": "".join(call_slot["arguments"])},
                    }
                    for _, call_slot in sorted(slot["tool_calls"].items())
                ]
            choices.append(
                {
                    "index": index,
                    "message": message,
                    "finish_reason": slot["finish_reason"],
                    **summed_fields(slot["choice"]),
                }
            )
        completion: dict[str, Any] = {
            **self.extra,
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        }
        if self.usage is not None:
            completion["usage"] = self.usage
        return completion


def fold_stream(events: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The response that the events of one streamed reply fold into (:class:`StreamFold`)."""
    fold = StreamFold()
    for event in events:
        fold.add(event)
    return fold.response


def usage_of(response: object) -> dict[str, int] | None:
    """The tokens a response reports, as ``{"input_tokens", "output_tokens"}``
    whatever the dialect (Chat Completions counts ``prompt_tokens`` /
    ``completion_tokens``; Messages and Responses count ``input_tokens`` /
    ``output_tokens``); None when the response carries no usage.
    """

    usage = response.get("usage") if isinstance(response, Mapping) else None
    if not isinstance(usage, Mapping):
        return None

    def count(*keys: str) -> int | None:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
        return None

    inputs = count("input_tokens", "prompt_tokens")
    outputs = count("output_tokens", "completion_tokens")
    if inputs is None and outputs is None:
        return None
    return {"input_tokens": inputs or 0, "output_tokens": outputs or 0}


__all__ = [
    "ANTHROPIC_CLIENT_HEADERS",
    "ANTHROPIC_PATHS",
    "ANTHROPIC_VERSION",
    "MODEL_CALL_ROUTES",
    "SSE_DONE",
    "SSEFrameDecoder",
    "StreamFold",
    "fold_stream",
    "frame_data",
    "frame_payloads",
    "frame_values",
    "merge_reasoning_details",
    "provider_headers",
    "response_events",
    "stream_events",
    "usage_of",
]

"""Fold the JSON events of one streamed reply into the response that the request returns without streaming.

``StreamFold`` reads Chat Completions chunks, OpenAI Responses events and Anthropic Messages events, and keeps
Reef's receipt from the end of the stream. It reads events, not bytes: ``reef_client.sse_frames`` reads a stream
into events.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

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
#: The three tuples above as sets, for the fold, which asks of each field of each token whether it is in one.
_FOLDED_DELTA_FIELDS = frozenset(FOLDED_DELTA_FIELDS)
_CHUNK_FIELDS = frozenset(CHUNK_FIELDS)
_CHOICE_FIELDS = frozenset(CHOICE_FIELDS)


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


#: The text fields of an object that a delta sends in parts, which add up: the JSON text of a call's ``arguments``, a
#: spoken ``transcript`` and the base64 ``data`` of audio. Each other field of such an object keeps its last value.
_OBJECT_TEXT_FIELDS = frozenset({"arguments", "transcript", "data"})


class ObjectSum(StreamedField):
    """A delta field whose value may be an object that the stream sends in parts, such as ``audio``.

    Values: while each value is an object, its fields add up. A text field named in ``_OBJECT_TEXT_FIELDS`` adds up
    with the text before it. Each other field keeps its last value, and a null replaces no value. Any other value
    replaces the object, and otherwise it adds up by the rule of :class:`FieldSum`.
    Purpose: :class:`StreamFold` keeps each delta field outside ``FOLDED_DELTA_FIELDS`` in one, so that the parts of an
    object are not lost to the last fragment.
    """

    text_fields = _OBJECT_TEXT_FIELDS

    def __init__(self) -> None:
        #: The fields of the object so far, or None while the last value was not an object.
        self.fields: dict[str, Any] | None = None
        #: The sum of the values that were not objects since the last object.
        self.other = FieldSum()

    def add(self, value: Any) -> None:
        if isinstance(value, Mapping):
            if self.fields is None:
                self.fields = {}
            for name, part in value.items():
                if part is None and self.fields.get(name) is not None:
                    continue
                if name in self.text_fields and isinstance(part, str):
                    add_to_field(self.fields, name, part)
                else:
                    self.fields[name] = part
        else:
            if self.fields is not None:
                self.fields, self.other = None, FieldSum()
            self.other.add(value)

    @property
    def value(self) -> Any:
        if self.fields is None:
            return self.other.value
        return summed_fields(self.fields)


class FunctionCallSum(ObjectSum):
    """A legacy function call streams its name in pieces too, like a tool call."""

    text_fields = frozenset({"name", "arguments"})


#: The lists of a choice's ``logprobs`` that a stream sends in pieces: the tokens of the content, and those of a refusal.
LOGPROB_LISTS = ("content", "refusal")


class LogprobsSum(StreamedField):
    """The ``logprobs`` of a streamed choice.

    Values: while each value is an object with a list under one of ``LOGPROB_LISTS``, each of those lists adds up
    and each other key keeps its last value; a null where a list has added up leaves the list. A value without such
    a list, or the first one with it, replaces what was there, by the rule of :class:`FieldSum`.
    Purpose: a choice of a :class:`StreamFold` keeps its ``logprobs`` in one.
    """

    def __init__(self) -> None:
        #: The last value of each key, and the sum of each list, or None while the value is ``other``.
        self.fields: dict[str, Any] = {}
        self.lists: dict[str, FieldSum] | None = None
        #: The sum of the values without a list since the last one with it.
        self.other = FieldSum()

    def add(self, value: Any) -> None:
        if isinstance(value, dict) and any(isinstance(value.get(name), list) for name in LOGPROB_LISTS):
            if self.lists is None:
                self.fields, self.lists, self.other = {}, {}, FieldSum()
            self.fields.update(value)
            for name in LOGPROB_LISTS:
                if isinstance(value.get(name), list):
                    self.lists.setdefault(name, FieldSum()).add(value[name])
        else:
            self.lists = None
            self.other.add(value)

    @property
    def value(self) -> Any:
        if self.lists is None:
            return self.other.value
        return {**self.fields, **{name: total.value for name, total in self.lists.items()}}


def added_up(kept: Any, value: Any) -> Any:
    """``value`` added to ``kept``, the value so far of one field of a stream, by the rule of :class:`FieldSum`."""
    total = FieldSum()
    total.add(kept)
    total.add(value)
    return total.value


def add_to_field(fields: dict[str, Any], name: str, value: Any, kind: type[StreamedField] = FieldSum) -> None:
    """Add ``value`` to the field ``name`` of ``fields``. The field is a :class:`StreamedField` from then on: the one
    that it was, or a ``kind`` (:class:`FieldSum` by default) that starts with the value that it had."""
    total = fields.get(name)
    if not isinstance(total, StreamedField):
        kept, total = total, kind()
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


#: The one field of an Anthropic delta that holds its text, by the type of the delta.
TEXT_OF_DELTA = {"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "partial_json"}


def text_of_delta(event: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """The one text that ``event`` adds to a reply, as the object and the name of its field, or None.

    With a place, :class:`StreamFold` makes the same response of two events that differ in this text alone as of one
    with the two texts joined: the fold adds the text up, and sets every other field of the event to the value that
    it has already. The answer is None for an event of which that is not sure.
    """
    kind = event.get("type")
    if event.get("error") is not None:
        return None
    if isinstance(kind, str):
        delta = event.get("delta")
        if kind == "content_block_delta" and isinstance(delta, dict) and len(delta) == 2:
            name = TEXT_OF_DELTA.get(delta["type"]) if isinstance(delta.get("type"), str) else None
            return (delta, name) if name is not None and isinstance(delta.get(name), str) else None
        if kind.startswith("response.") and kind.endswith(".delta") and isinstance(delta, str):
            return None if "response" in event else (event, "delta")
        return None
    choices = event.get("choices")
    if kind is not None or not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    delta = choice.get("delta")
    if not isinstance(delta, dict) or any(
        value is not None and field not in _CHOICE_FIELDS for field, value in choice.items()
    ):
        return None
    # A text that is empty adds nothing, however often it comes, so one that is not empty is the text of the event.
    places: list[tuple[dict[str, Any], str]] = []
    for field, value in delta.items():
        if value is None or field == "role":
            continue
        if field == "tool_calls" and isinstance(value, list):
            if not value:
                continue
            call = value[0]
            function = call.get("function") if isinstance(call, dict) else None
            if len(value) > 1 or not isinstance(function, dict) or function.get("name"):
                return None
            places.append((function, "arguments"))
        else:
            places.append((delta, field))
    if any(not isinstance(holder.get(field), str) for holder, field in places):
        return None
    filled = [place for place in places if place[0][place[1]]] or places
    return filled[0] if len(filled) == 1 else None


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

    - **Chat Completions chunks.** Content, tool names and arguments add up by
      choice index and tool-call index. Content that a stream sends as lists
      of parts is a list (:func:`joined_content`). Extra fields of a tool call and its
      function keep their last values. ``reasoning_details`` fragments join by
      their index or id (:class:`ReasoningDetails`). Every other delta
      field keeps its own name. Text and lists add up. Objects keep the
      last non-null value of each field, except that audio data and
      transcripts, arguments and legacy function names add up as text.
      For other choice fields, text and lists (such as ``token_ids``) add up,
      as do the lists of ``logprobs``. Other values and extra chunk fields
      keep their last value.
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
        self.choices: dict[int | float | str, dict[str, Any]] = {}
        # Responses
        self.terminal_response: dict[str, Any] | None = None
        self.last_response: dict[str, Any] | None = None
        self.output_items: dict[int | float | str, dict[str, Any]] = {}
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
        if not isinstance(kind, str):
            kind = None  # no type that this fold knows: the event is read as a chat chunk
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
            if field not in _CHUNK_FIELDS and value is not None:
                self.extra[field] = value
        # This loop runs for each token of a reply. A chunk as its dialect has it passes each check below by the
        # class of its value alone; ``objects``, ``object_of`` and ``index_of`` say what the checks are for.
        choices = chunk.get("choices")
        for choice in choices if choices.__class__ is list else items_of(choices):
            if choice.__class__ is not dict and not isinstance(choice, Mapping):
                continue
            index = choice.get("index", 0)
            if index.__class__ is not int:
                index = index_of(choice)
            # Not ``setdefault``: that would make the new choice below for every token, to drop it again.
            slot = self.choices.get(index)
            if slot is None:
                slot = self.choices[index] = {
                    "role": None,
                    "content": [],
                    "tool_calls": {},
                    "reasoning_details": ReasoningDetails(),
                    "finish_reason": None,
                    "fields": {},
                    "choice": {},
                }
            delta = choice.get("delta")
            if delta.__class__ is not dict:
                delta = object_of(delta)
            if delta.get("role"):
                slot["role"] = delta["role"]
            if isinstance(delta.get("content"), (str, list)):
                slot["content"].append(delta["content"])
            if isinstance(delta.get("reasoning_details"), list):
                slot["reasoning_details"].add(delta["reasoning_details"])
            for field, value in delta.items():
                if field in _FOLDED_DELTA_FIELDS or value is None:
                    continue
                if value != "" or field in slot["fields"]:
                    kind = FunctionCallSum if field == "function_call" else ObjectSum
                    add_to_field(slot["fields"], field, value, kind)
            for field, value in choice.items():
                if field in _CHOICE_FIELDS or value is None:
                    continue
                if field == "logprobs" and field not in slot["choice"]:
                    slot["choice"][field] = LogprobsSum()
                add_to_field(slot["choice"], field, value)
            calls = delta.get("tool_calls")
            for call in calls if calls.__class__ is list else items_of(calls):
                if call.__class__ is not dict and not isinstance(call, Mapping):
                    continue
                index = call.get("index", 0)
                if index.__class__ is not int:
                    index = index_of(call)
                call_slot = slot["tool_calls"].get(index)
                if call_slot is not None and call_slot["id"]:
                    call_id = call.get("id")
                    if isinstance(call_id, str) and call_id and call_id != call_slot["id"]:
                        # A provider may reuse one index for parallel calls. The original slot still
                        # takes deltas without an id. A pair cannot collide with a later explicit index.
                        index = (index, call_id)
                        call_slot = slot["tool_calls"].get(index)
                if call_slot is None:
                    call_slot = slot["tool_calls"][index] = {
                        "id": None,
                        "type": None,
                        "name": [],
                        "arguments": [],
                        "fields": {},
                        "function_fields": {},
                    }
                if call.get("id"):
                    call_slot["id"] = call["id"]
                if call.get("type"):
                    call_slot["type"] = call["type"]
                for field, value in call.items():
                    if field not in ("index", "id", "type", "function"):
                        call_slot["fields"][field] = value
                function = call.get("function")
                if function.__class__ is not dict:
                    function = object_of(function)
                for field, value in function.items():
                    if field not in ("name", "arguments"):
                        call_slot["function_fields"][field] = value
                # The name and the arguments are text that adds up: a value of another type is no part of it.
                name = function.get("name")
                if name and isinstance(name, str):
                    call_slot["name"].append(name)
                arguments = function.get("arguments")
                if arguments:
                    if isinstance(arguments, str):
                        call_slot["arguments"].append(arguments)
                    elif isinstance(arguments, Mapping):
                        # Arguments sent as an object, where the dialect has its JSON text: the text of that object.
                        call_slot["arguments"].append(json.dumps(arguments))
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
            self.output_items[index_of(event, "output_index", len(self.output_items))] = event["item"]

    def add_message_event(self, kind: str, event: Mapping[str, Any]) -> None:
        """Fold one Anthropic Messages event."""
        if kind == "message_start" and isinstance(event.get("message"), dict):
            self.message = dict(event["message"])
            content = self.message.get("content")
            for index, block in enumerate(items_of(content)):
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
                # The counts of a ``message_delta`` are totals, so each replaces the one before. One that is null
                # is one that the event does not give: the count of ``message_start`` stays.
                kept = message.get("usage")
                given = {name: count for name, count in event["usage"].items() if count is not None}
                message["usage"] = {**(kept if isinstance(kept, dict) else {}), **given}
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
            block = self.blocks.get(index)
            if block is None:
                # A delta for a block that no ``content_block_start`` opened: the delta's type says what it builds.
                delta_type = delta.get("type")
                block_type = BLOCK_TYPE_OF_DELTA.get(delta_type, "text") if isinstance(delta_type, str) else "text"
                block = self.blocks[index] = {"type": block_type}
            replaces = delta.get("type") == "signature_delta"
            for field, value in delta.items():
                if field == "type" or value is None:
                    continue
                if field == "partial_json" and isinstance(value, str):
                    self.partial_json.setdefault(index, []).append(value)
                elif field == "citation":
                    add_to_field(block, "citations", [value])
                elif replaces:
                    # The signature of a thinking block comes whole, and a later one is the signature: Anthropic's
                    # own accumulator sets it, where it adds the text of every other delta.
                    block[field] = value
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
        except (ValueError, RecursionError):  # not JSON, or nested deeper than the reader goes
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
            items = [self.output_items[index] for index in in_order(self.output_items)]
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
            return {**base, "content": [summed_fields(blocks[index]) for index in in_order(blocks)]}
        if not self.choices and self.usage is None:
            return self.error
        choices = []
        for index in in_order(self.choices):
            slot = self.choices[index]
            message: dict[str, Any] = {"role": slot["role"] or "assistant", "content": joined_content(slot["content"])}
            message.update({field: value for field, value in summed_fields(slot["fields"]).items() if value != ""})
            if slot["reasoning_details"].details:
                message["reasoning_details"] = slot["reasoning_details"].value
            calls = slot["tool_calls"]
            if calls:
                message["tool_calls"] = [
                    {
                        "id": call_slot["id"],
                        "type": call_slot["type"] or "function",
                        "function": {
                            "name": "".join(call_slot["name"]),
                            "arguments": "".join(call_slot["arguments"]),
                            **call_slot["function_fields"],
                        },
                        **call_slot["fields"],
                    }
                    for call_slot in (calls[at] for at in sorted(calls, key=_tool_call_order))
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


def joined_content(pieces: Sequence[str | list[Any]]) -> str | list[Any]:
    """The ``content`` that the deltas ``pieces`` make together: text when each is text, else a list of parts.

    Mistral's reasoning models send lists of parts while they think, and then text. In a list, text is a ``text`` part.
    """
    if not any(isinstance(piece, list) for piece in pieces):
        return "".join(piece for piece in pieces if isinstance(piece, str))
    lists = [
        piece if isinstance(piece, list) else [{"type": "text", "text": piece}] for piece in pieces if piece != ""
    ]
    return joined_parts(lists, {"text": str, "thinking": list})


def joined_parts(lists: Iterable[Sequence[Any]], joins: Mapping[str, type]) -> list[Any]:
    """The parts of ``lists`` in order. The first part of a list continues the last part before it when both are of one
    type that ``joins`` names, and hold a value of its class under that name. The values add up, and each other field
    keeps its last value that is not null. The texts within joined ``thinking`` parts add up in the same way."""
    #: Each part, with the type that it joins by and its values so far, or with None.
    parts: list[tuple[Any, str | None, list[Any]]] = []
    for items in lists:
        for position, item in enumerate(items):
            name = item.get("type") if isinstance(item, Mapping) else None
            if not isinstance(name, str) or name not in joins or not isinstance(item.get(name), joins[name]):
                parts.append((item, None, []))
            elif position == 0 and parts and parts[-1][1] == name:
                kept, _, values = parts[-1]
                kept.update({field: value for field, value in item.items() if value is not None or field not in kept})
                values.append(item[name])
            else:
                parts.append((dict(item), name, [item[name]]))
    return [
        part
        if name is None
        else {**part, name: "".join(values) if name == "text" else joined_parts(values, {"text": str})}
        for part, name, values in parts
    ]


def objects(value: Any) -> list[Mapping[str, Any]]:
    """The objects of ``value`` when it is a list, and none for any other value: a stream can hold a value of
    another type where its dialect has a list of objects, and such a value costs its own content, never the fold."""
    return [item for item in items_of(value) if isinstance(item, Mapping)]


def items_of(value: Any) -> Sequence[Any]:
    """``value`` when it is a list or a tuple, which a caller that builds its events in Python may give, else no
    item."""
    return value if isinstance(value, (list, tuple)) else ()


def object_of(value: Any) -> Mapping[str, Any]:
    """``value`` when it is an object, else an empty one."""
    return value if isinstance(value, Mapping) else {}


def index_of(item: Mapping[str, Any], name: str = "index", default: int = 0) -> int | float | str:
    """The index ``name`` of ``item``: its number or its text, or ``default`` when it has none or a value of another
    type. The items of one index add up, and ``in_order`` sorts the indexes."""
    value = item.get(name, default)
    return value if isinstance(value, (int, float, str)) else default


def _index_order(index: Any) -> tuple[bool, Any]:
    return isinstance(index, str), index


def _tool_call_order(key: Any) -> tuple[bool, Any]:
    """Sort by the provider's index only, keeping calls that share it in order of arrival."""
    return _index_order(key[0] if isinstance(key, tuple) else key)


def in_order(indexes: Iterable[Any]) -> list[Any]:
    """``indexes`` as ``index_of`` gives them, sorted: the numbers by their value, then the texts. A stream that
    numbers its items with both still folds."""
    return sorted(indexes, key=_index_order)


def fold_stream(events: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The response that the events of one streamed reply fold into (:class:`StreamFold`)."""
    fold = StreamFold()
    for event in events:
        fold.add(event)
    return fold.response


__all__ = [
    "BLOCK_TYPE_OF_DELTA",
    "CHOICE_FIELDS",
    "CHUNK_FIELDS",
    "FOLDED_DELTA_FIELDS",
    "MESSAGE_DELTA_FIELDS",
    "MESSAGE_EVENTS",
    "RESPONSES_TERMINAL_EVENTS",
    "FieldSum",
    "LogprobsSum",
    "ReasoningDetails",
    "StreamFold",
    "StreamedField",
    "add_to_field",
    "added_up",
    "fold_stream",
    "in_order",
    "index_of",
    "items_of",
    "merge_reasoning_details",
    "object_of",
    "objects",
    "summed_fields",
    "text_of_delta",
]

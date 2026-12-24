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

The framing is in ``reef_client.sse_frames`` and the fold in
``reef_client.stream_fold``; this module holds the routes and the headers, and
gives every name of the three, so a reader of the wire format imports one
module.

The modules import only the standard library, so a harness and a model client
can use them without the ``reef`` package.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from reef_client.sse_frames import (
    SSEFrameDecoder,
    SSE_DONE,
    frame_data,
    frame_payloads,
    frame_values,
    response_events,
    stream_events,
)
from reef_client.stream_fold import (
    BLOCK_TYPE_OF_DELTA,
    CHOICE_FIELDS,
    CHUNK_FIELDS,
    FOLDED_DELTA_FIELDS,
    FieldSum,
    LogprobsSum,
    MESSAGE_DELTA_FIELDS,
    MESSAGE_EVENTS,
    RESPONSES_TERMINAL_EVENTS,
    ReasoningDetails,
    StreamFold,
    StreamedField,
    add_to_field,
    added_up,
    fold_stream,
    merge_reasoning_details,
    summed_fields,
)

#: The routes that make one model call, in each dialect: Chat Completions, Responses and Anthropic Messages.
#: A proxy matches the path of a request without its query: the Anthropic SDK posts ``/v1/messages?beta=true``.
MODEL_CALL_ROUTES = ("/v1/chat/completions", "/v1/responses", "/v1/messages")

#: The Anthropic Messages API version that Reef sends when its client names none.
ANTHROPIC_VERSION = "2023-06-01"

#: Routes that speak the Anthropic Messages API and take its native auth headers.
ANTHROPIC_PATHS = frozenset({"/v1/messages", "/v1/messages/count_tokens"})

#: The Anthropic request headers that a relay passes on from its client: the API version and the beta features.
ANTHROPIC_CLIENT_HEADERS = ("anthropic-version", "anthropic-beta")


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
            # JSON as Python reads it can hold NaN and infinity, which are no count.
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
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
    "BLOCK_TYPE_OF_DELTA",
    "CHOICE_FIELDS",
    "CHUNK_FIELDS",
    "FOLDED_DELTA_FIELDS",
    "MESSAGE_DELTA_FIELDS",
    "MESSAGE_EVENTS",
    "MODEL_CALL_ROUTES",
    "RESPONSES_TERMINAL_EVENTS",
    "SSE_DONE",
    "FieldSum",
    "LogprobsSum",
    "ReasoningDetails",
    "SSEFrameDecoder",
    "StreamFold",
    "StreamedField",
    "add_to_field",
    "added_up",
    "fold_stream",
    "frame_data",
    "frame_payloads",
    "frame_values",
    "merge_reasoning_details",
    "provider_headers",
    "response_events",
    "stream_events",
    "summed_fields",
    "usage_of",
]

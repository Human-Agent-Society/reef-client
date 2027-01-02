"""The names of Reef's own HTTP headers, each written once.

A request names its scenario and what sends it; an inference answer names its record, the receipt that a report
references. The two headers of a recipe and of an artifact version are from an older Reef.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping

from reef_client._version import __version__

#: What each request of this package says that it comes from. Without it ``urllib`` says ``Python-urllib/3.x`` and
#: ``http.client`` nothing, which some services in front of a Reef refuse as the mark of a script: Cloudflare's
#: Browser Integrity Check answers 403 (error 1010) to both.
USER_AGENT = f"reef-client/{__version__} Python/{sys.version_info.major}.{sys.version_info.minor}"
#: The request header that names the scenario of a call.
SCENARIO = "x-reef-scenario"
#: The request header that named a recipe other than the scenario's. A current Reef does not read it: the scenario
#: names the recipe.
RECIPE = "x-reef-recipe"
#: The request header that named the artifact version that answers. A current Reef does not read it: the ``model``
#: of a model call names the artifact.
ARTIFACT_VERSION = "x-reef-artifact-version"
#: The response header of an inference that names its record: the receipt.
RECEIPT = "x-reef-agent-record-id"

#: The request header of a model call that names its conversation: Reef keeps the calls of one key on one artifact
#: while a scenario splits its traffic between two.
SESSION_KEY = "x-reef-session-key"
#: The request header of a model call that names the receipt of the call it follows. Reef keeps it in the record,
#: and links the two calls when the content of this one continues the other.
PARENT = "x-reef-parent"
#: What starts the name of a tag header: ``x-reef-tag-<name>``. Reef keeps each tag in the record of the call, with
#: the name in lower case, and reads no value itself.
TAG_PREFIX = "x-reef-tag-"


def scenario_header(scenario: str) -> dict[str, str]:
    """The ``SCENARIO`` header of ``scenario``, as its UTF-8 bytes: every Reef reads those, and no other encoding holds
    every name. ``http.client`` writes each character of a header as one Latin-1 byte, so the value has one character
    for each byte."""
    return {SCENARIO: scenario.encode().decode("latin-1")}


#: The characters of a header name (RFC 9110, 5.6.2).
_TOKEN = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")


def header_value(name: str, value: str) -> str:
    """``value`` as the value of the header that ``name`` describes, without the blanks around it; ``ValueError``
    for one that no header carries: empty, with a line break, or with a character outside Latin-1."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, not {type(value).__name__}")
    text = value.strip()
    if not text or "\r" in text or "\n" in text or "\0" in text:
        raise ValueError(f"{name} must be one line of text, not {value!r}")
    try:
        text.encode("latin-1")
    except UnicodeEncodeError:
        raise ValueError(f"{name} must be Latin-1 text, which a header carries, not {value!r}") from None
    return text


def call_headers(
    *, session_key: str | None = None, parent: str | None = None, tags: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The headers that say where a model call stands: ``SESSION_KEY``, ``PARENT`` and one ``TAG_PREFIX`` header
    for each of ``tags``. An argument that is None, and no tags, give no header.

    ``ValueError`` for a value that no header carries (``header_value``), for a tag name that is no header name,
    and for two tags whose names differ only in case, which Reef reads as one."""
    headers = {}
    if session_key is not None:
        headers[SESSION_KEY] = header_value("session_key", session_key)
    if parent is not None:
        headers[PARENT] = header_value("parent", parent)
    for name, value in (tags or {}).items():
        if not isinstance(name, str) or _TOKEN.fullmatch(name) is None:
            raise ValueError(f"a tag name must be letters, digits and - _ . without a blank, not {name!r}")
        header = TAG_PREFIX + name.lower()
        if header in headers:
            raise ValueError(f"two tags are named {name.lower()!r}: Reef reads a tag name without its case")
        headers[header] = header_value(f"the tag {name!r}", value)
    return headers


__all__ = [
    "ARTIFACT_VERSION",
    "PARENT",
    "RECEIPT",
    "RECIPE",
    "SCENARIO",
    "SESSION_KEY",
    "TAG_PREFIX",
    "USER_AGENT",
    "call_headers",
    "header_value",
    "scenario_header",
]

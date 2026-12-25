"""A model call says where it stands with three arguments: its conversation, the call it follows, and its tags.

Reef reads each as a header. Before, a caller had to know the header names and pass them as ``extra_headers``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client import ReefClient
from reef_client.headers import PARENT, SESSION_KEY, TAG_PREFIX, call_headers


@pytest.fixture
def reef() -> Iterator[tuple[list[dict[str, str]], ReefClient]]:
    seen: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append({name.lower(): value for name, value in self.headers.items()})
            body = json.dumps({"id": "c1", "choices": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("x-reef-agent-record-id", "rec-1")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield seen, ReefClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=5)
    finally:
        server.shutdown()
        server.server_close()


def reef_headers(headers: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items() if name.startswith("x-reef-") and name != "x-reef-scenario"}


def test_each_model_call_sends_the_three_as_the_headers_that_reef_reads(
    reef: tuple[list[dict[str, str]], ReefClient],
) -> None:
    seen, client = reef
    context: dict[str, Any] = {"session_key": "chat-7", "parent": "rec-0", "tags": {"Client": "ada", "trial": "t3"}}
    client.inference("s", "/v1/chat/completions", {"model": "active"}, **context)
    client.inference_with_record("s", "/v1/chat/completions", {"model": "active"}, **context)
    client.inference_stream("s", "/v1/chat/completions", {"model": "active"}, **context).read_all()
    wanted = {SESSION_KEY: "chat-7", PARENT: "rec-0", f"{TAG_PREFIX}client": "ada", f"{TAG_PREFIX}trial": "t3"}
    assert [reef_headers(headers) for headers in seen] == [wanted] * 3


def test_a_call_that_names_none_sends_none_and_an_argument_wins_over_an_extra_header(
    reef: tuple[list[dict[str, str]], ReefClient],
) -> None:
    seen, client = reef
    client.inference("s", "/v1/chat/completions", {"model": "active"})
    extra = {"X-Reef-Session-Key": "old", "x-reef-tag-client": "old", "x-reef-tag-kept": "yes"}
    client.inference("s", "/v1/chat/completions", {}, session_key="new", tags={"client": "new"}, extra_headers=extra)
    assert reef_headers(seen[0]) == {}
    assert reef_headers(seen[1]) == {SESSION_KEY: "new", f"{TAG_PREFIX}client": "new", f"{TAG_PREFIX}kept": "yes"}
    assert extra == {"X-Reef-Session-Key": "old", "x-reef-tag-client": "old", "x-reef-tag-kept": "yes"}


def test_the_headers_of_a_call() -> None:
    assert call_headers() == {} and call_headers(tags={}) == {}
    assert call_headers(session_key=" k ", parent="r", tags={"a.b_c-d": " v "}) == {
        SESSION_KEY: "k",
        PARENT: "r",
        f"{TAG_PREFIX}a.b_c-d": "v",
    }


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"session_key": ""}, "session_key must be one line"),
        ({"session_key": "  "}, "session_key must be one line"),
        ({"session_key": "a\r\nx-reef-scenario: other"}, "session_key must be one line"),
        ({"parent": "rec\n1"}, "parent must be one line"),
        ({"parent": 7}, "parent must be a string"),
        ({"session_key": "会話"}, "session_key must be Latin-1"),
        ({"tags": {"client": "a\nb"}}, "the tag 'client' must be one line"),
        ({"tags": {"client": ""}}, "the tag 'client' must be one line"),
        ({"tags": {"two words": "v"}}, "a tag name must be"),
        ({"tags": {"": "v"}}, "a tag name must be"),
        ({"tags": {"a:b": "v"}}, "a tag name must be"),
        ({"tags": {"Client": "a", "client": "b"}}, "two tags are named 'client'"),
    ],
)
def test_a_value_that_no_header_carries_is_refused_before_the_call(
    reef: tuple[list[dict[str, str]], ReefClient], arguments: dict[str, Any], message: str
) -> None:
    seen, client = reef
    with pytest.raises(ValueError, match=message):
        call_headers(**arguments)
    with pytest.raises(ValueError, match=message):
        client.inference("s", "/v1/chat/completions", {}, **arguments)
    assert seen == []

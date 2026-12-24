"""``recipe`` and ``artifact_version`` send headers that a current Reef does not read.

A caller that names an artifact version there gets an answer of whatever artifact serves, with no word that the
choice was ignored. The client says so, at the caller's line, and keeps sending the headers for an older Reef.
"""

from __future__ import annotations

import json
import threading
import warnings
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reef_client import ReefClient

SEEN: list[dict[str, str]] = []


class Reef(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        SEEN.append({name.lower(): value for name, value in self.headers.items()})
        body = json.dumps({"ok": True}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("x-reef-agent-record-id", "r1")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def client() -> Iterator[ReefClient]:
    SEEN.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Reef)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield ReefClient(f"http://127.0.0.1:{server.server_address[1]}")
    finally:
        server.shutdown()
        server.server_close()


def test_an_ignored_argument_warns_at_the_callers_line_and_still_sends_its_header(client: ReefClient) -> None:
    body = {"model": "active", "messages": []}
    calls = [
        lambda: client.inference("s", "/v1/chat/completions", body, artifact_version="v3"),
        lambda: client.inference_with_record("s", "/v1/chat/completions", body, artifact_version="v3"),
        lambda: client.report("s", {"score": 1}, artifact_version="v3"),
        lambda: client.post("/reef/report", "s", {"score": 1}, artifact_version="v3"),
    ]
    for call in calls:
        with pytest.warns(
            DeprecationWarning, match="ignores artifact_version: name the artifact in the model"
        ) as caught:
            call()
        assert [warning.filename for warning in caught] == [__file__]
    assert [seen["x-reef-artifact-version"] for seen in SEEN] == ["v3"] * 4
    with pytest.warns(DeprecationWarning, match="ignores recipe: the scenario names the recipe"):
        client.report("s", {"score": 1}, recipe="other")
    assert SEEN[-1]["x-reef-recipe"] == "other"


def test_a_call_without_them_warns_of_nothing(client: ReefClient) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client.inference("s", "/v1/chat/completions", {"model": "artifact:dda988c4", "messages": []})
        client.report("s", {"score": 1}, references=["r1"])
    assert all("x-reef-artifact-version" not in seen and "x-reef-recipe" not in seen for seen in SEEN)

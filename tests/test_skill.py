"""The skill helpers return the skill with the artifact that serves it."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from reef_client import fetch_skill, sync_skill


class Harness(BaseHTTPRequestHandler):
    manifest: ClassVar[dict[str, object]] = {}

    def log_message(self, *_args: object) -> None:
        pass

    def do_GET(self) -> None:
        body = json.dumps(Harness.manifest).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Harness)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("identity", "version"),
    [
        ({"artifact_id": "artifact:dda988c4"}, "artifact:dda988c4"),
        # A Reef before artifact IDs.
        ({"artifact_version": "v3"}, "v3"),
        ({"artifact_id": "artifact:dda988c4", "artifact_version": "v3"}, "artifact:dda988c4"),
        ({}, ""),
        ({"artifact_id": None}, ""),
    ],
)
def test_the_version_of_a_skill_is_the_artifact_that_serves_it(url: str, tmp_path: Path, identity, version) -> None:
    """Reef names the artifact of its harness manifest ``artifact_id``. The helpers read ``artifact_version``
    alone, which no current Reef sends, and returned an empty version for every skill."""
    Harness.manifest = {"files": {"skills/SKILL.md": "# Skill\n"}, **identity}
    assert fetch_skill(url, "s") == ("# Skill\n", version)
    assert sync_skill(url, "s", tmp_path / "SKILL.md") == (version, True)
    assert sync_skill(url, "s", tmp_path / "SKILL.md") == (version, False)

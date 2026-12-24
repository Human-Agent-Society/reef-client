"""Every request of this package says that it comes from this package.

A request of ``urllib`` says ``Python-urllib/3.x`` and one of ``http.client`` nothing. A service in front of a Reef
can refuse both as the mark of a script (Cloudflare answers 403, error 1010), with a token that is right.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import reef_client
from reef_client import ReefClient, fetch_skill
from reef_client.headers import USER_AGENT
from reef_client.record_import import import_records_file

SEEN: list[tuple[str, str | None]] = []


class Reef(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None:
        pass

    def answer(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        SEEN.append((self.path, self.headers.get("User-Agent")))
        answer: dict[str, object] = {"files": {"skills/SKILL.md": "x"}}
        if self.path == "/reef/records/batch":
            records = json.loads(body)["records"]
            answer = {
                "records": [
                    {**{k: r[k] for k in ("agent_record_id", "request_type")}, "scenario": "s"} for r in records
                ]
            }
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = answer


@pytest.fixture
def url() -> Iterator[str]:
    SEEN.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Reef)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_user_agent_names_the_package_its_version_and_the_python() -> None:
    assert f"reef-client/{reef_client.__version__} Python/{sys.version_info[0]}.{sys.version_info[1]}" == USER_AGENT


def test_the_version_is_the_one_that_the_package_is_built_with() -> None:
    project = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    built = re.search(r'^version = "([^"]+)"$', project, re.MULTILINE)
    assert built is not None and reef_client.__version__ == built.group(1)


def test_each_call_of_the_client_the_skill_and_the_importer_names_the_package(url: str, tmp_path: Path) -> None:
    client = ReefClient(url)
    client.get("/reef/scenarios")
    client.post("/reef/report", "s", {"score": 1})
    fetch_skill(url, "s")
    records = tmp_path / "records.jsonl"
    records.write_text(json.dumps({"agent_record_id": "r1", "request_type": "report"}) + "\n")
    assert import_records_file(records, url=url, scenario="s") == 1
    assert [path for path, _ in SEEN] == ["/reef/scenarios", "/reef/report", "/reef/harness", "/reef/records/batch"]
    assert {agent for _, agent in SEEN} == {USER_AGENT}


def test_a_caller_names_its_own_agent_in_any_case(url: str) -> None:
    client = ReefClient(url)
    client.get("/reef/scenarios", extra_headers={"user-agent": "my-harness/2"})
    client.post("/reef/report", "s", {}, extra_headers={"User-Agent": "my-harness/2"})
    assert [agent for _, agent in SEEN] == ["my-harness/2", "my-harness/2"]

"""ReefClient's scenario, readiness and record helpers against a stub Reef service."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from reef_client import ReefClient, ReefClientError


class _Reef(BaseHTTPRequestHandler):
    scenarios: ClassVar[dict[str, dict]] = {}
    healthz_failures = 0
    limit = 2

    def log_message(self, *_args):
        pass

    def _answer(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/healthz":
            if type(self).healthz_failures:
                type(self).healthz_failures -= 1
                return self._answer(503, {"error": "starting"})
            return self._answer(200, {"ok": True})
        if self.path == "/reef/scenarios/my%2Fscenario/records/r%201":
            return self._answer(200, {"agent_record_id": "r 1", "payload": {"messages": []}})
        return self._answer(404, {"error": f"no {self.path}"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/reef/scenarios" and self.headers["x-reef-scenario"] == body["name"]
        if body["name"] in self.scenarios:
            return self._answer(200, self.scenarios[body["name"]])
        if len(self.scenarios) >= self.limit:
            return self._answer(409, {"error": "scenario limit"})
        self.scenarios[body["name"]] = {"scenario": body["name"], "owner": body.get("owner", body["name"])}
        return self._answer(201, self.scenarios[body["name"]])


@pytest.fixture
def reef():
    _Reef.scenarios, _Reef.healthz_failures = {}, 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Reef)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield ReefClient(f"http://127.0.0.1:{server.server_port}", token="t")
    server.shutdown()
    server.server_close()


def test_wait_ready_waits_while_the_service_answers_an_error(reef):
    _Reef.healthz_failures = 2
    reef.wait_ready(timeout_s=5, interval_s=0.01)
    assert _Reef.healthz_failures == 0


def test_wait_ready_raises_when_nothing_answers():
    client = ReefClient("http://127.0.0.1:9", timeout_s=0.2)
    with pytest.raises(TimeoutError):
        client.wait_ready(timeout_s=0.1, interval_s=0.05)


def test_create_scenario_is_idempotent_and_a_409_is_the_limit(reef):
    assert reef.create_scenario("a", owner="team") == {"scenario": "a", "owner": "team"}
    assert reef.create_scenario("a") == {"scenario": "a", "owner": "team"}
    reef.create_scenario("b")
    with pytest.raises(ReefClientError) as error:
        reef.create_scenario("c")
    assert error.value.status == 409


def test_record_quotes_the_scenario_and_the_id(reef):
    assert reef.record("my/scenario", "r 1")["payload"] == {"messages": []}
    with pytest.raises(ReefClientError) as error:
        reef.record("my/scenario", "gone")
    assert error.value.status == 404

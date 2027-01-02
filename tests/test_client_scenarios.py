"""The scenario loop of ``ReefClient``: create, list and read a scenario, wait for inference and for a commit, and check
a report against the scenario's ``report_schema`` before it is sent."""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client import ReefClient, ReefClientError, ReportCheckError, fetch_skill
from reef_client.client import check_schema_value
from reef_client.harness import HarnessInstall, HarnessSyncError
from reef_client.record_import import import_records_file

#: A schema of the form that Reef gives for a report type with ``score: float`` and typed metadata fields.
REPORT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "references": {"type": "array", "items": {"type": "string"}},
        "score": {"type": "number"},
        "feedback": {"type": ["string", "object"]},
        "agent_record_id": {"type": "string"},
        "metadata": {
            "type": "object",
            "properties": {
                "passed": {"type": "boolean"},
                "attempts": {"type": "integer", "default": 1},
                "note": {"type": ["string", "null"], "default": None},
                "labels": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            "required": ["passed"],
        },
    },
    "required": ["score", "metadata"],
}


class FakeReef:
    """The routes of the scenario loop, with the requests they got.

    ``commits`` are the scenario's commits; each read of the commits first appends the next commit of ``coming``.
    ``statuses`` are the inference statuses, read in turn, the last one again and again.
    """

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str], Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.coming: list[dict[str, Any]] = []
        self.statuses: list[dict[str, Any]] = [{"artifact_id": "a1", "state": "ready", "error": None}]
        self.contract: dict[str, Any] = {"scenario": "s", "report_schema": REPORT_SCHEMA}

    def answer(self, method: str, url: str, body: Any) -> tuple[int, Any]:
        parsed = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        if (method, parsed.path) == ("POST", "/reef/scenarios"):
            return 201, {"scenario": body["name"], "owner": body.get("owner", body["name"]), "components": {}}
        if (method, parsed.path) == ("GET", "/reef/scenarios"):
            return 200, {"scenarios": [{"scenario": "s", "loaded": True}]}
        if parsed.path == "/reef/scenarios/a%2Fb/contract" or parsed.path == "/reef/scenarios/s/contract":
            return 200, self.contract
        if parsed.path == "/reef/scenarios/s/commits":
            if self.coming:
                self.commits.append(self.coming.pop(0))
            after, limit = int(query.get("after_commit_number", 0)), int(query.get("limit", 50))
            rows = [commit for commit in self.commits if commit["commit_number"] > after]
            page = rows[:limit]
            more = page[-1]["commit_number"] if len(rows) > limit else None
            return 200, {"scenario": "s", "commits": page, "next_after_commit_number": more}
        if parsed.path == "/reef/scenarios/s/inference/status":
            return 200, self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if (method, parsed.path) == ("POST", "/reef/report"):
            return 200, {"accepted": True}
        return 404, "404: Not Found"


def commit(number: int, operation: str = "training", activated: bool = True) -> dict[str, Any]:
    return {"commit_number": number, "operation": operation, "activated": activated, "consumed_ids": [], "metrics": {}}


@pytest.fixture
def reef() -> Iterator[tuple[FakeReef, ReefClient]]:
    fake = FakeReef()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def handle_request(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else None
            fake.requests.append((method, self.path, dict(self.headers.items()), body))
            status, answer = fake.answer(method, self.path, body)
            data = (answer if isinstance(answer, str) else json.dumps(answer)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain" if isinstance(answer, str) else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self.handle_request("GET")

        def do_POST(self) -> None:
            self.handle_request("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield fake, ReefClient(f"http://127.0.0.1:{server.server_port}", token="secret")
    server.shutdown()
    server.server_close()


def test_a_scenario_is_created_with_only_the_options_given_and_read_back(reef) -> None:
    fake, client = reef
    assert client.create_scenario("s")["scenario"] == "s"
    client.create_scenario("s", owner="team", serves=False)
    client.create_scenario("s", model="gpt-4o-mini")
    assert [body for method, _, _, body in fake.requests if method == "POST"] == [
        {"name": "s"},
        {"name": "s", "owner": "team", "serves": False},
        {"name": "s", "model": "gpt-4o-mini"},
    ]
    assert fake.requests[0][2]["Authorization"] == "Bearer secret"
    assert client.scenarios() == [{"scenario": "s", "loaded": True}]
    assert client.contract("s")["report_schema"] == REPORT_SCHEMA and client.report_schemas["s"] == REPORT_SCHEMA
    # A scenario name is one path segment.
    client.contract("a/b")
    assert fake.requests[-1][1] == "/reef/scenarios/a%2Fb/contract"


@pytest.mark.parametrize("name", ["s", "my scenario", "café", "Ã©", "修复-bug", "🐠"])
def test_every_request_names_its_scenario_in_utf_8(reef, tmp_path, name: str) -> None:
    fake, client = reef
    source = tmp_path / "records.jsonl"
    source.write_text('{"agent_record_id": "r", "request_type": "inference", "payload": {}}\n')
    client.create_scenario(name)
    client.report(name, {"score": 1.0})
    # The stub serves none of these routes: what counts is the request that it got.
    with pytest.raises(ReefClientError):
        client.inference_stream(name, "/v1/chat/completions", {})
    with pytest.raises(ReefClientError):
        fetch_skill(client.service_url, name)
    with pytest.raises(HarnessSyncError, match="404"):
        HarnessInstall.create(tmp_path / "s", client.service_url, name, token=None).head()
    with pytest.raises(ValueError, match="404"):
        import_records_file(source, url=client.service_url, scenario=name, max_retries=0)
    # ``http.server`` reads each byte of a header as one Latin-1 character.
    headers = [{key.lower(): value for key, value in found.items()} for _, _, found, _ in fake.requests]
    sent = [found["x-reef-scenario"].encode("latin-1").decode("utf-8") for found in headers]
    assert sent == [name] * 6


def test_commits_pass_the_page_arguments_given(reef) -> None:
    fake, client = reef
    fake.commits = [commit(1), commit(2), commit(3)]
    assert client.commits("s")["commits"] == fake.commits
    page = client.commits("s", after_commit_number=1, limit=1)
    assert page["commits"] == [commit(2)] and page["next_after_commit_number"] == 2
    assert fake.requests[-1][1] == "/reef/scenarios/s/commits?after_commit_number=1&limit=1"


def test_the_wait_returns_the_first_activated_training_commit_after_the_number(reef) -> None:
    fake, client = reef
    # Commit 1 is before the wait; 2 is a sync; 3 trained without an artifact; 4 serves a new version.
    fake.commits = [commit(1), commit(2, "sync")]
    fake.coming = [commit(3, activated=False), commit(4)]
    assert client.wait_for_commit("s", after_commit_number=1, timeout_s=10, poll_interval_s=0.01) == commit(4)
    # Each poll reads only the commits after the last one seen.
    reads = [path for _, path, _, _ in fake.requests if "/commits" in path]
    assert reads[-1] == "/reef/scenarios/s/commits?after_commit_number=3&limit=100"
    assert client.wait_for_commit("s", after_commit_number=1, timeout_s=0, operation=None) == commit(2, "sync")
    assert client.wait_for_commit("s", after_commit_number=2, timeout_s=0, require_activated=False) == commit(
        3, activated=False
    )


def test_the_wait_reads_every_page_of_commits(reef) -> None:
    fake, client = reef
    fake.commits = [commit(number, "sync") for number in range(1, 151)] + [commit(151)]
    assert client.wait_for_commit("s", after_commit_number=0, timeout_s=0)["commit_number"] == 151


def test_the_wait_times_out_naming_the_last_commit(reef) -> None:
    fake, client = reef
    with pytest.raises(
        TimeoutError, match=re.escape("made no activated training commit after commit 0 within 0.05 s; no commit")
    ):
        client.wait_for_commit("s", after_commit_number=0, timeout_s=0.05, poll_interval_s=0.01)
    fake.commits = [commit(1, activated=False)]
    with pytest.raises(TimeoutError, match="the last was commit 1: training, not activated"):
        client.wait_for_commit("s", after_commit_number=0, timeout_s=0)


def test_the_inference_wait_returns_the_ready_status_and_raises_on_a_failed_start(reef) -> None:
    fake, client = reef
    ready = {"artifact_id": "a1", "state": "ready", "error": None}
    fake.statuses = [{"artifact_id": "a1", "state": "starting", "error": None}, ready]
    assert client.wait_for_inference("s", timeout_s=10, poll_interval_s=0.01) == ready
    client.inference_status("s", model="a1")
    assert fake.requests[-1][1] == "/reef/scenarios/s/inference/status?model=a1"
    fake.statuses = [{"artifact_id": "a1", "state": "failed", "error": "out of memory"}]
    with pytest.raises(RuntimeError, match="failed to start: out of memory"):
        client.wait_for_inference("s", timeout_s=10)
    fake.statuses = [{"artifact_id": "a1", "state": "starting", "error": None}]
    with pytest.raises(TimeoutError, match=re.escape("still starting after 0.02 s")):
        client.wait_for_inference("s", timeout_s=0.02, poll_interval_s=0.01)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"metadata": {"passed": True}}, "score is required"),
        ({"score": 1}, "metadata.passed is required"),
        ({"score": "high", "metadata": {"passed": True}}, "score must be a number"),
        ({"score": True, "metadata": {"passed": True}}, "score must be a number"),
        ({"score": float("nan"), "metadata": {"passed": True}}, "score must be finite"),
        ({"score": 1, "metadata": {"passed": "yes"}}, "metadata.passed must be a boolean"),
        ({"score": 1, "metadata": {"passed": True, "attempts": 1.5}}, "metadata.attempts must be an integer"),
        ({"score": 1, "metadata": {"passed": True, "note": 3}}, "metadata.note must be a string or null"),
        ({"score": 1, "metadata": {"passed": True, "labels": {"k": 1}}}, "metadata.labels.k must be a string"),
        ({"score": 1, "metadata": {"passed": True}, "feedback": 3}, "feedback must be a string or an object"),
        ({"score": 1, "metadata": {"passed": True}, "references": ["r1", 2]}, "references[1] must be a string"),
        ({"score": 1, "metadata": []}, "metadata must be an object"),
    ],
)
def test_the_check_names_the_field_that_reef_would_refuse(payload: dict[str, Any], message: str) -> None:
    with pytest.raises(ReportCheckError, match=re.escape(message)) as refusal:
        check_schema_value(payload, REPORT_SCHEMA, "")
    # The same status as Reef's refusal, and the message alone, with no "Reef service returned".
    assert refusal.value.status == 400 and str(refusal.value) == refusal.value.body


def test_the_check_takes_null_integral_numbers_and_extra_keys() -> None:
    check_schema_value(
        {
            "score": 2,
            "metadata": {"passed": False, "attempts": 3.0, "note": None, "labels": {"k": "v"}, "extra": [1]},
            "feedback": {"text": "ok"},
            "extra": True,
        },
        REPORT_SCHEMA,
        "",
    )
    with pytest.raises(ReportCheckError, match=re.escape("metadata.passed is not allowed")):
        check_schema_value(
            {"metadata": {"passed": True}}, {"properties": {"metadata": {"additionalProperties": False}}}, ""
        )


def test_a_report_of_several_components_passes_when_one_component_takes_it() -> None:
    other = {"type": "object", "properties": {"metadata": {"type": "object", "required": ["teacher"]}}}
    other["required"] = ["metadata"]
    schema = {"anyOf": [REPORT_SCHEMA, other]}
    check_schema_value({"metadata": {"teacher": "t"}}, schema, "")
    check_schema_value({"score": 1, "metadata": {"passed": True}}, schema, "")
    with pytest.raises(
        ReportCheckError,
        match=re.escape("no component accepts this report: score is required; metadata.teacher is required"),
    ):
        check_schema_value({"metadata": {}}, schema, "")


def test_a_checked_report_reads_the_schema_once_and_sends_only_what_passes(reef) -> None:
    fake, client = reef
    client.report("s", {"score": 1}, references=["r1"])
    assert fake.requests[-1][3] == {"references": ["r1"], "score": 1}
    with pytest.raises(ReportCheckError, match=re.escape("metadata.passed is required")):
        client.report("s", {"score": 1}, references=["r1"], check=True)
    client.report("s", {"score": 1, "metadata": {"passed": True}}, references=["r1"], check=True)
    paths = [path for _, path, _, _ in fake.requests]
    assert paths.count("/reef/scenarios/s/contract") == 1 and paths.count("/reef/report") == 2


def test_a_typed_report_is_checked_after_its_to_dict(reef) -> None:
    fake, client = reef

    class Passed:
        def to_dict(self, *, references: tuple[str, ...]) -> dict[str, Any]:
            return {"references": list(references), "score": 1.0, "metadata": {"passed": True}}

    client.report("s", Passed(), references=["r1"], check=True)
    assert fake.requests[-1][3] == {"references": ["r1"], "score": 1.0, "metadata": {"passed": True}}


def test_a_recipe_without_a_report_type_passes_every_report_and_an_older_reef_says_so(reef) -> None:
    fake, client = reef
    fake.contract = {"scenario": "s", "report_schema": None}
    client.check_report("s", {"anything": 1})
    client.report_schemas.clear()
    fake.contract = {"scenario": "s"}
    with pytest.raises(RuntimeError, match="older than report checks"):
        client.check_report("s", {"score": 1})


def test_an_integer_that_no_float_holds_is_refused_as_reef_refuses_it(reef) -> None:
    """Reef refuses a report whose integer field holds a number too large for a float, and reads the
    ``OverflowError`` of ``check_schema_value`` to do so: the function keeps that error, and ``check_report`` gives
    the refusal in Reef's words. An earlier change of this client made such a number pass the check."""
    schema = {"type": "object", "properties": {"n": {"type": "integer"}, "x": {"type": "number"}}}
    check_schema_value({"n": 10**300, "x": 10**400}, schema, "")
    check_schema_value({"n": 2.0}, schema, "")
    with pytest.raises(OverflowError):
        check_schema_value({"n": 10**309}, schema, "")
    with pytest.raises(ReportCheckError, match="n must be an integer"):
        check_schema_value({"n": 2.5}, schema, "")
    _, client = reef
    client.report_schemas["s"] = schema
    with pytest.raises(ReportCheckError, match="an integer holds a number that is too large"):
        client.check_report("s", {"n": 10**309})
    client.check_report("s", {"n": 10**300})

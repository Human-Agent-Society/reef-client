"""The helper of a recipe's scripts (``reef_client.recipe``): it reads the round, calls the round routes with the
round token, and writes the tests' decision where Harbor reads it."""

from __future__ import annotations

import json
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from reef_client import ReefClientError
from reef_client.recipe import Reef, TrajectorySet

TOKEN = "reef-round.claims.signature"
ROUND = {
    "recipe": {"name": "minimal", "version": "1"},
    "round": 2,
    "attempt": 1,
    "start_artifact": "a1",
    "serving_artifact": "a1",
    "config": {"min_score": 1.0},
    "budget": {"limits": {}, "used": {"gpu_hours": 0, "credits": 0}},
    "history": [{"round": 1, "outcome": "served", "candidates": ["a1"], "served_artifact": "a1", "feedback": {}}],
}


class FakeRounds:
    """The round routes of one scenario, with the requests they got. ``records`` is the scenario's records;
    ``trainings`` the answers of the training status route, read in turn, the last one again and again."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.sets: list[Any] = []
        self.resumes: list[Any] = []
        self.state: dict[str, Any] = {}
        self.records = [
            {"sequence": number, "agent_record_id": f"r{number}", "request_type": "report", "score": number % 2}
            for number in range(1, 151)
        ]
        self.trainings = [{"request_id": "recipe:round:x:t", "state": "queued", "job_id": None, "artifact_id": None}]

    def answer(self, method: str, url: str, body: Any) -> tuple[int, Any]:
        parsed = urllib.parse.urlsplit(url)
        path = parsed.path.removeprefix("/reef/scenarios/s/rounds/v1")
        query = dict(urllib.parse.parse_qsl(parsed.query))
        if path == "/records":
            after, limit = int(query["after_sequence"]), int(query["limit"])
            rows = [row for row in self.records if row["sequence"] > after][:limit]
            more = len([row for row in self.records if row["sequence"] > after]) > limit
            return 200, {"records": rows, "next_after_sequence": rows[-1]["sequence"] if more else None}
        if path.startswith("/state/src/"):
            key = urllib.parse.unquote(path.removeprefix("/state/src/"))
            if method == "PUT":
                self.state[key] = body["value"]
            if method == "DELETE":
                self.state.pop(key, None)
            return 200, {"key": key, "value": self.state.get(key)}
        if (method, path) == ("POST", "/sets"):
            self.sets.append(body)
            made = {"set": "set-1", "records": len(body["records"]), "trajectory_count": len(body["records"])}
            return 200, {**made, "skipped": ["r3"] if "samples" in body else []}
        if (method, path) == ("POST", "/train"):
            return 200, {"request_id": "recipe:round:x:t"}
        if (method, path) == ("GET", "/train/t"):
            return 200, self.trainings.pop(0) if len(self.trainings) > 1 else self.trainings[0]
        if (method, path) == ("POST", "/propose"):
            return 200, {"candidates": [body["artifact_id"]]}
        if (method, path) in (("POST", "/resume"), ("POST", "/finish")):
            self.resumes.append(body)
            return 200, {}
        return 409, {"error": "the run used the key 'k' for another register_set request", "code": "action_conflict"}


@pytest.fixture
def rounds(tmp_path: Path, monkeypatch) -> Iterator[tuple[FakeRounds, Reef]]:
    fake = FakeRounds()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def handle_request(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            fake.requests.append((method, self.path, self.headers.get("Authorization")))
            status, answer = fake.answer(method, self.path, body)
            data = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self.handle_request("GET")

        def do_POST(self) -> None:
            self.handle_request("POST")

        def do_PUT(self) -> None:
            self.handle_request("PUT")

        def do_DELETE(self) -> None:
            self.handle_request("DELETE")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    round_file = tmp_path / "round.json"
    round_file.write_text(json.dumps(ROUND))
    monkeypatch.setenv("REEF_RECIPE_API_URL", f"http://127.0.0.1:{server.server_port}/reef/scenarios/s/rounds/v1/")
    monkeypatch.setenv("REEF_RECIPE_TOKEN", TOKEN)
    monkeypatch.setenv("REEF_ROUND_FILE", str(round_file))
    try:
        yield fake, Reef.from_env()
    finally:
        server.shutdown()


def test_the_helper_reads_its_round_and_pages_through_the_records(rounds) -> None:
    fake, reef = rounds
    assert (reef.round.round, reef.round.recipe_name, reef.config) == (2, "minimal", {"min_score": 1.0})
    assert reef.round.history[0].served_artifact == "a1" and reef.round.history[0].metrics == {}
    passed = [row for row in reef.records(after_sequence=10, request_type="report") if row["score"] >= 1]
    assert [row["sequence"] for row in passed] == list(range(11, 151, 2))
    # Two pages, each with the round token and the request type.
    reads = [path for method, path, _ in fake.requests if path.startswith("/reef/scenarios/s/rounds/v1/records")]
    assert len(reads) == 2 and all("request_type=report" in path for path in reads)
    assert {auth for _, _, auth in fake.requests} == {f"Bearer {TOKEN}"}


def test_src_registers_a_set_trains_waits_and_proposes(rounds) -> None:
    fake, reef = rounds
    made = reef.register_set([{"agent_record_id": "r1"}, "r3"], key="k")
    assert made == TrajectorySet("set-1", 2, 2)
    fake.trainings += [
        {"request_id": "recipe:round:x:t", "state": "running", "job_id": "j1", "artifact_id": None},
        {"request_id": "recipe:round:x:t", "state": "finished", "job_id": "j1", "artifact_id": "a2"},
    ]
    started = reef.train(key="t", sets=[made], objective="sft")
    assert started.state == "queued" and not started.ended
    done = reef.wait("t", poll_s=0.01)
    assert (done.state, done.artifact_id) == ("finished", "a2")
    reef.propose(done.artifact_id)
    reef.resume_when(new_records=4)
    sent = [(method, path) for method, path, _ in fake.requests]
    assert ("POST", "/reef/scenarios/s/rounds/v1/propose") in sent and (
        "POST",
        "/reef/scenarios/s/rounds/v1/resume",
    ) in sent
    with pytest.raises(ValueError, match="exactly one"):
        reef.resume_when(new_records=4, done="t")


def test_the_state_keeps_json_values_and_a_refusal_raises(rounds) -> None:
    _, reef = rounds
    reef.state.update(after_sequence=12, plan={"records": ["r1"]})
    assert reef.state.get("plan") == {"records": ["r1"]} and reef.state.get("missing", 0) == 0
    reef.state.delete("plan")
    assert reef.state.get("plan") is None
    with pytest.raises(ReefClientError) as refused:
        reef.request("POST", "/unknown", {})
    assert refused.value.status == 409 and "action_conflict" in refused.value.body


def test_the_tests_write_their_decision_where_harbor_reads_it(rounds, tmp_path: Path) -> None:
    _, reef = rounds
    logs = tmp_path / "verifier"
    reef.decide(
        activate="a2",
        reason="0.71 > 0.69",
        reward=0.71,
        metrics={"serving": 0.69},
        feedback={"improved": True},
        logs_dir=logs,
    )
    assert json.loads((logs / "reward.json").read_text()) == {"reward": 0.71, "serving": 0.69}
    assert json.loads((logs / "decision.json").read_text()) == {
        "activate": "a2",
        "reason": "0.71 > 0.69",
        "feedback": {"improved": True},
    }


def test_a_script_outside_a_round_is_told_what_is_missing(monkeypatch) -> None:
    for name in ("REEF_RECIPE_API_URL", "REEF_RECIPE_TOKEN", "REEF_ROUND_FILE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="REEF_RECIPE_API_URL, REEF_RECIPE_TOKEN, REEF_ROUND_FILE"):
        Reef.from_env()


def test_a_built_in_samples_class_makes_the_samples_of_the_reports(rounds) -> None:
    fake, reef = rounds
    made = reef.register_set(
        ["r1", "r3"],
        key="k",
        samples="reef.plugins.samples:DemonstrationSamples",
        samples_config={"max_teacher_tokens": 2048},
        report="reef.plugins.samples:TeacherContextReport",
    )
    assert made.skipped == ("r3",)
    assert fake.sets[-1]["samples"] == {
        "class": "reef.plugins.samples:DemonstrationSamples",
        "config": {"max_teacher_tokens": 2048},
        "report": "reef.plugins.samples:TeacherContextReport",
    }
    with pytest.raises(ValueError, match="go with samples"):
        reef.register_set(["r1"], key="k", report="reef.plugins.samples:TeacherContextReport")


def test_a_record_with_a_group_puts_its_trajectories_in_the_group(rounds) -> None:
    fake, reef = rounds
    reef.register_set([{"agent_record_id": "r1", "group": "g0"}, {"agent_record_id": "r3"}, "r4"], key="k")
    assert fake.sets[-1]["records"] == [{"record": "r1", "group": "g0"}, "r3", "r4"]


def test_a_record_with_a_teacher_and_a_weight_names_them_for_its_trajectories(rounds) -> None:
    fake, reef = rounds
    teacher = {"messages": [{"role": "user", "content": "2+2? Correct solution: 4"}]}
    reef.register_set(
        [{"agent_record_id": "r1", "teacher": teacher, "weight": 1.0}, {"agent_record_id": "r3", "weight": 0.0}],
        key="k",
    )
    assert fake.sets[-1]["records"] == [
        {"record": "r1", "teacher": teacher, "weight": 1.0},
        {"record": "r3", "weight": 0.0},
    ]


def test_a_round_waits_for_records_after_its_own_cursor(rounds) -> None:
    fake, reef = rounds
    reef.resume_when(new_records=3, after_sequence=41, request_type="report")
    assert fake.resumes[-1] == {"new_records": 3, "after_sequence": 41, "request_type": "report"}
    with pytest.raises(ValueError, match="go with new_records"):
        reef.resume_when(at=5, after_sequence=41)


def test_a_record_with_a_reward_names_it_for_its_trajectories(rounds) -> None:
    fake, reef = rounds
    reef.register_set([{"agent_record_id": "i1", "reward": -1.0}, "i2"], key="k")
    assert fake.sets[-1]["records"] == [{"record": "i1", "reward": -1.0}, "i2"]


def test_a_record_with_teacher_candidates_names_them_for_its_trajectories(rounds) -> None:
    fake, reef = rounds
    teachers = [
        {"hint": "Add units.", "messages": [{"role": "user", "content": "2+2? Add units."}]},
        {"hint": "", "messages": None},
    ]
    reef.register_set([{"agent_record_id": "i1", "teachers": teachers, "reward": 1.0}], key="k")
    assert fake.sets[-1]["records"] == [{"record": "i1", "teachers": teachers, "reward": 1.0}]

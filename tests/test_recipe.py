"""The helper of a recipe's scripts (``reef_client.recipe``): it reads the round, calls the round routes with the
round token, and writes the tests' decision where Harbor reads it."""

from __future__ import annotations

import base64
import io
import json
import os
import tarfile
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from reef_client import ReefClientError
from reef_client.recipe import Reef, TaskSet, TrajectorySet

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
    ``trainings`` the answers of the training status route, read in turn, the last one again and again; ``archives`` the
    bytes of each task's archive. ``evaluation_states`` holds the states of the evaluation, read in turn as
    ``trainings`` is; it has three tasks."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.sets: list[Any] = []
        self.resumes: list[Any] = []
        self.trains: list[Any] = []
        self.task_sets: list[Any] = []
        self.imports: list[Any] = []
        self.archives: dict[str, bytes] = {}
        self.evaluations: list[Any] = []
        self.evaluation_states = ["finished"]
        self.evaluation_model = {"model": "base", "model_artifact_id": "weights-1"}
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
            return 200, {**made, "skipped": [record for record in body["records"] if record == "gone"]}
        if method == "GET" and path.startswith("/sets/"):
            if not any(body["key"] == urllib.parse.unquote(path.removeprefix("/sets/")) for body in self.sets):
                return 404, {"error": {"code": "not_found", "message": "no set"}}
            return 200, {"set": "set-1", "records": 2, "trajectory_count": 2, "skipped": ["gone"]}
        if (method, path) == ("POST", "/tasks"):
            self.task_sets.append(body)
            return 200, {"set": "bench-1", "tasks": {name: f"id-{name}" for name in body.get("tasks", ["one"])}}
        if (method, path) == ("GET", "/tasks"):
            after = int(query["after"])
            rows = [{"id": f"id-{n}", "name": f"t{n}", "splits": ["train"]} for n in range(after + 1, after + 3)]
            return 200, {"benchmark": query["benchmark"], "tasks": rows, "next": after + 2 if after < 4 else None}
        if path.startswith("/tasks/"):
            return 200, self.archives[urllib.parse.unquote(path.removeprefix("/tasks/").removesuffix("/archive"))]
        if (method, path) == ("GET", "/artifacts/artifact%3Aa1/tree"):
            parts = {"rules": {"path": "rules.md", "format": "text", "review": False}}
            tree = {"artifact_id": "artifact:a1", "files": {"rules.md": "Be brief."}}
            return 200, {**tree, "adapter": "demo", "parts": parts, "config_targets": ["primary"]}
        if (method, path) == ("POST", "/artifacts"):
            self.imports.append(body)
            return 200, {"artifact_id": "artifact:a2"}
        if (method, path) == ("POST", "/evaluations"):
            self.evaluations.append(body)
            return 200, {"evaluation_id": "eval-1"}
        if path == "/evaluations/e":
            state = self.evaluation_states.pop(0) if len(self.evaluation_states) > 1 else self.evaluation_states[0]
            # The server's pages have at most 100 tasks; this one has two.
            after, limit = int(query.get("after", 0)), min(int(query.get("limit", 2)), 2)
            scored = {"repeat": 0, "state": "scored", "score": 1.0, "rewards": {"reward": 1.0}, "error": None}
            tasks = [{"task": f"id-{n}", "task_index": n, "rollouts": [scored]} for n in range(3)][after:][:limit]
            values = {
                "error": "it was cancelled" if state == "failed" else None,
                "mean_score": 1.0 if state == "finished" else None,
                **self.evaluation_model,
                "next": after + limit if after + limit < 3 else None,
            }
            return 200, {"evaluation_id": "eval-1", "state": state, "tasks": tasks, **values}
        if path == "/evaluations/e/rollouts/2/0":
            left = {"task": "id-2", "reply": "4", "verifier_calls": [{"label": "judge", "reply": "right"}]}
            if query.get("messages") == "true":
                left |= {"messages": [{"role": "assistant", "content": "4"}], "messages_left_out": 0}
            return 200, left
        if (method, path) == ("POST", "/train"):
            self.trains.append(body)
            return 200, {"request_id": "recipe:round:x:t"}
        if (method, path) == ("GET", "/train/t"):
            return 200, self.trainings.pop(0) if len(self.trainings) > 1 else self.trainings[0]
        if (method, path) == ("POST", "/propose"):
            return 200, {"candidates": [body["artifact_id"]]}
        if (method, path) in (("POST", "/resume"), ("POST", "/finish")):
            self.resumes.append(body)
            return 200, {}
        message = "the run used the key 'k' for another register_set request"
        error = {"code": "action_conflict", "message": message, "retryable": False, "details": {}}
        return 409, {"error": error, "request_id": "request-1"}


@pytest.fixture
def rounds(tmp_path: Path, monkeypatch) -> Iterator[tuple[FakeRounds, Reef]]:
    monkeypatch.delenv("REEF_MODEL_GATEWAY_URL", raising=False)
    fake = FakeRounds()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def handle_request(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            fake.requests.append((method, self.path, self.headers.get("Authorization")))
            status, answer = fake.answer(method, self.path, body)
            data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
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
        server.server_close()


def test_the_helper_reads_its_round_and_pages_through_the_records(rounds) -> None:
    fake, reef = rounds
    assert (reef.round.round, reef.round.recipe_name, reef.config) == (2, "minimal", {"min_score": 1.0})
    assert reef.round.training_start == reef.round.start_artifact == "a1"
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
    assert (refused.value.status, refused.value.code) == (409, "action_conflict")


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


def test_a_set_names_the_records_that_gave_no_trajectory(rounds) -> None:
    fake, reef = rounds
    assert reef.register_set(["r1", "gone"], key="k").skipped == ("gone",)
    assert fake.sets[-1] == {"key": "k", "records": ["r1", "gone"]}


def test_a_later_attempt_finds_a_set_by_its_key(rounds) -> None:
    _, reef = rounds
    assert reef.registered_set("round-0/k") is None
    made = reef.register_set(["r1", "gone"], key="round-0/k")
    assert reef.registered_set("round-0/k") == made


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


def test_a_report_names_the_calls_of_its_one_trajectory(rounds) -> None:
    fake, reef = rounds
    own = {"messages": None}
    reef.register_set(
        [{"agent_record_id": "r1", "calls": ["i1", "i2"]}, {"agent_record_id": "r3", "calls": ["i4"], "teacher": own}],
        key="k",
    )
    assert fake.sets[-1]["records"] == [
        {"record": "r1", "calls": ["i1", "i2"]},
        {"record": "r3", "calls": ["i4"], "teacher": own},
    ]


def test_a_record_of_the_scripts_own_names_only_known_keys(rounds) -> None:
    fake, reef = rounds
    # A record as Reef gives it: its other fields stay unsent, also one that a newer Reef adds.
    row = {"sequence": 1, "agent_record_id": "r1", "request_type": "report", "score": 1.0, "added_later": 1}
    reef.register_set([row, {**row, "agent_record_id": "r2", "weight": 1.0}], key="k")
    assert fake.sets[-1]["records"] == ["r1", {"record": "r2", "weight": 1.0}]
    sent = len(fake.sets)
    # A misspelled choice, and the wire form's own key.
    for unknown in ({"wieght": 1.0}, {"call": ["i1"]}, {"record": "r1"}):
        with pytest.raises(ValueError, match=f"not {next(iter(unknown))}"):
            reef.register_set([{"agent_record_id": "r1", **unknown}], key="k")
    assert len(fake.sets) == sent


def test_an_ended_training_has_the_metrics_of_its_job(rounds) -> None:
    fake, reef = rounds
    assert reef.training("t").metrics is None
    metrics = {"rollout_rewards": {"id-one": [1.0, 0.0]}, "optimizer_steps": 2}
    fake.trainings = [{"request_id": "x", "state": "finished", "job_id": "j", "artifact_id": "a2", "metrics": metrics}]
    assert reef.training("t").metrics == metrics
    # An older Reef gives none.
    del fake.trainings[0]["metrics"]
    assert reef.training("t").metrics is None


def task_directory(root: Path, name: str) -> Path:
    """A task directory with a script, a hidden file and an empty directory."""
    directory = root / name
    (directory / "tests").mkdir(parents=True)
    (directory / "empty").mkdir()
    (directory / "instruction.md").write_text(f"Solve {name}. \u00e9")
    (directory / ".hidden").write_text("")
    (directory / "tests" / "test.sh").write_text("#!/bin/bash\n")
    (directory / "tests" / "test.sh").chmod(0o755)
    return directory


def contents(directory: Path) -> dict[str, tuple[bytes, bool] | None]:
    """The bytes and the executable flag of each file below ``directory``, and None for each directory."""
    return {
        path.relative_to(directory).as_posix(): None
        if path.is_dir()
        else (path.read_bytes(), os.access(path, os.X_OK))
        for path in directory.rglob("*")
    }


def test_src_registers_task_directories_and_gets_them_back(rounds, tmp_path: Path) -> None:
    fake, reef = rounds
    one, two = (task_directory(tmp_path / "made", name) for name in ("one", "two"))
    # A hard link is a file of its own in the archive.
    os.link(one / "instruction.md", one / "same.md")
    made = reef.register_tasks(key="k", directories=[one, str(two)], split="train", title="Made")
    assert made == TaskSet("bench-1", {"one": "id-one"})
    body = fake.task_sets[-1]
    assert (set(body), body["split"], body["title"]) == ({"key", "archive", "split", "title"}, "train", "Made")
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(body["archive"])), mode="r:gz") as tar:
        assert all(member.isreg() or member.isdir() for member in tar)
        assert {name.split("/")[0] for name in tar.getnames()} == {"one", "two"}
    # The same files at another time are the same bytes.
    os.utime(one / "instruction.md", (1, 1))
    reef.register_tasks(key="k", directories=[two, one], split="train", title="Made")
    assert fake.task_sets[-1] == body

    reef.train(key="t", sets=[made, {"benchmark": "seeds"}, "set-1"])
    assert fake.trains[-1]["sets"] == [{"benchmark": "bench-1"}, {"benchmark": "seeds"}, {"name": "set-1"}]

    reef.register_tasks(key="one", directories=[one])
    fake.archives["lib/id-one"] = base64.b64decode(fake.task_sets[-1]["archive"])
    directory = reef.download_task("lib/id-one", tmp_path / "read" / "tasks")
    assert directory == tmp_path / "read" / "tasks" / "one" and contents(directory) == contents(one)
    assert [path.name for path in directory.parent.iterdir()] == ["one"]
    with pytest.raises(FileExistsError):
        reef.download_task("lib/id-one", tmp_path / "read" / "tasks")


def test_src_registers_tasks_by_id_and_lists_every_page(rounds) -> None:
    fake, reef = rounds
    made = reef.register_tasks(key="accepted", tasks=("a", "b"))
    assert fake.task_sets[-1] == {"key": "accepted", "tasks": ["a", "b"]}
    assert made.tasks == {"a": "id-a", "b": "id-b"}
    assert [task["name"] for task in reef.tasks("a set")] == [f"t{number}" for number in range(1, 7)]


def test_register_tasks_refuses_what_is_no_task_directory(rounds, tmp_path: Path) -> None:
    fake, reef = rounds
    one, other = task_directory(tmp_path, "one"), task_directory(tmp_path / "other", "one")
    linked = task_directory(tmp_path, "linked")
    (linked / "secret").symlink_to("/etc/passwd")
    for given, message in (
        ({}, "one of the two"),
        ({"directories": [one], "tasks": ["a"]}, "one of the two"),
        ({"directories": str(one)}, "are lists"),
        ({"tasks": "a"}, "are lists"),
        ({"directories": [one, other]}, "same name"),
        ({"directories": [tmp_path / "missing"]}, "not a task directory"),
        ({"directories": [one / "instruction.md"]}, "not a task directory"),
        ({"directories": ["/"]}, "not a task directory"),
        ({"directories": [linked]}, "is a link or a special file"),
    ):
        with pytest.raises(ValueError, match=message):
            reef.register_tasks(key="k", **given)
    assert fake.task_sets == []


def entry(name: str, kind: bytes = tarfile.REGTYPE, link: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, link
    return info


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([entry("one/a"), entry("../out")], "not a relative path"),
        ([entry("one/../../out")], "not a relative path"),
        ([entry("/tmp/out")], "not a relative path"),
        ([entry(".", tarfile.DIRTYPE)], "not a relative path"),
        ([entry("one/link", tarfile.SYMTYPE, "/etc"), entry("one/link/out")], "not a file or a directory"),
        ([entry("one/a"), entry("one/b", tarfile.LNKTYPE, "one/a")], "not a file or a directory"),
        ([entry("one/pipe", tarfile.FIFOTYPE)], "not a file or a directory"),
        ([entry("one")], "outside the task"),
        ([entry("one/a"), entry("two/a")], "2 tasks"),
        ([], "0 tasks"),
    ],
)
def test_a_download_writes_nothing_of_an_unsafe_archive(rounds, tmp_path: Path, entries, message: str) -> None:
    fake, reef = rounds
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for info in entries:
            tar.addfile(info)
    fake.archives["t"] = buffer.getvalue()
    target = tmp_path / "target" / "tasks"
    with pytest.raises(ValueError, match=message):
        reef.download_task("t", target)
    assert not target.parent.exists()


def test_src_reads_a_harness_and_imports_edited_files(rounds) -> None:
    fake, reef = rounds
    tree = reef.artifact_tree("artifact:a1")
    assert (tree.artifact_id, tree.adapter, tree.config_targets) == ("artifact:a1", "demo", ("primary",))
    assert tree.parts["rules"]["path"] == "rules.md"
    files = {**tree.files, "rules.md": "Be brief. Check the units."}
    assert reef.import_artifact(files, key="k", parent_artifact_id=tree.artifact_id) == "artifact:a2"
    assert fake.imports == [{"key": "k", "files": files, "parent_artifact_id": "artifact:a1"}]


def test_src_gets_the_address_and_the_key_of_the_served_model(rounds, monkeypatch) -> None:
    _, reef = rounds
    # The tests, and a scenario that serves no model, get no address.
    assert reef.model_url is None and reef.model_token is None
    monkeypatch.setenv("REEF_MODEL_GATEWAY_URL", "https://reef.test/reef/scenarios/s/evaluation/")
    reef = Reef.from_env()
    assert (reef.model_url, reef.model_token) == ("https://reef.test/reef/scenarios/s/evaluation", TOKEN)


def reads_of(fake: FakeRounds) -> list[str]:
    """The query of each read of the evaluation so far."""
    return [
        path.partition("?")[2] for method, path, _ in fake.requests if method == "GET" and "/evaluations/e" in path
    ]


def test_a_script_evaluates_waits_and_reads_every_task_once(rounds) -> None:
    fake, reef = rounds
    fake.evaluation_states = ["running", "running", "running", "finished"]
    started = reef.evaluate(key="e", artifact_id="a2", harness="terminus-2", benchmark=TaskSet("bench-1", {}))
    assert (started.evaluation_id, started.state, started.ended) == ("eval-1", "running", False)
    assert fake.evaluations == [
        {
            "key": "e",
            "rollouts_per_task": 1,
            "artifact_id": "a2",
            "harness": {"name": "terminus-2"},
            "benchmark": "bench-1",
        }
    ]
    done = reef.wait_evaluation("e", poll_s=0.01)
    assert (done.state, done.ended, done.error, done.mean_score) == ("finished", True, None, 1.0)
    assert (done.model, done.model_artifact_id) == ("base", "weights-1")
    # The state alone needs one task of each read, not every page.
    assert reads_of(fake) == ["limit=1"] * 4
    assert [task["task"] for task in done.tasks] == ["id-0", "id-1", "id-2"]
    assert done.tasks[2]["rollouts"][0]["score"] == 1.0
    assert reads_of(fake)[4:] == ["after=0", "after=2"]


def test_an_older_reef_names_no_model_of_an_evaluation(rounds) -> None:
    fake, reef = rounds
    fake.evaluation_states, fake.evaluation_model = ["finished"], {}
    read = reef.evaluation("e")
    assert (read.model, read.model_artifact_id) == (None, None)


def test_the_tests_read_the_evaluation_of_src(rounds) -> None:
    fake, reef = rounds
    fake.evaluation_states = ["failed"]
    read = reef.evaluation("e", script="src")
    assert (read.state, read.ended, read.error, read.script) == ("failed", True, "it was cancelled", "src")
    assert len(read.tasks) == 3
    assert reef.evaluation_rollout("e", 2, 0, script="src")["verifier_calls"] == [{"label": "judge", "reply": "right"}]
    assert reads_of(fake) == ["script=src&limit=1", "script=src&after=0", "script=src&after=2", "script=src"]


def test_a_script_reads_the_conversation_of_a_rollout(rounds) -> None:
    fake, reef = rounds
    read = reef.evaluation_rollout("e", 2, 0, messages=True)
    assert (read["messages"], read["messages_left_out"]) == ([{"role": "assistant", "content": "4"}], 0)
    assert "messages" not in reef.evaluation_rollout("e", 2, 0)
    assert reads_of(fake) == ["messages=true", ""]


def test_an_evaluation_sends_what_the_script_names_and_a_wait_ends_in_time(rounds) -> None:
    fake, reef = rounds
    fake.evaluation_states = ["running"]
    reef.evaluate(
        key="e",
        model="active",
        component="harness",
        collection="c",
        task_names=("id-0",),
        rollouts_per_task=3,
        max_concurrent_rollouts=2,
        max_failed_fraction=0.0,
    )
    assert fake.evaluations[-1] == {
        "key": "e",
        "model": "active",
        "component": "harness",
        "collection": "c",
        "task_names": ["id-0"],
        "rollouts_per_task": 3,
        "max_concurrent_rollouts": 2,
        "max_failed_fraction": 0.0,
    }
    options = {"max_turns": 8, "enable_summarize": False}
    reef.evaluate(key="e", model="active", harness="terminus-2", harness_kwargs=options, benchmark="b")
    assert fake.evaluations[-1] == {
        "key": "e",
        "model": "active",
        "harness": {"name": "terminus-2", "kwargs": options},
        "benchmark": "b",
        "rollouts_per_task": 1,
    }
    with pytest.raises(ValueError, match="harness_kwargs goes with harness"):
        reef.evaluate(key="e", harness_kwargs=options)
    with pytest.raises(TimeoutError, match="the evaluation 'e' is running"):
        reef.wait_evaluation("e", timeout_s=0.02, poll_s=0.01)
    with pytest.raises(TimeoutError, match="the training 't' is queued"):
        reef.wait("t", timeout_s=0.02, poll_s=0.01)


def test_a_wait_ends_at_its_timeout_when_the_poll_is_longer(monkeypatch) -> None:
    """A ``timeout_s`` of a tenth of a second with the default poll of five is a wait of a tenth, not of five, and
    what is read at the deadline still counts."""
    import time

    from reef_client import recipe

    class Value:
        def __init__(self, state: str) -> None:
            self.state = state
            self.ended = state == "finished"

    slept: list[float] = []
    sleep = time.sleep
    monkeypatch.setattr(recipe.time, "sleep", lambda seconds: (slept.append(seconds), sleep(seconds))[0])
    reads = iter([Value("running"), Value("finished")])
    assert recipe.wait_until_ended(lambda: next(reads), "the training 't'", 0.1, 5.0).state == "finished"
    assert len(slept) == 1 and 0 < slept[0] <= 0.1
    with pytest.raises(TimeoutError, match="the training 't' is running after 0.1 s"):
        recipe.wait_until_ended(lambda: Value("running"), "the training 't'", 0.1, 5.0)
    # Without a timeout each wait is the poll.
    slept.clear()
    reads = iter([Value("running"), Value("finished")])
    recipe.wait_until_ended(lambda: next(reads), "x", None, 0.01)
    assert slept == [0.01]


@pytest.mark.parametrize(
    ("reward", "metrics", "named"),
    [(float("nan"), {}, "reward"), (0.5, {"serving": float("inf")}, "serving")],
)
def test_a_decision_with_a_number_that_is_no_number_writes_no_file(rounds, tmp_path: Path, reward, metrics, named):
    """``NaN`` in ``reward.json`` is no JSON, and what its reader makes of it is not the script's to know."""
    _, reef = rounds
    with pytest.raises(ValueError, match=f"{named} must be a finite number"):
        reef.decide(activate=None, reason="r", reward=reward, metrics=metrics, logs_dir=tmp_path / "verifier")
    assert not (tmp_path / "verifier").exists()

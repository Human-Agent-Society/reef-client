"""A wait that runs for hours sits out a Reef that restarts, and still ends at once on a failure that will not pass.

Each wait reads again and again. One read that fails, because Reef restarts or a connection drops, used to end the
whole wait, and with it the script that had waited an hour for its training.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import urllib.error
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client import ReefClient, ReefClientError
from reef_client import recipe as recipe_module
from reef_client._http import OUTAGE_S, Patience
from reef_client.errors import TRANSIENT_STATUSES, is_transient

STARTING = {"artifact_id": "a1", "state": "starting", "error": None}
READY = {"artifact_id": "a1", "state": "ready", "error": None}
DROP = "drop"


def commit(number: int, operation: str = "training", activated: bool = True) -> dict[str, Any]:
    return {"commit_number": number, "operation": operation, "activated": activated}


def page(*commits: dict[str, Any]) -> dict[str, Any]:
    return {"commits": list(commits), "next_after_commit_number": None}


class Script:
    """A Reef that gives the answers of ``answers`` in turn, the last one again and again: a JSON value with status
    200, a ``(status, body)``, or ``DROP`` for a connection closed without an answer."""

    def __init__(self) -> None:
        self.answers: list[Any] = []
        self.paths: list[str] = []
        self.lock = threading.Lock()

    def next(self, path: str) -> Any:
        with self.lock:
            self.paths.append(path)
            return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture
def reef() -> Iterator[tuple[Script, ReefClient]]:
    script = Script()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_GET(self) -> None:
            answer = script.next(self.path)
            if answer == DROP:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            status, value = answer if isinstance(answer, tuple) else (200, answer)
            body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain" if isinstance(value, str) else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield script, ReefClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=5)
    finally:
        server.shutdown()
        server.server_close()


def test_the_inference_wait_sits_out_a_restart(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    script.answers = [STARTING, (503, "restarting"), DROP, (502, "<html>Bad Gateway</html>"), STARTING, READY]
    assert client.wait_for_inference("s", timeout_s=10, poll_interval_s=0.005) == READY
    assert len(script.paths) == 6


def test_the_commit_wait_reads_the_same_page_again_after_a_read_that_failed(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    first = {"commits": [commit(1, "sync")], "next_after_commit_number": 1}
    script.answers = [
        first,
        DROP,
        (503, "restarting"),
        page(commit(2, activated=False)),
        page(),
        DROP,
        page(commit(3)),
    ]
    assert client.wait_for_commit("s", after_commit_number=0, timeout_s=10, poll_interval_s=0.005) == commit(3)
    cursors = [path.split("after_commit_number=")[1].split("&")[0] for path in script.paths]
    # The page after commit 1 failed twice and was read a third time; no commit is skipped or read as new twice.
    assert cursors == ["0", "1", "1", "1", "2", "2", "2"]


@pytest.mark.parametrize("answer", [(503, "starting"), DROP])
def test_a_wait_whose_first_read_fails_raises_it(reef: tuple[Script, ReefClient], answer: Any) -> None:
    """Nothing shows yet that the address is right: a wait of hours does not start on one that never answers."""
    script, client = reef
    script.answers = [answer, READY]
    with pytest.raises((ReefClientError, OSError, http.client.HTTPException)):
        client.wait_for_inference("s", timeout_s=10, poll_interval_s=0.005)
    assert len(script.paths) == 1


@pytest.mark.parametrize(
    "refusal",
    [
        (404, "unknown scenario"),
        (401, "no token"),
        (503, {"error": {"code": "engine_gone", "message": "no", "retryable": False}}),
        "<html>a page that is not Reef's</html>",
    ],
)
def test_a_wait_raises_a_failure_that_will_not_pass(reef: tuple[Script, ReefClient], refusal: Any) -> None:
    script, client = reef
    script.answers = [STARTING, refusal, READY]
    with pytest.raises(ReefClientError):
        client.wait_for_inference("s", timeout_s=10, poll_interval_s=0.005)
    assert len(script.paths) == 2


def test_a_wait_sits_out_a_refusal_that_reef_marks_as_one_that_can_pass(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    busy = (409, {"error": {"code": "engine_busy", "message": "later", "retryable": True}, "request_id": "r1"})
    script.answers = [STARTING, busy, READY]
    assert client.wait_for_inference("s", timeout_s=10, poll_interval_s=0.005) == READY


def test_a_wait_raises_the_failure_of_an_outage_that_lasts(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    script.answers = [STARTING, (503, "gone for good")]
    with pytest.raises(ReefClientError, match="gone for good") as raised:
        client.wait_for_inference("s", timeout_s=30, poll_interval_s=0.005, outage_s=0.05)
    assert raised.value.status == 503
    assert len(script.paths) > 3  # it read on for the time of the outage


def test_no_patience_raises_the_first_failure(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    script.answers = [STARTING, (503, "restarting"), READY]
    with pytest.raises(ReefClientError):
        client.wait_for_inference("s", timeout_s=10, poll_interval_s=0.005, outage_s=0)
    # One dropped read is sent again by the connection layer, on a new connection; two in a row are a failure.
    script.answers = [page(), DROP, DROP, page(commit(1))]
    with pytest.raises((OSError, http.client.HTTPException)):
        client.wait_for_commit("s", after_commit_number=0, timeout_s=10, poll_interval_s=0.005, outage_s=0)


def test_a_wait_that_ends_in_an_outage_says_so(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    script.answers = [STARTING, (503, "restarting")]
    with pytest.raises(TimeoutError, match=r"still starting after 0\.05 s; .*Reef has not answered for") as raised:
        client.wait_for_inference("s", timeout_s=0.05, poll_interval_s=0.005)
    assert isinstance(raised.value.__cause__, ReefClientError)
    script.answers = [page(commit(1, activated=False)), DROP]
    with pytest.raises(TimeoutError, match="the last was commit 1.*Reef has not answered for") as raised:
        client.wait_for_commit("s", after_commit_number=0, timeout_s=0.05, poll_interval_s=0.005)
    assert raised.value.__cause__ is not None


def test_a_wait_that_ends_while_reef_answers_names_no_outage(reef: tuple[Script, ReefClient]) -> None:
    script, client = reef
    script.answers = [STARTING, (503, "restarting"), STARTING]
    with pytest.raises(TimeoutError) as raised:
        client.wait_for_inference("s", timeout_s=0.05, poll_interval_s=0.005)
    assert "not answered" not in str(raised.value) and raised.value.__cause__ is None


def test_a_wait_refuses_a_negative_outage(reef: tuple[Script, ReefClient]) -> None:
    _script, client = reef
    with pytest.raises(ValueError, match="outage_s"):
        client.wait_for_inference("s", timeout_s=1, outage_s=-1)
    with pytest.raises(ValueError, match="outage_s"):
        client.wait_for_commit("s", after_commit_number=0, timeout_s=1, outage_s=-1)


# -- the waits of a recipe script --------------------------------------------------------------------------------------


@dataclass
class Job:
    state: str

    @property
    def ended(self) -> bool:
        return self.state == "finished"


def reads_of(*steps: Any) -> Any:
    remaining = list(steps)

    def read() -> Job:
        step = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        if isinstance(step, Exception):
            raise step
        return Job(step)

    return read


def test_the_wait_of_a_script_sits_out_reads_that_fail() -> None:
    read = reads_of(
        "running",
        ReefClientError(503, "restarting"),
        ConnectionRefusedError("refused"),
        urllib.error.URLError(TimeoutError("timed out")),
        http.client.IncompleteRead(b"half"),
        "running",
        "finished",
    )
    assert recipe_module.wait_until_ended(read, "the training 't'", 10, 0.001).state == "finished"
    assert recipe_module.wait_until_ended(read, "the training 't'", None, 0.001).ended


def test_the_wait_of_a_script_raises_what_will_not_pass_and_what_lasts() -> None:
    with pytest.raises(ReefClientError, match="404"):
        recipe_module.wait_until_ended(reads_of("running", ReefClientError(404, "no such key")), "t", 10, 0.001)
    with pytest.raises(KeyError):  # a fault of the code is no outage
        recipe_module.wait_until_ended(reads_of("running", KeyError("state")), "t", 10, 0.001)
    with pytest.raises(ConnectionRefusedError):
        recipe_module.wait_until_ended(reads_of(ConnectionRefusedError("refused"), "finished"), "t", 10, 0.001)
    with pytest.raises(ReefClientError, match="503"):
        recipe_module.wait_until_ended(reads_of("running", ReefClientError(503, "down")), "t", None, 0.001, 0.03)
    with pytest.raises(TimeoutError, match=r"t is running after 0\.03 s; Reef has not answered for"):
        recipe_module.wait_until_ended(reads_of("running", ReefClientError(503, "down")), "t", 0.03, 0.001)


def test_the_waits_of_a_script_pass_their_outage_on(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Any, ...]] = []
    monkeypatch.setattr(recipe_module, "wait_until_ended", lambda *args: seen.append(args[1:]) or "ended")
    script = recipe_module.Reef.__new__(recipe_module.Reef)
    assert script.wait("t") == "ended" and script.wait_evaluation("e", outage_s=5, poll_s=1) == "ended"
    assert seen == [("the training 't'", None, 5.0, OUTAGE_S), ("the evaluation 'e'", None, 1, 5)]


# -- what counts as a failure that can pass ------------------------------------------------------------------------------


def test_what_can_pass() -> None:
    for status in TRANSIENT_STATUSES:
        assert is_transient(ReefClientError(status, "x"))
    for status in (400, 401, 403, 404, 409, 422, 501):
        assert not is_transient(ReefClientError(status, "x"))
    assert not is_transient(ReefClientError(200, "the answer is not JSON"))
    marked = json.dumps({"error": {"code": "c", "message": "m", "retryable": True}})
    assert is_transient(ReefClientError(409, marked))
    assert not is_transient(ReefClientError(503, marked.replace("true", "false")))
    for error in (
        ConnectionResetError(),
        TimeoutError(),
        urllib.error.URLError("refused"),
        http.client.RemoteDisconnected("closed"),
        http.client.IncompleteRead(b""),
    ):
        assert is_transient(error)
    for fault in (ValueError("x"), KeyError("x"), RuntimeError("x")):
        assert not is_transient(fault)


def test_patience_counts_an_outage_from_its_first_failure_and_forgets_it_at_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    monkeypatch.setattr("reef_client._http.time.monotonic", lambda: now[0])
    patience = Patience(10)

    def failing() -> str:
        raise ConnectionResetError("reset")

    assert patience.read(lambda: "a") == "a"
    assert patience.read(failing) is None and patience.error is not None
    now[0] += 9.9
    assert patience.read(failing) is None
    assert patience.unanswered() == "; Reef has not answered for 10 s: reset"
    assert patience.read(lambda: "b") == "b" and patience.error is None
    now[0] += 9.9
    assert patience.read(failing) is None  # a new outage, counted from here
    now[0] += 10
    with pytest.raises(ConnectionResetError):
        patience.read(failing)

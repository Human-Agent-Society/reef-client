"""ReefClient's scenario, readiness and record helpers against a stub Reef service."""

from __future__ import annotations

import json
import os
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


ENVELOPE = {
    "error": {"code": "model_not_ready", "message": "the model loads", "retryable": True, "details": {}},
    "request_id": "4f0c",
}


@pytest.mark.parametrize(
    ("body", "code", "message", "retryable", "request_id"),
    [
        (json.dumps(ENVELOPE), "model_not_ready", "the model loads", True, "4f0c"),
        ("model_not_ready: the model loads", "model_not_ready", "the model loads", None, None),
        ("action_conflict: two\nlines: here", "action_conflict", "two\nlines: here", None, None),
        ("unknown scenario 'math'", None, "unknown scenario 'math'", None, None),
        ("tree: a path is no string", None, "tree: a path is no string", None, None),
        ("404: Not Found", None, "404: Not Found", None, None),
        ('{"error": {"message": "slow down", "code": "rate"}}', "rate", "slow down", None, None),
        ('{"error": {"type": "inference_starting", "message": "wait"}}', "inference_starting", "wait", None, None),
        ('{"error": {"type": "bad", "code": null, "message": "no"}}', "bad", "no", None, None),
        ('{"error": {"code": 402, "message": "no credits"}}', None, "no credits", None, None),
        ('{"error": "Trace body is unavailable."}', None, "Trace body is unavailable.", None, None),
        ('{"detail": "x"}', None, '{"detail": "x"}', None, None),
        ('["x"]', None, '["x"]', None, None),
        ("", None, "", None, None),
    ],
)
def test_an_error_reads_the_code_and_the_message_of_each_body(body, code, message, retryable, request_id):
    error = ReefClientError(409, body, "application/json; charset=utf-8")
    assert (error.code, error.message, error.retryable, error.request_id) == (code, message, retryable, request_id)
    # What callers of an earlier release read stays.
    assert (error.status, error.body, error.content_type) == (409, body, "application/json")
    assert str(error) == f"Reef service returned 409: {body}"


def test_wait_ready_uses_its_whole_timeout_when_the_interval_is_longer(reef):
    # One failure, then ready: with an interval above the timeout, the client still asks again before it gives up.
    _Reef.healthz_failures = 1
    reef.wait_ready(timeout_s=0.3, interval_s=60)
    assert _Reef.healthz_failures == 0


def test_a_skill_that_reef_refuses_raises_the_error_of_every_other_call(reef):
    from reef_client import fetch_skill

    with pytest.raises(ReefClientError) as refused:
        fetch_skill(reef.service_url, "s", token="t")
    assert (refused.value.status, refused.value.message) == (404, "no /reef/harness")


def test_the_moved_names_are_the_same_objects_at_their_old_place():
    from reef_client import client, errors, report_schema

    assert client.ReefClientError is errors.ReefClientError is ReefClientError
    assert client.check_schema_value is report_schema.check_schema_value
    assert client.CODED_TEXT is errors.CODED_TEXT


def test_the_arguments_of_a_post_own_their_headers_whatever_the_case_of_an_extra_one():
    from reef_client._http import merged_headers, with_query

    own = {"x-reef-scenario": "mine", "Authorization": "Bearer t"}
    extra = {"X-Reef-Scenario": "theirs", "authorization": "Bearer other", "X-Trace": "1"}
    assert merged_headers(own, extra) == {**own, "X-Trace": "1"}
    assert with_query("/p", a=1, b=None, c="x y") == "/p?a=1&c=x+y"
    assert with_query("/p", a=None) == "/p"


class _Redirecting(BaseHTTPRequestHandler):
    """A Reef that redirects: ``/reef/scenarios`` to its own ``/moved``, anything else to another host."""

    other = ""
    seen: ClassVar[list[tuple[str, str, str | None]]] = []

    def log_message(self, *_args):
        pass

    def answer(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).seen.append((self.command, self.path, self.headers.get("Authorization")))
        if self.path == "/moved":
            body = b'{"scenarios": [{"scenario": "a"}]}'
            self.send_response(200)
        else:
            body = b""
            self.send_response(302)
            self.send_header("Location", "/moved" if self.path == "/reef/scenarios" else f"{self.other}/taken")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = answer


@pytest.fixture
def redirecting():
    _Redirecting.seen.clear()
    other = ThreadingHTTPServer(("127.0.0.1", 0), _Redirecting)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Redirecting)
    # ``localhost`` is another origin than ``127.0.0.1``, with the same listener behind it.
    _Redirecting.other = f"http://localhost:{other.server_port}"
    for each in (other, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield ReefClient(f"http://127.0.0.1:{server.server_port}", token="secret")
    for each in (other, server):
        each.shutdown()
        each.server_close()


def test_a_read_follows_a_redirect_of_the_same_origin(redirecting):
    assert redirecting.scenarios() == [{"scenario": "a"}]
    assert _Redirecting.seen == [("GET", "/reef/scenarios", "Bearer secret"), ("GET", "/moved", "Bearer secret")]


def test_the_token_never_follows_a_redirect_to_another_host(redirecting):
    with pytest.raises(ReefClientError) as refused:
        redirecting.get("/elsewhere")
    assert refused.value.status == 302 and "/taken" in refused.value.message
    # The other host got no request at all, so no token.
    assert _Redirecting.seen == [("GET", "/elsewhere", "Bearer secret")]


def test_a_redirected_post_is_an_error_and_not_the_answer_of_a_read(redirecting):
    # urllib would send the report again as a GET without its body, and return what that read answers.
    with pytest.raises(ReefClientError) as refused:
        redirecting.create_scenario("a")
    assert refused.value.status == 302 and "does not follow for a POST" in refused.value.message
    assert _Redirecting.seen == [("POST", "/reef/scenarios", "Bearer secret")]


def test_an_address_that_is_not_http_is_refused_before_any_call(tmp_path):
    (tmp_path / "healthz").write_text("{}")
    with pytest.raises(ValueError, match="http:// or https://"):
        ReefClient(f"file://{tmp_path}").get("/healthz")


def test_the_origin_of_an_address_is_its_scheme_host_and_port():
    from reef_client._redirects import origin

    assert origin("http://Reef.example/a") == origin("http://reef.example:80/b?c") == ("http", "reef.example", 80)
    assert origin("https://reef.example") == ("https", "reef.example", 443)
    assert origin("https://reef.example") != origin("http://reef.example")
    assert origin("http://reef.example:8900") != origin("http://reef.example")
    with pytest.raises(ValueError):
        origin("http://reef.example:port/")


def test_the_https_handler_is_made_at_the_first_https_call_and_not_for_http(reef, monkeypatch):
    """Making it reads the certificates of the machine, which a client of a Reef over http never needs."""
    import urllib.request

    from reef_client import _redirects

    made: list[FakeHTTPS] = []

    class FakeHTTPS:
        def __init__(self) -> None:
            made.append(self)
            self.parents: list[object] = []
            self.opened: list[str] = []

        def add_parent(self, parent: object) -> None:
            self.parents.append(parent)

        def https_request(self, request: urllib.request.Request) -> urllib.request.Request:
            return request

        def https_open(self, request: urllib.request.Request) -> object:
            # A call through a proxy comes here, as the machine of the test may have one for https.
            self.opened.append(request.full_url)
            raise OSError("no network in this test")

    really_open = _redirects.kept_open

    def kept_open(request: urllib.request.Request, scheme: str, **arguments: object) -> object:
        if scheme == "http":
            return really_open(request, scheme, **arguments)
        # An https call that goes straight to its host comes here, once the handler was made.
        assert len(made) == 1
        made[0].opened.append(request.full_url)
        raise OSError("no network in this test")

    monkeypatch.setattr(urllib.request, "HTTPSHandler", FakeHTTPS)
    monkeypatch.setattr(_redirects, "kept_open", kept_open)
    _redirects.opener.cache_clear()
    try:
        reef.create_scenario("made-over-http")
        assert made == []
        for _ in range(2):
            with pytest.raises(OSError, match="no network"):
                ReefClient("https://reef.example").create_scenario("s")
        assert len(made) == 1 and made[0].parents == [_redirects.opener()]
        assert made[0].opened == ["https://reef.example/reef/scenarios"] * 2
    finally:
        _redirects.opener.cache_clear()


def test_the_opener_handles_what_the_standard_one_does_for_http_and_https():
    import urllib.request

    from reef_client._redirects import opener

    ours, standard = opener(), urllib.request.build_opener()
    for table in ("handle_open", "handle_error", "process_request", "process_response"):
        kinds = {
            kind: [type(handler).__name__ for handler in handlers] for kind, handlers in getattr(ours, table).items()
        }
        expected = {
            kind: [type(handler).__name__ for handler in handlers]
            for kind, handlers in getattr(standard, table).items()
            if kind not in ("data", "file", "ftp")
        }
        named = (
            str(kinds)
            .replace("SameOriginRedirects", "HTTPRedirectHandler")
            .replace("HTTPSAtFirstUse", "HTTPSHandler")
            .replace("KeptHTTP", "HTTPHandler")
        )
        assert named == str(expected), table


def test_an_answer_that_is_not_json_is_a_refusal_and_a_wait_goes_on() -> None:
    """A proxy in front of a Reef that is starting answers with a page of its own: the wait for Reef goes on, and
    any other call raises what a caller of Reef already handles, not a ``ValueError`` of the JSON parser."""

    class Portal(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            body = b"<html>Sign in to the network</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Portal)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        client = ReefClient(f"http://127.0.0.1:{server.server_address[1]}")
        with pytest.raises(ReefClientError, match="not JSON") as refused:
            client.scenarios()
        assert refused.value.status == 200 and "Sign in" in refused.value.message
        with pytest.raises(TimeoutError, match="did not answer /healthz"):
            client.wait_ready(timeout_s=0.2, interval_s=0.05)
    finally:
        server.shutdown()
        server.server_close()


def test_a_skill_is_written_once_and_over_a_file_that_is_not_its_text(tmp_path) -> None:
    from reef_client import sync_skill

    class Harness(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({"artifact_version": "v3", "files": {"skills/SKILL.md": "# Skill\nBe brief. \u00e9\n"}})
            self.send_response(200)
            self.send_header("Content-Length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Harness)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    out = tmp_path / "skills" / "SKILL.md"
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        assert sync_skill(url, "s", out) == ("v3", True)
        assert out.read_text(encoding="utf-8") == "# Skill\nBe brief. \u00e9\n"
        assert sync_skill(url, "s", out) == ("v3", False)
        # A file that is not UTF-8 is another text: it is written over, where it raised ``UnicodeDecodeError``.
        out.write_bytes(b"\xff\xfe old")
        assert sync_skill(url, "s", out) == ("v3", True) and sync_skill(url, "s", out) == ("v3", False)
        # The file is replaced in one step: an agent that has the old one open reads the old one to its end, and
        # no part of a write is left beside it.
        out.write_text("old text\n", encoding="utf-8")
        out.chmod(0o640)
        with out.open(encoding="utf-8") as held:
            assert sync_skill(url, "s", out) == ("v3", True)
            assert held.read() == "old text\n"
        assert out.read_text(encoding="utf-8") == "# Skill\nBe brief. \u00e9\n"
        assert out.stat().st_mode & 0o777 == 0o640 and [each.name for each in out.parent.iterdir()] == ["SKILL.md"]
        # A link stays a link, and the file that it names gets the text.
        linked = tmp_path / "agent" / "SKILL.md"
        linked.parent.mkdir()
        out.write_text("old text\n", encoding="utf-8")
        linked.symlink_to(out)
        assert sync_skill(url, "s", linked) == ("v3", True)
        assert linked.is_symlink() and out.read_text(encoding="utf-8") == "# Skill\nBe brief. \u00e9\n"
        # A write that fails leaves the file of before and nothing else.
        out.write_text("old text\n", encoding="utf-8")
        out.parent.chmod(0o500)
        try:
            if not os.access(out.parent, os.W_OK):  # root writes where the mode forbids it
                with pytest.raises(OSError):
                    sync_skill(url, "s", out)
                assert out.read_text(encoding="utf-8") == "old text\n"
        finally:
            out.parent.chmod(0o700)
        assert [each.name for each in out.parent.iterdir()] == ["SKILL.md"]
    finally:
        server.shutdown()
        server.server_close()

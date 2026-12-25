"""Serve mode that is told to stop answers the calls that agents already wait for, and then ends.

SIGTERM is how a container and a supervisor stop a process. Its default ended the sidecar at once, in the middle of
every answer on its way to an agent.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import reef_client
from reef_client.serve import ServeConfig, ServeState, main

ANSWER = {"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "after the wait"}}]}


class SlowUpstream(BaseHTTPRequestHandler):
    """Answers a call after ``wait`` seconds, as a model that is still writing."""

    protocol_version = "HTTP/1.1"
    wait = 1.0
    started = threading.Event()

    def log_message(self, *_args: Any) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).started.set()
        time.sleep(self.wait)
        body = json.dumps(ANSWER).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture
def sidecar() -> Iterator[tuple[subprocess.Popen[str], int]]:
    SlowUpstream.started.clear()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), SlowUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    port = free_port()
    command = [sys.executable, "-m", "reef_client", "serve", "--listen", str(port), "--stop-grace", "0.3"]
    command += ["--upstream", f"http://127.0.0.1:{upstream.server_address[1]}"]
    environment = {**os.environ, "PYTHONPATH": str(Path(reef_client.__file__).parent.parent)}
    process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None and "listening" in process.stdout.readline()
        yield process, port
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        upstream.shutdown()
        upstream.server_close()


def call(port: int, results: list[Any]) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("POST", "/v1/chat/completions", body=json.dumps({"model": "m"}))
        response = connection.getresponse()
        results.append((response.status, json.loads(response.read())))
    except Exception as error:
        results.append(error)
    finally:
        connection.close()


def test_a_call_in_progress_is_answered_after_the_stop(sidecar: tuple[subprocess.Popen[str], int]) -> None:
    process, port = sidecar
    SlowUpstream.wait = 0.2  # shorter than the grace of the fixture
    results: list[Any] = []
    agent = threading.Thread(target=call, args=(port, results))
    agent.start()
    assert SlowUpstream.started.wait(10)
    process.send_signal(signal.SIGTERM)
    agent.join(10)
    assert results == [(200, ANSWER)]
    assert process.wait(10) == 0
    # It takes no new connection once it was told to stop.
    with pytest.raises(OSError):
        http.client.HTTPConnection("127.0.0.1", port, timeout=2).request("GET", "/_captures")


def test_a_stop_does_not_wait_past_its_grace_and_says_what_it_left(sidecar: tuple[subprocess.Popen[str], int]) -> None:
    process, port = sidecar
    SlowUpstream.wait = 3.0  # longer than the grace
    results: list[Any] = []
    agent = threading.Thread(target=call, args=(port, results))
    agent.start()
    assert SlowUpstream.started.wait(10)
    started = time.monotonic()
    process.send_signal(signal.SIGTERM)
    assert process.wait(10) == 0 and time.monotonic() - started < 2.5
    assert process.stderr is not None
    assert "1 calls were still in progress 0.3 s after the stop" in process.stderr.read()
    agent.join(10)
    assert len(results) == 1 and isinstance(results[0], Exception)


def test_a_stop_with_nothing_in_progress_ends_at_once(sidecar: tuple[subprocess.Popen[str], int]) -> None:
    process, port = sidecar
    # An agent's connection that waits between two calls does not hold the stop up.
    waiting = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    waiting.request("GET", "/_captures")
    assert json.loads(waiting.getresponse().read()) == {"turns": [], "dropped": 0}
    started = time.monotonic()
    process.send_signal(signal.SIGTERM)
    assert process.wait(10) == 0 and time.monotonic() - started < 2
    assert process.stderr is not None and process.stderr.read() == ""
    waiting.close()


def test_the_requests_in_progress_are_counted() -> None:
    state = ServeState(ServeConfig(upstream="http://127.0.0.1:1"), store=None, upstream_root="")  # type: ignore[arg-type]
    assert state.wait_until_idle(0)
    with state.answering():
        with state.answering():
            assert state.in_progress == 2
        assert not state.wait_until_idle(0.01)
        waited: list[bool] = []
        waiter = threading.Thread(target=lambda: waited.append(state.wait_until_idle(5)))
        waiter.start()
    waiter.join(5)
    assert waited == [True] and state.in_progress == 0


def test_the_command_line_takes_the_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[ServeConfig] = []
    monkeypatch.setattr("reef_client.serve.run", seen.append)
    main(["--upstream", "http://127.0.0.1:1"])
    main(["--upstream", "http://127.0.0.1:1", "--stop-grace", "5"])
    assert [config.stop_grace_s for config in seen] == [30.0, 5.0]
    with pytest.raises(ValueError, match="stop_grace_s"):
        ServeConfig(upstream="http://127.0.0.1:1", stop_grace_s=-1)

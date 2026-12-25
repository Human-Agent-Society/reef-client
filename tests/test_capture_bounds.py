"""The capture store keeps a bounded number of bytes when asked, and says how many turns its bounds removed.

An agent sends its whole conversation with every call. The store kept the last 10,000 turns whatever their size,
so a long session could fill the memory of its sidecar, and a turn that the bound removed was gone without a sign.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from reef_client.capture import CapturedTurn, CaptureStore, kept_bytes
from reef_client.serve import ServeConfig, ServeServer, build_handler, main


def turn(text: str, response: Any = None) -> CapturedTurn:
    return CapturedTurn("s", "/v1/chat/completions", 200, {"t": text}, response, None, False, 0.0)


def texts(store: CaptureStore) -> list[str]:
    return [kept["request"]["t"] for kept in store.snapshot()]


def test_the_bytes_of_a_turn_are_those_of_its_request_and_response_as_json() -> None:
    assert kept_bytes(turn("abc")) == len('{"t":"abc"}')
    assert kept_bytes(turn("é", {"r": [1, 2]})) == len('{"t":"é"}') + len('{"r":[1,2]}')
    assert kept_bytes(CapturedTurn("s", "/", 502, None, None, None, False, 0.0)) == 0
    loop: dict[str, Any] = {}
    loop["self"] = loop
    assert kept_bytes(turn("x", loop)) == len('{"t":"x"}')  # what cannot be written counts as nothing
    assert kept_bytes(turn("x", {"when": object})) > len('{"t":"x"}')  # what is no JSON counts as its text


def test_a_store_with_a_byte_bound_drops_its_oldest_turns() -> None:
    each = kept_bytes(turn("a" * 100))
    store = CaptureStore(max_bytes=each * 3)
    for name in "abcde":
        store.add(turn(name * 100))
    assert texts(store) == ["c" * 100, "d" * 100, "e" * 100]
    assert store.dropped == 2
    store.add(turn("f" * 200))  # nearly as large as two: two more go
    assert texts(store) == ["e" * 100, "f" * 200]
    assert store.dropped == 4


def test_a_turn_larger_than_the_bound_is_still_kept_alone() -> None:
    store = CaptureStore(max_bytes=50)
    store.add(turn("a"))
    store.add(turn("b" * 1000))
    assert texts(store) == ["b" * 1000] and store.dropped == 1
    store.add(turn("c"))
    assert texts(store) == ["c"] and store.dropped == 2


def test_the_count_bound_holds_as_before_and_counts_what_it_drops() -> None:
    store = CaptureStore(limit=2)
    for name in "abc":
        store.add(turn(name * 10000))
    assert texts(store) == ["b" * 10000, "c" * 10000] and store.dropped == 1 and len(store) == 2
    nothing = CaptureStore(limit=0)
    nothing.add(turn("a"))
    assert len(nothing) == 0 and nothing.dropped == 1
    both = CaptureStore(limit=2, max_bytes=10**9)
    for name in "abc":
        both.add(turn(name))
    assert texts(both) == ["b", "c"]


def test_a_clear_empties_the_store_and_its_count_of_dropped_turns() -> None:
    each = kept_bytes(turn("a" * 100))
    store = CaptureStore(max_bytes=each * 2)
    for name in "abc":
        store.add(turn(name * 100))
    assert store.clear() == 2 and store.dropped == 0 and len(store) == 0
    for name in "de":
        store.add(turn(name * 100))
    assert texts(store) == ["d" * 100, "e" * 100] and store.dropped == 0  # the bytes were counted from zero again


def test_a_store_without_a_byte_bound_measures_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_turn: CapturedTurn) -> int:
        raise AssertionError("measured")

    monkeypatch.setattr("reef_client.capture.kept_bytes", fail)
    store = CaptureStore()
    store.add(turn("a"))
    assert len(store) == 1


def test_a_store_refuses_bounds_that_mean_nothing() -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        CaptureStore(max_bytes=0)
    with pytest.raises(ValueError, match="limit"):
        CaptureStore(limit=-1)
    with pytest.raises(ValueError, match="capture_bytes"):
        ServeConfig(upstream="http://127.0.0.1:1", capture_bytes=0)


def test_many_threads_leave_the_store_within_its_bound() -> None:
    each = kept_bytes(turn("a" * 100))
    store = CaptureStore(max_bytes=each * 10)

    def fill() -> None:
        for _ in range(200):
            store.add(turn("a" * 100))

    threads = [threading.Thread(target=fill) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store) == 10 and store.dropped == 1590 and store._bytes == each * 10


def test_the_sidecar_bounds_its_captures_and_says_what_it_dropped() -> None:
    class Upstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"id": "c", "choices": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    config = ServeConfig(upstream=f"http://127.0.0.1:{upstream.server_address[1]}", listen_port=0, capture_bytes=2500)
    server = ServeServer(
        ("127.0.0.1", 0), build_handler(config, CaptureStore(config.capture_limit, config.capture_bytes))
    )
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, daemon=True).start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)

        def call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            connection.request(method, path, body=None if body is None else json.dumps(body))
            return json.loads(connection.getresponse().read())

        for number in range(5):
            call("POST", "/v1/chat/completions", {"n": number, "pad": "x" * 1000})
        captures = call("GET", "/_captures")
        assert [kept["request"]["n"] for kept in captures["turns"]] == [3, 4] and captures["dropped"] == 3
        assert call("DELETE", "/_captures") == {"cleared": 2}
        assert call("GET", "/_captures") == {"turns": [], "dropped": 0}
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_the_command_line_takes_the_byte_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[ServeConfig] = []
    monkeypatch.setattr("reef_client.serve.run", seen.append)
    main(["--upstream", "http://127.0.0.1:1"])
    main(["--upstream", "http://127.0.0.1:1", "--capture-bytes", "1000000"])
    assert [config.capture_bytes for config in seen] == [None, 1000000]
    with pytest.raises(SystemExit):
        main(["--upstream", "http://127.0.0.1:1", "--capture-bytes", "0"])

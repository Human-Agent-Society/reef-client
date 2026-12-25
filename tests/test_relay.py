"""``Relay`` is the forwarding code of serve mode, usable from another server's handler.

A gateway that holds the provider key has its own routes, headers and upstream URL. It forwards with ``Relay`` and
gets the same streaming and the whole answer as an ``Exchange``. Serve mode itself forwards to the path of its
upstream URL.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from reef_client.serve import CaptureStore, Exchange, Relay, ServeConfig, build_handler

COMPLETION = {
    "id": "c1",
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
}
CHUNKS = [
    {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hel"}}]},
    {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
]


class Upstream(BaseHTTPRequestHandler):
    """A provider under ``/prefix``: a stream for ``stream``, a 429 for the model ``busy``, else a completion."""

    protocol_version = "HTTP/1.1"
    seen: list[tuple[str, dict[str, str], dict]] = []

    def log_message(self, *_args):
        pass

    def answer(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        Upstream.seen.append((self.path, {key.lower(): value for key, value in self.headers.items()}, request))
        if not self.path.startswith("/prefix/v1/"):
            self.answer(404, "application/json", b'{"error": {"message": "no such route"}}')
        elif request.get("model") == "busy":
            self.answer(429, "application/json", b'{"error": {"message": "slow down"}}')
        elif request.get("model") == "refused":
            self.answer(429, "application/json", b'"rate limited"')
        elif request.get("stream"):
            events = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in CHUNKS) + "data: [DONE]\n\n"
            self.answer(200, "text/event-stream", events.encode())
        else:
            self.answer(200, "application/json", json.dumps(COMPLETION).encode())


class Gateway(BaseHTTPRequestHandler):
    """A server with its own route and its own upstream credential, which forwards with ``Relay``."""

    protocol_version = "HTTP/1.1"
    upstream = ""
    exchanges: list[Exchange] = []

    def log_message(self, *_args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        body = json.dumps({**payload, "model": payload.get("model") or "bound"}).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer provider-key"}
        relay = Relay(self, timeout_s=5.0, early_sse_head=False)
        if self.path != "/agent/v1/chat/completions":
            relay.reply_error(404, "the gateway serves no such route")
            return
        Gateway.exchanges.append(
            relay.forward(
                "POST",
                f"{Gateway.upstream}/v1/chat/completions",
                body,
                headers,
                client_stream=payload.get("stream") is True,
            )
        )


def serve(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def post(port: int, path: str, payload: dict) -> tuple[int, str, bytes]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer agent-key"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.headers.get("Content-Type", ""), error.read()


def exchange(count: int) -> Exchange:
    """The exchange ``count`` of the gateway, which appends it only after the client has its answer."""
    deadline = time.monotonic() + 10
    while len(Gateway.exchanges) < count and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(Gateway.exchanges) == count
    return Gateway.exchanges[-1]


def test_a_server_forwards_with_its_own_route_headers_and_upstream_path():
    upstream = serve(Upstream)
    Upstream.seen.clear()
    Gateway.exchanges.clear()
    Gateway.upstream = f"http://127.0.0.1:{upstream.server_address[1]}/prefix"
    gateway = serve(Gateway)
    port = gateway.server_address[1]
    try:
        status, content_type, body = post(port, "/agent/v1/chat/completions", {"messages": []})
        assert (status, content_type, json.loads(body)) == (200, "application/json", COMPLETION)
        path, headers, request = Upstream.seen[-1]
        # The upstream gets the gateway's path, key and body, not the agent's.
        assert (path, headers["authorization"], request["model"]) == (
            "/prefix/v1/chat/completions",
            "Bearer provider-key",
            "bound",
        )
        buffered = exchange(1)
        assert (buffered.status, buffered.response, buffered.error) == (200, COMPLETION, None)
        assert json.loads(buffered.body) == COMPLETION

        # A stream reaches the client as the upstream wrote it, and the exchange holds the answer it adds up to.
        status, content_type, body = post(port, "/agent/v1/chat/completions", {"messages": [], "stream": True})
        assert (status, content_type) == (200, "text/event-stream")
        assert b'"content": "hel"' in body and body.rstrip().endswith(b"data: [DONE]")
        streamed = exchange(2)
        assert streamed.response["choices"][0]["message"]["content"] == "hello"
        assert streamed.response["choices"][0]["finish_reason"] == "stop"
        assert streamed.body == b""

        # Without the early SSE head, a client that asked for a stream gets the upstream's own refusal.
        status, _, body = post(port, "/agent/v1/chat/completions", {"model": "busy", "stream": True})
        assert (status, json.loads(body)) == (429, {"error": {"message": "slow down"}})
        assert exchange(3).status == 429

        assert post(port, "/agent/other", {})[0] == 404
        assert len(Gateway.exchanges) == 3
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_an_upstream_that_does_not_answer_is_a_502_exchange_with_its_error():
    Gateway.exchanges.clear()
    closed = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    Gateway.upstream = f"http://127.0.0.1:{closed.server_address[1]}"
    closed.server_close()
    gateway = serve(Gateway)
    try:
        status, _, body = post(gateway.server_address[1], "/agent/v1/chat/completions", {"messages": []})
        assert status == 502 and "reef-client serve" in json.loads(body)["error"]["message"]
        refused = exchange(1)
        assert (refused.status, refused.response) == (502, None)
        assert refused.error is not None
    finally:
        gateway.shutdown()
        gateway.server_close()


def test_serve_mode_forwards_to_the_path_of_its_upstream():
    upstream = serve(Upstream)
    Upstream.seen.clear()
    store = CaptureStore()
    config = ServeConfig(upstream=f"http://127.0.0.1:{upstream.server_address[1]}/prefix/", listen_port=0)
    proxy = serve(build_handler(config, store))
    try:
        status, _, body = post(proxy.server_address[1], "/v1/chat/completions?beta=true", {"model": "m"})
        assert (status, json.loads(body)) == (200, COMPLETION)
        assert Upstream.seen[-1][0] == "/prefix/v1/chat/completions?beta=true"
        [turn] = store.snapshot()
        assert (turn["path"], turn["status"], turn["response"]) == ("/v1/chat/completions?beta=true", 200, COMPLETION)
        # A failed call keeps its body, also when the JSON is no object.
        status, _, body = post(proxy.server_address[1], "/v1/chat/completions", {"model": "refused"})
        assert (status, body) == (429, b'"rate limited"')
        assert store.snapshot()[-1]["response"] == "rate limited"
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


class SlowStore(CaptureStore):
    """A store that takes a moment to keep a turn, as a store with an observer does."""

    def add(self, turn):
        time.sleep(0.2)
        super().add(turn)


def test_a_capture_is_in_the_store_when_the_client_has_its_answer():
    upstream = serve(Upstream)
    store = SlowStore()
    config = ServeConfig(upstream=f"http://127.0.0.1:{upstream.server_address[1]}/prefix", listen_port=0)
    proxy = serve(build_handler(config, store))
    try:
        # A harness reads the captures when its agent returns: the last call must be there, buffered or streamed.
        for count, stream in enumerate([False, True], start=1):
            assert post(proxy.server_address[1], "/v1/chat/completions", {"model": "m", "stream": stream})[0] == 200
            assert len(store.snapshot()) == count
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()

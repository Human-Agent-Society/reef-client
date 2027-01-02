"""A client of HTTP/1.0 gets the bytes of a stream without chunks, which it cannot read (RFC 9112, 6.1)."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from reef_client.serve import CaptureStore, ServeConfig, build_handler

EVENTS = [
    b'data: {"id":"c","choices":[{"index":0,"delta":{"content":"he"}}]}\n\n',
    b'data: {"id":"c","choices":[{"index":0,"delta":{"content":"llo"},"finish_reason":"stop"}]}\n\n',
    b"data: [DONE]\n\n",
]


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event in EVENTS:
            self.wfile.write(b"%x\r\n%b\r\n" % (len(event), event))
        self.wfile.write(b"0\r\n\r\n")


@pytest.mark.parametrize("connection", ["close", "keep-alive"])
def test_a_client_of_http_1_0_gets_a_stream_without_chunks(connection: str) -> None:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    store = CaptureStore()
    config = ServeConfig(upstream=f"http://127.0.0.1:{upstream.server_address[1]}")
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(config, store))
    for each in (upstream, server):
        threading.Thread(target=each.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        head = f"POST /v1/chat/completions HTTP/1.0\r\nConnection: {connection}\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(server.server_address, timeout=10) as client:
            client.sendall(head.encode() + body)
            answer = b"".join(iter(lambda: client.recv(65536), b""))  # the connection closes at the end of the body
    finally:
        for each in (server, upstream):
            each.shutdown()
            each.server_close()
    fields, _, got = answer.partition(b"\r\n\r\n")
    assert b"transfer-encoding" not in fields.lower()
    assert got == b"".join(EVENTS)
    assert store.snapshot()[0]["response"]["choices"][0]["message"]["content"] == "hello"

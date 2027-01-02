"""What a call raises that gets no whole answer, and what a refusal says of a later try."""

from __future__ import annotations

import http.client
import json
import pickle
import socket
import threading
import time
import urllib.error
from collections.abc import Iterator
from contextlib import contextmanager
from email.utils import formatdate
from pathlib import Path

import pytest

from reef_client import ReefClient, ReefClientError, _http
from reef_client.errors import is_transient
from reef_client.record_import import import_records_file, record_batches
from reef_client.serve import CaptureStore, ServeConfig, ServeServer, build_handler


@contextmanager
def answering(*answers: bytes | None) -> Iterator[tuple[str, list[bytes]]]:
    """A server that gives each connection one of ``answers``, the last one again and again, and closes it; None is no
    answer until the client leaves. With its address and the requests that it read."""
    listener = socket.create_server(("127.0.0.1", 0))
    requests: list[bytes] = []

    def serve() -> None:
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            with connection:
                request = b""
                while b"\r\n\r\n" not in request:
                    request += connection.recv(65536)
                head, _, body = request.partition(b"\r\n\r\n")
                length = next(
                    (
                        int(line.split(b":")[1])
                        for line in head.split(b"\r\n")
                        if line.lower().startswith(b"content-len")
                    ),
                    0,
                )
                while len(body) < length:
                    body += connection.recv(65536)
                requests.append(head + b"\r\n\r\n" + body)
                answer = answers[min(len(requests), len(answers)) - 1]
                if answer is None:
                    connection.recv(1)
                else:
                    connection.sendall(answer)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}", requests
    finally:
        listener.shutdown(socket.SHUT_RDWR)
        listener.close()
        thread.join(5)


CHUNKED = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        (b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{", http.client.IncompleteRead),
        (b"HTTP/1.1 503 Gone\r\nContent-Length: 50\r\n\r\n{", http.client.IncompleteRead),
        (b"SSH-2.0-OpenSSH_9\r\n", http.client.BadStatusLine),
        (b"", http.client.RemoteDisconnected),
        (None, TimeoutError),
        (b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{", http.client.HTTPException),
    ],
)
def test_a_call_without_a_whole_answer_raises_a_url_error_of_its_own_class(
    answer: bytes | None, kind: type[Exception]
) -> None:
    with answering(answer) as (url, _), pytest.raises(urllib.error.URLError) as caught:
        ReefClient(url, timeout_s=0.2).scenarios()
    error = caught.value
    assert isinstance(error, kind) and isinstance(error.reason, kind)
    assert is_transient(error)
    again = pickle.loads(pickle.dumps(error))
    assert str(again) == str(error) and isinstance(again, urllib.error.URLError)


@pytest.mark.parametrize(
    ("rest", "kind"), [(b"40\r\ndata: {", http.client.IncompleteRead), (b"", http.client.IncompleteRead)]
)
def test_a_stream_that_is_cut_raises_a_url_error(rest: bytes, kind: type[Exception]) -> None:
    event = b'data: {"id": "c"}\n\n'
    with answering(CHUNKED + b"%X\r\n%b\r\n" % (len(event), event) + rest) as (url, _):
        stream = ReefClient(url).inference_stream("s", "/v1/chat/completions", {})
        assert next(stream) == {"id": "c"}
        with pytest.raises(urllib.error.URLError) as caught:
            next(stream)
    assert isinstance(caught.value, kind)


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("7", 7.0), ("0.5", 0.5), (None, None), ("soon", None), ("-1", None), ("nan", None), ("9" * 400, None)],
)
def test_a_refusal_has_the_wait_that_its_answer_asks_for(value: str | None, seconds: float | None) -> None:
    header = b"" if value is None else b"Retry-After: " + value.encode() + b"\r\n"
    answer = b"HTTP/1.1 429 Slow\r\n" + header + b"Content-Length: 2\r\n\r\n{}"
    with answering(answer) as (url, _), pytest.raises(ReefClientError) as caught:
        ReefClient(url).scenarios()
    assert caught.value.retry_after_s == seconds


def test_a_retry_after_can_be_a_date() -> None:
    wait_s = _http.retry_after(formatdate(time.time() + 60, usegmt=True))
    assert wait_s is not None and 57 < wait_s <= 60
    assert _http.retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0
    assert _http.retry_after("Wed, 99 Oct 99999999999 07:28:00 GMT") is None


def record(record_id: str = "a", **fields: object) -> dict[str, object]:
    return {"agent_record_id": record_id, "request_type": "inference", **fields}


def refusal(status: int, body: bytes, headers: bytes = b"") -> bytes:
    return b"HTTP/1.1 %d X\r\n%bConnection: close\r\nContent-Length: %d\r\n\r\n%b" % (status, headers, len(body), body)


ACCEPTED = json.dumps({"records": [{"agent_record_id": "a", "request_type": "inference", "scenario": "s"}]}).encode()


def test_the_importer_says_why_reef_refused_a_batch(tmp_path: Path) -> None:
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record()) + "\n")
    body = b'{"error": {"code": "bad", "message": "no such inference", "retryable": false}, "request_id": "req-1"}'
    told = r"at byte 0: .* HTTP 400; .*: no such inference \(request ID req-1\)"
    with answering(refusal(400, body)) as (url, requests), pytest.raises(ValueError, match=told):
        import_records_file(source, url=url, scenario="s")
    assert len(requests) == 1


def test_the_importer_sends_a_batch_again_unchanged_after_the_wait_that_reef_asks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(time, "sleep", waits.append)
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record(text="汉字"), ensure_ascii=False) + "\n", encoding="utf-8")
    answers = (refusal(429, b"busy", b"Retry-After: 7\r\n"), b"", refusal(503, b"busy"), refusal(200, ACCEPTED))
    with answering(*answers) as (url, requests):
        assert import_records_file(source, url=url, scenario="s") == 1
    assert waits == [7, 2, 4]
    bodies = {request.partition(b"\r\n\r\n")[2] for request in requests}
    # The bytes that the batch limit counted, not JSON with the characters escaped.
    assert bodies == {b'{"records":[%b]}' % source.read_bytes().strip().replace(b'": ', b'":').replace(b", ", b",")}


def test_the_importer_goes_through_the_proxy_of_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef_client import _redirects

    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record()) + "\n")
    with answering(refusal(200, ACCEPTED)) as (proxy, requests):
        for name in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(name, proxy)
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        _redirects.opener.cache_clear()  # it reads the variables once
        try:
            assert import_records_file(source, url="http://reef.invalid/base/", scenario="s") == 1
        finally:
            _redirects.opener.cache_clear()
    assert requests[0].startswith(b"POST http://reef.invalid/base/reef/records/batch HTTP/1.1\r\n")


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('{"request_type": "inference"}', "has no agent_record_id"),
        ('{"agent_record_id": "b", "request_type": "r", "x": NaN}', "cannot be sent as JSON: Out of range"),
        ('{"agent_record_id": "b", "request_type": "r", "x": "\\ud800"}', "cannot be sent as JSON: .*surrogates"),
    ],
)
def test_the_importer_names_the_place_of_a_record_that_it_cannot_send(line: str, message: str) -> None:
    import io

    first = json.dumps(record()).encode() + b"\n"
    with pytest.raises(ValueError, match=f"record at byte {len(first)} {message}"):
        list(record_batches(io.BytesIO(first + line.encode() + b"\n"), batch_size=9, max_bytes=4096))


@pytest.mark.parametrize(("raised", "reported"), [(ConnectionResetError, False), (ValueError, True)])
def test_the_server_reports_an_error_and_not_a_client_that_left(
    raised: type[Exception], reported: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    config = ServeConfig(upstream="http://127.0.0.1:9")
    with ServeServer(("127.0.0.1", 0), build_handler(config, CaptureStore())) as server:
        try:
            raise raised("x")
        except raised:
            server.handle_error(None, ("127.0.0.1", 1))
    assert (raised.__name__ in capsys.readouterr().err) is reported

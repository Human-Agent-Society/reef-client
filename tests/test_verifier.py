"""The verifier's model calls are whole lines in the file that Reef reads."""

import fcntl
import json
import multiprocessing
import os
import resource
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

import pytest

from reef_client import verifier
from reef_client.verifier import append_verifier_call

REQUEST = {"model": "judge", "messages": [{"role": "user", "content": "Grade it."}]}
RESPONSE = {"choices": [{"message": {"role": "assistant", "content": "4"}}]}
#: A list in a list, 100,000 times: more than the JSON encoder of Python takes.
NESTED = []
for _ in range(100_000):
    NESTED = [NESTED]


def lines(file):
    return [json.loads(line) for line in file.read_text("ascii").splitlines()]


def append_calls(file, writer, count):
    for index in range(count):
        request = {"writer": writer, "index": index, "text": "x" * 70_000}
        assert append_verifier_call(request, None, started_at=1.0, duration_s=0.5, file=file)


def test_a_call_is_one_line_with_every_field(tmp_path):
    file = tmp_path / "judge" / "calls.jsonl"
    assert append_verifier_call(REQUEST, RESPONSE, started_at=12.5, duration_s=0, file=file)
    assert append_verifier_call(
        REQUEST,
        {"error": "busy"},
        started_at=13,
        duration_s=1.5,
        status=503,
        path="/v1/messages",
        label="judge:quality",
        file=str(file),
    )
    assert lines(file) == [
        {
            "request": REQUEST,
            "response": RESPONSE,
            "status": 200,
            "started_at": 12.5,
            "duration_s": 0,
            "path": "/v1/chat/completions",
            "label": None,
        },
        {
            "request": REQUEST,
            "response": {"error": "busy"},
            "status": 503,
            "started_at": 13,
            "duration_s": 1.5,
            "path": "/v1/messages",
            "label": "judge:quality",
        },
    ]


@pytest.mark.parametrize("workers", ["threads", "processes"])
def test_calls_of_several_writers_stay_whole_and_in_order(tmp_path, workers):
    file = tmp_path / "calls.jsonl"
    if workers == "threads":
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda writer: append_calls(file, writer, 20), range(8)))
    else:
        context = multiprocessing.get_context("spawn")
        processes = [context.Process(target=append_calls, args=(file, writer, 20)) for writer in range(8)]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        assert [process.exitcode for process in processes] == [0] * 8
    calls = [call["request"] for call in lines(file)]
    assert len(calls) == 160
    for writer in range(8):
        assert [call["index"] for call in calls if call["writer"] == writer] == list(range(20))


def test_a_call_waits_for_the_lock_and_leaves_none(tmp_path, monkeypatch):
    file = tmp_path / "calls.jsonl"
    copies = []
    fstat = os.fstat

    def copying_fstat(descriptor):
        # A copy of the descriptor, as a child has that another thread forks during the write.
        copies.append(os.dup(descriptor))
        return fstat(descriptor)

    monkeypatch.setattr(os, "fstat", copying_fstat)
    with open(file, "ab") as other, ThreadPoolExecutor(1) as pool:
        fcntl.flock(other, fcntl.LOCK_EX)
        waiting = pool.submit(append_verifier_call, REQUEST, None, started_at=1.0, duration_s=1.0, file=file)
        with pytest.raises(FutureTimeoutError):
            waiting.result(timeout=0.3)
        assert file.read_bytes() == b""
        fcntl.flock(other, fcntl.LOCK_UN)
        assert waiting.result(timeout=30)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for copy in copies:
        os.close(copy)
    assert len(copies) == len(lines(file)) == 1


def test_a_process_that_keeps_the_lock_does_not_stop_the_verifier(tmp_path, monkeypatch):
    file = tmp_path / "calls.jsonl"
    monkeypatch.setattr(verifier, "LOCK_WAIT_SECONDS", 0.05)
    with open(file, "ab") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        # The verifier catches an OSError, as the docstring says.
        with pytest.raises(OSError, match="held .* for 0.05 seconds"):
            append_verifier_call(REQUEST, None, started_at=1.0, duration_s=1.0, file=file)
    assert file.read_bytes() == b""
    assert append_verifier_call(REQUEST, None, started_at=1.0, duration_s=1.0, file=file)


def test_a_full_disk_raises_and_the_next_call_is_whole(tmp_path):
    file = tmp_path / "calls.jsonl"
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # Like a full disk, the limit takes the first bytes of the line and refuses the rest.
    resource.setrlimit(resource.RLIMIT_FSIZE, (100, hard))
    try:
        with pytest.raises(OSError):
            append_verifier_call({"text": "x" * 1000}, None, started_at=1.0, duration_s=1.0, file=file)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert append_verifier_call(REQUEST, None, started_at=1.0, duration_s=1.0, file=file)
    partial, whole = file.read_bytes().splitlines()
    assert len(partial) == 100 and json.loads(whole)["request"] == REQUEST


def test_a_part_of_a_line_does_not_damage_the_next_call(tmp_path):
    file = tmp_path / "calls.jsonl"
    file.write_bytes(b'{"request": {"mod')
    assert append_verifier_call(REQUEST, None, started_at=1.0, duration_s=1.0, file=file)
    partial, whole = file.read_bytes().splitlines()
    assert partial == b'{"request": {"mod' and json.loads(whole)["request"] == REQUEST


def test_a_symbolic_link_which_reef_skips_is_refused(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"")
    file = tmp_path / "calls.jsonl"
    file.symlink_to(target)
    with pytest.raises(OSError):
        append_verifier_call(REQUEST, None, started_at=1.0, duration_s=1.0, file=file)
    assert target.read_bytes() == b""


def test_a_file_at_the_limit_of_reef_does_not_grow(tmp_path, monkeypatch):
    file = tmp_path / "calls.jsonl"
    call = {"started_at": 1.0, "duration_s": 1.0, "file": file}
    assert append_verifier_call(REQUEST, None, **call)
    kept = file.read_bytes()
    monkeypatch.setattr(verifier, "MAX_CALLS_FILE_BYTES", 2 * len(kept) - 1)
    assert append_verifier_call(REQUEST, None, **call) is False
    assert file.read_bytes() == kept
    monkeypatch.setattr(verifier, "MAX_CALLS_FILE_BYTES", 2 * len(kept))
    assert append_verifier_call(REQUEST, None, **call) is True
    # The newline that ends a part of a line counts too.
    file.write_bytes(kept[:-1])
    monkeypatch.setattr(verifier, "MAX_CALLS_FILE_BYTES", 2 * len(kept) - 1)
    assert append_verifier_call(REQUEST, None, **call) is False


@pytest.mark.parametrize(
    "change",
    [
        {"request": []},
        {"request": None},
        {"request": {"image": b"bytes"}},
        {"request": {"temperature": float("inf")}},
        {"request": {"text": "\ud83d"}},
        {"request": {"nested": NESTED}},
        {"response": "text"},
        {"response": b"bytes"},
        {"status": True},
        {"status": 0},
        {"status": "200"},
        {"started_at": float("nan")},
        {"started_at": None},
        {"started_at": 10**400},
        {"duration_s": -1},
        {"duration_s": True},
        {"duration_s": float("inf")},
        {"path": ""},
        {"path": " /v1/messages"},
        {"path": "/v1/messages\0"},
        {"label": ""},
        {"label": "x" * 201},
        {"label": "judge\0"},
        {"label": "\ud83d"},
    ],
)
def test_a_call_that_reef_would_skip_is_refused_before_any_file_exists(tmp_path, change):
    call = {
        "request": REQUEST,
        "response": RESPONSE,
        "started_at": 1.0,
        "duration_s": 1.0,
        "file": tmp_path / "judge" / "calls.jsonl",
        **change,
    }
    with pytest.raises((TypeError, ValueError)):
        append_verifier_call(call.pop("request"), call.pop("response"), **call)
    assert list(tmp_path.iterdir()) == []


def test_a_body_with_line_separators_stays_on_one_line(tmp_path):
    file = tmp_path / "calls.jsonl"
    request = {"text": "a\u2028b\u2029c\u0085d\ne"}
    append_verifier_call(request, None, started_at=1.0, duration_s=1.0, file=file)
    (call,) = lines(file)
    assert call["request"] == request


def test_a_copy_of_the_module_alone_writes_a_call(tmp_path):
    shutil.copy(verifier.__file__, tmp_path / "verifier.py")
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); from verifier import append_verifier_call; "
        "append_verifier_call({}, None, started_at=1.0, duration_s=1.0, file=sys.argv[2])"
    )
    file = tmp_path / "calls.jsonl"
    subprocess.run([sys.executable, "-I", "-S", "-c", script, str(tmp_path), str(file)], check=True)
    assert len(lines(file)) == 1


def nested(levels: int) -> object:
    value: object = "x"
    for _ in range(levels):
        value = [value] if levels % 2 else {"a": value}
    return value


def test_the_depth_of_a_call_has_one_bound_on_every_python(tmp_path) -> None:
    """Where ``json.dumps`` gives up depends on the Python that runs it: about 1,000 levels on 3.10 and more than
    100,000 on 3.14. A verifier on a newer Python wrote a line that Reef, on its own Python, could not read. The
    bound is counted, so the same call is taken or refused everywhere, and what is taken is read back."""
    from reef_client.verifier import MAX_NESTING

    file = tmp_path / "judge" / "calls.jsonl"
    # Two levels are the call's own: the line, and the request or the response in it.
    for levels in (1, MAX_NESTING - 2):
        assert append_verifier_call({"deep": nested(levels)}, RESPONSE, started_at=1.0, duration_s=1.0, file=file)
    assert [len(json.dumps(call["request"])) > 0 for call in lines(file)] == [True, True]
    for levels in (MAX_NESTING - 1, 250, 900):
        for request, response in (({"deep": nested(levels)}, RESPONSE), (REQUEST, {"deep": nested(levels)})):
            with pytest.raises(ValueError, match=f"nests deeper than {MAX_NESTING} levels"):
                append_verifier_call(request, response, started_at=1.0, duration_s=1.0, file=file)
    assert len(lines(file)) == 2

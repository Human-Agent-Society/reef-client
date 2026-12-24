"""Write the model calls of a Harbor task's verifier where Reef reads them.

A verifier can ask a model of its own, such as a judge. Reef does not see these calls, so the verifier writes each one
to ``CALLS_FILE`` with ``append_verifier_call``. Reef keeps the calls with the rollout, for people to read. They never
change the score.

This module imports the standard library alone and no other module of ``reef_client``, so a task can hold a copy of the
file in place of an installed package. It needs Linux or macOS.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path

#: Where Reef reads the calls: one JSON object on each line, in the order in which the calls ended.
CALLS_FILE = Path("/logs/verifier/judge/calls.jsonl")
#: The largest calls file that Reef reads, in bytes. Reef skips every call of a larger file.
MAX_CALLS_FILE_BYTES = 32 * 1024 * 1024
#: The longest ``label`` of a call, in characters.
MAX_LABEL_CHARACTERS = 200
#: The deepest nesting of the objects and lists of a call. Every Python reads JSON of this depth; a model call has
#: a few levels.
MAX_NESTING = 200
#: The longest wait for the lock of another writer, in seconds.
LOCK_WAIT_SECONDS = 30.0


def open_no_link(path: str, flags: int) -> int:
    """Open ``path`` for ``open``, but raise ``OSError`` when it is a symbolic link."""
    return os.open(path, flags | os.O_NOFOLLOW, 0o666)


def nests_deeper(value: object, limit: int) -> bool:
    """Whether the objects and lists of ``value`` nest deeper than ``limit`` levels. It walks without recursion, so
    no depth stops it."""
    level: list[object] = [value]
    for _ in range(limit + 1):
        below: list[object] = []
        for item in level:
            if isinstance(item, Mapping):
                below.extend(item.values())
            elif isinstance(item, (list, tuple)):
                below.extend(item)
        if not below:
            return False
        level = below
    return True


def append_verifier_call(
    request: Mapping[str, object],
    response: Mapping[str, object] | None,
    *,
    started_at: float,
    duration_s: float,
    status: int = 200,
    path: str = "/v1/chat/completions",
    label: str | None = None,
    file: str | Path = CALLS_FILE,
) -> bool:
    """Append one model call of the verifier to ``file``, and return whether the call is in it.

    ``request`` is the JSON object that the verifier sent. ``response`` is the JSON object that it got, also the body
    of an error, or None when it got none. For an answer that is no JSON object, give ``{"raw": text}``. ``started_at``
    is in Unix seconds and ``duration_s`` in seconds from 0, both finite. ``status`` is the HTTP status, an integer
    from 100; use 502 for a call that got no HTTP answer. ``path`` is the path of the model API, a non-empty string
    without surrounding spaces. ``label`` names the call for a reader, a string of 1 to ``MAX_LABEL_CHARACTERS``
    characters, or None. Neither string has a NUL.

    The line is ASCII, and Reef reads the same values back. Threads and processes of one host can append to one file:
    each holds a lock on the file while it writes its line. The result is False, and the file does not change, when the
    line would make the file larger than ``MAX_CALLS_FILE_BYTES``. Reef keeps the first 2000 calls of a file; this
    function does not count them.

    ``TypeError`` or ``ValueError``: a value is not as above, or JSON cannot hold a body, as with bytes, NaN, infinity,
    a lone surrogate or objects and lists that nest deeper than ``MAX_NESTING`` levels. The file does not change. ``OSError``: the file cannot be written, it
    is a symbolic link, which Reef does not read, its file system has no locks, or another process held the lock for
    ``LOCK_WAIT_SECONDS`` (``TimeoutError``). The calls are only for people to read, so catch these errors where the
    score must not depend on them.
    """
    if not isinstance(request, Mapping):
        raise TypeError("request must be a JSON object")
    if response is not None and not isinstance(response, Mapping):
        raise TypeError("response must be a JSON object or None")
    for name, seconds in (("started_at", started_at), ("duration_s", duration_s)):
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not abs(seconds) <= sys.float_info.max
        ):
            raise ValueError(f"{name} must be a finite number of seconds")
    if duration_s < 0:
        raise ValueError("duration_s must be at least 0")
    if isinstance(status, bool) or not isinstance(status, int) or status < 100:
        raise ValueError("status must be an HTTP status, an integer from 100")
    if not isinstance(path, str) or not path or path != path.strip() or "\0" in path:
        raise ValueError("path must be a non-empty string without surrounding spaces or a NUL")
    if label is not None and (
        not isinstance(label, str) or not 1 <= len(label) <= MAX_LABEL_CHARACTERS or "\0" in label
    ):
        raise ValueError(f"label must be None or a string of 1 to {MAX_LABEL_CHARACTERS} characters without a NUL")
    call = {
        "request": dict(request),
        "response": None if response is None else dict(response),
        "status": status,
        "started_at": started_at,
        "duration_s": duration_s,
        "path": path,
        "label": label,
    }
    if nests_deeper(call, MAX_NESTING):
        # Counted here, not left to ``json.dumps``: where that gives up depends on the Python that runs it, from
        # about 1,000 levels on 3.10 to more than 100,000 on 3.14, and Reef reads the line with its own.
        raise ValueError(f"request or response nests deeper than {MAX_NESTING} levels")
    try:
        # Reef keeps UTF-8 text, so it cannot keep a lone surrogate. The escapes of the line would hide one.
        json.dumps(call, ensure_ascii=False, allow_nan=False).encode("utf-8")
        # ASCII alone: Reef also ends a line at some other characters, such as U+2028.
        line = json.dumps(call, ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n"
    except RecursionError:
        raise ValueError("request or response nests too deep for JSON") from None
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    # Without a buffer: a buffered file can write the rest of a failed line at its close, after the unlock.
    with open(file, "ab+", buffering=0, opener=open_no_link) as calls:
        deadline = time.monotonic() + LOCK_WAIT_SECONDS
        while True:
            try:
                fcntl.flock(calls, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                # The agent can leave a process behind that holds the lock. It must not stop the verifier.
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"another process held {file} for {LOCK_WAIT_SECONDS:g} seconds") from None
                time.sleep(0.01)
        try:
            size = os.fstat(calls.fileno()).st_size
            if size and os.pread(calls.fileno(), 1, size - 1) != b"\n":
                # A writer that stopped left a part of a line.
                line = b"\n" + line
            if size + len(line) > MAX_CALLS_FILE_BYTES:
                return False
            remaining = memoryview(line)
            while remaining:
                remaining = remaining[calls.write(remaining) :]
        finally:
            # A child that forked meanwhile holds a copy of the descriptor, so the close alone does not unlock.
            fcntl.flock(calls, fcntl.LOCK_UN)
    return True


__all__ = ["CALLS_FILE", "MAX_NESTING", "append_verifier_call"]

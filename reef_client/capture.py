"""The model calls that a relay captured: one ``CapturedTurn`` per call, in a bounded ``CaptureStore``.

The store knows nothing of HTTP: serve mode fills it from the exchanges of its relay, and a harness reads it.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CapturedTurn:
    session_id: str
    path: str
    status: int
    request: dict[str, Any] | None
    response: dict[str, Any] | None
    receipt: str | None
    client_stream: bool
    duration_s: float
    at: float = field(default_factory=time.time)


def kept_bytes(turn: CapturedTurn) -> int:
    """The bytes of ``turn``'s request and response as JSON, which is about what they took on the wire: the measure
    of a store with ``max_bytes``. In memory the two take some times that."""
    size = 0
    for value in (turn.request, turn.response):
        if value is not None:
            # A value that is no JSON, or nested too deep to write, counts as nothing: the turn is still kept.
            with contextlib.suppress(ValueError, TypeError, RecursionError):
                size += len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str))
    return size


class CaptureStore:
    """Thread-safe bounded store of captured turns.

    It keeps the last ``limit`` turns. With ``max_bytes`` it also keeps no more than that many bytes of requests
    and responses (``kept_bytes``), and at least the newest turn: an agent sends its whole conversation with every
    call, so the turns of a long session grow with each one, and a count alone does not bound what the store
    holds. ``dropped`` counts the turns that either bound removed since the store was made or last cleared: a
    reader of a store whose ``dropped`` is not 0 has not seen every call.
    """

    def __init__(self, limit: int = 10000, max_bytes: int | None = None) -> None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.limit = limit
        self.max_bytes = max_bytes
        self.dropped = 0
        self._turns: deque[CapturedTurn] = deque()
        self._sizes: deque[int] = deque()
        self._bytes = 0
        self._lock = threading.Lock()

    def add(self, turn: CapturedTurn) -> None:
        # Measured before the lock: the JSON of a long conversation takes milliseconds.
        size = 0 if self.max_bytes is None else kept_bytes(turn)
        with self._lock:
            self._turns.append(turn)
            self._sizes.append(size)
            self._bytes += size
            while len(self._turns) > self.limit or (
                self.max_bytes is not None and self._bytes > self.max_bytes and len(self._turns) > 1
            ):
                self._turns.popleft()
                self._bytes -= self._sizes.popleft()
                self.dropped += 1

    def snapshot(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Each kept turn as a dict of its fields, oldest first; with ``session_id``, the turns of that session.

        The lock is held only to copy the list of turns, so a long snapshot never holds a capture back. Each dict
        is new, and its ``request`` and ``response`` are the kept objects: read them, do not change them.
        """
        with self._lock:
            turns = list(self._turns)
        return [dict(vars(turn)) for turn in turns if session_id is None or turn.session_id == session_id]

    def clear(self) -> int:
        with self._lock:
            count = len(self._turns)
            self._turns.clear()
            self._sizes.clear()
            self._bytes = 0
            self.dropped = 0
            return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)


__all__ = [
    "CaptureStore",
    "CapturedTurn",
    "kept_bytes",
]

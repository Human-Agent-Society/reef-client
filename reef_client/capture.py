"""The model calls that a relay captured: one ``CapturedTurn`` per call, in a bounded ``CaptureStore``.

The store knows nothing of HTTP: serve mode fills it from the exchanges of its relay, and a harness reads it.
"""

from __future__ import annotations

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


class CaptureStore:
    """Thread-safe bounded store of captured turns."""

    def __init__(self, limit: int = 10000) -> None:
        self._turns: deque[CapturedTurn] = deque(maxlen=limit)
        self._lock = threading.Lock()

    def add(self, turn: CapturedTurn) -> None:
        with self._lock:
            self._turns.append(turn)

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
            return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)


__all__ = [
    "CaptureStore",
    "CapturedTurn",
]

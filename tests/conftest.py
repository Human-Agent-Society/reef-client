"""Shared test setup.

Nearly every test starts a stub server on a thread and shuts it down. ``serve_forever`` looks for the shutdown
every half second by default, so each such test waited up to half a second for nothing. The stub servers of the
tests look every few milliseconds instead.
"""

from __future__ import annotations

import socketserver

import pytest

_serve_forever = socketserver.BaseServer.serve_forever


@pytest.fixture(autouse=True)
def quick_server_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    def serve_forever(self: socketserver.BaseServer, poll_interval: float = 0.005) -> None:
        _serve_forever(self, poll_interval)

    monkeypatch.setattr(socketserver.BaseServer, "serve_forever", serve_forever)

"""Shared test setup.

Nearly every test starts a stub server on a thread and shuts it down. ``serve_forever`` looks for the shutdown
every half second by default, so each such test waited up to half a second for nothing. The stub servers of the
tests look every few milliseconds instead.
"""

from __future__ import annotations

import socketserver
import sys
import weakref
from collections.abc import Iterator
from typing import Any

import pytest

_serve_forever = socketserver.BaseServer.serve_forever


@pytest.fixture(autouse=True)
def quick_server_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    def serve_forever(self: socketserver.BaseServer, poll_interval: float = 0.005) -> None:
        _serve_forever(self, poll_interval)

    monkeypatch.setattr(socketserver.BaseServer, "serve_forever", serve_forever)


@pytest.fixture(autouse=True)
def no_kept_connections(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test starts and ends with no kept connection, of the client or of a relay.

    The stub server of one test is gone at the next, and a test that counts connections must count its own. A
    sidecar under a server that is no ``ServeServer`` never closes its pool, and a connection that the collector
    finds open is a ``ResourceWarning`` in whichever later test it runs."""
    from reef_client.upstream import UpstreamPool

    made: weakref.WeakSet[UpstreamPool] = weakref.WeakSet()
    first = UpstreamPool.__init__

    def tracked(self: UpstreamPool, **settings: Any) -> None:
        first(self, **settings)
        made.add(self)

    monkeypatch.setattr(UpstreamPool, "__init__", tracked)
    # The pool of the client is made when its module loads. It is read only when a test loaded that module:
    # importing it here would load ``urllib.request`` for every test.
    client_pool = getattr(sys.modules.get("reef_client._redirects"), "POOL", None)
    if isinstance(client_pool, UpstreamPool):
        client_pool.clear()
    yield
    client_pool = getattr(sys.modules.get("reef_client._redirects"), "POOL", None)
    for pool in [*made, client_pool]:
        if isinstance(pool, UpstreamPool):
            pool.clear()

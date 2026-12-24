"""Upstream connections that a relay keeps open between two calls: ``UpstreamPool``.

A relay without one opens a connection for each call: a TCP handshake, and for an https upstream a TLS handshake,
before the first byte of the request. An agent sends its calls one after another to the same upstream, so the
connection of the call before is nearly always there to take.

A kept connection can be closed by the upstream at any time, which the pool cannot prevent and three rules bound.
It hands out no connection that has waited longer than ``idle_s``, which should be below the time after which the
upstream closes one. It hands out none that has something to read: an upstream that closed, and what stands between,
says so on the connection, and nothing else arrives on one that waits. The third rule is the relay's: a request
that such a connection did not take is sent again on a new one, and a request that it may have taken is not, unless
its method says that a second one does no harm (``REPLAYABLE``).
"""

from __future__ import annotations

import contextlib
import http.client
import select
import socket
import threading
import time

#: The methods of a request that may be sent a second time when the first may have arrived (RFC 9110, 9.2.2).
REPLAYABLE = frozenset({"GET", "HEAD", "OPTIONS", "TRACE", "PUT", "DELETE"})
#: The seconds that a pool keeps a connection that waits, and the connections that it keeps, when it is told neither.
IDLE_S = 30.0
MAX_IDLE = 16

Origin = tuple[str, str, int]


def has_input(sock: socket.socket) -> bool:
    """Whether ``sock`` has something to read, or cannot say: a connection that waits for its next request has
    nothing, so one that has was closed by the other side, or holds bytes that belong to no answer."""
    pending = getattr(sock, "pending", None)  # what a TLS connection has read and not given out
    try:
        if pending is not None and pending():
            return True
        if hasattr(select, "poll"):
            poller = select.poll()
            poller.register(sock, select.POLLIN)
            return bool(poller.poll(0))
        return bool(select.select([sock], [], [], 0)[0])
    except (OSError, ValueError):  # the connection is closed, or its number is too high for ``select``
        return True


def origin_of(connection: http.client.HTTPConnection) -> Origin:
    scheme = "https" if isinstance(connection, http.client.HTTPSConnection) else "http"
    return scheme, connection.host, connection.port


def close_quietly(connection: http.client.HTTPConnection) -> None:
    with contextlib.suppress(OSError):
        connection.close()


class UpstreamPool:
    """The connections to upstreams that wait for their next request, for the relays of one server.

    ``take`` gives the one that waited the shortest time, since it is the one most likely still open, and ``give``
    takes a connection back whose answer was read to its end. The pool keeps ``max_idle`` connections, closing the
    one that waited longest for one more, and none for longer than ``idle_s``. Every method may be called from any
    thread. A pool belongs to one process: a child made by ``fork`` must make its own.
    """

    def __init__(self, *, max_idle: int = MAX_IDLE, idle_s: float = IDLE_S) -> None:
        if max_idle < 1:
            raise ValueError("max_idle must be at least 1")
        if idle_s <= 0:
            raise ValueError("idle_s must be positive")
        self.max_idle = max_idle
        self.idle_s = idle_s
        self.lock = threading.Lock()
        self.closed = False
        # Oldest first, each with the time it came back.
        self.waiting: list[tuple[float, Origin, http.client.HTTPConnection]] = []

    def __len__(self) -> int:
        with self.lock:
            return len(self.waiting)

    def expired(self, now: float) -> list[http.client.HTTPConnection]:
        """Remove and return the connections that have waited longer than ``idle_s``. The caller holds the lock."""
        count = 0
        while count < len(self.waiting) and now - self.waiting[count][0] >= self.idle_s:
            count += 1
        gone = [connection for _, _, connection in self.waiting[:count]]
        del self.waiting[:count]
        return gone

    def take(self, scheme: str, host: str, port: int) -> http.client.HTTPConnection | None:
        """A connection to that upstream which waits and looks open, or None: the caller then opens one."""
        origin = (scheme, host, port)
        found = None
        with self.lock:
            gone = self.expired(time.monotonic())
            for index in range(len(self.waiting) - 1, -1, -1):
                if self.waiting[index][1] != origin:
                    continue
                connection = self.waiting.pop(index)[2]
                if connection.sock is not None and not has_input(connection.sock):
                    found = connection
                    break
                gone.append(connection)
        for connection in gone:
            close_quietly(connection)
        return found

    def give(self, connection: http.client.HTTPConnection) -> None:
        """Keep ``connection`` for the next call to its upstream. The caller has read its answer to the end, and
        the upstream did not say that it closes the connection."""
        if connection.sock is None:
            return
        gone = []
        with self.lock:
            if self.closed:
                gone.append(connection)
            else:
                now = time.monotonic()
                gone = self.expired(now)
                self.waiting.append((now, origin_of(connection), connection))
                if len(self.waiting) > self.max_idle:
                    gone.append(self.waiting.pop(0)[2])
        for other in gone:
            close_quietly(other)

    def close(self) -> None:
        """Close every connection that waits, and each one that comes back later."""
        with self.lock:
            self.closed = True
            gone = [connection for _, _, connection in self.waiting]
            self.waiting.clear()
        for connection in gone:
            close_quietly(connection)


__all__ = ["IDLE_S", "MAX_IDLE", "REPLAYABLE", "UpstreamPool", "has_input"]

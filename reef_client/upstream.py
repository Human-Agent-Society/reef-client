"""Upstream connections that a relay keeps open between two calls: ``UpstreamPool``.

A relay without one opens a connection for each call: a TCP handshake, and for an https upstream a TLS handshake,
before the first byte of the request. An agent sends its calls one after another to the same upstream, so the
connection of the call before is nearly always there to take.

A kept connection can be closed by the upstream at any time, which the pool cannot prevent and three rules bound.
It hands out no connection that has waited longer than ``idle_s``, which should be below the time after which the
upstream closes one; an upstream that names that time (``Keep-Alive: timeout=5``) shortens the wait of its
connection to a second less. It hands out none that has something to read: an upstream that closed, and what stands between,
says so on the connection, and nothing else arrives on one that waits. The third rule is ``ask``'s, which sends a request for a relay and for the
client: a request that such a connection did not take is sent again on a new one, and a request that it may have
taken is not, unless its method says that a second one does no harm (``REPLAYABLE``).
"""

from __future__ import annotations

import contextlib
import http.client
import os
import re
import select
import socket
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any, TypeVar

#: The methods of a request that may be sent a second time when the first may have arrived (RFC 9110, 9.2.2).
REPLAYABLE = frozenset({"GET", "HEAD", "OPTIONS", "TRACE", "PUT", "DELETE"})
#: The seconds that a pool keeps a connection that waits, and the connections that it keeps, when it is told neither.
IDLE_S = 30.0
MAX_IDLE = 16

#: The seconds by which a connection leaves the pool before the time that its upstream named: the upstream counts
#: from its own clock, and a request needs time to arrive.
KEEP_ALIVE_MARGIN_S = 1.0
_TIMEOUT = re.compile(r"(?:^|[,;\s])timeout\s*=\s*\"?(\d{1,9})", re.IGNORECASE)

Origin = tuple[str, str, int]
#: The socket option that turns delayed acknowledgements off for what arrives next, where the system has it.
QUICK_ACK: int | None = getattr(socket, "TCP_QUICKACK", None)


def announced_idle_s(keep_alive: str | None) -> float | None:
    """The seconds for which the upstream keeps a waiting connection, from its ``Keep-Alive`` header, less
    ``KEEP_ALIVE_MARGIN_S``; None when the header names no time."""
    found = _TIMEOUT.search(keep_alive or "")
    return None if found is None else max(int(found.group(1)) - KEEP_ALIVE_MARGIN_S, 0.0)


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


def expect_answer(connection: http.client.HTTPConnection) -> None:
    """Have the system acknowledge at once what arrives next on ``connection``, where it can (Linux).

    A server that writes the head and the body of an answer in two writes, as ``http.server`` does, has the
    second held back by Nagle's algorithm until the first is acknowledged, and a connection past its first
    exchanges delays that acknowledgement by 40 ms. A connection that is opened for each call never gets there; a
    kept one would pay those 40 ms on every call to such a server. The setting lasts for the answer at hand, so
    it is made after each request."""
    if QUICK_ACK is not None and connection.sock is not None:
        with contextlib.suppress(OSError):
            connection.sock.setsockopt(socket.IPPROTO_TCP, QUICK_ACK, 1)


def keeps(scheme: str) -> bool:
    """Whether a connection of ``scheme`` is kept for a next call on this system.

    An https connection always is: the handshake that it saves is the larger part of a call. A plain connection
    saves a fraction of a millisecond on one machine, and is kept only where ``expect_answer`` can prevent the
    40 ms and more that a server which writes its answer in two writes would otherwise cost each call. Such a
    server is what tests put in the place of Reef, over http."""
    return scheme == "https" or QUICK_ACK is not None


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
    thread. A child made by ``fork`` starts with an empty pool: a connection that two processes wrote to would give
    each the answers of the other.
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
        # In the order they came back, each with the time at which it has waited too long.
        self.waiting: list[tuple[float, Origin, http.client.HTTPConnection]] = []
        _POOLS.add(self)

    def forget(self) -> None:
        """Drop every connection that waits without touching it, and take a new lock: for the child of a fork,
        where the connections are the parent's and the lock may be held by a thread that does not exist."""
        self.lock = threading.Lock()
        self.waiting = []

    def __len__(self) -> int:
        with self.lock:
            return len(self.waiting)

    def expired(self, now: float) -> list[http.client.HTTPConnection]:
        """Remove and return the connections that have waited too long. The caller holds the lock."""
        gone = [connection for until, _, connection in self.waiting if until <= now]
        if gone:
            self.waiting = [entry for entry in self.waiting if entry[0] > now]
        return gone

    def take(self, scheme: str, host: str, port: int) -> http.client.HTTPConnection | None:
        """A connection to that upstream which waits and looks open, or None: the caller then opens one."""
        origin = (scheme, host, port)
        found = None
        with self.lock:
            gone = self.expired(time.perf_counter())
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

    def give(self, connection: http.client.HTTPConnection, idle_s: float | None = None) -> None:
        """Keep ``connection`` for the next call to its upstream. The caller has read its answer to the end, and
        the upstream did not say that it closes the connection. ``idle_s`` is the time that the upstream keeps it,
        when it named one (``announced_idle_s``): the connection waits no longer than that, and is closed now when
        that is no time at all."""
        if connection.sock is None:
            return
        idle_s = self.idle_s if idle_s is None else min(idle_s, self.idle_s)
        gone = []
        with self.lock:
            if self.closed or idle_s <= 0:
                gone.append(connection)
            else:
                now = time.perf_counter()
                gone = self.expired(now)
                self.waiting.append((now + idle_s, origin_of(connection), connection))
                if len(self.waiting) > self.max_idle:
                    gone.append(self.waiting.pop(0)[2])
        for other in gone:
            close_quietly(other)

    def __del__(self) -> None:
        # A pool that nothing closed, such as that of a handler whose server is no ``ServeServer``: its
        # connections are closed here and not left for the collector to find open.
        with contextlib.suppress(Exception):
            self.clear()

    def clear(self) -> None:
        """Close every connection that waits. The pool keeps the ones that come back later."""
        with self.lock:
            gone = [connection for _, _, connection in self.waiting]
            self.waiting = []
        for connection in gone:
            close_quietly(connection)

    def close(self) -> None:
        """Close every connection that waits, and each one that comes back later."""
        with self.lock:
            self.closed = True
        self.clear()


#: Every pool of the process, held weakly, for the child of a fork.
_POOLS: weakref.WeakSet[UpstreamPool] = weakref.WeakSet()


def _forget_in_child() -> None:
    for pool in list(_POOLS):
        pool.forget()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_in_child)


Answer = TypeVar("Answer")


class HeadLines:
    """The start of a response as ``http.client`` reads it, line by line: ``last`` is the line that it read last."""

    def __init__(self, source: Any) -> None:
        self.source = source
        self.last = b""

    def readline(self, limit: int = -1) -> bytes:
        self.last = self.source.readline(limit)
        return self.last

    def close(self) -> None:
        self.source.close()


class WholeHeadResponse(http.client.HTTPResponse):
    """The response of ``http.client``, which refuses a head that ends before its empty line.

    ``http.client`` takes the end of the connection for the end of the head. An answer that is cut there can have
    lost its ``Content-Length``, and then reads as a whole answer without a body.
    """

    fp: Any

    def begin(self) -> None:
        if self.headers is not None:  # as ``http.client`` does: the head was read before
            return
        source = self.fp
        lines = self.fp = HeadLines(source)
        try:
            super().begin()
        finally:
            if self.fp is lines:  # a status line that it cannot read closes the response
                self.fp = source
        if not lines.last:
            raise http.client.RemoteDisconnected("Remote end closed connection inside the headers of its response")


def ask(
    pool: UpstreamPool | None,
    origin: Origin,
    method: str,
    timeout_s: float | None,
    *,
    connect: Callable[[], http.client.HTTPConnection],
    send: Callable[[http.client.HTTPConnection], None],
    receive: Callable[[http.client.HTTPConnection], Answer],
) -> tuple[http.client.HTTPConnection, Answer]:
    """Send one request to ``origin`` and read the head of its answer, on a connection of ``pool`` when one waits.

    ``send`` writes the request on the connection that it is given and ``receive`` reads the head of the answer
    from it; ``connect`` opens a connection when none waits, and with no pool. The result is the connection, which
    the caller gives to ``settle`` once the answer is read, and what ``receive`` returned. A connection that fails
    here is closed.

    The upstream may have closed a connection that waited. A request that did not go out whole has not arrived,
    so it goes out again on a new connection. One that went out may have arrived, and is not sent a second time
    (RFC 9110, 9.2.2) unless ``method`` is one of ``REPLAYABLE``: it raises ``ConnectionError``.
    """
    kept = pool.take(*origin) if pool is not None else None
    if kept is not None:
        sent = False
        try:
            kept.sock.settimeout(timeout_s)
            send(kept)
            sent = True
            expect_answer(kept)
            return kept, receive(kept)
        except ConnectionError:
            kept.close()
            if sent and method.upper() not in REPLAYABLE:
                raise ConnectionError(
                    f"{origin[1]} closed the connection that was kept open for the next call, and may have taken "
                    f"the {method} before it did, so it was not sent again"
                ) from None
        except BaseException:
            kept.close()
            raise
    connection = connect()
    connection.response_class = WholeHeadResponse
    try:
        send(connection)
        return connection, receive(connection)
    except BaseException:
        connection.close()
        raise


def at_its_end(response: http.client.HTTPResponse) -> bool:
    """Whether the body of ``response`` was read whole, so that nothing of it is left on the connection. A response
    closes itself there, except one with a ``Content-Length`` that was read in pieces before Python 3.11."""
    return response.isclosed() or response.length == 0


def settle(
    pool: UpstreamPool | None, connection: http.client.HTTPConnection, response: http.client.HTTPResponse
) -> bool:
    """Leave ``connection`` in ``pool`` when ``response`` was read to its end, the upstream keeps the connection
    and this system keeps one of its scheme (``keeps``), for no longer than the upstream says
    (``announced_idle_s``); close it otherwise. Whether it was left."""
    if pool is not None and at_its_end(response) and not response.will_close and keeps(origin_of(connection)[0]):
        pool.give(connection, announced_idle_s(response.getheader("Keep-Alive")))
        return True
    close_quietly(connection)
    return False


__all__ = [
    "IDLE_S",
    "KEEP_ALIVE_MARGIN_S",
    "MAX_IDLE",
    "REPLAYABLE",
    "UpstreamPool",
    "announced_idle_s",
    "ask",
    "at_its_end",
    "expect_answer",
    "has_input",
    "keeps",
    "settle",
]

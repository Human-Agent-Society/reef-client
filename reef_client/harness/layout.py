"""Where the harness client keeps its files on this machine, the names of the files of an install, and its locks."""

from __future__ import annotations

import contextlib
import fcntl
import os
from collections.abc import Iterator
from pathlib import Path


#: The record of an install, inside the install directory.
INSTALL_FILE = ".reef-install.json"
#: The texts of an install that is under way, and the files that it removed. It is there only until the install ends.
STAGED_DIRECTORY = ".reef-staged"
#: The key that Reef writes in the files and variables of a client install, which the client replaces with its token.
TOKEN_PLACEHOLDER = "REEF_TOKEN_PLACEHOLDER"
#: The key an install gets when the client has no token: some agents refuse to start without one.
NO_TOKEN_KEY = "reef"
#: Seconds the sync before a run waits for each answer, so a Reef that does not answer delays a session little.
RUN_SYNC_TIMEOUT_S = 2.0
#: The lock that each run holds, shared, while its agent runs; an install that writes files holds it alone.
SESSION_LOCK = ".reef-session.lock"
#: The lock that a sync holds, so two syncs of one install never run at once.
SYNC_LOCK = ".reef-sync.lock"
#: The report of the sync that a run starts in the background when its agent exits; the next run prints it.
SYNC_LOG = ".reef-sync.log"


class HarnessSyncError(RuntimeError):
    """A sync that cannot go on, with what the person should do next."""


def data_root() -> Path:
    """Where this client keeps its files: ``$XDG_DATA_HOME/reef-client``."""
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "reef-client"


def installs_root() -> Path:
    """Where this client keeps its installs: ``data_root()/harness``."""
    return data_root() / "harness"


def commands_root() -> Path:
    """Where this client keeps the agent commands that run through Reef: ``data_root()/bin``, ahead on ``PATH``."""
    return data_root() / "bin"


def agents_root() -> Path:
    """Where this client installs an agent that the machine lacks: ``data_root()/agents/<binary>``."""
    return data_root() / "agents"


def install_directory(scenario: str | None) -> Path:
    """The install of ``scenario``, or of the only scenario installed when ``scenario`` is ``None``."""
    if scenario is not None:
        return installs_root() / scenario
    found = sorted(path.parent.name for path in installs_root().glob(f"*/{INSTALL_FILE}"))
    if len(found) != 1:
        listed = f"installed: {', '.join(found)}" if found else "none is installed"
        raise HarnessSyncError(f"name the scenario; {listed}")
    return installs_root() / found[0]


@contextlib.contextmanager
def locked(path: Path, operation: int) -> Iterator[bool]:
    """Hold ``fcntl.flock(operation)`` on the file ``path`` for the block; whether it is held: false only when
    ``operation`` has ``LOCK_NB`` and another process holds a lock that conflicts. Closing the file releases it."""
    with path.open("a") as file:
        try:
            fcntl.flock(file, operation)
            held = True
        except BlockingIOError:
            held = False
        yield held


__all__ = [
    "INSTALL_FILE",
    "NO_TOKEN_KEY",
    "RUN_SYNC_TIMEOUT_S",
    "SESSION_LOCK",
    "STAGED_DIRECTORY",
    "SYNC_LOCK",
    "SYNC_LOG",
    "TOKEN_PLACEHOLDER",
    "HarnessSyncError",
    "agents_root",
    "commands_root",
    "data_root",
    "install_directory",
    "installs_root",
    "locked",
]

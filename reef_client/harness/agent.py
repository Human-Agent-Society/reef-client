"""The agent's own executable: find it on ``PATH``, or install the version that Reef evaluates with."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef_client.harness.layout import HarnessSyncError, agents_root, commands_root


def find_agent(binary: str) -> str | None:
    """The agent's own executable on ``PATH``, skipping this client's agent commands, which would run Reef again."""
    commands = commands_root().resolve()
    entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    return shutil.which(binary, path=os.pathsep.join(entry for entry in entries if Path(entry).resolve() != commands))


def install_agent(binary: str, install: Mapping[str, Any]) -> str:
    """Install ``install``, the agent's pinned vendor install, under ``agents_root()``; the installed executable.

    HarnessSyncError when the install is not an npm package, npm is missing, or npm fails.
    """
    package = f"{install.get('package')}@{install.get('version')}"
    if install.get("kind") != "npm":
        raise HarnessSyncError(f"{binary} is not installed: install {package} yourself, then connect again")
    npm = shutil.which("npm")
    if npm is None:
        raise HarnessSyncError(
            f"{binary} is not installed, and installing it needs npm: install Node.js, or {package}"
        )
    prefix = agents_root() / binary
    prefix.mkdir(parents=True, exist_ok=True)
    arguments = [npm, "install", "--prefix", str(prefix), "--no-fund", "--no-audit", "--loglevel=error", package]
    done = subprocess.run(arguments, capture_output=True, text=True, check=False)
    executable = prefix / str(install.get("binary_path"))
    if done.returncode != 0 or not executable.is_file():
        raise HarnessSyncError(f"npm could not install {package}: {done.stderr.strip()[-400:]}")
    return str(executable)


def installed_agent(binary: str, install: Mapping[str, Any] | None) -> str | None:
    """The executable that an earlier ``install_agent`` left for ``binary``, or ``None``."""
    if install is None:
        return None
    executable = agents_root() / binary / str(install.get("binary_path"))
    return str(executable) if executable.is_file() else None


__all__ = [
    "find_agent",
    "install_agent",
    "installed_agent",
]

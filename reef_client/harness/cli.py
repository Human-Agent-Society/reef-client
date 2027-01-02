"""The ``reef-client harness`` command: ``connect`` sets a machine up, and the other commands act on an install."""

from __future__ import annotations

import argparse
import fcntl
import getpass
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef_client.client import ReefClient, ReefClientError
from reef_client.harness.agent import find_agent, install_agent, installed_agent
from reef_client.harness.install import HarnessInstall, failure_text, required
from reef_client.harness.layout import (
    INSTALL_FILE,
    RUN_SYNC_TIMEOUT_S,
    SYNC_LOCK,
    HarnessSyncError,
    commands_root,
    install_directory,
    installs_root,
    locked,
)
from reef_client.harness.shell import command_scenario, route_through_reef


#: What ``reef-client harness --help`` says the command does.
DESCRIPTION = (
    "Run an agent on the harness Reef evolves, over the person's own configuration, and keep the two in sync."
)


def ask(question: str, *, secret: bool = False) -> str:
    """The person's typed answer to ``question``; HarnessSyncError without a terminal to ask in."""
    if not sys.stdin.isatty():
        raise HarnessSyncError(f"{question} (no terminal to ask in: pass it as an option or a variable)")
    try:
        return (getpass.getpass(f"{question} ") if secret else input(f"{question} ")).strip()
    except EOFError:  # the person closed the input
        raise HarnessSyncError(f"{question} got no answer") from None


def choose_harness(rows: Sequence[Mapping[str, Any]]) -> str:
    """The scenario of the harness the person picks from Reef's ``rows``: the only one without asking, else by its
    number, its agent or its name; a name of their own when Reef has none yet."""
    if len(rows) == 1:
        return str(rows[0]["scenario"])
    if not rows:
        return ask("Reef has no harness yet. Name one:") or "default"
    for number, row in enumerate(rows, start=1):
        print(f"  {number}. {row.get('adapter') or 'harness'}  {row.get('scenario')}")
    answer = ask("Harness:")
    if answer.isdigit() and 1 <= int(answer) <= len(rows):
        return str(rows[int(answer) - 1]["scenario"])
    matches = [row for row in rows if answer in (row.get("scenario"), row.get("adapter"))]
    if len(matches) != 1:
        raise HarnessSyncError(f"pick a harness by its number: {answer!r} names {len(matches)} of them")
    return str(matches[0]["scenario"])


def connect(
    scenario: str | None,
    reef_url: str | None,
    directory: Path | None,
    harness_url: str | None = None,
    model: str | None = None,
) -> str:
    """Set this machine up for ``scenario``'s harness: install its head as a layer, install the agent when the
    machine lacks it, and make the agent's own command run through Reef; what the person must still know.

    It asks only for the harness, when Reef serves more than one, and the token, when Reef refuses the call without
    one; the URL is asked for only when neither ``reef_url`` nor ``REEF_URL`` gives it. The list and the create of
    scenarios go to the Reef URL; the head and the sends go to ``harness_url``, else ``REEF_HARNESS_URL``, else the
    Reef URL. ``model`` is the model of a scenario that is new.
    """
    reef_url = reef_url or os.environ.get("REEF_URL") or ask("Reef URL:")
    harness_url = harness_url or os.environ.get("REEF_HARNESS_URL") or None
    token = os.environ.get("REEF_TOKEN") or None
    try:
        rows = ReefClient(reef_url, token=token).scenarios()
    except ReefClientError as exc:
        if exc.status != 401:
            raise
        token = ask("Reef token:", secret=True) or None
        rows = ReefClient(reef_url, token=token).scenarios()
    scenario = scenario or choose_harness(rows)
    directory = directory or installs_root() / scenario
    install = HarnessInstall.create(directory, reef_url, scenario, token, harness_url)
    directory.mkdir(parents=True, exist_ok=True)
    with locked(directory / SYNC_LOCK, fcntl.LOCK_EX):
        return set_up(install, model)


def set_up(install: HarnessInstall, model: str | None) -> str:
    """``connect`` for the new ``install``, whose ``SYNC_LOCK`` the caller holds."""
    directory, scenario = install.directory, install.record["scenario"]
    if (directory / INSTALL_FILE).is_file():
        old = HarnessInstall.open(directory)
        old.begin()
        # A new install writes the head over the files. What a session changed and no sync has sent would be lost.
        if unsent := old.unsent():
            raise HarnessSyncError(
                f"the install at {directory} holds changes that Reef does not have: {', '.join(unsent)}. Send them "
                "with reef-client harness sync, or drop them with reef-client harness sync --discard, then connect "
                "again"
            )
        install.replace(old)
    manifest = install.connect(model)
    binary, pinned = manifest["run"]["binary"], manifest["run"].get("install")
    agent = find_agent(binary) or installed_agent(binary, pinned)
    if agent is None and pinned is None:
        raise HarnessSyncError(f"{binary} is not installed: install it, then connect again")
    if agent is None:
        # npm takes a while, so the person learns why the command waits.
        print(f"installing {binary} {pinned['version']}...", file=sys.stderr)
        agent = install_agent(binary, pinned)
    install.record["agent"] = agent
    install.save()
    # The agent loads every artifact it has installed, so the one its command ran before leaves first.
    before = command_scenario(commands_root() / binary)
    lines = required(manifest)
    if before not in (None, scenario) and (installs_root() / before / INSTALL_FILE).is_file():
        left = HarnessInstall.open(installs_root() / before)
        if left.directory.resolve() != directory.resolve():
            with locked(left.directory / SYNC_LOCK, fcntl.LOCK_EX):
                left.reload()
                lines.extend(left.unregister())
    install.register()
    previous, profile = route_through_reef(binary, scenario, install.directory)
    if previous not in (None, scenario):
        lines.append(f"{binary} now runs {scenario} instead of {previous}")
    if profile is None:
        lines.append(f"put {commands_root()} first on PATH: reef-client knows no startup file of your shell")
    lines.append(f"Done. Open a new terminal and run {binary}.")
    return "\n".join(lines)


def split_command(argv: list[str]) -> tuple[list[str], list[str]]:
    """The arguments before the first ``--``, and the agent's arguments after it."""
    if "--" not in argv:
        return argv, []
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def main(argv: Sequence[str] | None = None) -> None:
    ours, agent_args = split_command(list(sys.argv[1:] if argv is None else argv))
    parser = argparse.ArgumentParser(prog="reef-client harness", description=DESCRIPTION)
    commands = parser.add_subparsers(dest="command", required=True)
    connect_command = commands.add_parser("connect", help="set this machine up: the layer, the agent and its command")
    connect_command.add_argument("scenario", nargs="?", help="the harness's scenario; asked for when Reef has several")
    connect_command.add_argument("--reef", help="the Reef URL, such as http://127.0.0.1:8900; else REEF_URL")
    connect_command.add_argument(
        "--harness-url",
        help="the address of the harness routes, such as a split deployment's harness service; else "
        "REEF_HARNESS_URL, else the Reef URL",
    )
    connect_command.add_argument(
        "--model", help="the model of a new scenario, which a Reef in front of a model provider needs"
    )
    for name, help in (
        ("run", "sync, run the agent, and send its changes when it exits; arguments after -- go to the agent"),
        ("sync", "send the changed files and install the head"),
        ("status", "show the installed artifact, the head and the changed files"),
        ("disconnect", "remove the install"),
    ):
        command = commands.add_parser(name, help=help)
        command.add_argument("scenario", nargs="?", help="the scenario; optional when only one is installed")
        if name in ("sync", "disconnect"):
            command.add_argument("--discard", action="store_true", help="drop the changed files")
    for command in commands.choices.values():
        command.add_argument("--dir", type=Path, help="the install directory")
    arguments = parser.parse_args(ours)
    if agent_args and arguments.command != "run":
        parser.error("only run takes the agent's arguments after --")
    try:
        if arguments.command == "connect":
            print(connect(arguments.scenario, arguments.reef, arguments.dir, arguments.harness_url, arguments.model))
            return
        directory = arguments.dir or install_directory(arguments.scenario)
        timeout_s = RUN_SYNC_TIMEOUT_S if arguments.command == "run" else 60.0
        install = HarnessInstall.open(directory, timeout_s=timeout_s)
        if arguments.command == "run":
            raise SystemExit(install.run(agent_args))
        if arguments.command == "sync":
            with locked(directory / SYNC_LOCK, fcntl.LOCK_EX):
                print(install.sync(discard=arguments.discard))
        elif arguments.command == "status":
            print(install.status())
        else:
            with locked(directory / SYNC_LOCK, fcntl.LOCK_EX):
                print(install.disconnect(discard=arguments.discard))
    except HarnessSyncError as exc:
        raise SystemExit(f"reef-client harness: {exc}") from exc
    except KeyboardInterrupt:
        # Ctrl-C at a question or in a call to Reef: the status of a command that it stopped, and no traceback.
        raise SystemExit(130) from None
    except (ReefClientError, OSError) as exc:
        # The send after a run reports to a file the next run prints: a line, not a traceback.
        raise SystemExit(f"reef-client harness: {failure_text(exc)}") from exc


__all__ = [
    "ask",
    "choose_harness",
    "connect",
    "main",
    "split_command",
]

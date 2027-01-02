"""One scenario's harness installed on this machine as a layer: its record, the routes of the Reef it syncs with,
and the install, sync and run of the agent on it.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef_client.client import ReefClient, ReefClientError
from reef_client.headers import SCENARIO
from reef_client.harness.agent import find_agent
from reef_client.harness.files import digest, file_pattern, held_back, synced_files
from reef_client.harness.layout import (
    INSTALL_FILE,
    NO_TOKEN_KEY,
    SESSION_LOCK,
    SYNC_LOCK,
    SYNC_LOG,
    TOKEN_PLACEHOLDER,
    HarnessSyncError,
    locked,
)
from reef_client.harness.shell import unroute


def required(manifest: Mapping[str, Any]) -> list[str]:
    """One line per item an artifact ``requires`` of this machine, with the sentence it asks the person; the client
    runs no check: a person reads a check before running it."""
    return [
        f"the artifact requires {item.get('kind')} {item.get('name')}: {item.get('prompt') or 'no prompt given'}"
        for item in manifest.get("requires") or []
    ]


class HarnessInstall:
    """One scenario's harness installed on this machine as a layer, and the Reef it syncs with.

    Values: ``directory`` holds the installed files at their render paths and
    ``INSTALL_FILE``, the record: the Reef URL, the URL of the harness routes
    (``harness_url``; an install from an older client has none and uses the
    Reef URL), the scenario, the token, the installed artifact, the digest of
    each installed file, the command that runs the agent and the agent's commands that record and remove the
    install (``run``), the templates of the files that sync (``synced``),
    once ``connect`` found it, the agent's own executable (``agent``), and
    the artifact whose files the agent's ``register`` commands last recorded
    (``registered``). The directory also holds ``SESSION_LOCK``, ``SYNC_LOCK`` and
    ``SYNC_LOG``. ``client`` reaches the Reef the record names, and
    ``harness_client`` the harness routes.
    Purpose: ``connect`` makes one (``create``); the other commands read it
    back (``open``).
    """

    def __init__(self, directory: Path, record: dict[str, Any], *, timeout_s: float = 60.0) -> None:
        self.directory = directory
        self.record = record
        self.client = ReefClient(record["reef_url"], token=record.get("token"), timeout_s=timeout_s)
        self.harness_client = ReefClient(self.harness_url, token=record.get("token"), timeout_s=timeout_s)

    @classmethod
    def open(cls, directory: Path, *, timeout_s: float = 60.0) -> HarnessInstall:
        path = directory / INSTALL_FILE
        if not path.is_file():
            raise HarnessSyncError(f"nothing is installed at {directory}: run reef-client harness connect first")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("reef_url"), str)
                or not isinstance(record.get("files"), dict)
                or not isinstance(record.get("synced"), list)
            ):
                raise ValueError("no record of an install")
        except ValueError as exc:  # not JSON, not UTF-8, or not a record
            raise HarnessSyncError(
                f"{path} is not the record of an install ({exc}): remove {directory}, then run reef-client harness "
                "connect"
            ) from exc
        return cls(directory, record, timeout_s=timeout_s)

    @classmethod
    def create(
        cls, directory: Path, reef_url: str, scenario: str, token: str | None, harness_url: str | None = None
    ) -> HarnessInstall:
        """A new install of ``scenario``; ``harness_url``, the address of the harness routes, defaults to
        ``reef_url``."""
        record = {
            "reef_url": reef_url.rstrip("/"),
            "harness_url": (harness_url or reef_url).rstrip("/"),
            "scenario": scenario,
            "token": token,
            "artifact_id": None,
        }
        return cls(directory, {**record, "files": {}, "run": None, "synced": []})

    @property
    def harness_url(self) -> str:
        """The address of the harness routes: ``harness_url``, or the Reef URL for an install from an older client."""
        return self.record.get("harness_url") or self.record["reef_url"]

    def synced(self) -> dict[str, str]:
        """The harness files of the install as they are now, by render path (``synced_files``).

        HarnessSyncError naming a file of the installed artifact that is there and cannot be sent: Reef would take it
        for one that the person removed, and remove it for everyone.
        """
        files = synced_files(self.directory, self.record["synced"])
        pattern = file_pattern(self.record["synced"])
        missing = [path for path in self.record["files"] if pattern.fullmatch(path) and path not in files]
        reasons = [reason for path in missing if (reason := held_back(self.directory, path)) is not None]
        if reasons:
            raise HarnessSyncError(f"nothing was sent, and your files stay as they are: {'; '.join(reasons)}")
        return files

    def changed(self, files: Mapping[str, str] | None = None) -> list[str]:
        """The harness files of the install that differ from the installed artifact: changed, added or removed.

        ``files`` is what ``synced`` read, for a caller that needs the files too; by default they are read here.
        """
        pattern = file_pattern(self.record["synced"])
        installed = {path: checksum for path, checksum in self.record["files"].items() if pattern.fullmatch(path)}
        current = {path: digest(text) for path, text in (self.synced() if files is None else files).items()}
        return sorted(path for path in installed.keys() | current.keys() if installed.get(path) != current.get(path))

    # -- the routes ------------------------------------------------------------------------------------------------

    def not_found(self, exc: ReefClientError) -> HarnessSyncError:
        """The error for a 404 from the harness routes, which may mean that ``harness_url`` serves none of them."""
        return HarnessSyncError(
            f"{self.harness_url} answered 404: {exc.message[:400]}. If the harness service of this Reef has another "
            "address, connect again with --harness-url naming it"
        )

    def head(self) -> dict[str, Any]:
        """The head artifact in the client form: the layer's files under this install, and the command."""
        query = urllib.parse.urlencode(
            {"form": "client", "service_url": self.record["reef_url"], "root": str(self.directory.resolve())}
        )
        try:
            return self.harness_client.get(f"/reef/harness?{query}", extra_headers={SCENARIO: self.record["scenario"]})
        except ReefClientError as exc:
            if exc.status == 404:
                raise self.not_found(exc) from exc
            raise

    @property
    def installed_id(self) -> str | None:
        """The installed artifact's ID. An install from an older client holds only the ``release_id`` of its release."""
        return self.record.get("artifact_id") or self.record.get("release_id")

    def import_files(self, files: Mapping[str, str]) -> dict[str, Any]:
        """``POST /reef/harness/import``; HarnessSyncError for a refusal the person resolves: a file that fails
        Reef's checks (HTTP 400), a file that the head changed too, or a step that is running (HTTP 409), and for a
        404, which may mean that ``harness_url`` serves no harness routes."""
        try:
            answer, _ = self.harness_client.post(
                "/reef/harness/import",
                self.record["scenario"],
                {
                    "files": dict(files),
                    **(
                        {"base_artifact_id": self.record["artifact_id"]}
                        if self.record.get("artifact_id")
                        else {"base_release_id": self.record["release_id"]}
                    ),
                },
            )
        except ReefClientError as exc:
            if exc.status in (400, 409):
                raise HarnessSyncError(exc.message) from exc
            if exc.status == 404:
                raise self.not_found(exc) from exc
            raise
        return answer

    # -- the commands ----------------------------------------------------------------------------------------------

    def install_files(self, manifest: Mapping[str, Any]) -> dict[str, str]:
        """``manifest``'s files, by path under the install, with this client's key in place of the placeholder."""
        key = self.record.get("token") or NO_TOKEN_KEY
        return {path: text.replace(TOKEN_PLACEHOLDER, key) for path, text in manifest["files"].items()}

    def target(self, path: str) -> Path:
        """The file at ``path`` under the install; HarnessSyncError naming ``path`` when it could reach outside it.

        ``path`` must be relative, with ``/`` between its parts, no part empty, ``.`` or ``..``, and no NUL. Neither the
        install directory nor any part of ``path`` under it may be a symlink: a write or a removal then stays in the
        directory, because nothing on the way to the file leads out of it.
        """
        parts = path.split("/")
        if "\0" in path or any(part in ("", ".", "..") for part in parts):
            raise HarnessSyncError(
                f"refused the install: {path!r} is not a relative path inside the install; connect again to reset it"
            )
        steps = [self.directory]
        for part in parts:
            steps.append(steps[-1] / part)
        for step in steps:
            if step.is_symlink():
                raise HarnessSyncError(
                    f"refused the install: {step} is a symlink, on the way to {path!r}; remove the symlink"
                )
        return steps[-1]

    def differing(self, manifest: Mapping[str, Any]) -> list[str]:
        """The paths that installing ``manifest`` writes or removes, sorted: each of its files that the install lacks
        or holds with other text, and each file of the previous install that it lacks and that is still there.

        HarnessSyncError, before any file is read, when a path of ``manifest`` or of the previous install fails
        ``target``.
        """
        files = self.install_files(manifest)
        targets = {path: self.target(path) for path in [*self.record["files"], *files]}
        paths = [path for path in self.record["files"] if path not in files and targets[path].exists()]
        for path, text in files.items():
            target = targets[path]
            if not target.is_file() or target.read_text(encoding="utf-8", errors="replace") != text:
                paths.append(path)
        return sorted(paths)

    def install(self, manifest: Mapping[str, Any]) -> list[str]:
        """Remove the paths that ``manifest`` drops, then write those that differ, and record it; those paths.

        Installing the artifact that the files already are writes no file and only moves the record.
        """
        files = self.install_files(manifest)
        removed = [path for path in self.differing(manifest) if path not in files]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        for path in removed:
            target = self.target(path)
            target.unlink(missing_ok=True)
            # A directory that this leaves empty goes too: its name can be a file of the manifest, or differ in case.
            for parent in target.parents:
                if parent == self.directory:
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break
        # Compare after the removals: on a case-insensitive filesystem a removed path, such as CLAUDE.md, can be the
        # file of a path of the manifest, such as claude.md, which then needs writing again.
        written = [path for path in self.differing(manifest) if path in files]
        for path in written:
            target = self.target(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(files[path], encoding="utf-8")
        self.record.pop("release_id", None)
        self.record.update(
            artifact_id=manifest["artifact_id"],
            files={path: digest(text) for path, text in files.items()},
            run=manifest["run"],
            synced=manifest["synced"],
        )
        self.save()
        return sorted([*removed, *written])

    def save(self) -> None:
        """Write the record, readable by this user alone from its first byte: it holds the token. The record is
        replaced whole, so a write that stops leaves the record before it."""
        record = self.directory / INSTALL_FILE
        # mkstemp makes a file of its own, with mode 0600: two processes that save at once never share one.
        descriptor, temporary = tempfile.mkstemp(prefix=f"{INSTALL_FILE}.", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(json.dumps(self.record, indent=2) + "\n")
            os.replace(temporary, record)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def agent(self) -> str:
        """The agent's own executable, never this client's command of the same name, which would run Reef again;
        HarnessSyncError when the machine has none."""
        agent = self.record.get("agent")
        if agent is None or not Path(agent).is_file():
            agent = find_agent(self.record["run"]["binary"])
        if agent is None:
            raise HarnessSyncError(f"{self.record['run']['binary']} is not installed: connect again to install it")
        return agent

    def register(self) -> None:
        """Run the agent's ``register`` commands on the installed artifact, once per artifact, so the agent loads
        what it reads from no path a flag names; HarnessSyncError naming a command that failed."""
        commands = self.record["run"].get("register") or []
        if not commands or self.record.get("registered") == self.installed_id:
            return
        agent = self.agent()
        for command in commands:
            done = subprocess.run([agent, *command], capture_output=True, text=True, check=False)
            if done.returncode != 0:
                raise HarnessSyncError(
                    f"{self.record['run']['binary']} {shlex.join(command)} failed: {done.stderr.strip()[-400:]}"
                )
        self.record["registered"] = self.installed_id
        self.save()

    def unregister(self) -> list[str]:
        """Run the agent's ``unregister`` commands, each even when one before it failed, and record that no artifact
        is registered; a line per command that did not finish, with the command for the person to run."""
        if self.record.get("registered") is None:
            return []
        commands = self.record["run"].get("unregister") or []
        binary = self.record["run"]["binary"]
        self.record["registered"] = None
        self.save()
        try:
            agent = self.agent()
        except HarnessSyncError:
            return [
                f"{binary} is not installed; once it is, run {binary} {shlex.join(command)}" for command in commands
            ]
        return [
            f"{binary} {shlex.join(command)} did not finish; run it yourself if it is needed"
            for command in commands
            if subprocess.run([agent, *command], capture_output=True, check=False).returncode != 0
        ]

    def connect(self) -> dict[str, Any]:
        """Create the scenario when it is new and install its head; the head's manifest."""
        self.client.create_scenario(self.record["scenario"])
        manifest = self.head()
        self.install(manifest)
        return manifest

    def sync(self, *, discard: bool = False) -> str:
        """Send the changed files, then install the head; a report.

        Reef merges the changes onto its head, so the head after the import holds them. HarnessSyncError when Reef
        refuses them; the changed files then stay as they are. A head that differs from the files waits for the next
        sync while an agent session runs on the install, so no file changes under the agent. ``discard`` sends
        nothing and installs the head over the changes; HarnessSyncError while a session runs.
        """
        previous = self.installed_id
        files = {} if discard else self.synced()
        changed = [] if discard else self.changed(files)
        lines = []
        if changed:
            answer = self.import_files(files)
            if answer["changed"]:
                onto = f", merged onto artifact {answer['parent_artifact_id']}" if answer["merged"] else ""
                lines.append(f"sent {', '.join(changed)} as artifact {answer['artifact_id']}{onto}")
        manifest = self.head()
        if manifest["artifact_id"] == previous and not changed and not discard:
            return f"artifact {previous} is installed and is the head"
        with locked(self.directory / SESSION_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as alone:
            if not alone and self.differing(manifest):
                if discard:
                    raise HarnessSyncError("an agent session runs on this install: discard after it exits")
                lines.append(f"artifact {manifest['artifact_id']} installs at the next run: an agent session runs")
                return "\n".join(lines)
            written = self.install(manifest)
        # A head that is the files just sent writes none: the sent line says it all.
        if written or not lines:
            lines.append(f"installed artifact {manifest['artifact_id']} (was {previous})")
        return "\n".join([*lines, *required(manifest)])

    def status(self) -> str:
        head = self.head()["artifact_id"]
        changed = self.changed()
        harness_url = self.harness_url
        on = self.record["reef_url"] + ("" if harness_url == self.record["reef_url"] else f" (harness: {harness_url})")
        return "\n".join(
            [
                f"scenario {self.record['scenario']} on {on}: {self.record['run']['binary']}",
                f"installed artifact {self.installed_id} at {self.directory}",
                "the head" if head == self.installed_id else f"the head is artifact {head}: sync to install it",
                f"changed, not sent: {', '.join(changed)}" if changed else "no file changed since the install",
            ]
        )

    def disconnect(self, *, discard: bool = False) -> str:
        """Remove the install; HarnessSyncError while it holds changes not sent, unless ``discard``."""
        changed = [] if discard else self.changed()
        if changed:
            raise HarnessSyncError(f"not sent yet: {', '.join(changed)}. Sync them, or disconnect with --discard")
        unfinished = self.unregister()
        shutil.rmtree(self.directory)
        scenario = self.record["scenario"]
        lines = [f"removed the install of {scenario}; your own configuration is as it was", *unfinished]
        binary = (self.record.get("run") or {}).get("binary")
        if binary and unroute(binary, scenario):
            lines.append(f"{binary} runs on its own again in a new terminal")
        return "\n".join(lines)

    def try_sync(self) -> None:
        """``sync``, telling the person on stderr why a sync that could not finish keeps the files as they are."""
        kept = f"kept your files on artifact {self.installed_id}"
        try:
            print(self.sync(), file=sys.stderr)
        except HarnessSyncError as exc:
            print(f"{kept}: {exc}", file=sys.stderr)
        except PermissionError as exc:
            print(f"{kept}: {exc}", file=sys.stderr)
        except (ReefClientError, OSError) as exc:
            print(f"{kept}: Reef did not answer ({failure_text(exc)}); the next run syncs", file=sys.stderr)

    def run(self, agent_args: Sequence[str]) -> int:
        """Sync, run the agent on the layer with ``agent_args`` added, and when it exits send what the session changed
        from a process of its own; the agent's exit status, as a shell gives it.

        The sync before the agent waits ``RUN_SYNC_TIMEOUT_S`` for each answer, and is skipped while the send after
        an earlier session still runs; a sync that cannot finish keeps the files, and the agent runs on them. The send
        after the agent writes its report to ``SYNC_LOG``, which the next run prints, so the terminal is back at once.
        While the agent runs, this process holds ``SESSION_LOCK`` shared, so no sync writes a file under the agent,
        and ignores Ctrl-C, which the agent handles. A signal that asks this process to end is passed to the agent
        (``run_passing_signals``), so the session ends with it and its changes are still sent.
        """
        log = self.directory / SYNC_LOG
        with locked(self.directory / SYNC_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as free:
            if free:
                report = log.read_text(encoding="utf-8").strip() if log.is_file() else ""
                log.unlink(missing_ok=True)
                if report:
                    print(f"after the last session: {report}", file=sys.stderr)
                self.try_sync()
            else:
                print(
                    f"the last session's changes are still on their way to Reef: this session starts on artifact "
                    f"{self.installed_id}",
                    file=sys.stderr,
                )
        command = self.record["run"]
        agent = self.agent()
        # The agent's register commands change what its other sessions read too, so they wait for none to run.
        with locked(self.directory / SESSION_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as alone:
            if alone:
                try:
                    self.register()
                except HarnessSyncError as exc:
                    print(f"{exc}; the agent starts without what those commands load", file=sys.stderr)
        key = self.record.get("token") or NO_TOKEN_KEY
        layer_env = {name: value.replace(TOKEN_PLACEHOLDER, key) for name, value in command["env"].items()}
        interrupt = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            argv = [agent, *command["args"], *agent_args]
            with locked(self.directory / SESSION_LOCK, fcntl.LOCK_SH):
                status = run_passing_signals(argv, {**os.environ, **layer_env})
        finally:
            signal.signal(signal.SIGINT, interrupt)
        # A send that ended during the session moved the record on disk.
        try:
            changed = HarnessInstall.open(self.directory).changed()
        except (HarnessSyncError, OSError) as exc:
            print(f"the session's changes wait for the next sync: {exc}", file=sys.stderr)
            changed = []
        if changed:
            with log.open("w", encoding="utf-8") as report_file:
                subprocess.Popen(
                    [sys.executable, "-m", "reef_client", "harness", "sync", "--dir", str(self.directory.resolve())],
                    stdin=subprocess.DEVNULL,
                    stdout=report_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"sending {', '.join(changed)} to Reef in the background", file=sys.stderr)
        # An agent that a signal ended has the status that a shell gives such a command, 128 and the signal: the
        # negative number of ``subprocess`` would leave this command as another status.
        return status if status >= 0 else 128 - status


#: The signals that ask a process to end, which ``run_passing_signals`` passes to the agent.
PASSED_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


def run_passing_signals(argv: Sequence[str], env: Mapping[str, str]) -> int:
    """Run ``argv`` and return its status as ``subprocess`` gives it, passing each of ``PASSED_SIGNALS`` that this
    process gets on to it.

    A signal that ends this process alone would leave the agent running with nothing that holds the session lock
    and nothing that sends its changes afterwards: what stops a command, such as ``kill`` or a supervisor, signals
    the process that it started and not the agent below it. So the signal goes to the agent, this process waits
    for it as before, and ends in its own way after it. The handlers of before are back when the agent has ended.
    """
    got: list[int] = []
    agent: subprocess.Popen[bytes] | None = None

    def pass_on(number: int, _frame: object) -> None:
        got.append(number)
        if agent is not None:
            with contextlib.suppress(ProcessLookupError):
                agent.send_signal(number)

    before = {number: signal.signal(number, pass_on) for number in PASSED_SIGNALS}
    try:
        agent = subprocess.Popen(argv, env=dict(env))
        try:
            # One that came between the handlers and the start had no agent to go to.
            for number in got:
                agent.send_signal(number)
            return agent.wait()
        except BaseException:
            agent.kill()
            agent.wait()
            raise
    finally:
        for number, handler in before.items():
            # None is a handler that was not set from Python, which cannot be set back from it.
            signal.signal(number, signal.SIG_DFL if handler is None else handler)


def failure_text(exc: ReefClientError | OSError) -> str:
    """``exc`` for a person: a refusal's status, its message without the JSON around it, and the request ID that the
    Reef logs hold, when the answer names one; the text of an ``OSError``."""
    if isinstance(exc, OSError):
        return str(exc)
    request = "" if exc.request_id is None else f" (request {exc.request_id})"
    return f"Reef service returned {exc.status}: {exc.message[:400]}{request}"


__all__ = [
    "HarnessInstall",
    "failure_text",
    "required",
]

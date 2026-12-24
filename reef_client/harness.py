"""Run an agent on the harness Reef evolves, over the person's own configuration, and keep the two in sync.

    reef-client harness connect [SCENARIO] [--reef URL] [--harness-url URL]
    reef-client harness run [SCENARIO] [-- AGENT ARGS]
    reef-client harness sync [SCENARIO] [--discard]
    reef-client harness status [SCENARIO]
    reef-client harness disconnect [SCENARIO] [--discard]

``connect`` sets a machine up in one command. It asks only for the harness,
when Reef serves more than one, and the token, when Reef refuses the call
without one (else ``REEF_TOKEN``); the Reef URL is ``--reef`` or
``REEF_URL``. The harness routes, which read the head and take the sends, are
at ``--harness-url`` or ``REEF_HARNESS_URL``, by default the Reef URL: name the
harness service of a split deployment there. It installs the harness's head in
a directory that this client owns. The artifact there is a plugin of the agent, and the agent's own
commands, which the artifact names (``register``), install it, such as
``claude plugin install`` or ``pi install``: the agent then loads it in every
session, beside the person's own configuration, which this client never
reads or writes. ``connect`` and each ``run`` run those commands once per
installed artifact, while no other session runs on the install, and
``disconnect`` undoes them (``unregister``). ``connect`` first undoes them
for the install that the agent's command ran before. It installs
the agent, at the version Reef evaluates with, when the machine lacks it, and
makes the agent's own command, such as ``claude``, run through Reef: a command
of that name in this client's ``bin`` directory, put ahead on ``PATH`` in the
shell's startup file. A session that it starts sends its model calls to Reef.
``run`` syncs, runs the agent with the layer's arguments and variables, and
when the agent exits sends what the session changed in the artifact, from a
process of its own: the terminal is back at once. Reef refuses the send while a
step runs, and the change then waits for the next ``run`` or ``sync``. ``sync`` sends the files changed since the install and
installs the head; Reef merges the changes onto its head as each part's
``merge`` says. An install writes only the files that differ, so a head that is
the files just sent writes none, and it writes none while an agent session runs
on the install. ``--discard`` drops the changes instead. ``status`` shows where
the install stands, and ``disconnect`` removes it and the agent command it added.

The client knows no adapter: the head, in the client form, carries the files,
the command and the templates of the files that sync. The token comes from
``REEF_TOKEN`` on ``connect``, and the install keeps it.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from reef_client.client import ReefClient, ReefClientError

#: The record of an install, inside the install directory.
INSTALL_FILE = ".reef-install.json"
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
#: The lines around what ``connect`` adds to the shell's startup file, so ``disconnect`` finds it again.
PROFILE_BLOCK = ("# >>> reef-client >>>", "# <<< reef-client <<<")
#: The line of an agent command that names the scenario it runs.
COMMAND_SCENARIO = re.compile(r"^# reef-client scenario: (.+)$", re.MULTILINE)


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


def file_pattern(templates: Sequence[str]) -> re.Pattern[str]:
    """One pattern that matches the render paths of an adapter's harness files: ``{name}`` is one path segment."""
    parts = [re.escape(template).replace(re.escape("{name}"), "[^/]+") for template in templates]
    return re.compile("|".join(f"(?:{part})" for part in parts) or "(?!)")


def required(manifest: Mapping[str, Any]) -> list[str]:
    """One line per item an artifact ``requires`` of this machine, with the sentence it asks the person; the client
    runs no check: a person reads a check before running it."""
    return [
        f"the artifact requires {item.get('kind')} {item.get('name')}: {item.get('prompt') or 'no prompt given'}"
        for item in manifest.get("requires") or []
    ]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synced_files(directory: Path, templates: Sequence[str]) -> dict[str, str]:
    """The harness files under ``directory``, by render path: each file whose relative path matches one of
    ``templates``, as ``file_pattern`` reads them.

    Only the directories that a template names are listed, so the cost follows the harness files and not what else
    the directory holds, such as an agent's sessions or its packages. A link is never followed, to a file or to a
    directory: what it names is outside the install. A file that is not UTF-8 text is no harness file.
    """
    pattern = file_pattern(templates)
    found: set[Path] = set()
    for template in templates:
        found.update(template_matches(directory, template.split("/")))
    files: dict[str, str] = {}
    for path in sorted(found):
        relative = path.relative_to(directory).as_posix()
        if pattern.fullmatch(relative):
            try:
                files[relative] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
    return files


def template_matches(directory: Path, segments: Sequence[str]) -> Iterator[Path]:
    """The regular files below ``directory`` whose path matches ``segments``, the path segments of a template; no
    path that goes through a link.

    Each segment is matched against the names that its directory lists, so a name matches in its own case on any
    filesystem, and a segment that is empty, ``.`` or ``..`` matches nothing: no template reads outside
    ``directory``.
    """
    segment, rest = segments[0], segments[1:]
    if segment in ("", ".", ".."):
        return
    names = file_pattern([segment])
    try:
        entries = [entry for entry in directory.iterdir() if names.fullmatch(entry.name)]
    except OSError:
        return
    for entry in entries:
        if entry.is_symlink():
            continue
        if not rest:
            if entry.is_file():
                yield entry
        elif entry.is_dir():
            yield from template_matches(entry, rest)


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


def ask(question: str, *, secret: bool = False) -> str:
    """The person's typed answer to ``question``; HarnessSyncError without a terminal to ask in."""
    if not sys.stdin.isatty():
        raise HarnessSyncError(f"{question} (no terminal to ask in: pass it as an option or a variable)")
    return (getpass.getpass(f"{question} ") if secret else input(f"{question} ")).strip()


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


def shell_profile() -> Path | None:
    """The startup file of the person's shell, by ``$SHELL``: zsh, bash or fish; ``None`` for another shell."""
    shell = Path(os.environ.get("SHELL", "")).name
    home = Path.home()
    if shell == "zsh":
        return Path(os.environ.get("ZDOTDIR") or home) / ".zshrc"
    if shell == "bash":
        # macOS terminals start login shells, which read .bash_profile instead of .bashrc.
        return home / (".bash_profile" if sys.platform == "darwin" else ".bashrc")
    if shell == "fish":
        return home / ".config" / "fish" / "config.fish"
    return None


def path_line(profile: Path) -> str:
    """The line of ``profile`` that puts ``commands_root()`` ahead on ``PATH``."""
    if profile.name == "config.fish":
        return f"fish_add_path --prepend {shlex.quote(str(commands_root()))}"
    return f'export PATH={shlex.quote(str(commands_root()))}:"$PATH"'


def command_scenario(command: Path) -> str | None:
    """The scenario an agent command of this client runs, or ``None`` when ``command`` is not one."""
    if not command.is_file():
        return None
    match = COMMAND_SCENARIO.search(command.read_text(encoding="utf-8", errors="replace"))
    return None if match is None else match.group(1)


def route_through_reef(binary: str, scenario: str, directory: Path) -> tuple[str | None, Path | None]:
    """Make ``binary`` run through Reef's ``scenario``, installed at ``directory``: an agent command of that name in
    ``commands_root()``, and ``commands_root()`` ahead on ``PATH`` in the shell's startup file.

    Returns the scenario the command ran before, if any, and the startup file, ``None`` when the shell is not one
    this client knows.
    """
    command = commands_root() / binary
    previous = command_scenario(command)
    command.parent.mkdir(parents=True, exist_ok=True)
    command.write_text(
        "#!/bin/sh\n"
        f"# reef-client scenario: {scenario}\n"
        f"# Runs {binary} through Reef. Undo with: reef-client harness disconnect {scenario}\n"
        f"exec {shlex.quote(sys.executable)} -m reef_client harness run {shlex.quote(scenario)}"
        f' --dir {shlex.quote(str(directory.resolve()))} -- "$@"\n',
        encoding="utf-8",
    )
    command.chmod(0o755)
    profile = shell_profile()
    if profile is not None:
        text = profile.read_text(encoding="utf-8") if profile.is_file() else ""
        if PROFILE_BLOCK[0] not in text:
            block = "\n".join([PROFILE_BLOCK[0], path_line(profile), PROFILE_BLOCK[1]])
            profile.parent.mkdir(parents=True, exist_ok=True)
            profile.write_text(f"{text.rstrip()}\n\n{block}\n" if text.strip() else f"{block}\n", encoding="utf-8")
    return previous, profile


def unroute(binary: str, scenario: str) -> bool:
    """Remove the agent command ``binary`` when it runs ``scenario``, and the startup file's block once no command
    is left; whether a command was removed."""
    command = commands_root() / binary
    if command_scenario(command) != scenario:
        return False
    command.unlink()
    if not any(commands_root().iterdir()):
        commands_root().rmdir()
        profile = shell_profile()
        if profile is not None and profile.is_file():
            text = profile.read_text(encoding="utf-8")
            start, end = text.find(PROFILE_BLOCK[0]), text.find(PROFILE_BLOCK[1])
            if 0 <= start < end:
                kept = text[:start].rstrip("\n") + text[end + len(PROFILE_BLOCK[1]) :]
                profile.write_text(kept.rstrip("\n") + "\n" if kept.strip() else "", encoding="utf-8")
    return True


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
        return cls(directory, json.loads(path.read_text(encoding="utf-8")), timeout_s=timeout_s)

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
        """The harness files of the install as they are now, by render path (``synced_files``)."""
        return synced_files(self.directory, self.record["synced"])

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
            return self.harness_client.get(
                f"/reef/harness?{query}", extra_headers={"x-reef-scenario": self.record["scenario"]}
            )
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
        changed = self.changed()
        if changed and not discard:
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
        except (ReefClientError, OSError) as exc:
            print(f"{kept}: Reef did not answer ({failure_text(exc)}); the next run syncs", file=sys.stderr)

    def run(self, agent_args: Sequence[str]) -> int:
        """Sync, run the agent on the layer with ``agent_args`` added, and when it exits send what the session changed
        from a process of its own; the agent's exit status.

        The sync before the agent waits ``RUN_SYNC_TIMEOUT_S`` for each answer, and is skipped while the send after
        an earlier session still runs; a sync that cannot finish keeps the files, and the agent runs on them. The send
        after the agent writes its report to ``SYNC_LOG``, which the next run prints, so the terminal is back at once.
        While the agent runs, this process holds ``SESSION_LOCK`` shared, so no sync writes a file under the agent,
        and ignores Ctrl-C, which the agent handles.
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
                status = subprocess.run(argv, env={**os.environ, **layer_env}, check=False).returncode
        finally:
            signal.signal(signal.SIGINT, interrupt)
        # A send that ended during the session moved the record on disk.
        changed = HarnessInstall.open(self.directory).changed()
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
        return status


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


def connect(scenario: str | None, reef_url: str | None, directory: Path | None, harness_url: str | None = None) -> str:
    """Set this machine up for ``scenario``'s harness: install its head as a layer, install the agent when the
    machine lacks it, and make the agent's own command run through Reef; what the person must still know.

    It asks only for the harness, when Reef serves more than one, and the token, when Reef refuses the call without
    one; the URL is asked for only when neither ``reef_url`` nor ``REEF_URL`` gives it. The list and the create of
    scenarios go to the Reef URL; the head and the sends go to ``harness_url``, else ``REEF_HARNESS_URL``, else the
    Reef URL.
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
    install = HarnessInstall.create(directory or installs_root() / scenario, reef_url, scenario, token, harness_url)
    manifest = install.connect()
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
        lines.extend(HarnessInstall.open(installs_root() / before).unregister())
    install.register()
    previous, profile = route_through_reef(binary, scenario, install.directory)
    if previous not in (None, scenario):
        lines.append(f"{binary} now runs {scenario} instead of {previous}")
    if profile is None:
        lines.append(f"put {commands_root()} first on PATH: reef-client knows no startup file of your shell")
    lines.append(f"Done. Open a new terminal and run {binary}.")
    return "\n".join(lines)


def failure_text(exc: ReefClientError | OSError) -> str:
    """``exc`` for a person: a refusal's status, its message without the JSON around it, and the request ID that the
    Reef logs hold, when the answer names one; the text of an ``OSError``."""
    if isinstance(exc, OSError):
        return str(exc)
    request = "" if exc.request_id is None else f" (request {exc.request_id})"
    return f"Reef service returned {exc.status}: {exc.message[:400]}{request}"


def split_command(argv: list[str]) -> tuple[list[str], list[str]]:
    """The arguments before the first ``--``, and the agent's arguments after it."""
    if "--" not in argv:
        return argv, []
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def main(argv: Sequence[str] | None = None) -> None:
    ours, agent_args = split_command(list(sys.argv[1:] if argv is None else argv))
    parser = argparse.ArgumentParser(prog="reef-client harness", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    connect_command = commands.add_parser("connect", help="set this machine up: the layer, the agent and its command")
    connect_command.add_argument("scenario", nargs="?", help="the harness's scenario; asked for when Reef has several")
    connect_command.add_argument("--reef", help="the Reef URL, such as http://127.0.0.1:8900; else REEF_URL")
    connect_command.add_argument(
        "--harness-url",
        help="the address of the harness routes, such as a split deployment's harness service; else "
        "REEF_HARNESS_URL, else the Reef URL",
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
            print(connect(arguments.scenario, arguments.reef, arguments.dir, arguments.harness_url))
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
            print(install.disconnect(discard=arguments.discard))
    except HarnessSyncError as exc:
        raise SystemExit(f"reef-client harness: {exc}") from exc
    except (ReefClientError, OSError) as exc:
        # The send after a run reports to a file the next run prints: a line, not a traceback.
        raise SystemExit(f"reef-client harness: {failure_text(exc)}") from exc


__all__ = [
    "INSTALL_FILE",
    "TOKEN_PLACEHOLDER",
    "HarnessInstall",
    "HarnessSyncError",
    "commands_root",
    "connect",
    "find_agent",
    "install_agent",
    "installs_root",
    "main",
    "route_through_reef",
    "unroute",
]

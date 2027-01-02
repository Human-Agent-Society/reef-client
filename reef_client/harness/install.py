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
import stat
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from reef_client.client import ReefClient, ReefClientError
from reef_client.headers import scenario_header
from reef_client.harness.agent import find_agent
from reef_client.harness.files import digest, digest_of_file, file_pattern, held_back, synced_files
from reef_client.harness.layout import (
    INSTALL_FILE,
    NO_TOKEN_KEY,
    SESSION_LOCK,
    STAGED_DIRECTORY,
    SYNC_LOCK,
    SYNC_LOG,
    TOKEN_PLACEHOLDER,
    HarnessSyncError,
    locked,
)
from reef_client.harness.merge import MergeConflictError, merge_texts
from reef_client.harness.shell import unroute


def required(manifest: Mapping[str, Any]) -> list[str]:
    """One line per item an artifact ``requires`` of this machine, with the sentence it asks the person; the client
    runs no check: a person reads a check before running it."""
    return [
        f"the artifact requires {item.get('kind')} {item.get('name')}: {item.get('prompt') or 'no prompt given'}"
        for item in manifest.get("requires") or []
    ]


def harness_files(manifest: Mapping[str, Any]) -> dict[str, str]:
    """The files of ``manifest`` that sync, by render path."""
    pattern = file_pattern(manifest["synced"])
    return {path: text for path, text in manifest["files"].items() if pattern.fullmatch(path)}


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
    (``registered``). ``started`` holds what the person's copy of a file started from where that is not the installed
    artifact's text, ``sending`` a send whose answer has not come (``send``),
    and ``installing`` an install that is under way (``install``). Whoever writes the record holds
    ``SYNC_LOCK`` and reads the record after it has the lock (``reload``). The directory also holds ``SESSION_LOCK``, ``SYNC_LOCK`` and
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

    def reload(self) -> None:
        """Read the record again: another command may have moved it while this one waited for ``SYNC_LOCK``."""
        timeout_s = self.harness_client.timeout_s
        now = HarnessInstall.open(self.directory, timeout_s=timeout_s)
        self.record, self.client, self.harness_client = now.record, now.client, now.harness_client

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
        missing = [path for path, start in self.starts().items() if start["digest"] is not None and path not in files]
        reasons = [reason for path in missing if (reason := held_back(self.directory, path)) is not None]
        if reasons:
            raise HarnessSyncError(f"nothing was sent, and your files stay as they are: {'; '.join(reasons)}")
        return files

    def start(self, path: str) -> dict[str, Any]:
        """What the person's copy of the harness file at ``path`` started from: its ``digest``, ``None`` for no file,
        and the ``artifact_id`` of an artifact that holds it. It is the installed artifact's text, except for a file
        that was sent since (``record_sent``) or whose edit an install left in place. A start that no known artifact
        holds has its ``text`` too, ``None`` for no file."""
        installed = {"digest": self.record["files"].get(path), "artifact_id": self.record.get("artifact_id")}
        return (self.record.get("started") or {}).get(path, installed)

    def starts(self) -> dict[str, dict[str, Any]]:
        """``start`` of each harness file that the installed artifact holds or that started from another text."""
        pattern = file_pattern(self.record["synced"])
        paths = [*self.record["files"], *(self.record.get("started") or {})]
        return {path: self.start(path) for path in paths if pattern.fullmatch(path)}

    def changed(self, files: Mapping[str, str] | None = None) -> list[str]:
        """The harness files that the person changed, added or removed: those that differ from their ``start``.

        ``files`` is what ``synced`` read, for a caller that needs the files too; by default they are read here.
        HarnessSyncError while an install waits for its end: until then the files are of two artifacts.
        """
        if self.record.get("installing"):
            raise HarnessSyncError("an install stopped half way; the next sync completes it")
        started = {path: start["digest"] for path, start in self.starts().items()}
        current = {path: digest(text) for path, text in (self.synced() if files is None else files).items()}
        return sorted(path for path in started.keys() | current.keys() if started.get(path) != current.get(path))

    # -- the routes ------------------------------------------------------------------------------------------------

    def not_found(self, exc: ReefClientError) -> HarnessSyncError:
        """The error for a 404 from the harness routes, which may mean that ``harness_url`` serves none of them."""
        return HarnessSyncError(
            f"{self.harness_url} answered 404: {exc.message[:400]}. If the harness service of this Reef has another "
            "address, connect again with --harness-url naming it"
        )

    def head(self) -> dict[str, Any]:
        """The head artifact in the client form: the layer's files under this install, and the command."""
        return self.manifest(None)

    def manifest(self, artifact_id: str | None) -> dict[str, Any]:
        """The artifact ``artifact_id``, or the head for ``None``, in the client form."""
        named = {} if artifact_id is None else {"artifact_id": artifact_id}
        query = urllib.parse.urlencode(
            {"form": "client", "service_url": self.record["reef_url"], "root": str(self.directory.resolve()), **named}
        )
        try:
            return self.harness_client.get(
                f"/reef/harness?{query}", extra_headers=scenario_header(self.record["scenario"])
            )
        except ReefClientError as exc:
            if exc.status == 404:
                raise self.not_found(exc) from exc
            raise

    @property
    def installed_id(self) -> str | None:
        """The installed artifact's ID. An install from an older client holds only the ``release_id`` of its release."""
        return self.record.get("artifact_id") or self.record.get("release_id")

    def import_files(self, files: Mapping[str, str], artifact_id: str | None = None) -> dict[str, Any]:
        """``POST /reef/harness/import`` of ``files``, the whole harness as the person has it, which they made from the
        artifact ``artifact_id``, by default the installed one; HarnessSyncError for a refusal the person resolves: a file that fails
        Reef's checks (HTTP 400), a file that the head changed too, or a step that is running (HTTP 409), and for a
        404, which may mean that ``harness_url`` serves no harness routes."""
        try:
            answer, _ = self.harness_client.post(
                "/reef/harness/import",
                self.record["scenario"],
                {
                    "files": dict(files),
                    **(
                        {"base_artifact_id": artifact_id or self.record["artifact_id"]}
                        if artifact_id or self.record.get("artifact_id")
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

    def steps(self, manifest: Mapping[str, Any], *, keep: bool) -> tuple[list[dict[str, Any]], list[str]]:
        """What installing ``manifest`` writes and removes, the removals first: each ``path`` with the ``digest`` that
        it gets, ``None`` for a removal, and the digests of the texts that the step replaces (``replaces``), ``None``
        for any text.

        A step on a harness file replaces the text that the person's copy started from and, without ``keep``, the
        text that it has now. Any other text is an edit that came later, and the step leaves it. With ``keep``, the
        paths that differ and hold an edit already come second. HarnessSyncError, before any file is read, when a path
        fails ``target``.
        """
        files = {path: digest(text) for path, text in self.install_files(manifest).items()}
        paths = sorted({*self.record["files"], *(self.record.get("started") or {}), *files})
        targets = {path: self.target(path) for path in paths}
        pattern = file_pattern([*self.record["synced"], *manifest["synced"]])
        removed = {path.casefold() for path in self.record["files"] if path not in files}
        steps, edited = [], []
        for path in paths:
            goal, now = files.get(path), digest_of_file(targets[path])
            # On a case-insensitive filesystem a removed path, such as CLAUDE.md, can be the file of a new path, such
            # as claude.md, which then needs writing although its text is there now.
            renamed = goal is not None and path not in self.record["files"] and path.casefold() in removed
            if (now == goal and not renamed) or (goal is None and now == ""):
                continue
            replaces = None
            if pattern.fullmatch(path):
                replaces = [self.start(path)["digest"], *([] if keep else [now])]
                # A directory may leave with a removal before this step, so that step decides when its turn comes.
                if now not in replaces and now != "":
                    edited.append(path)
                    continue
            steps.append({"path": path, "digest": goal, "replaces": replaces})
        return sorted(steps, key=lambda step: step["digest"] is not None), edited

    def differing(self, manifest: Mapping[str, Any], *, keep: bool = False) -> list[str]:
        """The paths that ``install`` writes or removes, sorted."""
        return sorted(step["path"] for step in self.steps(manifest, keep=keep)[0])

    def install(self, manifest: Mapping[str, Any], *, keep: bool = False) -> list[str]:
        """Remove the paths that ``manifest`` drops, write those that differ, and record it; those paths.

        With ``keep`` a harness file that the person changed since its ``start`` stays, and so does the record of what
        it started from, so the change is still theirs to send. An edit that comes while the install runs stays too.

        An install that stops at any point leaves the files and the record before it, or a record that holds the rest
        of the install: first every new text is written in ``STAGED_DIRECTORY``, then the record names the steps,
        then each step moves one file into place or away (``finish_install``). Installing the artifact that the files
        already are writes no file and only moves the record.
        """
        self.finish_install()
        files = self.install_files(manifest)
        steps, edited = self.steps(manifest, keep=keep)
        following = {
            "artifact_id": manifest["artifact_id"],
            "files": {path: digest(text) for path, text in files.items()},
            "run": manifest["run"],
            "synced": manifest["synced"],
            "started": {path: self.start(path) for path in edited},
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        if not steps:
            self.follow(following)
            return []
        staged = self.directory / STAGED_DIRECTORY
        try:
            staged.mkdir(mode=0o700)
            for number, step in enumerate(steps):
                if step["digest"] is not None:
                    with (staged / str(number)).open("wb") as file:
                        file.write(files[step["path"]].encode("utf-8"))
                        file.flush()
                        os.fsync(file.fileno())
            self.record["installing"] = {"steps": steps, "record": following}
            self.save()
        except Exception:
            # The record on the disk is the one before. An interrupt tells no such thing: it can come right after the
            # record moved, which then needs these texts.
            self.record.pop("installing", None)
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return self.finish_install()

    def finish_install(self) -> list[str]:
        """Take the steps of the install that the record holds, those that a stop left, and record its artifact; the
        paths that the steps wrote or removed. The caller holds ``SESSION_LOCK`` alone, or runs no agent."""
        staged = self.directory / STAGED_DIRECTORY
        installing = self.record.get("installing")
        if installing is None:
            if staged.is_dir():
                shutil.rmtree(staged)
            return []
        done, following = [], installing["record"]
        for number, step in enumerate(installing["steps"]):
            if self.take_step(step, staged / str(number)):
                done.append(step["path"])
            else:
                following["started"][step["path"]] = self.start(step["path"])
        self.follow(following)
        shutil.rmtree(staged, ignore_errors=True)
        return sorted(done)

    def follow(self, following: Mapping[str, Any]) -> None:
        """Record the artifact that the files now are."""
        for name in ("installing", "release_id"):
            self.record.pop(name, None)
        self.record.update(following)
        self.save()

    def take_step(self, step: Mapping[str, Any], staged: Path) -> bool:
        """Move the new text at ``staged`` to its place, or the file that the step removes to ``staged``; whether the
        path is now as the step makes it. False leaves an edit of the person.

        One rename is the step and its mark: a written text is gone from ``staged``, and a removed file is there. So a
        step that was taken before a stop is never taken again, over what the person did after it.
        """
        target = self.target(step["path"])
        if step["digest"] is None:
            if not staged.exists() and (now := digest_of_file(target)):
                if step["replaces"] is not None and now not in step["replaces"]:
                    return False
                os.replace(target, staged)
            # A directory that this leaves empty goes too: its name can be a file of the manifest, or differ in case.
            for parent in target.parents:
                if parent == self.directory:
                    break
                try:
                    parent.rmdir()
                except FileNotFoundError:
                    continue
                except OSError:
                    break
            return True
        if not staged.exists():
            return True
        try:
            if target.is_dir():
                raise IsADirectoryError(f"{target} is no file")
            target.parent.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, IsADirectoryError, NotADirectoryError) as exc:
            # Something of the person's is in the way.
            if step["replaces"] is None:
                raise HarnessSyncError(f"cannot install {target}: {exc}; move it away, then sync") from exc
            return False
        with contextlib.suppress(FileNotFoundError):
            staged.chmod(stat.S_IMODE(target.stat().st_mode))
        # The last look at the file comes right before the rename: an edit made between the two is the one that an
        # install can still write over.
        if step["replaces"] is not None and digest_of_file(target) not in [*step["replaces"], step["digest"]]:
            return False
        os.replace(staged, target)
        return True

    def save(self) -> None:
        """Write the record, readable by this user alone from its first byte: it holds the token. The record is
        replaced whole, so a write that stops leaves the record before it."""
        record = self.directory / INSTALL_FILE
        # mkstemp makes a file of its own, with mode 0600: two processes that save at once never share one.
        descriptor, temporary = tempfile.mkstemp(prefix=f"{INSTALL_FILE}.", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(json.dumps(self.record, indent=2) + "\n")
                file.flush()
                os.fsync(file.fileno())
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

    def replace(self, old: HarnessInstall) -> None:
        """Take over the files of ``old``, the install that was in this directory: installing the head then removes
        those that it lacks. Left there, they would count as files that the person added."""
        started = {path: start["digest"] for path, start in old.starts().items()}
        for path, checksum in {**old.record["files"], **started}.items():
            # A path that ``target`` refuses is not taken over: connecting again resets such a record.
            with contextlib.suppress(HarnessSyncError):
                self.target(path)
                if checksum is not None:
                    self.record["files"][path] = checksum
        self.record["synced"] = old.record["synced"]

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

    def connect(self, model: str | None = None) -> dict[str, Any]:
        """Create the scenario when it is new, with ``model`` when given, and install its head; the head's manifest.
        HarnessSyncError when Reef refuses to create one without a model, and while an agent session runs on the
        install."""
        try:
            self.client.create_scenario(self.record["scenario"], model=model)
        except ReefClientError as exc:
            if exc.status != 400 or model is not None:
                raise
            # Reef says how its own commands and routes take the model, and not how this one does.
            raise HarnessSyncError(
                f"Reef did not create the scenario: {exc.message[:400]}. To name the model of a new scenario, connect "
                "with --model MODEL"
            ) from exc
        manifest = self.head()
        self.target(INSTALL_FILE)
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.alone("connect after it exits"):
            self.install(manifest)
        return manifest

    @contextlib.contextmanager
    def alone(self, instead: str) -> Iterator[None]:
        """Hold ``SESSION_LOCK`` alone for the block; HarnessSyncError, with what to do ``instead``, while an agent
        session runs on the install."""
        with locked(self.directory / SESSION_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as held:
            if not held:
                raise HarnessSyncError(f"an agent session runs on this install: {instead}")
            yield

    def begin(self) -> None:
        """What a command does first once it holds ``SYNC_LOCK``: read the record, and complete an install that
        stopped."""
        self.reload()
        if self.record.get("installing"):
            with self.alone("an install that stopped half way completes at the next sync after it exits"):
                self.finish_install()

    def send(self) -> list[str]:
        """Send each change of the person as made from the text that it started from; a line per new artifact.

        Reef merges three texts of a file: the base artifact's, the head's and the person's. With another base than
        the text that the person changed, an edit that Reef has looks new and one that they took back looks like none.
        So the changes go in one request for each artifact that they started from. One that started from a text of no
        known artifact is merged here with the head's text, and goes with the head as its base.
        """
        self.settle_sending()
        files = self.synced()
        by_artifact: dict[str | None, list[str]] = {}
        merging = []
        for path in self.changed(files):
            start = self.start(path)
            if "text" in start:
                merging.append(path)
            else:
                by_artifact.setdefault(start["artifact_id"], []).append(path)
        lines = []
        installed = self.record.get("artifact_id")
        for artifact_id, paths in by_artifact.items():
            if artifact_id == installed and not self.record.get("started"):
                base: Mapping[str, str] = files
            else:
                base = harness_files(self.manifest(artifact_id))
            lines.extend(self.deliver(artifact_id, base, {path: files.get(path) for path in paths}, files))
        if merging:
            head = self.head()
            theirs = harness_files(head)
            merged, conflicts = {}, []
            for path in merging:
                try:
                    merged[path] = merge_texts(self.start(path)["text"], theirs.get(path), files.get(path))
                except MergeConflictError:
                    conflicts.append(path)
            if conflicts:
                raise HarnessSyncError(
                    f"artifact {head['artifact_id']} and you both changed {', '.join(conflicts)}: make each one match "
                    "one side, or drop yours with sync --discard, then sync again"
                )
            lines.extend(self.deliver(head["artifact_id"], theirs, merged, files))
        return lines

    def deliver(
        self,
        artifact_id: str | None,
        base: Mapping[str, str],
        edits: Mapping[str, str | None],
        files: Mapping[str, str],
    ) -> list[str]:
        """Send ``edits`` on ``base``, the harness files of ``artifact_id``, and record that Reef has them; a line when
        that made an artifact. ``files`` are the person's own texts, which a merge may have changed in ``edits``.

        The record names the send before it goes out. A stop, or an answer that never comes, leaves it there, and the
        next sync finds out whether Reef took it (``settle_sending``). It names the head too: an artifact from before
        the send does not show that Reef took it.
        """
        local = {path: files.get(path) for path in edits}
        head_id = self.head()["artifact_id"]
        self.record["sending"] = {
            "artifact_id": artifact_id,
            "head_id": head_id,
            "edits": dict(edits),
            "local": local,
        }
        self.save()
        sent = {path: text for path, text in {**base, **edits}.items() if text is not None}
        try:
            if artifact_id == self.record.get("artifact_id"):
                answer = self.import_files(sent)
            else:
                answer = self.import_files(sent, artifact_id)
        except (HarnessSyncError, ReefClientError) as exc:
            if isinstance(exc, HarnessSyncError) or exc.status < 500:
                # Reef refused it, so it holds none of it.
                del self.record["sending"]
                self.save()
            raise
        # A merge can give a file another text than the one sent, so only an artifact that is the files sent holds it.
        self.record_sent(local, None if answer.get("merged") or edits != local else answer.get("artifact_id"))
        if not answer["changed"]:
            return [f"artifact {answer.get('artifact_id')} holds {', '.join(edits)} already"]
        onto = f", merged onto artifact {answer['parent_artifact_id']}" if answer["merged"] else ""
        return [f"sent {', '.join(edits)} as artifact {answer['artifact_id']}{onto}"]

    def record_sent(self, local: Mapping[str, str | None], artifact_id: str | None) -> None:
        """Record that Reef has the texts ``local``, in the artifact ``artifact_id`` when one is known to hold them:
        what the person does to such a file from now on starts from that text."""
        started = dict(self.record.get("started") or {})
        for path, text in local.items():
            known = {} if artifact_id is not None else {"text": text}
            started[path] = {"digest": None if text is None else digest(text), "artifact_id": artifact_id, **known}
        self.record["started"] = started
        self.record.pop("sending", None)
        self.save()

    def find_starts(self, manifest: Mapping[str, Any]) -> None:
        """Name ``manifest`` as the artifact of each start that it holds and that had none."""
        files = harness_files(manifest)
        started = self.record.get("started") or {}
        found = {
            path: start for path, start in started.items() if "text" in start and files.get(path) == start["text"]
        }
        if found:
            named = {
                path: {"digest": start["digest"], "artifact_id": manifest["artifact_id"]}
                for path, start in found.items()
            }
            self.record["started"] = {**started, **named}
            self.save()

    def settle_sending(self) -> None:
        """Find out whether Reef took a send whose answer never came, and record it.

        Sending it again could publish what the person took back since, and add a line twice. The artifacts that came
        after the send tell: one of them holds the edits, or is its parent with the edits merged. An older one can hold
        the same texts, which the head has lost since, so only the head itself counts then.
        """
        sending = self.record.get("sending")
        if not sending:
            return
        edits = sending["edits"]
        base = self.manifest(sending["artifact_id"])
        before = harness_files(base)
        older = self.ancestry(sending["head_id"], base["artifact_id"])
        manifest = self.head()
        taken = False
        while True:
            files = harness_files(manifest)
            taken = all(files.get(path) == text for path, text in edits.items())
            parent_id = manifest.get("parent_artifact_id")
            if taken or parent_id is None or manifest["artifact_id"] in older:
                break
            try:
                parent = self.manifest(parent_id)
            except HarnessSyncError:  # Reef keeps it no more
                break
            theirs = harness_files(parent)
            with contextlib.suppress(MergeConflictError):
                merged = {path: merge_texts(before.get(path), theirs.get(path), text) for path, text in edits.items()}
                taken = all(files.get(path) == text for path, text in merged.items()) and any(
                    theirs.get(path) != text for path, text in merged.items()
                )
            if taken or parent_id in older:
                break
            manifest = parent
        if taken:
            self.record_sent(sending["local"], None)
            self.find_starts(manifest)
        else:
            del self.record["sending"]
            self.save()

    def ancestry(self, artifact_id: str, base_id: str) -> set[str]:
        """The ids of ``base_id``, of ``artifact_id`` and of those before it, back to ``base_id`` or to the first that
        Reef keeps."""
        found = {base_id}
        following: str | None = artifact_id
        while following is not None and following not in found:
            found.add(following)
            try:
                following = self.manifest(following).get("parent_artifact_id")
            except HarnessSyncError:  # Reef keeps it no more
                break
        return found

    def unsent(self) -> list[str]:
        """The harness files whose changes Reef is not known to have: those ``changed``, and those of a send whose
        answer never came."""
        return sorted({*self.changed(), *(self.record.get("sending") or {"edits": ()})["edits"]})

    def sync(self, *, discard: bool = False) -> str:
        """Send the changed files, then install the head; a report. The caller holds ``SYNC_LOCK``.

        Reef merges the changes onto its head, so the head after the import holds them. HarnessSyncError when Reef
        refuses them; the changed files then stay as they are. A head that differs from the files waits for the next
        sync while an agent session runs on the install, so no file changes under the agent. ``discard`` sends
        nothing and installs the head over the changes; HarnessSyncError while a session runs.
        """
        self.begin()
        previous = self.installed_id
        lines = [] if discard else self.send()
        manifest = self.head()
        if discard:
            self.record.pop("sending", None)
        else:
            self.find_starts(manifest)
        if manifest["artifact_id"] == previous and not discard and not lines and not self.record.get("started"):
            return f"artifact {previous} is installed and is the head"
        with locked(self.directory / SESSION_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as alone:
            if not alone and self.differing(manifest, keep=not discard):
                if discard:
                    raise HarnessSyncError("an agent session runs on this install: discard after it exits")
                lines.append(f"artifact {manifest['artifact_id']} installs at the next run: an agent session runs")
                return "\n".join(lines)
            written = self.install(manifest, keep=not discard)
        # A head that is the files just sent writes none: the sent line says it all.
        if written or not lines:
            lines.append(f"installed artifact {manifest['artifact_id']} (was {previous})")
        if kept := self.record.get("started"):
            lines.append(f"kept your own {', '.join(kept)}, not sent yet")
        return "\n".join([*lines, *required(manifest)])

    def status(self) -> str:
        head = self.head()["artifact_id"]
        if self.record.get("installing"):
            stands = "an install stopped half way: the next sync completes it"
        else:
            changed = self.changed()
            stands = f"changed, not sent: {', '.join(changed)}" if changed else "no file changed since the install"
        harness_url = self.harness_url
        on = self.record["reef_url"] + ("" if harness_url == self.record["reef_url"] else f" (harness: {harness_url})")
        return "\n".join(
            [
                f"scenario {self.record['scenario']} on {on}: {self.record['run']['binary']}",
                f"installed artifact {self.installed_id} at {self.directory}",
                "the head" if head == self.installed_id else f"the head is artifact {head}: sync to install it",
                stands,
            ]
        )

    def disconnect(self, *, discard: bool = False) -> str:
        """Remove the install; HarnessSyncError while it holds changes not sent, unless ``discard``. The caller holds
        ``SYNC_LOCK``."""
        if not discard:
            self.begin()
        changed = [] if discard else self.unsent()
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
                # The agent's register commands change what its other sessions read too, so they wait for none to run.
                with locked(self.directory / SESSION_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as alone:
                    if alone:
                        try:
                            self.register()
                        except HarnessSyncError as exc:
                            print(f"{exc}; the agent starts without what those commands load", file=sys.stderr)
            else:
                print(
                    f"the last session's changes are still on their way to Reef: this session starts on artifact "
                    f"{self.installed_id}",
                    file=sys.stderr,
                )
        interrupt = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            with locked(self.directory / SESSION_LOCK, fcntl.LOCK_SH):
                # Nothing installs from here on, so these are the files and the command of one artifact.
                self.reload()
                command = self.record["run"]
                key = self.record.get("token") or NO_TOKEN_KEY
                layer_env = {name: value.replace(TOKEN_PLACEHOLDER, key) for name, value in command["env"].items()}
                argv = [self.agent(), *command["args"], *agent_args]
                status = run_passing_signals(argv, {**os.environ, **layer_env})
        finally:
            signal.signal(signal.SIGINT, interrupt)
        # A send that ended during the session moved the record on disk.
        try:
            changed = HarnessInstall.open(self.directory).unsent()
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

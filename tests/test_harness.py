"""The harness sync's local half: which files sync, what an install writes and records, which install a command
means, and how connect installs the agent and routes its command through Reef."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import signal
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from reef_client.client import ReefClientError
from reef_client.harness import (
    SESSION_LOCK,
    TOKEN_PLACEHOLDER,
    INSTALL_FILE,
    HarnessInstall,
    HarnessSyncError,
    commands_root,
    find_agent,
    install_agent,
    install_directory,
    locked,
    main,
    synced_files,
    route_through_reef,
    split_command,
    unroute,
)
from reef_client.harness.merge import MergeConflictError, merge_lines, merge_texts

SYNCED = ["claude/CLAUDE.md", "claude/skills/{name}/SKILL.md", "claude/memory/{name}.md"]


def test_only_the_files_the_templates_name_are_read(tmp_path: Path) -> None:
    (tmp_path / "claude" / "skills" / "fix").mkdir(parents=True)
    (tmp_path / "claude" / "memory").mkdir()
    (tmp_path / "claude" / "CLAUDE.md").write_text("Be brief.\n")
    (tmp_path / "claude" / "skills" / "fix" / "SKILL.md").write_text("skill\n")
    (tmp_path / "claude" / "memory" / "MEMORY.md").write_text("- a note\n")
    (tmp_path / "claude" / "settings.json").write_text('{"env": {}}\n')
    (tmp_path / "claude" / "skills" / "linked").mkdir()
    (tmp_path / "claude" / "skills" / "linked" / "SKILL.md").symlink_to(tmp_path / "claude" / "settings.json")
    assert synced_files(tmp_path, SYNCED) == {
        "claude/CLAUDE.md": "Be brief.\n",
        "claude/memory/MEMORY.md": "- a note\n",
        "claude/skills/fix/SKILL.md": "skill\n",
    }


def test_an_install_writes_the_token_keeps_the_command_and_sees_an_edit(tmp_path: Path) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token="secret")
    install.record["files"] = {"claude/skills/old/SKILL.md": "x"}
    (tmp_path / "s" / "claude" / "skills" / "old").mkdir(parents=True)
    (tmp_path / "s" / "claude" / "skills" / "old" / "SKILL.md").write_text("old\n")
    files = {"claude/CLAUDE.md": "Be brief.\n", "claude/settings.json": f'{{"key": "{TOKEN_PLACEHOLDER}"}}\n'}
    run = {"binary": "claude", "args": ["--settings", "x"], "env": {}}
    install.install({"artifact_id": "r1", "files": files, "run": run, "synced": SYNCED})
    assert json.loads((tmp_path / "s" / "claude" / "settings.json").read_text()) == {"key": "secret"}
    # The previous install's file is gone; the record, which holds the token, is the user's alone.
    assert not (tmp_path / "s" / "claude" / "skills" / "old" / "SKILL.md").exists()
    saved = json.loads((tmp_path / "s" / INSTALL_FILE).read_text())
    assert saved["artifact_id"] == "r1" and saved["run"] == run and saved["token"] == "secret"
    assert (tmp_path / "s" / INSTALL_FILE).stat().st_mode & 0o077 == 0
    assert install.changed() == []
    (tmp_path / "s" / "claude" / "CLAUDE.md").write_text("Briefer.\n")
    (tmp_path / "s" / "claude" / "memory").mkdir()
    (tmp_path / "s" / "claude" / "memory" / "MEMORY.md").write_text("- learned\n")
    (tmp_path / "s" / "claude" / "settings.json").write_text("{}\n")
    # A config file is Reef's: only the files that sync count as changed.
    assert install.changed() == ["claude/CLAUDE.md", "claude/memory/MEMORY.md"]


@pytest.mark.parametrize("path", ["../outside/x", "{outside}/x", "", "claude/./x", "claude//x", "claude/", "a\0b"])
def test_an_install_refuses_a_path_outside_the_install_and_writes_nothing(tmp_path: Path, path: str) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    path = path.format(outside=tmp_path / "outside")
    files = {"claude/CLAUDE.md": "Be brief.\n", path: "x\n"}
    with pytest.raises(HarnessSyncError, match=re.escape(repr(path))):
        install.install({"artifact_id": "r1", "files": files, "run": {}, "synced": SYNCED})
    assert not (tmp_path / "s").exists() and not (tmp_path / "outside").exists()


def test_an_install_never_removes_a_recorded_path_outside_the_install(tmp_path: Path) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install({"artifact_id": "r1", "files": {"claude/CLAUDE.md": "Be brief.\n"}, "run": {}, "synced": []})
    (tmp_path / "x").write_text("mine\n")
    install.record["files"]["../x"] = "x"
    with pytest.raises(HarnessSyncError, match=re.escape("'../x'")):
        install.install({"artifact_id": "r2", "files": {}, "run": {}, "synced": []})
    assert (tmp_path / "x").read_text() == "mine\n"
    assert (tmp_path / "s" / "claude" / "CLAUDE.md").read_text() == "Be brief.\n"


def test_an_install_writes_nothing_through_a_symlink(tmp_path: Path) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    rules = {"claude/CLAUDE.md": "Be brief.\n"}
    install.install({"artifact_id": "r1", "files": rules, "run": {}, "synced": []})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "CLAUDE.md").write_text("mine\n")
    (tmp_path / "s" / "plugin").symlink_to(elsewhere, target_is_directory=True)
    for path in ["plugin/CLAUDE.md", "plugin/new/x"]:
        with pytest.raises(HarnessSyncError, match=f"plugin is a symlink, on the way to '{path}'"):
            install.install({"artifact_id": "r2", "files": {**rules, path: "Reef's\n"}, "run": {}, "synced": []})
    # A symlink where a file goes is refused, not replaced, whether the head writes or removes the file.
    (tmp_path / "s" / "claude" / "CLAUDE.md").unlink()
    (tmp_path / "s" / "claude" / "CLAUDE.md").symlink_to(elsewhere / "CLAUDE.md")
    for files in [{"claude/CLAUDE.md": "Reef's\n"}, {}]:
        with pytest.raises(HarnessSyncError, match="CLAUDE.md is a symlink"):
            install.install({"artifact_id": "r2", "files": files, "run": {}, "synced": []})
    assert sorted(path.name for path in elsewhere.iterdir()) == ["CLAUDE.md"]
    assert (elsewhere / "CLAUDE.md").read_text() == "mine\n"
    assert (tmp_path / "s" / "claude" / "CLAUDE.md").is_symlink() and install.record["artifact_id"] == "r1"


def test_an_install_into_a_symlinked_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "s").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    with pytest.raises(HarnessSyncError, match="is a symlink"):
        install.install({"artifact_id": "r1", "files": {"claude/CLAUDE.md": "x\n"}, "run": {}, "synced": []})
    assert list((tmp_path / "elsewhere").iterdir()) == []


@pytest.mark.parametrize(
    ("old", "new", "text"), [("CLAUDE.md", "claude.md", "Be brief.\n"), ("claude.md", "CLAUDE.md", "Briefer.\n")]
)
def test_a_rename_in_case_alone_keeps_the_file(tmp_path: Path, old: str, new: str, text: str) -> None:
    # On a case-insensitive filesystem, such as the macOS default, both names find one file; elsewhere the old goes.
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install({"artifact_id": "r1", "files": {f"claude/{old}": "Be brief.\n"}, "run": {}, "synced": []})
    written = install.install({"artifact_id": "r2", "files": {f"claude/{new}": text}, "run": {}, "synced": []})
    assert written == sorted([f"claude/{old}", f"claude/{new}"])
    assert [path.name for path in (tmp_path / "s" / "claude").iterdir()] == [new]
    assert (tmp_path / "s" / "claude" / new).read_text() == text
    assert list(install.record["files"]) == [f"claude/{new}"]


@pytest.mark.parametrize(
    ("old", "new"), [("Skills/a/x.md", "skills/a/x.md"), ("skills/a/x.md", "skills"), ("skills", "skills/a/x.md")]
)
def test_a_directory_that_changes_case_or_becomes_a_file_is_replaced(tmp_path: Path, old: str, new: str) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    for artifact, path in (("r1", old), ("r2", new)):
        install.install({"artifact_id": artifact, "files": {path: "Be brief.\n"}, "run": {}, "synced": []})
    installed = [path for path in (tmp_path / "s").rglob("*") if path.is_file() and path.name != ".reef-install.json"]
    assert [path.relative_to(tmp_path / "s").as_posix() for path in installed] == [new]


def test_a_removal_keeps_a_directory_that_holds_a_file_of_the_person(tmp_path: Path) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install({"artifact_id": "r1", "files": {"skills/a/x.md": "Be brief.\n"}, "run": {}, "synced": []})
    (tmp_path / "s" / "skills" / "mine.md").write_text("mine\n")
    install.install({"artifact_id": "r2", "files": {}, "run": {}, "synced": []})
    assert [path.name for path in (tmp_path / "s" / "skills").iterdir()] == ["mine.md"]


def test_a_sync_writes_no_file_for_the_files_it_sent_and_none_under_a_session(tmp_path: Path, monkeypatch) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    base = {"artifact_id": "r1", "files": {"claude/CLAUDE.md": "Be brief.\n"}, "run": {}, "synced": SYNCED}
    heads = [base, {**base, "artifact_id": "r2", "files": {"claude/CLAUDE.md": "Briefer.\n"}}]
    sent = {"changed": True, "merged": False, "artifact_id": "r2", "parent_artifact_id": "r1"}
    monkeypatch.setattr(install, "head", lambda: heads[-1])
    monkeypatch.setattr(install, "import_files", lambda files: sent)
    install.install(base)
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    rules.write_text("Briefer.\n")
    with locked(tmp_path / "s" / SESSION_LOCK, fcntl.LOCK_SH):
        # The head is the files just sent: the record moves, and nothing is written or reported as installed.
        assert install.sync() == "sent claude/CLAUDE.md as artifact r2"
        assert install.record["artifact_id"] == "r2" and install.changed() == []
        # A step's artifact would write a file under the running session, so it waits.
        heads.append({**base, "artifact_id": "r3", "files": {"claude/CLAUDE.md": "Briefer, always.\n"}})
        assert install.sync() == "artifact r3 installs at the next run: an agent session runs"
        assert rules.read_text() == "Briefer.\n" and install.record["artifact_id"] == "r2"
        with pytest.raises(HarnessSyncError, match="discard after it exits"):
            install.sync(discard=True)
    assert install.sync() == "installed artifact r3 (was r2)"
    assert rules.read_text() == "Briefer, always.\n"


def test_the_agents_register_commands_run_once_per_release_until_disconnect_undoes_them(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    log = tmp_path / "codex.log"
    agent = tmp_path / "codex"
    agent.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\n[ "$1" != fail ]\n')
    agent.chmod(0o755)
    run = {"binary": "codex", "args": [], "env": {}, "register": [["plugin", "add", "reef@reef"]]}
    run["unregister"] = [["plugin", "remove", "reef@reef"]]
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install({"artifact_id": "r1", "files": {}, "run": run, "synced": []})
    install.record["agent"] = str(agent)
    install.register()
    install.register()
    install.install({"artifact_id": "r2", "files": {}, "run": run, "synced": []})
    install.register()
    assert log.read_text() == "plugin add reef@reef\n" * 2
    # A command that fails names itself, and the next run tries the release again.
    install.install({"artifact_id": "r3", "files": {}, "run": {**run, "register": [["fail"]]}, "synced": []})
    with pytest.raises(HarnessSyncError, match="codex fail failed"):
        install.register()
    assert install.record["registered"] == "r2"
    assert install.disconnect() == "removed the install of s; your own configuration is as it was"
    assert log.read_text().endswith("fail\nplugin remove reef@reef\n")


def test_a_command_without_a_scenario_means_the_only_install(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    with pytest.raises(HarnessSyncError, match="none is installed"):
        install_directory(None)
    one = tmp_path / "reef-client" / "harness" / "code-repair"
    one.mkdir(parents=True)
    (one / INSTALL_FILE).write_text("{}")
    assert install_directory(None) == one
    (tmp_path / "reef-client" / "harness" / "other").mkdir()
    (tmp_path / "reef-client" / "harness" / "other" / INSTALL_FILE).write_text("{}")
    with pytest.raises(HarnessSyncError, match="installed: code-repair, other"):
        install_directory(None)


def test_the_arguments_after_the_separator_are_the_agents() -> None:
    assert split_command(["run", "s", "--", "--resume", "--", "x"]) == (["run", "s"], ["--resume", "--", "x"])
    assert split_command(["status"]) == (["status"], [])


def test_the_agent_command_runs_through_reef_until_disconnect(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.delenv("ZDOTDIR", raising=False)
    profile = tmp_path / "home" / ".zshrc"
    profile.parent.mkdir()
    profile.write_text("export EDITOR=vim\n")
    real = tmp_path / "vendor"
    real.mkdir()
    (real / "claude").write_text("#!/bin/sh\n")
    (real / "claude").chmod(0o755)
    assert route_through_reef("claude", "code-repair", tmp_path / "install") == (None, profile)
    assert route_through_reef("claude", "code-repair", tmp_path / "install") == ("code-repair", profile)
    command = commands_root() / "claude"
    assert "harness run code-repair --dir" in command.read_text() and command.stat().st_mode & 0o111
    # The startup file gains one block, ahead on PATH, however often connect runs.
    assert profile.read_text().count("reef-client/bin") == 1 and profile.read_text().startswith("export EDITOR")
    # The client's own command never stands in for the agent it runs.
    monkeypatch.setenv("PATH", f"{commands_root()}{os.pathsep}{real}")
    assert find_agent("claude") == str(real / "claude")
    assert not unroute("claude", "another") and command.exists()
    assert unroute("claude", "code-repair") and not commands_root().exists()
    assert profile.read_text() == "export EDITOR=vim\n"


def test_a_missing_agent_installs_its_pinned_npm_package(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    pinned = {"kind": "npm", "package": "@acme/agent", "version": "1.2.3", "binary_path": "node_modules/.bin/agent"}
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(HarnessSyncError, match=re.escape("needs npm: install Node.js, or @acme/agent@1.2.3")):
        install_agent("agent", pinned)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # A stand-in npm: it records its arguments and makes the binary under the prefix it was given.
    (bin_dir / "npm").write_text(
        '#!/bin/sh\necho "$@" > "$3/args"\nmkdir -p "$3/node_modules/.bin" && touch "$3/node_modules/.bin/agent"\n'
    )
    (bin_dir / "npm").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    executable = install_agent("agent", pinned)
    prefix = tmp_path / "data" / "reef-client" / "agents" / "agent"
    assert executable == str(prefix / "node_modules" / ".bin" / "agent")
    arguments = [
        "install",
        "--prefix",
        str(prefix),
        "--no-fund",
        "--no-audit",
        "--loglevel=error",
        "@acme/agent@1.2.3",
    ]
    assert (prefix / "args").read_text().split() == arguments


class FakeService:
    """One address of a split Reef: it answers the paths in ``answers`` and 404 for the others, and keeps the
    requests it got, by method and path, and the JSON ``bodies`` of those that had one. ``refusals`` holds the status and the body of the paths that it refuses."""

    def __init__(self, answers: dict[tuple[str, str], dict]) -> None:
        self.answers = answers
        self.refusals: dict[tuple[str, str], tuple[int, str]] = {}
        self.requests: list[tuple[str, str]] = []
        self.bodies: list[dict] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def answer(self, method: str) -> None:
                if body := self.rfile.read(int(self.headers.get("Content-Length", 0))):
                    service.bodies.append(json.loads(body))
                path = self.path.split("?")[0]
                service.requests.append((method, path))
                answer = service.answers.get((method, path))
                data = b"404: Not Found" if answer is None else json.dumps(answer).encode()
                status = 404 if answer is None else 200
                if (method, path) in service.refusals:
                    status, text = service.refusals[method, path]
                    data = text.encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self.answer("GET")

            def do_POST(self) -> None:
                self.answer("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


HEAD = {
    "artifact_id": "r1",
    "files": {"claude/CLAUDE.md": "Be brief.\n"},
    "run": {"binary": "claude"},
    "synced": SYNCED,
}


@pytest.fixture
def split_reef():
    control = FakeService(
        {
            ("GET", "/reef/scenarios"): {"scenarios": [{"scenario": "s"}]},
            ("POST", "/reef/scenarios"): {"scenario": "s"},
        }
    )
    harness = FakeService({("GET", "/reef/harness"): HEAD, ("POST", "/reef/harness/import"): {"changed": False}})
    yield control, harness
    control.close()
    harness.close()


def test_the_harness_routes_go_to_the_harness_url_and_the_scenarios_to_reef(tmp_path: Path, split_reef) -> None:
    control, harness = split_reef
    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token=None, harness_url=harness.url + "/")
    install.connect()
    install.import_files({"claude/CLAUDE.md": "Briefer.\n"})
    assert control.requests == [("POST", "/reef/scenarios")]
    assert harness.requests == [("GET", "/reef/harness"), ("POST", "/reef/harness/import")]
    saved = json.loads((tmp_path / "s" / INSTALL_FILE).read_text())
    assert saved["reef_url"] == control.url and saved["harness_url"] == harness.url
    assert f"on {control.url} (harness: {harness.url})" in HarnessInstall.open(tmp_path / "s").status()


def test_connect_names_the_model_of_a_new_scenario(tmp_path: Path, monkeypatch, split_reef) -> None:
    control, _ = split_reef
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    refusal = refusal_body("invalid_request", "each scenario names its model")
    control.refusals["POST", "/reef/scenarios"] = (400, refusal)
    command = ["connect", "s", "--reef", control.url, "--dir", str(tmp_path / "s")]
    with pytest.raises(SystemExit, match="each scenario names its model. .* connect with --model MODEL"):
        main(command)
    # With a model, the refusal is about something else, and nothing is added to it.
    with pytest.raises(SystemExit) as refused:
        main([*command, "--model", "gpt-4o-mini"])
    assert str(refused.value).endswith("400: each scenario names its model (request 4f0c)")
    assert control.bodies == [{"name": "s"}, {"name": "s", "model": "gpt-4o-mini"}]


def test_an_install_without_a_harness_url_reads_the_head_from_reef_and_a_404_says_to_reconnect(
    tmp_path: Path, split_reef
) -> None:
    control, harness = split_reef
    install = HarnessInstall.create(tmp_path / "s", harness.url, "s", token=None)
    install.install(HEAD)
    record = json.loads((tmp_path / "s" / INSTALL_FILE).read_text())
    record.pop("harness_url")
    (tmp_path / "s" / INSTALL_FILE).write_text(json.dumps(record))
    # An install from an older client has only the Reef URL, and keeps working where that URL serves the harness.
    assert HarnessInstall.open(tmp_path / "s").head() == HEAD
    record["reef_url"] = control.url
    (tmp_path / "s" / INSTALL_FILE).write_text(json.dumps(record))
    with pytest.raises(HarnessSyncError, match=f"{control.url} answered 404: 404: Not Found. .* --harness-url"):
        HarnessInstall.open(tmp_path / "s").head()


def test_connect_takes_the_harness_url_from_the_option_else_the_variable(tmp_path: Path, monkeypatch, split_reef):
    control, harness = split_reef
    records = []

    def stop(self: HarnessInstall, _model: str | None) -> None:
        records.append(dict(self.record))
        raise HarnessSyncError("stop")

    monkeypatch.setattr(HarnessInstall, "connect", stop)
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    monkeypatch.setenv("REEF_HARNESS_URL", harness.url)
    with pytest.raises(SystemExit, match="stop"):
        main(["connect", "s", "--reef", control.url, "--dir", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="stop"):
        main(["connect", "s", "--reef", control.url, "--harness-url", "http://other.invalid", "--dir", str(tmp_path)])
    monkeypatch.delenv("REEF_HARNESS_URL")
    with pytest.raises(SystemExit, match="stop"):
        main(["connect", "s", "--reef", control.url, "--dir", str(tmp_path / "c")])
    assert [record["harness_url"] for record in records] == [harness.url, "http://other.invalid", control.url]
    assert control.requests == [("GET", "/reef/scenarios")] * 3


def refusal_body(code: str, message: str) -> str:
    """Reef's JSON error body."""
    error = {"code": code, "message": message, "retryable": False, "details": {}}
    return json.dumps({"error": error, "request_id": "4f0c"})


@pytest.mark.parametrize("body", [refusal_body("invalid_request", "claude/x is no path"), "claude/x is no path"])
def test_a_refused_import_says_why_without_the_json(tmp_path: Path, split_reef, body: str) -> None:
    control, harness = split_reef
    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token=None, harness_url=harness.url)
    install.connect()
    harness.refusals["POST", "/reef/harness/import"] = (400, body)
    with pytest.raises(HarnessSyncError) as refused:
        install.import_files({"claude/x": "x"})
    assert str(refused.value) == "claude/x is no path"


def test_the_command_prints_a_refusal_without_the_json(tmp_path: Path, monkeypatch, split_reef, capsys) -> None:
    control, harness = split_reef
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    monkeypatch.delenv("REEF_HARNESS_URL", raising=False)
    control.refusals["GET", "/reef/scenarios"] = (503, refusal_body("unavailable", "the store is down"))
    with pytest.raises(SystemExit) as stopped:
        main(["connect", "s", "--reef", control.url, "--dir", str(tmp_path / "s")])
    text = "Reef service returned 503: the store is down (request 4f0c)"
    assert stopped.value.code == f"reef-client harness: {text}"

    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token=None, harness_url=harness.url)
    install.install(HEAD)
    harness.refusals["GET", "/reef/harness"] = (503, refusal_body("unavailable", "the store is down"))
    install.try_sync()
    assert f"Reef did not answer ({text})" in capsys.readouterr().err
    harness.refusals["GET", "/reef/harness"] = (404, refusal_body("not_found", "no such route"))
    with pytest.raises(HarnessSyncError, match=r"answered 404: no such route\. If"):
        install.head()


def test_the_record_is_private_from_its_first_byte_and_replaced_whole(tmp_path: Path) -> None:
    install = HarnessInstall.create(tmp_path, "http://reef.invalid", "s", token="secret")
    old_mask = os.umask(0)
    try:
        install.save()
        install.record["agent"] = "/usr/bin/claude"
        install.save()
    finally:
        os.umask(old_mask)
    record = tmp_path / INSTALL_FILE
    # Private whatever the umask, and no file of a write is left beside it.
    assert record.stat().st_mode & 0o777 == 0o600
    assert [path.name for path in tmp_path.iterdir()] == [INSTALL_FILE]
    assert HarnessInstall.open(tmp_path).record == install.record


def test_a_template_reads_no_file_outside_the_install_and_a_name_in_its_own_case(tmp_path: Path) -> None:
    install = tmp_path / "install"
    (install / "claude").mkdir(parents=True)
    (install / "claude" / "claude.md").write_text("lower case\n")
    (tmp_path / "secret.md").write_text("outside\n")
    (install / "secret.md").write_text("inside\n")
    # ``..`` and an absolute path match nothing, and ``CLAUDE.md`` is not ``claude.md``, on any filesystem.
    templates = [
        "../secret.md",
        "claude/../../secret.md",
        str(tmp_path / "secret.md"),
        "./secret.md",
        "claude/CLAUDE.md",
    ]
    assert synced_files(install, templates) == {}
    assert synced_files(install, ["secret.md", "claude/{name}"]) == {
        "claude/claude.md": "lower case\n",
        "secret.md": "inside\n",
    }


def test_the_synced_files_are_found_without_reading_the_rest_of_the_install(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "claude" / "memory").mkdir(parents=True)
    (tmp_path / "claude" / "memory" / "MEMORY.md").write_text("- a note\n")
    (tmp_path / "claude" / "memory" / "binary.md").write_bytes(b"\xff\xfe")
    (tmp_path / "claude" / "memory" / "deep").mkdir()
    (tmp_path / "claude" / "memory" / "deep" / "x.md").write_text("too deep\n")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("x")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.md").write_text("not a harness file\n")
    (tmp_path / "claude" / "linked").symlink_to(tmp_path / "outside")
    listed: list[str] = []
    iterdir = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: (listed.append(self.name), iterdir(self))[1])
    templates = [
        "claude/memory/{name}",
        "claude/linked/{name}",
        "claude/{name}/MEMORY.md",
        "missing/{name}",
        "x-{name}.md",
    ]
    assert synced_files(tmp_path, templates) == {"claude/memory/MEMORY.md": "- a note\n"}
    assert "node_modules" not in listed and "pkg" not in listed and "outside" not in listed


def test_a_startup_file_that_is_not_utf8_keeps_its_bytes_and_its_line_ends(tmp_path: Path, monkeypatch) -> None:
    """The file is the person's, in the encoding their shell reads: the client adds and removes its own block, and
    every other byte stays."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.delenv("ZDOTDIR", raising=False)
    profile = tmp_path / "home" / ".zshrc"
    profile.parent.mkdir()
    own = b"export NAME=caf\xe9\r\nalias ll='ls -l'\r\n"
    profile.write_bytes(own)
    assert route_through_reef("claude", "s", tmp_path / "install") == (None, profile)
    assert profile.read_bytes().startswith(own) and b"reef-client/bin" in profile.read_bytes()
    # What the person adds below the block later stays too.
    profile.write_bytes(profile.read_bytes() + b"export LATER=1\r\n")
    assert unroute("claude", "s")
    assert profile.read_bytes() == own + b"export LATER=1\r\n"
    # A file without a last line end gets one, and nothing else changes.
    profile.write_bytes(b"export A=1")
    route_through_reef("claude", "s", tmp_path / "install")
    assert unroute("claude", "s") and profile.read_bytes() == b"export A=1\n"


def test_connect_refuses_to_write_over_changes_that_reef_does_not_have(
    tmp_path: Path, monkeypatch, split_reef
) -> None:
    """A second connect installs the head anew. What a session changed and no sync has sent would be lost with no
    word: the person sends or drops it first."""
    control, harness = split_reef
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    monkeypatch.delenv("REEF_HARNESS_URL", raising=False)
    directory = tmp_path / "s"
    HarnessInstall.create(directory, control.url, "s", token=None, harness_url=harness.url).connect()
    (directory / "claude" / "CLAUDE.md").write_text("What the session learned.\n")
    arguments = ["connect", "s", "--reef", control.url, "--harness-url", harness.url, "--dir", str(directory)]
    with pytest.raises(SystemExit, match=r"changes that Reef does not have: claude/CLAUDE.md\. .*sync --discard"):
        main(arguments)
    assert (directory / "claude" / "CLAUDE.md").read_text() == "What the session learned.\n"


def test_a_record_that_is_no_record_says_what_to_do(tmp_path: Path) -> None:
    for text in ["{", "[]", "{}", "\xff", '{"reef_url": "http://reef.invalid", "files": {}}']:
        (tmp_path / INSTALL_FILE).write_bytes(text.encode("latin-1"))
        with pytest.raises(HarnessSyncError, match="is not the record of an install .* connect"):
            HarnessInstall.open(tmp_path)


def test_a_question_that_gets_no_answer_and_a_ctrl_c_end_the_command_without_a_traceback(
    tmp_path: Path, monkeypatch, split_reef
) -> None:
    from reef_client.harness import cli

    control, _ = split_reef
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _question: (_ for _ in ()).throw(EOFError()))
    with pytest.raises(HarnessSyncError, match="Reef URL: got no answer"):
        cli.ask("Reef URL:")

    def interrupted(self: HarnessInstall, _model: str | None) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(HarnessInstall, "connect", interrupted)
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    with pytest.raises(SystemExit) as stopped:
        main(["connect", "s", "--reef", control.url, "--dir", str(tmp_path / "s")])
    assert stopped.value.code == 130


@pytest.fixture
def running(tmp_path: Path, monkeypatch, split_reef) -> Iterator[tuple[HarnessInstall, FakeService, Path]]:
    """An install whose agent is a script that writes its arguments and its key, then does what ``AGENT_DOES``
    says; the install, the harness service and the file that the agent writes."""
    control, harness = split_reef
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    seen = tmp_path / "seen"
    agent = bin_dir / "claude"
    agent.write_text(f'#!/bin/sh\necho "$@ key=$AGENT_KEY" > {seen}\neval "$AGENT_DOES"\n')
    agent.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    run = {"binary": "claude", "args": ["--settings", "x"], "env": {"AGENT_KEY": f"k-{TOKEN_PLACEHOLDER}"}}
    harness.answers["GET", "/reef/harness"] = {**HEAD, "run": run}
    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token="secret", harness_url=harness.url)
    install.connect()
    yield install, harness, seen


def test_a_run_starts_the_agent_on_the_layer_and_gives_its_status(running, monkeypatch, capfd) -> None:
    install, harness, seen = running
    monkeypatch.setenv("AGENT_DOES", "exit 7")
    assert HarnessInstall.open(install.directory).run(["--print", "hello"]) == 7
    # The layer's arguments, then the person's; the layer's variables with the client's token in the placeholder.
    assert seen.read_text() == "--settings x --print hello key=k-secret\n"
    assert "artifact r1 is installed and is the head" in capfd.readouterr().err
    assert ("POST", "/reef/harness/import") not in harness.requests


def test_an_agent_that_a_signal_ended_has_the_status_of_a_shell(running, monkeypatch) -> None:
    install, _, _ = running
    monkeypatch.setenv("AGENT_DOES", "kill -TERM $$")
    assert HarnessInstall.open(install.directory).run([]) == 128 + 15


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT])
def test_a_signal_that_ends_the_command_ends_the_agent_and_the_session_is_still_sent(
    running, monkeypatch, capfd, tmp_path: Path, number: signal.Signals
) -> None:
    """What stops a command signals the process that it started. That signal used to end the command alone: the
    agent ran on with nothing that held the session lock, and what it had changed was never sent."""
    install, _, _ = running
    started, ended = tmp_path / "started", tmp_path / "ended"
    memory = install.directory / "claude" / "CLAUDE.md"
    monkeypatch.setenv(
        "AGENT_DOES",
        f"trap 'echo changed >> {memory}; touch {ended}; exit 7' TERM HUP QUIT; touch {started}; sleep 30 & wait $!",
    )

    def stop_the_command() -> None:
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        os.kill(os.getpid(), number)

    before = {each: signal.getsignal(each) for each in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)}
    stopper = threading.Thread(target=stop_the_command)
    stopper.start()
    try:
        status = HarnessInstall.open(install.directory).run([])
    finally:
        stopper.join()
    # The agent got the signal, ended in its own way, and the command went on to send what the session changed.
    assert status == 7 and ended.exists()
    assert "sending claude/CLAUDE.md to Reef in the background" in capfd.readouterr().err
    assert {each: signal.getsignal(each) for each in before} == before


def test_a_run_sends_what_the_session_changed_and_the_next_run_says_so(running, monkeypatch, capfd) -> None:
    install, harness, _ = running
    sent = {"changed": True, "merged": False, "artifact_id": "r2", "parent_artifact_id": "r1"}
    harness.answers["POST", "/reef/harness/import"] = sent
    monkeypatch.setenv("AGENT_DOES", f"echo learned > {install.directory}/claude/CLAUDE.md")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    assert HarnessInstall.open(install.directory).run([]) == 0
    assert "sending claude/CLAUDE.md to Reef in the background" in capfd.readouterr().err
    # The send runs in a process of its own: the terminal is back before Reef has the change.
    deadline = time.monotonic() + 20
    while ("POST", "/reef/harness/import") not in harness.requests and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ("POST", "/reef/harness/import") in harness.requests
    log = install.directory / ".reef-sync.log"
    while "sent claude/CLAUDE.md" not in (log.read_text() if log.is_file() else "") and time.monotonic() < deadline:
        time.sleep(0.05)
    monkeypatch.setenv("AGENT_DOES", "true")
    harness.answers["GET", "/reef/harness"] = {**harness.answers["GET", "/reef/harness"], "artifact_id": "r2"}
    assert HarnessInstall.open(install.directory).run([]) == 0
    assert "after the last session: sent claude/CLAUDE.md as artifact r2" in capfd.readouterr().err


def test_a_run_starts_the_agent_when_reef_does_not_answer(running, monkeypatch, capfd) -> None:
    """A sync that cannot finish keeps the files, and the agent runs on them: Reef being down stops no session."""
    install, harness, seen = running
    harness.close()
    monkeypatch.setenv("AGENT_DOES", "true")
    assert HarnessInstall.open(install.directory, timeout_s=1.0).run([]) == 0
    assert seen.read_text() == "--settings x key=k-secret\n"
    assert "kept your files on artifact r1: Reef did not answer" in capfd.readouterr().err


def not_utf8(path: Path, _elsewhere: Path) -> None:
    path.write_bytes("caf\u00e9 first\n".encode("latin-1"))


def a_link(path: Path, elsewhere: Path) -> None:
    path.replace(elsewhere / "mine.md")
    path.symlink_to(elsewhere / "mine.md")


def a_link_to_nothing(path: Path, elsewhere: Path) -> None:
    path.unlink()
    path.symlink_to(elsewhere / "missing.md")


def below_a_link(path: Path, elsewhere: Path) -> None:
    path.parent.replace(elsewhere / "fix")
    path.parent.symlink_to(elsewhere / "fix", target_is_directory=True)


def a_directory(path: Path, _elsewhere: Path) -> None:
    path.unlink()
    path.mkdir()


def unreadable(path: Path, _elsewhere: Path) -> None:
    path.chmod(0)


@pytest.mark.parametrize("change", [not_utf8, a_link, a_link_to_nothing, below_a_link, a_directory, unreadable])
def test_a_file_that_cannot_be_sent_is_never_sent_as_removed(
    tmp_path: Path, split_reef, monkeypatch, capsys, change
) -> None:
    """Reef takes a file that a sync leaves out for one that the person removed: it removed the file for everyone, and
    the install of that head then deleted the person's own copy."""
    if change is unreadable and os.geteuid() == 0:
        read_bytes = Path.read_bytes

        def refused(self: Path) -> bytes:
            if self.stat().st_mode & 0o400 == 0:
                raise PermissionError(13, "Permission denied", str(self))
            return read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", refused)
    control, harness = split_reef
    skill = "claude/skills/fix/SKILL.md"
    head = {**HEAD, "files": {**HEAD["files"], skill: "skill\n"}}
    harness.answers["GET", "/reef/harness"] = head
    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token=None, harness_url=harness.url)
    install.connect()
    (install.directory / "claude" / "CLAUDE.md").write_text("An edit beside it.\n")
    (tmp_path / "elsewhere").mkdir()
    change(install.directory / skill, tmp_path / "elsewhere")
    with pytest.raises((HarnessSyncError, PermissionError), match="SKILL.md|skills/fix is a link"):
        install.sync()
    install.try_sync()
    assert "kept your files on artifact r1" in capsys.readouterr().err
    assert ("POST", "/reef/harness/import") not in harness.requests
    assert os.path.lexists(install.directory / skill)
    # What is no file of Reef's is the person's own, and holds up nothing.
    with pytest.raises((HarnessSyncError, PermissionError)):
        install.disconnect()
    assert install.disconnect(discard=True).startswith("removed the install")


def test_a_file_that_the_person_removed_is_still_sent_as_removed(tmp_path: Path, split_reef) -> None:
    control, harness = split_reef
    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token=None, harness_url=harness.url)
    install.connect()
    (install.directory / "claude" / "memory").mkdir()
    (install.directory / "claude" / "memory" / "own.md").write_bytes(b"\xff")
    assert install.changed() == []
    (install.directory / "claude" / "CLAUDE.md").unlink()
    assert install.synced() == {} and install.changed() == ["claude/CLAUDE.md"]


@pytest.mark.parametrize("text", ["one\r\ntwo\r\n", "one\rtwo", "one\r\ntwo\nthree\r", "\ufeffone\n"])
def test_line_ends_are_installed_and_sent_as_they_are(tmp_path: Path, monkeypatch, text: str) -> None:
    """A read that made every line end a newline counted an installed file as changed by the person, and a sync then
    sent the newlines as the person's edit."""
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    head = {"artifact_id": "r1", "files": {"claude/CLAUDE.md": text}, "run": {}, "synced": SYNCED}
    install.install(head)
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    assert rules.read_bytes() == text.encode("utf-8")
    assert install.synced() == head["files"] and install.changed() == [] and install.install(head) == []
    # The same lines with other line ends are another text, which the head replaces.
    rules.write_bytes(text.replace("\r", "\n").encode("utf-8") + b"\n")
    assert install.changed() == ["claude/CLAUDE.md"] and install.install(head) == ["claude/CLAUDE.md"]


class Stopped(BaseException):
    """The process ends here, as a kill or a power cut ends it: no handler runs on."""


def stop_at(monkeypatch, count: int) -> list[str]:
    """Stop at the ``count``-th call that changes the disk; the names of the calls that were made."""
    made: list[str] = []
    calls = [(os, "replace"), (os, "fsync"), (os, "unlink"), (os, "mkdir"), (os, "rmdir"), (os, "chmod")]
    for module, name in calls:
        real = getattr(module, name)

        def call(*args, real=real, name=name, **kwargs):
            made.append(name)
            if len(made) >= count:
                raise Stopped(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, call)
    return made


def files_of(directory: Path) -> dict[str, str]:
    """What is under ``directory``, without the client's own files."""
    return {
        path.relative_to(directory).as_posix(): path.read_text()
        for path in directory.rglob("*")
        if path.is_file() and not path.relative_to(directory).parts[0].startswith(".reef-")
    }


RELEASES = [
    {
        "artifact_id": "r1",
        "files": {
            "claude/CLAUDE.md": "one\n",
            "claude/memory/a.md": "a\n",
            "claude/skills/fix/SKILL.md": "fix\n",
            "claude/swap": "a file\n",
            "claude/settings.json": "{}\n",
        },
        "run": {"binary": "claude"},
        "synced": SYNCED,
    },
    {
        "artifact_id": "r2",
        "files": {
            "claude/CLAUDE.md": "two\n",
            "claude/memory/a.md": "a, longer\n",
            "claude/skills/new/SKILL.md": "new\n",
            "claude/swap/inside": "a directory\n",
            "claude/settings.json": '{"a": 1}\n',
        },
        "run": {"binary": "claude"},
        "synced": SYNCED,
    },
]


def install_that_stops(directory: Path, monkeypatch, count: int) -> bool:
    """An install of the second release over the first that stops at the ``count``-th change of the disk; whether it
    stopped."""
    install = HarnessInstall.create(directory, "http://reef.invalid", "s", token=None)
    install.install(RELEASES[0])
    with monkeypatch.context() as patch:
        made = stop_at(patch, count)
        with contextlib.suppress(Stopped):
            install.install(RELEASES[1])
    return len(made) >= count


def test_an_install_that_stops_anywhere_is_the_old_one_or_is_completed(tmp_path: Path, monkeypatch) -> None:
    """A stop used to leave files of the new artifact under the record of the old one: they counted as the person's
    edits, and the next sync sent them."""
    states = set()
    count = 1
    while install_that_stops(directory := tmp_path / str(count), monkeypatch, count):
        install = HarnessInstall.open(directory)
        if install.record.get("installing"):
            states.add("half way")
            with pytest.raises(HarnessSyncError, match="stopped half way"):
                install.changed()
            install.finish_install()
        else:
            states.add(install.record["artifact_id"])
        release = RELEASES[0] if install.record["artifact_id"] == "r1" else RELEASES[1]
        assert install.changed() == [] and files_of(directory) == release["files"], count
        install.install(RELEASES[1])
        assert files_of(directory) == RELEASES[1]["files"]
        assert not (directory / ".reef-staged").exists()
        count += 1
    assert states == {"r1", "half way", "r2"}


@pytest.mark.parametrize("edit", ["mine\n", "one\n", "two\nmine\n", None])
def test_what_the_person_does_after_a_stop_is_their_edit(tmp_path: Path, monkeypatch, edit: str | None) -> None:
    """Whether the stopped install had written the file already decides what the person's edit started from."""
    count = 1
    while install_that_stops(directory := tmp_path / str(count), monkeypatch, count):
        install = HarnessInstall.open(directory)
        rules = directory / "claude" / "CLAUDE.md"
        before = rules.read_text()
        if edit is None:
            rules.unlink()
        else:
            rules.write_text(edit)
        install.finish_install()
        install.install(RELEASES[1], keep=True)
        now = rules.read_text() if rules.exists() else None
        if edit == before:
            assert now == "two\n" and install.changed() == []
        else:
            assert now == edit and install.changed() == ([] if edit == "two\n" else ["claude/CLAUDE.md"]), count
            assert install.start("claude/CLAUDE.md")["artifact_id"] == ("r1" if before == "one\n" else "r2")
        count += 1


def test_a_full_disk_leaves_the_install_as_it_was(tmp_path: Path, monkeypatch) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install(RELEASES[0])

    def full(_descriptor: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full)
        with pytest.raises(OSError, match="No space left"):
            install.install(RELEASES[1])
    install = HarnessInstall.open(tmp_path / "s")
    assert install.record["artifact_id"] == "r1" and install.changed() == []
    assert files_of(tmp_path / "s") == RELEASES[0]["files"] and not (tmp_path / "s" / ".reef-staged").exists()


def test_an_interrupt_right_after_the_record_moved_leaves_the_texts_that_it_needs(tmp_path: Path, monkeypatch) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install(RELEASES[0])
    save = HarnessInstall.save

    def save_then_stop(self: HarnessInstall) -> None:
        save(self)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(HarnessInstall, "save", save_then_stop)
        install.install(RELEASES[1])
    install = HarnessInstall.open(tmp_path / "s")
    install.finish_install()
    assert install.changed() == [] and files_of(tmp_path / "s") == RELEASES[1]["files"]


def test_an_edit_made_while_an_install_runs_stays_and_is_sent_later(tmp_path: Path, monkeypatch) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install(RELEASES[0])
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    monkeypatch.setattr(install, "head", lambda: RELEASES[1])
    save = HarnessInstall.save

    def save_then_edit(self: HarnessInstall) -> None:
        save(self)
        if self.record.get("installing"):
            rules.write_text("one\nmine\n")

    with monkeypatch.context() as patch:
        patch.setattr(HarnessInstall, "save", save_then_edit)
        assert "kept your own claude/CLAUDE.md, not sent yet" in install.sync()
    assert rules.read_text() == "one\nmine\n" and install.record["artifact_id"] == "r2"
    install = HarnessInstall.open(tmp_path / "s")
    assert install.changed() == ["claude/CLAUDE.md"] and install.start("claude/CLAUDE.md")["artifact_id"] == "r1"


def test_an_install_replaces_a_read_only_file_and_keeps_its_mode(tmp_path: Path) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install(RELEASES[0])
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    rules.chmod(0o444)
    install.install(RELEASES[1])
    assert rules.read_text() == "two\n" and rules.stat().st_mode & 0o777 == 0o444


def test_a_file_of_the_person_in_the_way_stays(tmp_path: Path, monkeypatch) -> None:
    install = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    install.install(RELEASES[0])
    monkeypatch.setattr(install, "head", lambda: RELEASES[1])
    skill = tmp_path / "s" / "claude" / "skills" / "new"
    skill.write_bytes(b"\xff a file where the head has a directory")
    assert "kept your own claude/skills/new/SKILL.md" in install.sync()
    assert skill.read_bytes().startswith(b"\xff") and install.changed() == []
    # The head's file comes as soon as there is room for it.
    skill.unlink()
    install.sync()
    assert (skill / "SKILL.md").read_text() == "new\n" and not install.record["started"]


def test_a_sync_reads_the_record_that_the_sync_before_it_left(tmp_path: Path, monkeypatch) -> None:
    """Two syncs wait for one lock. The second had read the record before the first moved it, and sent the files of
    the artifact that the first installed as the person's."""
    first = HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None)
    first.install(RELEASES[0])
    second = HarnessInstall.open(tmp_path / "s")
    sent: list[dict[str, str]] = []
    for install in (first, second):
        monkeypatch.setattr(install, "head", lambda: RELEASES[1])
        monkeypatch.setattr(install, "import_files", lambda files: sent.append(files))
    first.sync()
    assert second.sync() == "artifact r2 is installed and is the head" and sent == []


def test_a_second_connect_removes_the_files_that_the_head_dropped(tmp_path: Path, monkeypatch, split_reef) -> None:
    """They stayed, and the record of the new install did not know them, so the next sync sent them as files that the
    person had added."""
    control, harness = split_reef
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    monkeypatch.delenv("REEF_HARNESS_URL", raising=False)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "claude").write_text("#!/bin/sh\n")
    (tmp_path / "bin" / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    directory = tmp_path / "s"
    arguments = ["connect", "s", "--reef", control.url, "--harness-url", harness.url, "--dir", str(directory)]
    for release in RELEASES:
        harness.answers["GET", "/reef/harness"] = release
        main(arguments)
        assert files_of(directory) == release["files"] and HarnessInstall.open(directory).changed() == []
    with locked(directory / SESSION_LOCK, fcntl.LOCK_SH), pytest.raises(SystemExit, match="connect after it exits"):
        main(arguments)


class MemoryReef:
    """The artifacts of one harness, and the merge of an import as Reef does it: by lines for a Markdown file, whole for
    another. ``broken`` raises after an import, as when its answer is lost."""

    def __init__(self, files: dict[str, str]) -> None:
        self.artifacts = [(files, None)]
        self.broken: BaseException | None = None
        self.posts = 0
        self.head_number = 0

    def release(self, **changes: str | None) -> None:
        names = {"rules": "claude/CLAUDE.md", "fix": "claude/skills/fix/SKILL.md", "note": "claude/memory/note.md"}
        files = {**self.head, **{names[name]: text for name, text in changes.items()}}
        self.commit({path: text for path, text in files.items() if text is not None})

    def commit(self, files: dict[str, str]) -> None:
        self.artifacts.append((files, f"r{self.head_number}"))
        self.head_number = len(self.artifacts) - 1

    def manifest(self, artifact_id: str | None = None) -> dict:
        number = self.head_number if artifact_id is None else int(artifact_id[1:])
        files, parent = self.artifacts[number]
        return {
            "artifact_id": f"r{number}",
            "parent_artifact_id": parent,
            "files": files,
            "run": {"binary": "claude"},
            "synced": SYNCED,
        }

    def post(self, files: dict[str, str], artifact_id: str) -> dict:
        self.posts += 1
        base, parent = self.manifest(artifact_id)["files"], self.manifest()
        merged = {}
        for path in sorted({*base, *parent["files"], *files}):
            try:
                text = merge_texts(base.get(path), parent["files"].get(path), files.get(path))
            except MergeConflictError:
                raise HarnessSyncError(f"both changed {path}") from None
            if text is not None:
                merged[path] = text
        changed = merged != parent["files"]
        if changed:
            self.commit(merged)
        if self.broken is not None:
            raise self.broken
        return {
            "changed": changed,
            "merged": artifact_id != parent["artifact_id"],
            "parent_artifact_id": parent["artifact_id"],
            "artifact_id": self.manifest()["artifact_id"],
        }

    def open(self, directory: Path, monkeypatch) -> HarnessInstall:
        install = HarnessInstall.open(directory)
        monkeypatch.setattr(install, "manifest", self.manifest)
        monkeypatch.setattr(
            install, "import_files", lambda files, base=None: self.post(files, base or install.record["artifact_id"])
        )
        return install

    @property
    def head(self) -> dict[str, str]:
        return self.artifacts[self.head_number][0]


@pytest.fixture
def memory_reef(tmp_path: Path) -> MemoryReef:
    reef = MemoryReef({"claude/CLAUDE.md": "one\ntwo\n", "claude/skills/fix/SKILL.md": "fix\n"})
    HarnessInstall.create(tmp_path / "s", "http://reef.invalid", "s", token=None).install(reef.manifest())
    return reef


@pytest.mark.parametrize(
    "release", [{}, {"note": "a note\n"}, {"rules": "zero\none\ntwo\n"}, {"rules": "one\ntwo\nR\n"}]
)
def test_an_edit_that_is_taken_back_after_it_was_sent_leaves_the_head(
    tmp_path: Path, monkeypatch, memory_reef, release: dict[str, str]
) -> None:
    """A session keeps the install on its artifact while a sync sends. Against that artifact a taken back edit looked
    like no edit, and the next install brought the line back to the person."""
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    memory_reef.release(**release)
    released = memory_reef.head
    with locked(tmp_path / "s" / SESSION_LOCK, fcntl.LOCK_SH):
        rules.write_text("one\ntwo\nmine\n")
        (tmp_path / "s" / "claude" / "skills" / "fix" / "SKILL.md").unlink()
        memory_reef.open(tmp_path / "s", monkeypatch).sync()
        assert "mine\n" in memory_reef.head["claude/CLAUDE.md"] and len(memory_reef.head) == len(released) - 1
        posts = memory_reef.posts
        memory_reef.open(tmp_path / "s", monkeypatch).sync()
        assert memory_reef.posts == posts
        rules.write_text("one\ntwo\n")
        memory_reef.open(tmp_path / "s", monkeypatch).sync()
    assert memory_reef.head["claude/CLAUDE.md"] == released["claude/CLAUDE.md"]
    memory_reef.open(tmp_path / "s", monkeypatch).sync()
    assert files_of(tmp_path / "s") == memory_reef.head and "claude/skills/fix/SKILL.md" not in memory_reef.head


@pytest.mark.parametrize("lands", [True, False])
@pytest.mark.parametrize("keeps", [True, False])
@pytest.mark.parametrize("release", [{}, {"rules": "one\ntwo\nR\n"}])
def test_a_send_without_an_answer_is_settled_before_the_next(
    tmp_path: Path, monkeypatch, memory_reef, lands: bool, keeps: bool, release: dict[str, str]
) -> None:
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    memory_reef.release(**release)
    released = memory_reef.head["claude/CLAUDE.md"]
    rules.write_text("one\ntwo\nmine\n")
    install = memory_reef.open(tmp_path / "s", monkeypatch)
    if lands:
        memory_reef.broken = TimeoutError("no answer")
    else:
        monkeypatch.setattr(install, "import_files", lambda files: (_ for _ in ()).throw(TimeoutError("no answer")))
    with pytest.raises(TimeoutError):
        install.sync()
    memory_reef.broken = None
    with pytest.raises(HarnessSyncError, match="not sent yet: claude/CLAUDE.md"):
        memory_reef.open(tmp_path / "s", monkeypatch).disconnect()
    memory_reef.release(note="a later release\n")
    posts = memory_reef.posts
    if not keeps:
        rules.write_text("one\ntwo\n")
    memory_reef.open(tmp_path / "s", monkeypatch).sync()
    # What landed is not sent again, and what the person took back before it landed is never sent.
    assert memory_reef.posts - posts == (lands != keeps)
    assert memory_reef.head["claude/CLAUDE.md"] == released + ("mine\n" if keeps else "")
    assert rules.read_text() == memory_reef.head["claude/CLAUDE.md"]


@pytest.mark.parametrize("lands", [True, False])
@pytest.mark.parametrize("restored", [None, 0, 2])
def test_an_edit_that_an_older_artifact_held_is_not_taken_for_sent(
    tmp_path: Path, monkeypatch, memory_reef, lands: bool, restored: int | None
) -> None:
    """Reef once had the same text and lost it again before the send. An older artifact can also become the head."""
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    memory_reef.release(rules="one\ntwo\nmine\n")
    memory_reef.release(rules="one\ntwo\n")
    memory_reef.release(note="a note\n")
    rules.write_text("one\ntwo\nmine\n")
    install = memory_reef.open(tmp_path / "s", monkeypatch)
    if lands:
        memory_reef.broken = TimeoutError("no answer")
    else:
        monkeypatch.setattr(install, "import_files", lambda *_: (_ for _ in ()).throw(TimeoutError("no answer")))
    with pytest.raises(TimeoutError):
        install.sync()
    memory_reef.broken = None
    if restored is not None:
        memory_reef.head_number = restored
    posts = memory_reef.posts
    memory_reef.open(tmp_path / "s", monkeypatch).sync()
    assert memory_reef.posts - posts == (not lands or restored is not None)
    assert rules.read_text() == memory_reef.head["claude/CLAUDE.md"] == "one\ntwo\nmine\n"


def test_a_refused_send_is_not_kept_as_sent(tmp_path: Path, monkeypatch, memory_reef) -> None:
    (tmp_path / "s" / "claude" / "CLAUDE.md").write_text("mine\n")
    for refusal in (HarnessSyncError("a step runs"), ReefClientError(403, "no")):
        install = memory_reef.open(tmp_path / "s", monkeypatch)
        monkeypatch.setattr(install, "import_files", lambda files, refusal=refusal: (_ for _ in ()).throw(refusal))
        with pytest.raises(type(refusal)):
            install.sync()
        install = HarnessInstall.open(tmp_path / "s")
        assert "sending" not in install.record and install.unsent() == ["claude/CLAUDE.md"]


def test_lines_that_both_changed_since_a_send_are_refused_and_stay(tmp_path: Path, monkeypatch, memory_reef) -> None:
    rules = tmp_path / "s" / "claude" / "CLAUDE.md"
    memory_reef.release(rules="zero\none\ntwo\n")
    with locked(tmp_path / "s" / SESSION_LOCK, fcntl.LOCK_SH):
        rules.write_text("one\ntwo\nmine\n")
        memory_reef.open(tmp_path / "s", monkeypatch).sync()
        memory_reef.release(rules="zero\none\ntwo\ntheirs\n")
        rules.write_text("one\ntwo\nmine, again\n")
        with pytest.raises(HarnessSyncError, match="you both changed claude/CLAUDE.md"):
            memory_reef.open(tmp_path / "s", monkeypatch).sync()
    assert rules.read_text() == "one\ntwo\nmine, again\n"


@pytest.mark.parametrize(
    ("theirs", "mine", "merged"),
    [
        ("0\na\nb\nc\n", "a\nb\nc\nd\n", "0\na\nb\nc\nd\n"),
        ("a\nB\nc\n", "a\nB\nc\nd\n", "a\nB\nc\nd\n"),
        ("a\nb\nc\nt\n", "a\nb\nc\nm\n", "a\nb\nc\nt\nm\n"),
        ("b\nc\n", "a\nb\n", "b\n"),
        ("a\nT\nc\n", "a\nM\nc\n", None),
        ("a\nc\n", "a\nM\nc\n", None),
    ],
)
def test_a_merge_keeps_what_each_side_changed(theirs: str, mine: str, merged: str | None) -> None:
    if merged is None:
        with pytest.raises(MergeConflictError):
            merge_lines("a\nb\nc\n", theirs, mine)
    else:
        assert merge_lines("a\nb\nc\n", theirs, mine) == merged


def test_a_send_from_another_artifact_names_it_and_reads_its_files(tmp_path: Path, split_reef, monkeypatch) -> None:
    control, harness = split_reef
    install = HarnessInstall.create(tmp_path / "s", control.url, "s", token=None, harness_url=harness.url)
    install.connect()
    posted: list[dict] = []
    monkeypatch.setattr(install.harness_client, "post", lambda path, scenario, body: (posted.append(body) or {}, None))
    install.import_files({"claude/CLAUDE.md": "x\n"}, "r7")
    install.import_files({"claude/CLAUDE.md": "x\n"})
    assert [body["base_artifact_id"] for body in posted] == ["r7", "r1"]
    asked: list[str] = []
    monkeypatch.setattr(install.harness_client, "get", lambda path, extra_headers: asked.append(path) or HEAD)
    install.manifest("r7")
    install.head()
    assert "artifact_id=r7" in asked[0] and "artifact_id" not in asked[1]

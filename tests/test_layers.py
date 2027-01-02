"""Each subsystem imports only the modules below it, and a name that moved is still at its old place.

The table is the design: a module that needs a new import either belongs to another layer or the table changes
with it, in the same review. Without the test, one convenient import ties the relay to the client again.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import reef_client

PACKAGE = Path(reef_client.__file__).parent

#: The modules of ``reef_client`` that each module may import; a module that is not listed may import none.
ALLOWED = {
    "__init__": {"_version", "client", "skill"},
    "__main__": {"harness", "record_import", "serve"},
    "_http": {"_redirects", "errors", "headers"},
    "_redirects": {"upstream"},
    "headers": {"_version"},
    "report_schema": {"errors"},
    # ``_http`` loads ``_redirects``, and ``urllib.request`` with it, at the first call that is sent.
    # A stream is read with the fold of the wire format, which the client loads at its first streamed call.
    "inference_stream": {"errors", "headers", "sse_frames", "stream_fold"},
    "client": {"_http", "errors", "headers", "inference_stream", "report_schema"},
    "skill": {"_http", "headers"},
    "recipe": {"_http", "errors", "task_archive"},
    # The wire format: frames, then the fold; ``provider_protocol`` gives the names of both.
    "provider_protocol": {"sse_frames", "stream_fold"},
    "text_runs": {"sse_frames", "stream_fold"},
    "sse": {"sse_frames", "stream_fold", "text_runs"},
    # Serve mode: the relay and the capture store stand alone, and only ``serve`` knows both.
    "record_import": {"_http", "errors", "headers"},
    "relay": {"headers", "sse", "upstream"},
    "serve": {"capture", "relay", "upstream"},
    # The harness command: each module of the package, lowest first.
    "harness.__init__": {
        "harness.agent",
        "harness.cli",
        "harness.files",
        "harness.install",
        "harness.layout",
        "harness.merge",
        "harness.shell",
    },
    "harness.agent": {"harness.layout"},
    "harness.shell": {"harness.layout"},
    "harness.merge": set(),
    "harness.install": {
        "client",
        "headers",
        "harness.agent",
        "harness.files",
        "harness.layout",
        "harness.merge",
        "harness.shell",
    },
    "harness.cli": {"client", "harness.agent", "harness.install", "harness.layout", "harness.shell"},
}


def modules() -> dict[str, Path]:
    return {
        path.relative_to(PACKAGE).with_suffix("").as_posix().replace("/", "."): path for path in PACKAGE.rglob("*.py")
    }


def imported(path: Path) -> set[str]:
    """The modules of ``reef_client`` that the file at ``path`` imports, anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "reef_client":
            found.add(node.module.removeprefix("reef_client").removeprefix("."))
        elif isinstance(node, ast.Import):
            found.update(
                alias.name.removeprefix("reef_client.")
                for alias in node.names
                if alias.name.startswith("reef_client.")
            )
    return found


@pytest.mark.parametrize("name", sorted(modules()))
def test_a_module_imports_only_the_modules_below_it(name: str) -> None:
    assert imported(modules()[name]) <= ALLOWED.get(name, set())


def test_no_module_imports_one_that_imports_it() -> None:
    graph = {name: imported(path) for name, path in modules().items()}

    def reaches(start: str, seen: set[str]) -> set[str]:
        for below in graph.get(start, set()) | graph.get(f"{start}.__init__", set()):
            if below not in seen:
                seen.add(below)
                reaches(below, seen)
        return seen

    # A package's entry module gives the names of its own modules, which is no cycle.
    assert [name for name in graph if not name.endswith("__init__") and name in reaches(name, set())] == []


def test_a_name_that_moved_is_the_same_object_at_its_old_place() -> None:
    from reef_client import (
        capture,
        harness,
        provider_protocol,
        recipe,
        relay,
        serve,
        sse_frames,
        stream_fold,
        task_archive,
    )
    from reef_client.harness import cli, files, install, layout, shell

    assert serve.Relay is relay.Relay and serve.Exchange is relay.Exchange
    assert serve._HOP_BY_HOP is relay.HOP_BY_HOP and serve.RECEIPT_HEADER is relay.RECEIPT_HEADER
    assert serve.CaptureStore is capture.CaptureStore and serve.CapturedTurn is capture.CapturedTurn
    assert provider_protocol.SSEFrameDecoder is sse_frames.SSEFrameDecoder
    assert provider_protocol.frame_data is sse_frames.frame_data and provider_protocol.SSE_DONE is sse_frames.SSE_DONE
    assert provider_protocol.StreamFold is stream_fold.StreamFold
    assert provider_protocol.merge_reasoning_details is stream_fold.merge_reasoning_details
    assert provider_protocol.CHUNK_FIELDS is stream_fold.CHUNK_FIELDS
    assert recipe.pack_tasks is task_archive.pack_tasks and recipe.unpack_task is task_archive.unpack_task
    assert harness.HarnessInstall is install.HarnessInstall and harness.main is cli.main
    assert harness.synced_files is files.synced_files and harness.locked is layout.locked
    assert harness.route_through_reef is shell.route_through_reef


def test_every_module_is_in_the_built_package() -> None:
    """A package that ``pyproject.toml`` does not list is missing from the wheel, and nothing else says so."""
    listed = (PACKAGE.parent / "pyproject.toml").read_text(encoding="utf-8").split("packages = [")[1].split("]")[0]
    packages = {
        path.parent.relative_to(PACKAGE.parent).as_posix().replace("/", ".") for path in PACKAGE.rglob("__init__.py")
    }
    assert {name.strip().strip('"') for name in listed.split(",")} == packages


def test_the_package_declares_no_requirement_of_any_kind() -> None:
    """Zero dependencies is a hard rule, and an extra counts: it is a ``Requires-Dist`` line of the built package,
    which Reef's packaging check refuses. What the checks of this repository need is a dependency group."""
    tomllib = pytest.importorskip("tomllib")  # Python 3.11 or later

    project = tomllib.loads((PACKAGE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["dependencies"] == []
    assert "optional-dependencies" not in project


def test_importing_the_package_loads_no_network_module() -> None:
    """``urllib.request`` brings in ``http.client``, ``email`` and ``ssl``, which doubles the import of the package.
    A caller that sends nothing, such as a verifier or a reader of the wire format, never pays for them: the modules
    load at the first call that is sent. A fresh interpreter, since this one has them loaded already."""
    import subprocess
    import sys

    quiet = "reef_client, reef_client.verifier, reef_client.provider_protocol, reef_client.sse, reef_client.capture"
    program = (
        f"import sys, {quiet}, reef_client.recipe, reef_client.skill\n"
        "heavy = ('urllib.request', 'http.client', 'ssl', 'email.parser', 'http.server', 'subprocess')\n"
        "print(sorted(name for name in heavy if name in sys.modules))"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=True, cwd=PACKAGE.parent
    )
    assert done.stdout.strip() == "[]"

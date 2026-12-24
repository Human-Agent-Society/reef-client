"""The package gives its names when they are asked for, so a program that imports one module pays for that module.

Importing any module of a package runs the package's own file first. With the client and the skill helpers
imported there, a verifier that writes its calls and a reader of the wire format each paid for both.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def loaded(program: str) -> list[str]:
    """The modules of the package that a fresh interpreter has loaded after ``program``."""
    code = f"{program}\nimport sys\nprint(*sorted(name for name in sys.modules if name.startswith('reef_client')))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    return done.stdout.split()


@pytest.mark.parametrize(
    ("program", "modules"),
    [
        ("import reef_client", ["reef_client", "reef_client._version"]),
        ("import reef_client.verifier", ["reef_client", "reef_client._version", "reef_client.verifier"]),
        (
            "import reef_client.provider_protocol",
            [
                "reef_client",
                "reef_client._version",
                "reef_client.provider_protocol",
                "reef_client.sse_frames",
                "reef_client.stream_fold",
            ],
        ),
    ],
)
def test_importing_a_module_loads_that_module_and_what_it_needs(program: str, modules: list[str]) -> None:
    assert loaded(program) == modules


def test_a_name_of_the_package_loads_its_module_when_it_is_asked_for() -> None:
    assert "reef_client.client" in loaded("from reef_client import ReefClient")
    assert "reef_client.skill" not in loaded("from reef_client import ReefClient")
    assert "reef_client.skill" in loaded("import reef_client; reef_client.fetch_skill")
    # The two modules are reached as attributes of the package too, as when the package imported them itself.
    assert "reef_client.client" in loaded("import reef_client; reef_client.client.ReefClient")
    everything = loaded("from reef_client import *; ReefClient, fetch_skill, sync_skill, __version__")
    assert {"reef_client.client", "reef_client.skill"} <= set(everything)


def test_each_name_is_the_object_of_its_module_and_the_package_lists_them() -> None:
    import reef_client
    from reef_client import client, skill

    assert reef_client.ReefClient is client.ReefClient and reef_client.ReefClientError is client.ReefClientError
    assert reef_client.ReportCheckError is client.ReportCheckError
    assert reef_client.SkillNotServedError is skill.SkillNotServedError
    assert reef_client.fetch_skill is skill.fetch_skill and reef_client.sync_skill is skill.sync_skill
    assert set(reef_client.__all__) <= set(dir(reef_client))
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        reef_client.no_such_name  # noqa: B018
    with pytest.raises(ImportError):
        from reef_client import no_such_name  # noqa: F401
    # An error still travels between processes by the name of its own module.
    error = pickle.loads(pickle.dumps(reef_client.ReportCheckError("score is required")))
    assert type(error) is client.ReportCheckError and str(error) == "score is required"


def test_the_recipe_helper_loads_the_archive_code_when_a_task_is_packed() -> None:
    """``tarfile``, ``gzip``, ``shutil`` and ``tempfile`` are a sixth of the helper's import, and most scripts of a
    round register and download no task."""
    assert "reef_client.task_archive" not in loaded("import reef_client.recipe")
    assert "reef_client.task_archive" in loaded("from reef_client.recipe import pack_tasks")
    from reef_client import recipe, task_archive

    assert recipe.pack_tasks is task_archive.pack_tasks and recipe.unpack_task is task_archive.unpack_task
    assert recipe.directory_entry is task_archive.directory_entry
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        recipe.no_such_name  # noqa: B018

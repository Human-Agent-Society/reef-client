"""Fetch the served skill file from a running Reef.

The skill component of the ``reef_client`` SDK, standard library only. It
reads the scenario's harness manifest (``GET /reef/harness``), extracts
``skills/SKILL.md``, and can write it to a local path only when the content
changed, in one step.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

from reef_client._http import bearer, json_answer, send
from reef_client.headers import scenario_header

SKILL_PATH = "skills/SKILL.md"


class SkillNotServedError(RuntimeError):
    """The scenario's harness manifest serves no ``skills/SKILL.md``."""


def fetch_skill(url: str, scenario: str, token: str | None = None, *, timeout_s: float = 30.0) -> tuple[str, str]:
    """Return (skill text, version) from the scenario's harness manifest. The version is the ID of the artifact
    that serves the skill, or empty when the manifest names none.

    ``url`` is the address of the harness routes: the harness service in a split deployment, else Reef. A refusal
    raises ``ReefClientError``, as every other call of this package does.
    """
    headers = {**scenario_header(scenario), **bearer(token)}
    manifest = json_answer(send("GET", f"{url.rstrip('/')}/reef/harness", headers=headers, timeout_s=timeout_s)[0])
    text = manifest.get("files", {}).get(SKILL_PATH)
    if text is None:
        raise SkillNotServedError(f"scenario {scenario!r} serves no {SKILL_PATH}")
    # Reef names the artifact ``artifact_id``; a Reef before artifact IDs named it ``artifact_version``.
    return text, str(manifest.get("artifact_id") or manifest.get("artifact_version") or "")


def sync_skill(
    url: str, scenario: str, out: Path, token: str | None = None, *, timeout_s: float = 30.0
) -> tuple[str, bool]:
    """Fetch and write the skill to ``out``; returns (version, changed)."""
    text, version = fetch_skill(url, scenario, token, timeout_s=timeout_s)
    try:
        if out.exists() and out.read_text(encoding="utf-8") == text:
            return version, False
    except UnicodeDecodeError:  # a file at ``out`` that is not UTF-8 is another text, not an error
        pass
    out.parent.mkdir(parents=True, exist_ok=True)
    replace_text(out, text)
    return version, True


def replace_text(path: Path, text: str) -> None:
    """Put ``text`` at ``path`` in one step, so that a reader sees the file of before or the new one, and never a
    part of it: an agent reads its skill while a sync writes it. The file keeps the mode that it had, or gets the
    mode of a new file. A link at ``path`` stays a link, and the file that it names is the one replaced."""
    path = Path(os.path.realpath(path))
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        mask = os.umask(0)
        os.umask(mask)
        mode = 0o666 & ~mask
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise

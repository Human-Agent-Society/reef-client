"""The harness files of an install: which paths the templates of an adapter name, and what those files hold."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path


def file_pattern(templates: Sequence[str]) -> re.Pattern[str]:
    """One pattern that matches the render paths of an adapter's harness files: ``{name}`` is one path segment."""
    parts = [re.escape(template).replace(re.escape("{name}"), "[^/]+") for template in templates]
    return re.compile("|".join(f"(?:{part})" for part in parts) or "(?!)")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_of_file(path: Path) -> str | None:
    """The digest of what the file at ``path`` holds; ``None`` when nothing is there, ``""`` for what is no regular
    file, such as a directory."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "" if path.exists() else None
    except FileNotFoundError:
        return None


def synced_files(directory: Path, templates: Sequence[str]) -> dict[str, str]:
    """The harness files under ``directory``, by render path: each file whose relative path matches one of
    ``templates``, as ``file_pattern`` reads them.

    Only the directories that a template names are listed, so the cost follows the harness files and not what else
    the directory holds, such as an agent's sessions or its packages. A link is never followed, to a file or to a
    directory: what it names is outside the install. A file that is not UTF-8 text is left out; ``held_back`` tells
    it, and a link, from a file that is gone. The text keeps the line ends of the file.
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
                files[relative] = path.read_bytes().decode("utf-8")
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
    except (FileNotFoundError, NotADirectoryError):
        # Any other error goes to the caller: a directory that cannot be read may well hold files.
        return
    for entry in entries:
        if entry.is_symlink():
            continue
        if not rest:
            if entry.is_file():
                yield entry
        elif entry.is_dir():
            yield from template_matches(entry, rest)


def held_back(directory: Path, path: str) -> str | None:
    """Why the harness file at ``path`` under ``directory`` cannot be sent although something is there; ``None`` when
    it is gone.

    ``path`` is one that ``synced_files`` did not read. Reef takes a file that a sync leaves out for one that the
    person removed, so a caller must tell the two apart.
    """
    step = directory
    for part in path.split("/"):
        step = step / part
        if step.is_symlink():
            return f"{step} is a link, which a sync does not follow"
    if not os.path.lexists(step):
        return None
    if not step.is_file():
        return f"{step} is no file"
    return f"{step} is not UTF-8 text, or has its name in another case"


__all__ = [
    "digest",
    "digest_of_file",
    "file_pattern",
    "held_back",
    "synced_files",
    "template_matches",
]

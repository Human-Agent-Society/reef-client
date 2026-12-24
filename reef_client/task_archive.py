"""The archive of Harbor task directories that a recipe script registers and downloads.

``pack_tasks`` writes task directories as one tar.gz whose bytes depend only on the files, and ``unpack_task``
unpacks the archive of one task, refusing an entry that would leave its directory. Both work on files alone: the
round routes that carry the archives are in ``reef_client.recipe``.
"""

from __future__ import annotations

import gzip
import io
import os
import shutil
import stat
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath


def pack_tasks(directories: Sequence[str | Path]) -> bytes:
    """The tar.gz of the task ``directories``, each below its name: its regular files, with their executable flags, and
    its directories. The same files always give the same bytes. ``ValueError`` for two directories of one name, and
    for a link or a special file."""
    # The absolute path names a directory given as "." too, and keeps the name of one given as a link.
    roots = {Path(os.path.abspath(directory)).name: Path(directory) for directory in directories}
    if len(roots) != len(directories):
        raise ValueError("two task directories have the same name")
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w") as tar,
    ):
        for name, root in sorted(roots.items()):
            if not name or not root.is_dir():
                raise ValueError(f"{root} is not a task directory")
            tar.addfile(directory_entry(name))
            for path in sorted(root.rglob("*")):
                arcname = f"{name}/{path.relative_to(root).as_posix()}"
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    tar.addfile(directory_entry(arcname))
                elif stat.S_ISREG(mode):
                    # Not TarFile.add: it packs the second name of a hard-linked file as a link, which Reef refuses.
                    content = path.read_bytes()
                    entry = tarfile.TarInfo(arcname)
                    entry.size, entry.mode = len(content), 0o755 if mode & 0o111 else 0o644
                    tar.addfile(entry, io.BytesIO(content))
                else:
                    raise ValueError(f"{path} is a link or a special file: a task holds files and directories")
    return buffer.getvalue()


def directory_entry(name: str) -> tarfile.TarInfo:
    """The archive entry of the directory ``name``."""
    entry = tarfile.TarInfo(name)
    entry.type, entry.mode = tarfile.DIRTYPE, 0o755
    return entry


def unpack_task(archive: bytes, target: Path) -> Path:
    """Unpack ``archive``, a tar.gz of one directory, into the directory ``target`` and return the new directory.

    ``ValueError`` for an entry that is not a file or a directory, such as a link, for one with an absolute path or a
    ``..``, and for an archive of another number of top-level directories; ``FileExistsError`` when ``target`` holds the
    name already. Nothing is left in ``target`` then."""
    # Not extractall: its filter against such entries is missing in the first releases of Python 3.10 and 3.11.
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError(f"the archive entry {member.name!r} is not a relative path below the task")
            if not (member.isreg() or member.isdir()):
                raise ValueError(f"the archive entry {member.name!r} is not a file or a directory")
            if len(path.parts) == 1 and not member.isdir():
                raise ValueError(f"the archive entry {member.name!r} is a file outside the task")
        names = {PurePosixPath(member.name).parts[0] for member in members}
        if len(names) != 1:
            raise ValueError(f"the archive holds {len(names)} tasks, not one")
        directory = target / names.pop()
        target.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(directory):
            raise FileExistsError(f"{directory} exists already")
        # The directory appears with all its files or not at all.
        with tempfile.TemporaryDirectory(prefix=".reef-task-", dir=target) as work:
            for member in members:
                extracted = Path(work) / member.name
                if member.isdir():
                    extracted.mkdir(parents=True, exist_ok=True)
                    continue
                extracted.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"the archive entry {member.name!r} has no content")
                with source, extracted.open("wb") as copy:
                    shutil.copyfileobj(source, copy)
                if member.mode & 0o111:
                    extracted.chmod(extracted.stat().st_mode | 0o111)
            (Path(work) / directory.name).rename(directory)
    return directory


__all__ = [
    "directory_entry",
    "pack_tasks",
    "unpack_task",
]

"""Make the agent's own command run through Reef: a command of its name ahead on ``PATH``, and the line of the
shell's startup file that puts it there.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path

from reef_client.harness.layout import commands_root

#: The lines around what ``connect`` adds to the shell's startup file, so ``disconnect`` finds it again.
PROFILE_BLOCK = ("# >>> reef-client >>>", "# <<< reef-client <<<")
#: The line of an agent command that names the scenario it runs.
COMMAND_SCENARIO = re.compile(r"^# reef-client scenario: (.+)$", re.MULTILINE)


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


def read_profile(profile: Path) -> str:
    """The text of a startup file, with each byte that is not UTF-8 kept as it is for ``write_profile``: the file is
    the person's, in whatever encoding their shell reads, and this client changes its own block alone."""
    with profile.open(encoding="utf-8", errors="surrogateescape", newline="") as file:
        return file.read()


def write_profile(profile: Path, text: str) -> None:
    """Write ``text``, which ``read_profile`` read, with its bytes and its line ends as they were."""
    with profile.open("w", encoding="utf-8", errors="surrogateescape", newline="") as file:
        file.write(text)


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
        text = read_profile(profile) if profile.is_file() else ""
        if PROFILE_BLOCK[0] not in text:
            block = "\n".join([PROFILE_BLOCK[0], path_line(profile), PROFILE_BLOCK[1]])
            profile.parent.mkdir(parents=True, exist_ok=True)
            # After the person's text as it is, a line end if it lacks one, and an empty line: ``unroute`` takes
            # exactly this away again.
            ahead = text + ("" if text.endswith("\n") else "\n") + "\n" if text.strip() else ""
            write_profile(profile, f"{ahead}{block}\n")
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
            text = read_profile(profile)
            start, end = text.find(PROFILE_BLOCK[0]), text.find(PROFILE_BLOCK[1])
            if 0 <= start < end:
                # The block, the empty line ahead of it and its own line end, and no other byte.
                ahead, behind = text[:start], text[end + len(PROFILE_BLOCK[1]) :]
                ahead = ahead[:-1] if ahead.endswith("\n\n") else ahead
                behind = behind.removeprefix("\n")
                write_profile(profile, ahead + behind if (ahead + behind).strip() else "")
    return True


__all__ = [
    "COMMAND_SCENARIO",
    "PROFILE_BLOCK",
    "command_scenario",
    "path_line",
    "read_profile",
    "route_through_reef",
    "shell_profile",
    "unroute",
    "write_profile",
]

"""Run an agent on the harness Reef evolves, over the person's own configuration, and keep the two in sync.

    reef-client harness connect [SCENARIO] [--reef URL] [--harness-url URL] [--model MODEL]
    reef-client harness run [SCENARIO] [-- AGENT ARGS]
    reef-client harness sync [SCENARIO] [--discard]
    reef-client harness status [SCENARIO]
    reef-client harness disconnect [SCENARIO] [--discard]

``connect`` sets a machine up in one command. It asks only for the harness,
when Reef serves more than one, and the token, when Reef refuses the call
without one (else ``REEF_TOKEN``); the Reef URL is ``--reef`` or
``REEF_URL``. The harness routes, which read the head and take the sends, are
at ``--harness-url`` or ``REEF_HARNESS_URL``, by default the Reef URL: name the
harness service of a split deployment there. ``--model`` is the model of a
scenario that is new, which a Reef in front of a model provider needs. It installs the harness's head in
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
``merge`` says. A change is sent as made from the text that it started from, which is the text last sent when a
session has kept the install from moving since. A send whose answer never came is settled before the next one. An install writes only the files that differ, so a head that is
the files just sent writes none, and it writes none while an agent session runs
on the install. An install that is stopped at any point is not begun, or the next command completes it; a file that
the person edits while it runs stays theirs, and the next sync sends it. ``--discard`` drops the changes instead. ``status`` shows where
the install stands, and ``disconnect`` removes it and the agent command it added.

The client knows no adapter: the head, in the client form, carries the files,
the command and the templates of the files that sync. The token comes from
``REEF_TOKEN`` on ``connect``, and the install keeps it. ``connect`` on a machine
that is set up installs the head anew; it refuses while the install holds
changes that no sync has sent, which it would write over: ``sync`` sends
them and ``sync --discard`` drops them.
"""

from __future__ import annotations

from reef_client.harness.layout import (
    HarnessSyncError,
    INSTALL_FILE,
    NO_TOKEN_KEY,
    RUN_SYNC_TIMEOUT_S,
    SESSION_LOCK,
    STAGED_DIRECTORY,
    SYNC_LOCK,
    SYNC_LOG,
    TOKEN_PLACEHOLDER,
    agents_root,
    commands_root,
    data_root,
    install_directory,
    installs_root,
    locked,
)
from reef_client.harness.files import (
    digest,
    file_pattern,
    held_back,
    synced_files,
    template_matches,
)
from reef_client.harness.agent import (
    find_agent,
    install_agent,
    installed_agent,
)
from reef_client.harness.shell import (
    COMMAND_SCENARIO,
    PROFILE_BLOCK,
    command_scenario,
    path_line,
    route_through_reef,
    shell_profile,
    unroute,
)
from reef_client.harness.install import (
    HarnessInstall,
    failure_text,
    required,
)
from reef_client.harness.cli import (
    ask,
    choose_harness,
    connect,
    main,
    split_command,
)


__all__ = [
    "COMMAND_SCENARIO",
    "INSTALL_FILE",
    "NO_TOKEN_KEY",
    "PROFILE_BLOCK",
    "RUN_SYNC_TIMEOUT_S",
    "SESSION_LOCK",
    "STAGED_DIRECTORY",
    "SYNC_LOCK",
    "SYNC_LOG",
    "TOKEN_PLACEHOLDER",
    "HarnessInstall",
    "HarnessSyncError",
    "agents_root",
    "ask",
    "choose_harness",
    "command_scenario",
    "commands_root",
    "connect",
    "data_root",
    "digest",
    "failure_text",
    "file_pattern",
    "find_agent",
    "held_back",
    "install_agent",
    "install_directory",
    "installed_agent",
    "installs_root",
    "locked",
    "main",
    "path_line",
    "required",
    "route_through_reef",
    "shell_profile",
    "split_command",
    "synced_files",
    "template_matches",
    "unroute",
]

"""Stdlib-only SDK for harnesses talking to a Reef service.

Components, each a subsystem that imports only what is below it
(``tests/test_layers.py`` holds the table):

- ``client`` (the ask/observe/report loop), on ``_http`` (the one HTTP call),
  ``errors`` and ``report_schema``; ``skill`` (the served skill file) and
  ``recipe`` (the helper of a recipe's scripts, with ``task_archive``) use
  the same call.
- ``provider_protocol`` (the provider wire format that Reef shares), which
  gives the names of ``sse_frames`` (bytes to events) and ``stream_fold``
  (events to a response); ``sse`` (stream synthesis/accumulation).
- ``serve`` (a local sidecar agents treat as their model endpoint), on
  ``relay`` (forward one request, usable alone) and ``capture`` (the store
  of captured calls).
- ``harness`` (run an agent on the harness Reef evolves), a package.
- ``record_import`` (resumable uploads of existing records) and ``verifier``
  (the model calls of a task's verifier, for Reef to show), which stand
  alone.

Everything is standard library only, so external harnesses can copy or
import the package with no dependency on the ``reef`` package.

The client and skill helpers are re-exported here; import the
``provider_protocol``, ``sse``, ``serve``, ``recipe`` and ``verifier``
submodules directly (``from reef_client.serve import ServeConfig``)
so ``python -m reef_client.serve`` stays the single import of that module.
"""

from reef_client._version import __version__
from reef_client.client import ReefClient, ReefClientError, ReportCheckError
from reef_client.skill import SkillNotServedError, fetch_skill, sync_skill

__all__ = [
    "ReefClient",
    "ReefClientError",
    "ReportCheckError",
    "SkillNotServedError",
    "__version__",
    "fetch_skill",
    "sync_skill",
]

"""Stdlib-only SDK for harnesses talking to a Reef service.

Components: ``client`` (the ask/observe/report loop), ``skill`` (fetch and
sync the served skill file), ``provider_protocol`` (the provider wire format
that Reef shares: routes, headers, SSE frames and the fold of a streamed
reply), ``sse`` (stream synthesis/accumulation), and
``serve`` (a local sidecar agents treat as their model endpoint),
``record_import`` (resumable uploads of existing records), ``recipe``
(the helper of a recipe's scripts: the round, the recipe API and the tests'
decision), and ``verifier`` (the model calls of a task's verifier, for Reef to
show).
Everything is standard library only, so external harnesses can copy or
import the package with no dependency on the ``reef`` package.

The client and skill helpers are re-exported here; import the
``provider_protocol``, ``sse``, ``serve``, ``recipe`` and ``verifier``
submodules directly (``from reef_client.serve import ServeConfig``)
so ``python -m reef_client.serve`` stays the single import of that module.
"""

from reef_client.client import ReefClient, ReefClientError, ReportCheckError
from reef_client.skill import SkillNotServedError, fetch_skill, sync_skill

__all__ = [
    "ReefClient",
    "ReefClientError",
    "ReportCheckError",
    "SkillNotServedError",
    "fetch_skill",
    "sync_skill",
]

"""The names of Reef's own HTTP headers, each written once.

A request names its scenario and what sends it; an inference answer names its record, the receipt that a report
references. The two headers of a recipe and of an artifact version are from an older Reef.
"""

from __future__ import annotations

import sys

from reef_client._version import __version__

#: What each request of this package says that it comes from. Without it ``urllib`` says ``Python-urllib/3.x`` and
#: ``http.client`` nothing, which some services in front of a Reef refuse as the mark of a script: Cloudflare's
#: Browser Integrity Check answers 403 (error 1010) to both.
USER_AGENT = f"reef-client/{__version__} Python/{sys.version_info.major}.{sys.version_info.minor}"
#: The request header that names the scenario of a call.
SCENARIO = "x-reef-scenario"
#: The request header that named a recipe other than the scenario's. A current Reef does not read it: the scenario
#: names the recipe.
RECIPE = "x-reef-recipe"
#: The request header that named the artifact version that answers. A current Reef does not read it: the ``model``
#: of a model call names the artifact.
ARTIFACT_VERSION = "x-reef-artifact-version"
#: The response header of an inference that names its record: the receipt.
RECEIPT = "x-reef-agent-record-id"

__all__ = ["ARTIFACT_VERSION", "RECEIPT", "RECIPE", "SCENARIO", "USER_AGENT"]

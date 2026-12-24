"""The names of Reef's own HTTP headers, each written once.

A request names its scenario, and optionally a recipe and an artifact version; an inference answer names its record,
the receipt that a report references.
"""

from __future__ import annotations

#: The request header that names the scenario of a call.
SCENARIO = "x-reef-scenario"
#: The request header that names a recipe other than the scenario's.
RECIPE = "x-reef-recipe"
#: The request header that names the artifact version that answers.
ARTIFACT_VERSION = "x-reef-artifact-version"
#: The response header of an inference that names its record: the receipt.
RECEIPT = "x-reef-agent-record-id"

__all__ = ["ARTIFACT_VERSION", "RECEIPT", "RECIPE", "SCENARIO"]

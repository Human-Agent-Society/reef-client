"""Check a report body against a scenario's ``report_schema`` before the client sends it.

The checker reads the subset of JSON Schema (draft 2020-12) that Reef's ``report_schema`` uses, and names the field
that Reef would refuse in Reef's own words. It is no general JSON Schema validator.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from reef_client.errors import ReportCheckError

#: The words of each JSON Schema type in an error message.
SCHEMA_TYPE_WORDS = {
    "object": "an object",
    "array": "an array",
    "string": "a string",
    "number": "a number",
    "integer": "an integer",
    "boolean": "a boolean",
    "null": "null",
}


def schema_type_matches(value: Any, type_name: str) -> bool:
    """Whether ``value``, a decoded JSON value, has the JSON Schema type ``type_name``.

    A boolean is no number and no integer, and an integer is a number with an integral value, as Reef reads them.
    ``OverflowError`` for the type ``integer`` and an integer that no float holds, such as ``10**309``.
    """
    if type_name == "object":
        return isinstance(value, Mapping)
    if type_name == "array":
        return isinstance(value, (list, tuple))
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "null":
        return value is None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if type_name == "number":
        return True
    if type_name == "integer":
        # ``OverflowError`` for an integer that no float holds: Reef refuses such a number, and reads this error
        # to do so (``check_schema_value``).
        return float(value).is_integer()
    raise ValueError(f"report_schema names the unknown type {type_name!r}")


def first_required_path(schema: Mapping[str, Any], path: str) -> str:
    """The path of the first field that a missing value at ``path`` lacks, as Reef names it.

    A missing ``metadata`` whose schema requires ``passed`` gives ``metadata.passed``.
    """
    required = schema.get("required") or []
    if not required:
        return path
    name = required[0]
    return first_required_path((schema.get("properties") or {}).get(name) or {}, f"{path}.{name}")


def check_schema_value(value: Any, schema: Mapping[str, Any], path: str) -> None:
    """Raise ``ReportCheckError`` naming ``path`` when ``value`` does not match ``schema``.

    ``schema`` is a JSON Schema (draft 2020-12) of the subset that Reef's ``report_schema`` uses: ``type`` (one name
    or a list), ``properties``, ``required``, ``additionalProperties`` (a boolean or a schema), ``items`` and
    ``anyOf``. Other keywords, such as ``default`` and ``title``, check nothing. ``path`` is empty for the report.

    ``OverflowError`` when a field that the schema calls an integer holds an integer that no float holds. Reef
    catches it and refuses the report, so it stays the error of this function: ``ReefClient.check_report`` raises
    ``ReportCheckError`` for it, in Reef's words.
    """
    label = path or "the report"
    if "anyOf" in schema:
        refusals = []
        for option in schema["anyOf"]:
            try:
                check_schema_value(value, option, path)
            except ReportCheckError as exc:
                refusals.append(str(exc))
            else:
                break
        else:
            lead = "no component accepts this report" if not path else f"{path} matches no allowed schema"
            raise ReportCheckError(f"{lead}: {'; '.join(refusals)}")
    if "type" in schema:
        type_names = [schema["type"]] if isinstance(schema["type"], str) else list(schema["type"])
        if not any(schema_type_matches(value, type_name) for type_name in type_names):
            words = " or ".join(SCHEMA_TYPE_WORDS[type_name] for type_name in type_names)
            raise ReportCheckError(f"{label} must be {words}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ReportCheckError(f"{label} must be finite")
    if isinstance(value, Mapping):
        properties = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in value:
                field_path = f"{path}.{name}" if path else name
                raise ReportCheckError(f"{first_required_path(properties.get(name) or {}, field_path)} is required")
        extra_schema = schema.get("additionalProperties", True)
        for name, item in value.items():
            field_path = f"{path}.{name}" if path else str(name)
            if name in properties:
                check_schema_value(item, properties[name], field_path)
            elif extra_schema is False:
                raise ReportCheckError(f"{field_path} is not allowed")
            elif isinstance(extra_schema, Mapping):
                check_schema_value(item, extra_schema, field_path)
    if isinstance(value, (list, tuple)) and isinstance(schema.get("items"), Mapping):
        for index, item in enumerate(value):
            check_schema_value(item, schema["items"], f"{label}[{index}]")


__all__ = ["SCHEMA_TYPE_WORDS", "check_schema_value", "first_required_path", "schema_type_matches"]

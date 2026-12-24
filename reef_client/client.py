"""Stdlib-only client that external harnesses can copy or import."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

#: The text body ``"<code>: <message>"`` of some refusals. Each code of Reef in this form has two or more words, so a
#: message that starts with one word and a colon, such as ``"tree: ..."``, names no code.
CODED_TEXT = re.compile(r"([a-z][a-z0-9]*(?:_[a-z0-9]+)+): (.*)", re.DOTALL)


class ReefClientError(RuntimeError):
    """The service answered with a status of 400 or more.

    Values: ``status`` is the HTTP status and ``body`` the body as text. ``content_type`` is the bare mime type
    (parameters like charset stripped), mirroring aiohttp's ``.content_type``, or None when the answer names none.

    ``code`` is the machine-readable name of the refusal, such as ``model_not_ready``, or None when the body names
    none. ``message`` is the text for a person: the message in the body, else the whole body. Act on ``code``, since
    the message can change. ``retryable`` says whether the same request can pass later unchanged, and ``request_id``
    is the ID that Reef logs with the refusal.

    Reef answers ``{"error": {"code", "message", "retryable", "details"}, "request_id"}``. ``retryable`` and
    ``request_id`` are None for the other bodies: those of the model routes and of an older Reef, which are plain text,
    ``"<code>: <message>"``, ``{"error": {"message", "code"}}``, ``{"error": {"type", "message"}}``, whose ``type`` is
    the ``code`` here, and ``{"error": "<message>"}``.
    """

    def __init__(self, status: int, body: str, content_type: str | None = None) -> None:
        super().__init__(f"Reef service returned {status}: {body[:400]}")
        self.status = status
        self.body = body
        self.content_type = content_type.split(";")[0].strip() if content_type else None
        self.code: str | None = None
        self.message = body
        self.retryable: bool | None = None
        self.request_id: str | None = None
        self._read_body()

    def _read_body(self) -> None:
        """Set ``code``, ``message``, ``retryable`` and ``request_id`` from ``body``."""
        try:
            answer = json.loads(self.body)
        except ValueError:
            coded = CODED_TEXT.fullmatch(self.body)
            if coded is not None:
                self.code, self.message = coded.groups()
            return
        error = answer.get("error") if isinstance(answer, dict) else None
        if isinstance(error, str):
            self.message = error
        if not isinstance(error, dict):
            return
        # A model provider can give a null or numeric code beside its type.
        self.code = next((name for name in (error.get("code"), error.get("type")) if isinstance(name, str)), None)
        if isinstance(error.get("message"), str):
            self.message = error["message"]
        if isinstance(error.get("retryable"), bool):
            self.retryable = error["retryable"]
        if isinstance(answer.get("request_id"), str):
            self.request_id = answer["request_id"]


class ReportCheckError(ReefClientError):
    """A report that the scenario's ``report_schema`` refuses, found before the client sends it.

    ``status`` is 400, the status of the same refusal from Reef, so one ``except ReefClientError`` handles both.
    The message names the field path as Reef does, such as ``metadata.passed is required``.
    """

    def __init__(self, message: str) -> None:
        super().__init__(400, message, "text/plain")
        self.args = (message,)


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


class ReefClient:
    """A client of one Reef address.

    Values: ``service_url`` without a trailing slash, ``token`` (sent as a bearer token when set), ``timeout_s``
    for each request, and ``report_schemas``, the ``report_schema`` of each scenario whose contract the client read:
    a JSON Schema, or ``None`` when the recipe declares no report type. A schema changes only when Reef restarts
    with another recipe, so the client keeps each one for its life; clear ``report_schemas`` to read them again.
    """

    def __init__(
        self,
        service_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.service_url = service_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s
        self.report_schemas: dict[str, dict[str, Any] | None] = {}

    # -- scenarios ---------------------------------------------------------------------------------------------------

    def create_scenario(
        self,
        name: str,
        *,
        owner: str | None = None,
        artifact_id: str | None = None,
        component: str | None = None,
        serves: bool = True,
    ) -> dict[str, Any]:
        """``POST /reef/scenarios``: create the scenario ``name``, or read it when it exists; Reef's answer,
        ``{scenario, owner, components}`` and ``artifact_id`` for one component.

        ``owner`` owns the scenario's data items (default: ``name``). ``artifact_id`` is an artifact item of the owner
        to start from, and ``component`` its component when the recipe has several. ``serves=False`` makes a scenario
        that trains but serves nothing. The body holds only the options given, so an older Reef takes a plain create.
        The route is idempotent: an existing scenario answers 200 with its current selections. A 409 is the service's
        scenario limit, not an existing scenario, so it raises.
        """
        options = {"owner": owner, "artifact_id": artifact_id, "component": component}
        payload: dict[str, Any] = {"name": name, **{key: value for key, value in options.items() if value is not None}}
        if not serves:
            payload["serves"] = False
        return self._post("/reef/scenarios", name, payload)

    def scenarios(self) -> list[dict[str, Any]]:
        """``GET /reef/scenarios``: one row per scenario, with ``scenario``, ``loaded`` and, when loaded, the active
        ``components``."""
        return list(self.get("/reef/scenarios")["scenarios"])

    def contract(self, scenario: str) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/contract``: what the recipe needs from clients.

        When the answer holds ``report_schema``, the client keeps it for ``check_report``.
        """
        answer = self.get(f"/reef/scenarios/{urllib.parse.quote(scenario, safe='')}/contract")
        if "report_schema" in answer:
            self.report_schemas[scenario] = answer["report_schema"]
        return answer

    def commits(
        self,
        scenario: str,
        *,
        after_commit_number: int | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/commits``: one page of the commit history, oldest first.

        The answer is ``{scenario, commits, next_after_commit_number}``. Each commit has ``commit_number``,
        ``operation`` (such as ``training``), ``activated``, ``components``, ``consumed_ids`` and ``metrics``.
        ``next_after_commit_number`` is the ``after_commit_number`` of the next page, or ``None`` on the last page.
        Reef's defaults apply to the arguments left out: 0, and 50 commits (at most 100).
        """
        query = {"after_commit_number": after_commit_number, "limit": limit}
        encoded = urllib.parse.urlencode({key: value for key, value in query.items() if value is not None})
        path = f"/reef/scenarios/{urllib.parse.quote(scenario, safe='')}/commits"
        return self.get(f"{path}?{encoded}" if encoded else path)

    def wait_for_commit(
        self,
        scenario: str,
        *,
        after_commit_number: int,
        timeout_s: float,
        poll_interval_s: float = 2.0,
        operation: str | None = "training",
        require_activated: bool = True,
    ) -> dict[str, Any]:
        """Wait for the first commit after ``after_commit_number`` that matches, and return it.

        By default a commit matches when training made it (``operation`` is ``"training"``) and it activated an
        artifact, so the scenario serves a new version. Training also commits steps that make no artifact, such as
        a submitted or failed job, and activation rules can keep a new artifact from serving; those commits do not
        match. ``operation=None`` matches every operation, and ``require_activated=False`` also matches commits that
        activated nothing.

        The client reads every page of commits each ``poll_interval_s`` seconds. It raises ``TimeoutError`` when no
        commit matches within ``timeout_s`` seconds, and ``ReefClientError`` when Reef refuses a read.
        """
        if after_commit_number < 0 or timeout_s < 0 or poll_interval_s <= 0:
            raise ValueError("after_commit_number and timeout_s must be non-negative and poll_interval_s positive")
        deadline = time.monotonic() + timeout_s
        cursor: int | None = after_commit_number
        last_seen: dict[str, Any] | None = None
        while True:
            # A commit never changes, so the next poll reads only the commits after the last one seen.
            while cursor is not None:
                page = self.commits(scenario, after_commit_number=cursor, limit=100)
                for commit in page["commits"]:
                    if (operation is None or commit["operation"] == operation) and (
                        commit["activated"] or not require_activated
                    ):
                        return commit
                    last_seen = commit
                cursor = page["next_after_commit_number"]
            cursor = after_commit_number if last_seen is None else last_seen["commit_number"]
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                wanted = " ".join(
                    word for word in ("activated" if require_activated else "", operation, "commit") if word
                )
                seen = (
                    "no commit came"
                    if last_seen is None
                    else f"the last was commit {last_seen['commit_number']}: {last_seen['operation']}, "
                    f"{'activated' if last_seen['activated'] else 'not activated'}"
                )
                raise TimeoutError(
                    f"scenario {scenario!r} made no {wanted} after commit {after_commit_number} within "
                    f"{timeout_s:g} s; {seen}"
                )
            time.sleep(min(poll_interval_s, remaining_s))

    def inference_status(self, scenario: str, *, model: str | None = None) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/inference/status``: the startup state of a served artifact.

        ``model`` is ``active`` (Reef's default), or a served artifact ID or alias. The answer has ``artifact_id``,
        ``state`` (``pending``, ``starting``, ``ready`` or ``failed``), ``error`` and the engine's state. The read
        starts nothing. In a split deployment only the inference service answers this route, so point the client at
        the inference service there; a one-process Reef answers it at its own URL.
        """
        path = f"/reef/scenarios/{urllib.parse.quote(scenario, safe='')}/inference/status"
        return self.get(path if model is None else f"{path}?{urllib.parse.urlencode({'model': model})}")

    def wait_for_inference(
        self,
        scenario: str,
        *,
        timeout_s: float,
        poll_interval_s: float = 1.0,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Wait until ``inference_status`` says ``ready``, and return that status.

        Point the client at the URL that answers ``inference_status``: the inference service in a split deployment.
        It raises ``RuntimeError`` with Reef's ``error`` when the start failed, ``TimeoutError`` when the artifact is
        not ready within ``timeout_s`` seconds, and ``ReefClientError`` when Reef refuses the read, such as 404 for an
        unknown scenario.
        """
        if timeout_s < 0 or poll_interval_s <= 0:
            raise ValueError("timeout_s must be non-negative and poll_interval_s positive")
        deadline = time.monotonic() + timeout_s
        while True:
            status = self.inference_status(scenario, model=model)
            if status["state"] == "ready":
                return status
            if status["state"] == "failed":
                raise RuntimeError(f"inference of scenario {scenario!r} failed to start: {status.get('error')}")
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                raise TimeoutError(
                    f"inference of scenario {scenario!r} is still {status['state']} after {timeout_s:g} s; "
                    "read the Reef logs"
                )
            time.sleep(min(poll_interval_s, remaining_s))

    def check_report(self, scenario: str, payload: Mapping[str, Any]) -> None:
        """Check the report body ``payload`` against the scenario's ``report_schema``; ``ReportCheckError`` names
        the first field that Reef would refuse.

        The first check of a scenario reads its contract; later checks use the kept schema. A recipe without a
        report type gives no schema, and every payload passes. ``RuntimeError`` when the contract holds no
        ``report_schema``: that Reef is older than report schemas.
        """
        if scenario not in self.report_schemas and "report_schema" not in self.contract(scenario):
            raise RuntimeError(
                f"Reef at {self.service_url} gives no report_schema in the contract of {scenario!r}: "
                "it is older than report checks, so report with check=False"
            )
        schema = self.report_schemas[scenario]
        if schema is not None:
            check_schema_value(payload, schema, "")

    # -- the protocol ------------------------------------------------------------------------------------------------

    def inference(
        self,
        scenario: str,
        path: str,
        payload: Mapping[str, Any],
        *,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        return self._post(
            path,
            scenario,
            payload,
            recipe=recipe,
            artifact_version=artifact_version,
            extra_headers=extra_headers,
        )

    def inference_with_record(
        self,
        scenario: str,
        path: str,
        payload: Mapping[str, Any],
        *,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], str]:
        body, headers = self.post(
            path,
            scenario,
            payload,
            recipe=recipe,
            artifact_version=artifact_version,
            extra_headers=extra_headers,
        )
        agent_record_id = headers.get("x-reef-agent-record-id")
        if not agent_record_id:
            raise ReefClientError(502, "inference response is missing x-reef-agent-record-id")
        return body, agent_record_id

    def report(
        self,
        scenario: str,
        payload: Mapping[str, Any] | Any,
        *,
        references: Sequence[str] | None = None,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        check: bool = False,
    ) -> dict[str, Any]:
        """POST a report: a plain wire dict, or a typed report instance.

        A payload that is not a mapping is serialized through its
        ``to_dict(references=...)`` method, such as a recipe's report type
        (a subclass of ``reef.core.reports.ReportBase``), so the report body is
        built and validated by the contract's own code before the request
        leaves the process. ``references`` are the inference
        ``x-reef-agent-record-id`` receipts this report grades; with a plain
        dict they merge into the payload (the dict's own ``references`` key
        wins). ``check=True`` runs ``check_report`` on the body first, so a
        body that Reef would refuse raises ``ReportCheckError`` and is not
        sent.
        """
        if not isinstance(payload, Mapping):
            payload = payload.to_dict(references=tuple(references or ()))
        elif references is not None:
            payload = {"references": list(references), **payload}
        if check:
            self.check_report(scenario, payload)
        return self._post(
            "/reef/report",
            scenario,
            payload,
            recipe=recipe,
            artifact_version=artifact_version,
            extra_headers=extra_headers,
        )

    def wait_ready(self, *, timeout_s: float = 600.0, interval_s: float = 5.0) -> None:
        """Return once ``GET /healthz`` answers; raise ``TimeoutError`` after ``timeout_s``.

        A service that refuses the connection or answers an error is still
        starting (its engines load before ``/healthz`` answers), so both wait.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.get("/healthz")
                return
            except (ReefClientError, OSError) as exc:
                if time.monotonic() + interval_s > deadline:
                    raise TimeoutError(f"{self.service_url} did not answer /healthz in {timeout_s} s") from exc
            time.sleep(interval_s)

    def record(self, scenario: str, record_id: str) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/records/{record_id}``: one record
        with its ``payload``, such as the inference that a receipt names. A
        record whose body expired raises ``ReefClientError`` with status 404."""
        quoted = urllib.parse.quote(scenario, safe=""), urllib.parse.quote(record_id, safe="")
        return self.get("/reef/scenarios/{}/records/{}".format(*quoted))

    def post(
        self,
        path: str,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, str]]:
        """POST an arbitrary protocol path; return (parsed body, response headers).

        This is the low-level entry point behind ``inference``/``report``,
        exposed for callers that need the response headers (e.g. a
        forwarding proxy capturing the ``x-reef-agent-record-id`` receipt, where
        a missing receipt is tolerated rather than an error) or that mirror
        upstream behavior. Response header names are lowercased.
        """
        return self._post_with_headers(
            path,
            scenario,
            payload,
            recipe=recipe,
            artifact_version=artifact_version,
            extra_headers=extra_headers,
        )

    def get(
        self,
        path: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """GET an arbitrary protocol path and return the parsed JSON body.

        Read-side counterpart of ``post`` (e.g.
        ``/reef/scenarios/{scenario}/versions``). On HTTP errors the raised
        ``ReefClientError`` carries ``.status`` and ``.code``, so callers can
        distinguish a not-yet-created scenario (404) from a failed probe.
        """
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        covered = {name.lower() for name in headers}
        headers.update({name: value for name, value in (extra_headers or {}).items() if name.lower() not in covered})
        request = urllib.request.Request(f"{self.service_url}{path}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = response.read().decode()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise ReefClientError(exc.code, body, exc.headers.get("Content-Type")) from exc
        return json.loads(body) if body else {}

    def _post(
        self,
        path: str,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        body, _ = self._post_with_headers(
            path,
            scenario,
            payload,
            recipe=recipe,
            artifact_version=artifact_version,
            extra_headers=extra_headers,
        )
        return body

    def _post_with_headers(
        self,
        path: str,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, str]]:
        # Explicit arguments own the protocol headers; extra_headers only fill
        # in what the arguments do not cover (scenario/recipe overrides must
        # therefore be resolved by the caller before dispatch).
        headers = {
            "Content-Type": "application/json",
            "x-reef-scenario": scenario,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if recipe:
            headers["x-reef-recipe"] = recipe
        if artifact_version:
            headers["x-reef-artifact-version"] = artifact_version
        covered = {name.lower() for name in headers}
        headers.update({name: value for name, value in (extra_headers or {}).items() if name.lower() not in covered})
        request = urllib.request.Request(
            f"{self.service_url}{path}",
            data=json.dumps(dict(payload)).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = response.read().decode()
                response_headers = dict(getattr(response, "headers", {}).items())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise ReefClientError(exc.code, body, exc.headers.get("Content-Type")) from exc
        return (json.loads(body) if body else {}), {key.lower(): value for key, value in response_headers.items()}

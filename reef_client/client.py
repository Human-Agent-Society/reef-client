"""Stdlib-only client that external harnesses can copy or import."""

from __future__ import annotations

import sys
from functools import partial
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from reef_client._http import (
    OUTAGE_S,
    Patience,
    bearer,
    json_answer,
    merged_headers,
    open_answer,
    quote,
    send,
    with_query,
)
from reef_client.headers import ARTIFACT_VERSION, RECEIPT, RECIPE, call_headers, scenario_header
from reef_client.errors import CODED_TEXT, ReefClientError, ReportCheckError

if TYPE_CHECKING:
    from reef_client.inference_stream import InferenceStream

from reef_client.report_schema import (
    SCHEMA_TYPE_WORDS,
    check_schema_value,
    first_required_path,
    schema_type_matches,
)

#: The header of an inference answer that names its record, the receipt that a report references.
RECEIPT_HEADER = RECEIPT


def scenario_path(scenario: str, below: str = "") -> str:
    """The path of the routes of ``scenario``, or of ``below`` it."""
    return f"/reef/scenarios/{quote(scenario)}{below}"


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
        model: str | None = None,
    ) -> dict[str, Any]:
        """``POST /reef/scenarios``: create the scenario ``name``, or read it when it exists; Reef's answer,
        ``{scenario, owner, components}`` and ``artifact_id`` for one component.

        ``owner`` owns the scenario's data items (default: ``name``). ``artifact_id`` is an artifact item of the owner
        to start from, and ``component`` its component when the recipe has several. ``model`` is the model that the
        scenario serves: a Reef in front of a provider, such as ``reef serve --provider openai``, creates no scenario
        without ``model`` or ``artifact_id``, and a scenario keeps its model. ``serves=False`` makes a scenario
        that trains but serves nothing. The body holds only the options given, so an older Reef takes a plain create.
        The route is idempotent: an existing scenario answers 200 with its current selections. A 409 is the service's
        scenario limit, not an existing scenario, so it raises.
        """
        options = {"owner": owner, "artifact_id": artifact_id, "component": component, "model": model}
        payload: dict[str, Any] = {"name": name, **{key: value for key, value in options.items() if value is not None}}
        if not serves:
            payload["serves"] = False
        return self.post("/reef/scenarios", name, payload)[0]

    def scenarios(self) -> list[dict[str, Any]]:
        """``GET /reef/scenarios``: one row per scenario, with ``scenario``, ``loaded`` and, when loaded, the active
        ``components``."""
        return list(self.get("/reef/scenarios")["scenarios"])

    def contract(self, scenario: str) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/contract``: what the recipe needs from clients.

        When the answer holds ``report_schema``, the client keeps it for ``check_report``.
        """
        answer = self.get(scenario_path(scenario, "/contract"))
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
        path = scenario_path(scenario, "/commits")
        return self.get(with_query(path, after_commit_number=after_commit_number, limit=limit))

    def wait_for_commit(
        self,
        scenario: str,
        *,
        after_commit_number: int,
        timeout_s: float,
        poll_interval_s: float = 2.0,
        operation: str | None = "training",
        require_activated: bool = True,
        outage_s: float = OUTAGE_S,
    ) -> dict[str, Any]:
        """Wait for the first commit after ``after_commit_number`` that matches, and return it.

        By default a commit matches when training made it (``operation`` is ``"training"``) and it activated an
        artifact, so the scenario serves a new version. Training also commits steps that make no artifact, such as
        a submitted or failed job, and activation rules can keep a new artifact from serving; those commits do not
        match. ``operation=None`` matches every operation, and ``require_activated=False`` also matches commits that
        activated nothing.

        The client reads every page of commits each ``poll_interval_s`` seconds. It raises ``TimeoutError`` when no
        commit matches within ``timeout_s`` seconds, and ``ReefClientError`` when Reef refuses a read.

        Once a read was answered, the wait sits out reads that fail in a way that can pass: a connection that fails,
        or an answer such as 502 or 503 while Reef restarts (``reef_client.errors.is_transient``). It raises the
        failure when the reads have failed for ``outage_s`` seconds in a row, 600 by default; with 0 it raises the
        first one.
        """
        if after_commit_number < 0 or timeout_s < 0 or poll_interval_s <= 0:
            raise ValueError("after_commit_number and timeout_s must be non-negative and poll_interval_s positive")
        patience = Patience(outage_s)
        deadline = time.monotonic() + timeout_s
        cursor: int | None = after_commit_number
        last_seen: dict[str, Any] | None = None
        while True:
            # A commit never changes, so the next poll reads only the commits after the last one seen.
            while cursor is not None:
                page = patience.read(partial(self.commits, scenario, after_commit_number=cursor, limit=100))
                if page is None:
                    break  # no answer: the same page again after the pause
                for commit in page["commits"]:
                    if (operation is None or commit["operation"] == operation) and (
                        commit["activated"] or not require_activated
                    ):
                        return commit
                    last_seen = commit
                cursor = page["next_after_commit_number"]
            else:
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
                    f"{timeout_s:g} s; {seen}{patience.unanswered() if patience.error else ''}"
                ) from patience.error
            time.sleep(min(poll_interval_s, remaining_s))

    def inference_status(self, scenario: str, *, model: str | None = None) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/inference/status``: the startup state of a served artifact.

        ``model`` is ``active`` (Reef's default), or a served artifact ID or alias. The answer has ``artifact_id``,
        ``state`` (``pending``, ``starting``, ``ready`` or ``failed``), ``error`` and the engine's state. The read
        starts nothing. In a split deployment only the inference service answers this route, so point the client at
        the inference service there; a one-process Reef answers it at its own URL.
        """
        return self.get(with_query(scenario_path(scenario, "/inference/status"), model=model))

    def wait_for_inference(
        self,
        scenario: str,
        *,
        timeout_s: float,
        poll_interval_s: float = 1.0,
        model: str | None = None,
        outage_s: float = OUTAGE_S,
    ) -> dict[str, Any]:
        """Wait until ``inference_status`` says ``ready``, and return that status.

        Point the client at the URL that answers ``inference_status``: the inference service in a split deployment.
        It raises ``RuntimeError`` with Reef's ``error`` when the start failed, ``TimeoutError`` when the artifact is
        not ready within ``timeout_s`` seconds, and ``ReefClientError`` when Reef refuses the read, such as 404 for an
        unknown scenario. Like ``wait_for_commit``, it sits out reads that fail in a way that can pass, for
        ``outage_s`` seconds in a row, once a read was answered.
        """
        if timeout_s < 0 or poll_interval_s <= 0:
            raise ValueError("timeout_s must be non-negative and poll_interval_s positive")
        patience = Patience(outage_s)
        deadline = time.monotonic() + timeout_s
        state = ""
        while True:
            status = patience.read(partial(self.inference_status, scenario, model=model))
            if status is not None:
                state = status["state"]
                if state == "ready":
                    return status
                if state == "failed":
                    raise RuntimeError(f"inference of scenario {scenario!r} failed to start: {status.get('error')}")
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                raise TimeoutError(
                    f"inference of scenario {scenario!r} is still {state} after {timeout_s:g} s; "
                    f"read the Reef logs{patience.unanswered() if patience.error else ''}"
                ) from patience.error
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
            try:
                check_schema_value(payload, schema, "")
            except OverflowError:
                # Reef's own refusal of such a report, which names no field.
                raise ReportCheckError(
                    "a field that the schema calls an integer holds a number that is too large"
                ) from None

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
        session_key: str | None = None,
        parent: str | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """POST a model call on the route ``path``, such as ``/v1/chat/completions``, and return its answer.

        Three arguments say where the call stands, each as the header that Reef reads
        (``reef_client.headers.call_headers``). ``session_key`` names the conversation: Reef keeps the calls of one
        key on one artifact while the scenario splits its traffic. ``parent`` is the receipt of the call that this
        one follows, which Reef keeps in the record and uses to link the two. ``tags`` are names and values that
        Reef keeps in the record, under ``metadata.tags``, and does not read. Each wins over the same header in
        ``extra_headers``; ``ValueError`` for a value that no header carries.
        """
        extra_headers = with_call_headers(extra_headers, session_key, parent, tags)
        return self.post(
            path, scenario, payload, recipe=recipe, artifact_version=artifact_version, extra_headers=extra_headers
        )[0]

    def inference_with_record(
        self,
        scenario: str,
        path: str,
        payload: Mapping[str, Any],
        *,
        recipe: str | None = None,
        artifact_version: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        session_key: str | None = None,
        parent: str | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], str]:
        """``inference``, with the receipt of the call: the record ID that a report references.

        ``ReefClientError`` with status 502 when the answer names no receipt.
        """
        extra_headers = with_call_headers(extra_headers, session_key, parent, tags)
        body, headers = self.post(
            path, scenario, payload, recipe=recipe, artifact_version=artifact_version, extra_headers=extra_headers
        )
        agent_record_id = headers.get(RECEIPT_HEADER)
        if not agent_record_id:
            raise ReefClientError(502, f"inference response is missing {RECEIPT_HEADER}")
        return body, agent_record_id

    def inference_stream(
        self,
        scenario: str,
        path: str,
        payload: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
        session_key: str | None = None,
        parent: str | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> InferenceStream:
        """POST a model call on the route ``path`` as a stream, and return it once Reef has answered its head.

        The call goes out with ``"stream": true`` whatever ``payload`` says of it. Iterate the stream for its
        events; it then has the whole answer as ``completion`` and the receipt as ``agent_record_id``::

            with reef.inference_stream(scenario, "/v1/chat/completions", payload) as stream:
                for chunk in stream:
                    ...
            reef.report(scenario, {...}, references=[stream.agent_record_id])

        A chat stream names its usage only when the payload asks for it (``stream_options``,
        ``include_usage``). ``ReefClientError`` when Reef refuses the call, here, or when an event of the stream
        says that it failed, in the iteration. ``reef_client.inference_stream.InferenceStream`` has the rest.
        ``session_key``, ``parent`` and ``tags`` are those of ``inference``.
        """
        extra_headers = with_call_headers(extra_headers, session_key, parent, tags)
        from reef_client.inference_stream import InferenceStream  # here, so a client that never streams loads no fold

        sent = {"Content-Type": "application/json", **scenario_header(scenario), **bearer(self.token)}
        response, headers = open_answer(
            "POST",
            f"{self.service_url}{path}",
            headers=merged_headers(sent, extra_headers),
            body={**payload, "stream": True},
            timeout_s=self.timeout_s,
        )
        return InferenceStream(response, headers)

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
        return self.post(
            "/reef/report",
            scenario,
            payload,
            recipe=recipe,
            artifact_version=artifact_version,
            extra_headers=extra_headers,
        )[0]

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
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0:
                    raise TimeoutError(f"{self.service_url} did not answer /healthz in {timeout_s:g} s") from exc
            # The last wait ends at the deadline, so a service that comes up late in ``timeout_s`` is still found.
            time.sleep(min(interval_s, remaining_s))

    def record(self, scenario: str, record_id: str) -> dict[str, Any]:
        """``GET /reef/scenarios/{scenario}/records/{record_id}``: one record
        with its ``payload``, such as the inference that a receipt names. A
        record whose body expired raises ``ReefClientError`` with status 404."""
        return self.get(scenario_path(scenario, f"/records/{quote(record_id)}"))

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

        Explicit arguments own the protocol headers; ``extra_headers`` only fill in what the arguments do not
        cover, so a caller resolves a scenario override before the call.

        ``recipe`` and ``artifact_version`` are deprecated. They send ``x-reef-recipe`` and
        ``x-reef-artifact-version``, which a current Reef does not read: the call is answered as if they were
        not given, also when they name what does not exist. The scenario names the recipe, and the ``model`` of a
        model call names the artifact that answers (an artifact ID or alias, or ``active``). The headers still
        go out, for a Reef that read them, and a ``DeprecationWarning`` says so.
        """
        for name, value, instead in (
            ("recipe", recipe, "the scenario names the recipe"),
            ("artifact_version", artifact_version, "name the artifact in the model of the request"),
        ):
            if value:
                warn_ignored(name, instead)
        sent = {"Content-Type": "application/json", **scenario_header(scenario), **bearer(self.token)}
        if recipe:
            sent[RECIPE] = recipe
        if artifact_version:
            sent[ARTIFACT_VERSION] = artifact_version
        body, response_headers = send(
            "POST",
            f"{self.service_url}{path}",
            headers=merged_headers(sent, extra_headers),
            body=payload,
            timeout_s=self.timeout_s,
        )
        return json_answer(body), response_headers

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
        headers = merged_headers(bearer(self.token), extra_headers)
        body, _ = send("GET", f"{self.service_url}{path}", headers=headers, timeout_s=self.timeout_s)
        return json_answer(body)


def with_call_headers(
    extra_headers: Mapping[str, str] | None,
    session_key: str | None,
    parent: str | None,
    tags: Mapping[str, str] | None,
) -> Mapping[str, str] | None:
    """``extra_headers`` with the headers of the three arguments of a model call, which win over the same header
    there; ``extra_headers`` itself when the call names none of the three."""
    named = call_headers(session_key=session_key, parent=parent, tags=tags)
    return merged_headers(named, extra_headers) if named else extra_headers


def warn_ignored(name: str, instead: str) -> None:
    """Warn the caller of this module that a current Reef ignores its argument ``name``, at the caller's own line."""
    depth = 2
    # The call can come through ``inference`` or ``report``: the line to name is the first outside this module.
    while sys._getframe(depth).f_code.co_filename == __file__ and sys._getframe(depth).f_back is not None:
        depth += 1
    warnings.warn(
        f"a current Reef ignores {name}: {instead}. The argument still sends its header, for an older Reef.",
        DeprecationWarning,
        stacklevel=depth + 1,
    )


__all__ = [
    "CODED_TEXT",
    "RECEIPT_HEADER",
    "SCHEMA_TYPE_WORDS",
    "ReefClient",
    "ReefClientError",
    "ReportCheckError",
    "check_schema_value",
    "first_required_path",
    "schema_type_matches",
]

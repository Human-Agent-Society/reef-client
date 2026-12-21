"""The helper of a recipe's scripts: read the round, take actions through Reef's recipe API, and decide the round.

A recipe directory (RFC #2370 of Reef) runs in rounds. Each round runs two scripts in a container of the recipe's
image: ``src``, which makes the round's candidates, and the optional tests, which decide whether one serves. Reef
gives each script four environment variables:

- ``REEF_RECIPE_API_URL``: the base URL of the round routes of the run's scenario
  (``.../reef/scenarios/{scenario}/rounds/v1``);
- ``REEF_RECIPE_TOKEN``: the round token of the script, which opens only this round of this run;
- ``REEF_ROUND_FILE``: the path of ``round.json``, the round's context (``RoundContext``);
- ``REEF_RECIPE_DIR``: the recipe directory in the container.

``Reef.from_env()`` reads them. A ``src`` script reads records, registers a trajectory set of the ones it picks,
trains on it and proposes the new artifact; either script sets when the next round opens or finishes the run; the
tests decide (``Reef.decide``). Each action takes a ``key``: the same key with the same request finds what the
first call wrote, also in a later attempt or round, so a script that runs again repeats its calls safely.

The module is standard library only, like the rest of ``reef_client``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef_client.client import ReefClientError

#: Where Harbor reads the verdict of the tests.
VERIFIER_LOGS = Path("/logs/verifier")
#: The most records of one page of the records route.
RECORD_PAGE = 100


@dataclass(frozen=True)
class RoundSummary:
    """One decided round as a later round reads it in ``round.json``.

    Values: ``round`` is the round's number; ``outcome`` is ``served`` (a candidate serves), ``kept`` (the serving
    artifact stays) or ``failed``. ``candidates`` are the artifacts that ``src`` proposed; ``served_artifact`` is the
    one that serves after the round, or None. ``feedback`` is what the tests told later rounds. ``metrics`` and
    ``reason`` are the tests' numbers and words: only the tests see them, so they are empty and None for ``src``.
    """

    round: int
    outcome: str
    candidates: tuple[str, ...] = ()
    served_artifact: str | None = None
    feedback: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str | None = None

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> RoundSummary:
        return cls(
            round=int(value["round"]),
            outcome=str(value["outcome"]),
            candidates=tuple(value.get("candidates", ())),
            served_artifact=value.get("served_artifact"),
            feedback=dict(value.get("feedback") or {}),
            metrics=dict(value.get("metrics") or {}),
            reason=value.get("reason"),
        )


@dataclass(frozen=True)
class RoundContext:
    """The context of the round, from ``round.json``.

    Values: ``recipe_name`` and ``recipe_version`` name the recipe. ``round`` counts from 0 and ``attempt`` from 1: a
    round that stopped with an error runs again as its next attempt. ``start_artifact`` is the artifact that the
    round starts from and ``serving_artifact`` the one that serves; each is None while the runtime has none.
    ``config`` is the recipe's ``config`` with the run's overrides. ``budget`` is the budget's limits and use, as
    ``round.json`` holds them. ``history`` holds each earlier decided round, oldest first.
    """

    recipe_name: str
    recipe_version: str
    round: int
    attempt: int
    start_artifact: str | None
    serving_artifact: str | None
    config: dict[str, Any]
    budget: dict[str, Any]
    history: tuple[RoundSummary, ...]

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> RoundContext:
        recipe = value["recipe"]
        return cls(
            recipe_name=str(recipe["name"]),
            recipe_version=str(recipe["version"]),
            round=int(value["round"]),
            attempt=int(value["attempt"]),
            start_artifact=value.get("start_artifact"),
            serving_artifact=value.get("serving_artifact"),
            config=dict(value.get("config") or {}),
            budget=dict(value.get("budget") or {}),
            history=tuple(RoundSummary.from_json(item) for item in value.get("history", ())),
        )


#: What a record of ``register_set`` may name for each of its trajectories besides its ID.
RECORD_CHOICES = ("group", "teacher", "teachers", "weight", "reward")


@dataclass(frozen=True)
class TrajectorySet:
    """A trajectory set that ``register_set`` wrote: its ``name``, which ``train`` takes, the number of records it
    named, the number of trajectories it holds, and ``skipped``, the records that gave no trajectory: a record that
    Reef no longer keeps, or a report that the report type or the samples class refuses."""

    name: str
    records: int
    trajectory_count: int
    skipped: tuple[str, ...] = ()


@dataclass(frozen=True)
class Training:
    """Where the training of a ``train`` action stands.

    Values: ``key`` is the action's key and ``request_id`` the training request that it filed. ``state`` is
    ``queued`` before the request has a job, ``running`` while the job runs, ``finished`` once Reef committed the
    job's end, and ``failed`` when the request or its job failed; ``error`` says why. ``job_id`` is the job, or None
    before it has one. ``artifact_id`` is the artifact of the job's newest committed checkpoint: once ``finished``,
    the candidate to propose, or None for a job that saved none.
    """

    key: str
    request_id: str
    state: str
    job_id: str | None = None
    artifact_id: str | None = None
    error: str | None = None

    @property
    def ended(self) -> bool:
        """Whether the training ended, in success or failure."""
        return self.state in ("finished", "failed")

    @classmethod
    def from_json(cls, key: str, value: Mapping[str, Any]) -> Training:
        return cls(
            key=key,
            request_id=str(value["request_id"]),
            state=str(value["state"]),
            job_id=value.get("job_id"),
            artifact_id=value.get("artifact_id"),
            error=value.get("error"),
        )


class ScriptState:
    """The state of one script of the run (``src`` or ``tests``), which outlives the round: JSON values by key.

    A key is 1 to 128 letters, digits, ``.``, ``_`` or ``-``, starting with a letter or digit. ``src`` reads and
    writes its own state; the tests read it, and read and write theirs, which ``src`` cannot see.
    """

    def __init__(self, reef: Reef, owner: str) -> None:
        self.reef = reef
        self.owner = owner

    def get(self, key: str, default: Any = None) -> Any:
        """The value of ``key``, or ``default`` when the state holds none."""
        value = self.reef.request("GET", f"/state/{self.owner}/{quote(key)}")["value"]
        return default if value is None else value

    def set(self, key: str, value: Any) -> None:
        """Keep ``value``, any JSON value of at most 1 MiB, under ``key``; None removes the key."""
        self.reef.request("PUT", f"/state/{self.owner}/{quote(key)}", {"value": value})

    def update(self, **values: Any) -> None:
        """``set`` each keyword."""
        for key, value in values.items():
            self.set(key, value)

    def delete(self, key: str) -> None:
        """Remove ``key``; a key that the state does not hold changes nothing."""
        self.reef.request("DELETE", f"/state/{self.owner}/{quote(key)}")

    def keys(self) -> list[str]:
        """The keys of the state, in increasing order."""
        return list(self.reef.request("GET", f"/state/{self.owner}")["keys"])


class Reef:
    """A script's view of its round and of Reef's recipe API.

    Values: ``api_url`` is the base URL of the round routes; ``token`` the script's round token; ``round_file`` the
    path of ``round.json``; ``timeout_s`` the seconds that one HTTP call may take. ``Reef.from_env`` builds it from
    the environment that Reef gives each script.
    """

    def __init__(self, api_url: str, token: str, round_file: str | Path, *, timeout_s: float = 60.0) -> None:
        self.api_url = api_url.rstrip("/")
        self.token = token
        self.round_file = Path(round_file)
        self.timeout_s = timeout_s
        self._round: RoundContext | None = None

    @classmethod
    def from_env(cls, *, timeout_s: float = 60.0) -> Reef:
        """The helper of the running script, from ``REEF_RECIPE_API_URL``, ``REEF_RECIPE_TOKEN`` and
        ``REEF_ROUND_FILE``; ``RuntimeError`` naming a variable that is not set."""
        missing = [
            name
            for name in ("REEF_RECIPE_API_URL", "REEF_RECIPE_TOKEN", "REEF_ROUND_FILE")
            if not os.environ.get(name)
        ]
        if missing:
            raise RuntimeError(f"a recipe script runs with {', '.join(missing)} set: Reef sets them in each round")
        return cls(
            os.environ["REEF_RECIPE_API_URL"],
            os.environ["REEF_RECIPE_TOKEN"],
            os.environ["REEF_ROUND_FILE"],
            timeout_s=timeout_s,
        )

    @property
    def round(self) -> RoundContext:
        """The round's context, read from ``round.json`` once."""
        if self._round is None:
            self._round = RoundContext.from_json(json.loads(self.round_file.read_text(encoding="utf-8")))
        return self._round

    @property
    def config(self) -> dict[str, Any]:
        """The recipe's ``config`` with the run's overrides."""
        return self.round.config

    @property
    def state(self) -> ScriptState:
        """The state of ``src``."""
        return ScriptState(self, "src")

    @property
    def tests_state(self) -> ScriptState:
        """The state of the tests; only the tests read it."""
        return ScriptState(self, "tests")

    def round_record(self) -> dict[str, Any]:
        """The round as Reef keeps it: its stage, its candidates, its resume condition and finish reason."""
        return self.request("GET", "/round")

    def records(self, *, after_sequence: int = 0, request_type: str | None = None) -> Iterator[dict[str, Any]]:
        """Each record of the scenario after ``after_sequence``, oldest first, optionally of one ``request_type``
        (``inference`` or ``report``). Each has its ``sequence``, ``agent_record_id``, ``request_type``,
        ``created_at``, ``references``, ``artifact_id`` and, for a report, ``score``; ``record`` reads its payload."""
        after: int | None = after_sequence
        while after is not None:
            query = {"after_sequence": after, "limit": RECORD_PAGE, "request_type": request_type}
            page = self.request(
                "GET", "/records?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
            )
            yield from page["records"]
            after = page.get("next_after_sequence")

    def record(self, record_id: str) -> dict[str, Any]:
        """The record ``record_id`` with its ``payload``."""
        return self.request("GET", f"/records/{quote(record_id)}")

    def register_set(
        self,
        records: Sequence[str | Mapping[str, Any]],
        *,
        key: str,
        title: str | None = None,
        samples: str | None = None,
        samples_config: Mapping[str, Any] | None = None,
        report: str | None = None,
    ) -> TrajectorySet:
        """Write the trajectories of ``records`` (record IDs, or records as ``records`` gives them) as a new trajectory
        set. A report gives the trajectory of each call that it references, with its score as the reward.

        A record given as a mapping may also name, for each of its trajectories: ``group``, its group, such as the
        comparison set of a grouped algorithm; ``teacher``, the request that a distillation teacher reads before the
        student's reply (``{"messages": [...], "tools": [...], "max_prompt_tokens": 0, "max_tokens": 0}``, only
        ``messages`` required); ``teachers``, a list of teacher candidates for a teacher that reads one of several
        prompts, each ``{"hint": ..., "messages": [...] or None, ...}``; ``weight``, the sample's weight in a
        distillation loss; and ``reward``, the trajectory's reward in place of a report's score, such as a score that
        the script judged itself. For example
        ``{**row, "teacher": {"messages": messages}, "weight": 1.0}`` for a row of ``records``.

        With ``samples``, a built-in samples class of Reef, such as ``reef.plugins.samples:DemonstrationSamples``,
        makes the samples of each report, with ``samples_config`` as its settings and ``report`` as the report type,
        such as ``reef.plugins.samples:TeacherContextReport``: every record is then a report.
        """
        listed: list[str | dict[str, Any]] = []
        for item in records:
            if isinstance(item, str):
                listed.append(item)
                continue
            chosen = {name: item[name] for name in RECORD_CHOICES if item.get(name) is not None}
            listed.append(
                {"record": str(item["agent_record_id"]), **chosen} if chosen else str(item["agent_record_id"])
            )
        body: dict[str, Any] = {"key": key, "records": listed}
        if title is not None:
            body["title"] = title
        if samples is not None:
            body["samples"] = {"class": samples, "config": dict(samples_config or {})}
            if report is not None:
                body["samples"]["report"] = report
        elif samples_config is not None or report is not None:
            raise ValueError("samples_config and report go with samples")
        made = self.request("POST", "/sets", body)
        return TrajectorySet(
            str(made["set"]),
            int(made["records"]),
            int(made["trajectory_count"]),
            tuple(made.get("skipped", ())),
        )

    def train(
        self,
        *,
        key: str,
        sets: Sequence[str | TrajectorySet | Mapping[str, Any]],
        objective: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        train_from: str | None = None,
        text: str | None = None,
    ) -> Training:
        """Start a training job on ``sets`` (set names, ``TrajectorySet`` values or ``{benchmark}`` selectors) with
        the built-in ``objective`` and the job ``parameters``, from ``train_from`` or the training start. It answers
        at once; ``training`` and ``wait`` read where the job stands."""
        selectors = [
            {"name": item}
            if isinstance(item, str)
            else {"name": item.name}
            if isinstance(item, TrajectorySet)
            else dict(item)
            for item in sets
        ]
        body: dict[str, Any] = {"key": key, "sets": selectors}
        for name, value in (
            ("objective", objective),
            ("parameters", parameters),
            ("train_from", train_from),
            ("text", text),
        ):
            if value is not None:
                body[name] = dict(value) if isinstance(value, Mapping) else value
        self.request("POST", "/train", body)
        return self.training(key)

    def training(self, key: str) -> Training:
        """Where the training of the ``train`` action ``key`` stands."""
        return Training.from_json(key, self.request("GET", f"/train/{quote(key)}"))

    def wait(self, key: str, *, timeout_s: float | None = None, poll_s: float = 5.0) -> Training:
        """Read the training of ``key`` every ``poll_s`` seconds until it ended; ``TimeoutError`` after ``timeout_s``.
        A long job outlives a round: a script can instead end the round with ``resume_when(done=key)``."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while not (training := self.training(key)).ended:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"the training {key!r} is {training.state} after {timeout_s} s")
            time.sleep(poll_s)
        return training

    def propose(self, artifact_id: str) -> dict[str, Any]:
        """Propose ``artifact_id`` as a candidate of the round (``src`` only). Without tests, the last candidate
        serves; with tests, the one that they activate."""
        return self.request("POST", "/propose", {"artifact_id": artifact_id})

    def resume_when(
        self,
        *,
        new_records: int | None = None,
        at: float | None = None,
        done: str | None = None,
        after_sequence: int | None = None,
        request_type: str | None = None,
    ) -> None:
        """Open the next round only once ``new_records`` records came, at the Unix time ``at``, or once the training
        of the ``train`` key ``done`` ended. Give exactly one.

        ``new_records`` counts the records after ``after_sequence``, such as the script's own cursor in its state, or
        after the scenario's newest record now. With ``request_type``, such as ``"report"``, only the records of that
        type that the scenario keeps count. A cursor makes the condition exact: a round that read some reports and
        waits for the rest names the sequence of the last report it used.
        """
        given = {
            name: value
            for name, value in (("new_records", new_records), ("at", at), ("done", done))
            if value is not None
        }
        if len(given) != 1:
            raise ValueError("resume_when takes exactly one of new_records, at and done")
        if new_records is None and (after_sequence is not None or request_type is not None):
            raise ValueError("after_sequence and request_type go with new_records")
        if after_sequence is not None:
            given["after_sequence"] = after_sequence
        if request_type is not None:
            given["request_type"] = request_type
        self.request("POST", "/resume", given)

    def finish(self, reason: str) -> None:
        """End the run once this round is decided, with ``reason``."""
        self.request("POST", "/finish", {"reason": reason})

    def decide(
        self,
        *,
        activate: str | None,
        reason: str,
        reward: float = 0.0,
        metrics: Mapping[str, float] | None = None,
        feedback: Mapping[str, Any] | None = None,
        logs_dir: str | Path = VERIFIER_LOGS,
    ) -> None:
        """End the tests with their decision: write ``reward.json`` (``reward`` and ``metrics``) and
        ``decision.json`` (``activate``, ``reason`` and ``feedback``) into Harbor's verifier logs.

        ``activate`` is the candidate that serves, which ``src`` must have proposed, or None to keep the serving
        artifact. ``feedback`` is the only part that ``src`` of a later round sees.
        """
        directory = Path(logs_dir)
        directory.mkdir(parents=True, exist_ok=True)
        numbers = {"reward": float(reward), **{name: float(value) for name, value in (metrics or {}).items()}}
        (directory / "reward.json").write_text(json.dumps(numbers), encoding="utf-8")
        decision = {"activate": activate, "reason": reason, "feedback": dict(feedback or {})}
        (directory / "decision.json").write_text(json.dumps(decision), encoding="utf-8")

    def request(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Call the round route ``path`` with the round token; ``ReefClientError`` for an answer of 400 or more."""
        headers = {"Authorization": f"Bearer {self.token}"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(dict(body)).encode()
        request = urllib.request.Request(f"{self.api_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                answer = response.read().decode()
        except urllib.error.HTTPError as exc:
            raise ReefClientError(
                exc.code, exc.read().decode(errors="replace"), exc.headers.get("Content-Type")
            ) from exc
        return json.loads(answer) if answer else {}


def quote(value: str) -> str:
    """``value`` as one path segment."""
    return urllib.parse.quote(value, safe="")


__all__ = ["Reef", "RoundContext", "RoundSummary", "ScriptState", "Training", "TrajectorySet"]

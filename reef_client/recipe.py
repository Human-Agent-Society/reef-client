"""The helper of a recipe's scripts: read the round, take actions through Reef's recipe API, and decide the round.

A recipe directory (RFC #2370 of Reef) runs in rounds. Each round runs two scripts in a container of the recipe's
image: ``src``, which makes the round's candidates, and the optional tests, which decide whether one serves. Reef
gives each script four environment variables:

- ``REEF_RECIPE_API_URL``: the base URL of the round routes of the run's scenario
  (``.../reef/scenarios/{scenario}/rounds/v1``);
- ``REEF_RECIPE_TOKEN``: the round token of the script, which opens only this round of this run;
- ``REEF_ROUND_FILE``: the path of ``round.json``, the round's context (``RoundContext``);
- ``REEF_RECIPE_DIR``: the recipe directory in the container.

``src`` also gets ``REEF_MODEL_GATEWAY_URL`` when the scenario serves a model: the base URL of the calls to it
(``Reef.model_url``).

``Reef.from_env()`` reads them. A ``src`` script reads records, registers a trajectory set of the ones it picks, or the
tasks that it made, trains on it and proposes the new artifact, or imports edited files of a harness as one; either
script evaluates an artifact, and sets when the next round opens or finishes the run; the tests decide
(``Reef.decide``). Each action takes a ``key``: the same key with the same request finds what the first call wrote, also
in a later attempt or round, so a script that runs again repeats its calls safely.

The module is standard library only, like the rest of ``reef_client``.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import shutil
import stat
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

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
    one that serves after the round, or None when the outcome is not ``served``. ``feedback`` is what the tests told
    later rounds. ``metrics`` and ``reason`` are the tests' numbers and words. Only the tests see them: for ``src``,
    ``metrics`` is empty and ``reason`` None. For a round without tests, ``reason`` is empty.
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
    round that stopped with an error runs again as its next attempt. ``start_artifact`` is the training start when the
    attempt opened: the newest trained artifact, also when it does not serve, or the one that an operator chose with
    ``train-from``. ``training_start`` is the same value under
    a clearer name. ``serving_artifact`` is the artifact that served then. Each is None while the runtime has none.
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

    @property
    def training_start(self) -> str | None:
        """The artifact that training started from by default when the attempt opened, or None while the runtime had
        none: the value of ``start_artifact``. A job that finished in this attempt does not change it."""
        return self.start_artifact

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


#: What a record of ``register_set`` may name besides its ID.
RECORD_CHOICES = ("calls", "group", "teacher", "teachers", "weight", "reward")


@dataclass(frozen=True)
class TrajectorySet:
    """A trajectory set that ``register_set`` wrote: its ``name``, which ``train`` takes, the number of records it
    named, the number of trajectories it holds, and ``skipped``, the records that gave no trajectory: a record that
    Reef no longer keeps, or one of whose calls it no longer keeps."""

    name: str
    records: int
    trajectory_count: int
    skipped: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskSet:
    """A benchmark that ``register_tasks`` wrote: its ``name``, which ``tasks`` reads and ``train`` and ``evaluate``
    take, and the item ID of each of its tasks, by the name of the task's directory, or by the ID for a task that was
    given by its ID."""

    name: str
    tasks: dict[str, str]


@dataclass(frozen=True)
class ArtifactTree:
    """The files of a harness artifact, and what an edit of them needs to know.

    Values: ``files`` maps the path of each file to its text. ``adapter`` is the name of the deployment's harness
    adapter. ``parts`` maps the name of each part that a tree of the adapter takes, such as ``rules``, to its ``path``,
    ``format``, ``renders``, ``holds`` and ``review``; a round cannot propose a change of a part whose ``review`` is
    true. ``config_targets`` lists the names that ``{name}`` takes in the path of the ``config`` part.
    """

    artifact_id: str
    files: dict[str, str]
    adapter: str
    parts: dict[str, dict[str, Any]]
    config_targets: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> ArtifactTree:
        return cls(
            artifact_id=str(value["artifact_id"]),
            files=dict(value["files"]),
            adapter=str(value["adapter"]),
            parts=dict(value["parts"]),
            config_targets=tuple(value.get("config_targets", ())),
        )


@dataclass(frozen=True)
class Training:
    """Where the training of a ``train`` action stands.

    Values: ``key`` is the action's key and ``request_id`` the training request that it filed. ``state`` is
    ``queued`` before the request has a job, ``running`` while the job runs, ``finished`` once Reef committed the
    job's end, and ``failed`` when the request or its job failed; ``error`` says why. ``job_id`` is the job, or None
    before it has one. ``artifact_id`` is the artifact of the job's newest committed checkpoint: once ``finished``,
    the candidate to propose, or None for a job that saved none. ``metrics`` is what the backend reported for the whole
    job once it ended, such as ``rollout_rewards``, the rewards of each task's rollouts; None before, and for a request
    that failed without a job.
    """

    key: str
    request_id: str
    state: str
    job_id: str | None = None
    artifact_id: str | None = None
    error: str | None = None
    metrics: dict[str, Any] | None = None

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
            metrics=value.get("metrics"),
        )


@dataclass(frozen=True)
class Evaluation:
    """Where an evaluation of the round's scripts stands.

    Values: ``key`` is the ``evaluate`` key and ``script`` the script that started it, or None for the one that reads.
    ``evaluation_id`` is its ID in the scenario. ``state`` is ``queued``, ``running``, ``finished`` or ``failed``;
    ``error`` says why it failed. ``mean_score`` is the mean of the rollouts that have a score: None until the evaluation finished, and
    when every rollout failed. ``model_artifact_id`` is the artifact with the weights that answer the evaluation, and
    ``model`` the name of the served model that it calls. ``model_artifact_id`` is None for a provider's model, both are
    None for ``oracle`` and ``nop``, and an older Reef gives neither. The same weights can get another name when an
    engine starts again. ``tasks`` reads the tasks through ``reef``.
    """

    reef: Reef = field(repr=False, compare=False)
    key: str
    evaluation_id: str
    state: str
    error: str | None = None
    mean_score: float | None = None
    script: str | None = None
    model: str | None = None
    model_artifact_id: str | None = None

    @property
    def ended(self) -> bool:
        """Whether the evaluation ended, in success or failure."""
        return self.state in ("finished", "failed")

    @cached_property
    def tasks(self) -> tuple[dict[str, Any], ...]:
        """Every task, in order: its item ID ``task``, its ``task_index`` and its ``rollouts``, each with ``repeat``,
        ``state`` (``waiting``, ``running``, ``scored`` or ``failed``), ``score``, ``rewards`` and ``error``. ``score``
        is None unless the rollout is ``scored``, and ``error`` None unless it ``failed``. ``rewards`` is None unless it
        is ``scored``, and also for a scored one whose rewards Reef no longer keeps. Read once, page by page, when a
        script first asks for them: those of a running evaluation can be newer than ``state``."""
        tasks: list[dict[str, Any]] = []
        after: int | None = 0
        while after is not None:
            page = self.reef.request("GET", evaluation_path(self.key, script=self.script, after=after))
            tasks.extend(page["tasks"])
            after = page["next"]
        return tuple(tasks)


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
    path of ``round.json``; ``model_url`` the base URL of the calls to the model that the scenario serves, or None;
    ``timeout_s`` the seconds that one HTTP call may take. ``Reef.from_env`` builds it from the environment that Reef
    gives each script.

    ``src`` calls the served model with an OpenAI client at ``model_url + "/v1"``, or an Anthropic client at
    ``model_url``, with ``model_token`` as the key and ``active`` as the model. Reef keeps no record of these calls, and
    they do not stream. ``model_url`` is None when the scenario serves no model, and in the tests.
    """

    def __init__(
        self,
        api_url: str,
        token: str,
        round_file: str | Path,
        *,
        model_url: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.token = token
        self.round_file = Path(round_file)
        self.model_url = model_url.rstrip("/") if model_url else None
        self.timeout_s = timeout_s
        self._round: RoundContext | None = None

    @classmethod
    def from_env(cls, *, timeout_s: float = 60.0) -> Reef:
        """The helper of the running script, from ``REEF_RECIPE_API_URL``, ``REEF_RECIPE_TOKEN`` and
        ``REEF_ROUND_FILE``, and ``REEF_MODEL_GATEWAY_URL`` when Reef sets it; ``RuntimeError`` naming one of the first
        three that is not set."""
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
            model_url=os.environ.get("REEF_MODEL_GATEWAY_URL"),
            timeout_s=timeout_s,
        )

    @property
    def model_token(self) -> str | None:
        """The key of the calls to ``model_url``, which is the round token; None without a ``model_url``."""
        return None if self.model_url is None else self.token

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
        """The round as Reef keeps it: ``round``, ``attempt``, ``stage`` (``src``, ``tests`` or ``decided``),
        ``start_artifact`` and ``serving_artifact`` (as in ``RoundContext``), ``candidates``, ``resume`` and
        ``finish_reason``. ``resume``, the condition of the next round, is None until a script calls ``resume_when``, and
        ``finish_reason`` None until one calls ``finish``."""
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
        """The record ``record_id`` with its ``payload``; an inference record also with its ``call``, the messages and
        the reply as a chat template reads them, and its ``trajectory``, the calls of the conversation that it ends.
        ``call`` is None when the record's response is no reply. Each call of ``trajectory`` is ``{record, artifact_id,
        kept}``: ``kept`` is False and ``artifact_id`` None for one that the scenario no longer keeps."""
        return self.request("GET", f"/records/{quote(record_id)}")

    def register_set(
        self,
        records: Sequence[str | Mapping[str, Any]],
        *,
        key: str,
        title: str | None = None,
    ) -> TrajectorySet:
        """Write the trajectories of ``records`` (record IDs, or records as ``records`` gives them) as a new trajectory
        set. A report gives the trajectory of each call that it references, with its score as the reward.

        A record given as a mapping may also name ``calls``, for a report: a list of the IDs of inference records. The
        report then gives one trajectory of exactly these calls, in this order. Each reply trains, except one that ended
        abnormally, such as at the token limit.

        It may also name, for each of its trajectories: ``group``, its group, such as the comparison set of a grouped
        algorithm; ``teacher``, the request that a distillation teacher reads before the student's reply (``{"messages":
        [...], "tools": [...], "max_prompt_tokens": 0, "max_tokens": 0}``, only ``messages`` required, None for a
        teacher that reads the student's own sequence); ``teachers``, a list of teacher candidates for a teacher that
        reads one of several prompts, each ``{"hint": ..., "messages": [...] or None, ...}``; ``weight``, the sample's
        weight in a distillation loss; and ``reward``, the trajectory's reward in place of a report's score, such as a
        score that the script judged itself. For example ``{**row, "teacher": {"messages": messages}, "weight": 1.0}``
        for a row of ``records``, whose other fields stay unsent. In a record that the script writes itself, with an
        ``agent_record_id`` and no ``sequence``, any other key raises ``ValueError``.
        """
        listed: list[str | dict[str, Any]] = []
        for item in records:
            if isinstance(item, str):
                listed.append(item)
                continue
            unknown = sorted(set(item) - {"agent_record_id", *RECORD_CHOICES})
            if unknown and "sequence" not in item:
                # Not a record as Reef gives it, which has a sequence: the script wrote each key.
                raise ValueError(f"a record of register_set names {', '.join(RECORD_CHOICES)}, not {', '.join(unknown)}")
            chosen = {name: item[name] for name in RECORD_CHOICES if item.get(name) is not None}
            listed.append(
                {"record": str(item["agent_record_id"]), **chosen} if chosen else str(item["agent_record_id"])
            )
        body: dict[str, Any] = {"key": key, "records": listed}
        if title is not None:
            body["title"] = title
        return trajectory_set_of(self.request("POST", "/sets", body))

    def registered_set(self, key: str) -> TrajectorySet | None:
        """The set that ``register_set`` wrote with ``key`` in this run, or None when it wrote none.

        It needs no record. A script that writes its records from others, such as teacher requests, keeps the key in its
        state before it calls ``register_set``: an attempt after a stop then finds the set here, also when the scenario
        no longer keeps the records."""
        try:
            return trajectory_set_of(self.request("GET", f"/sets/{quote(key)}"))
        except ReefClientError as exc:
            if exc.status == 404:
                return None
            raise

    def register_tasks(
        self,
        *,
        key: str,
        directories: Sequence[str | Path] | None = None,
        tasks: Sequence[str] | None = None,
        split: str | None = None,
        title: str | None = None,
    ) -> TaskSet:
        """Write tasks as a new benchmark of the scenario's owner (``src`` only): give one of ``directories`` and
        ``tasks``.

        ``directories`` are Harbor task directories, each a new task with the name of its directory; ``ValueError`` for
        two of one name, and for a directory that holds a link or a special file. The same files are the same request,
        whenever they were written. ``tasks`` are the item IDs of tasks that exist, such as those of another
        ``TaskSet``.

        With ``split``, ``train`` or ``eval``, the scenario uses the tasks in it, and ``train`` then takes a benchmark
        of the ``train`` split. Without one, nothing trains on them or evaluates with them: a script can register its
        candidates first, and then the accepted ones by ID with a split, under another key.
        """
        if (directories is None) == (tasks is None):
            raise ValueError("register_tasks takes directories or tasks, one of the two")
        if isinstance(directories, (str, Path)) or isinstance(tasks, str):
            raise ValueError("directories and tasks are lists")
        body: dict[str, Any] = {"key": key}
        if directories is not None:
            body["archive"] = base64.b64encode(pack_tasks(directories)).decode("ascii")
        if tasks is not None:
            body["tasks"] = list(tasks)
        if split is not None:
            body["split"] = split
        if title is not None:
            body["title"] = title
        made = self.request("POST", "/tasks", body)
        return TaskSet(str(made["set"]), dict(made["tasks"]))

    def tasks(self, benchmark: str) -> Iterator[dict[str, Any]]:
        """Each task of ``benchmark``, a benchmark that the scenario uses or that the run registered: its ``id``, its
        ``name`` and its ``splits``, the splits in which the scenario uses it."""
        after: int | None = 0
        while after is not None:
            query = urllib.parse.urlencode({"benchmark": benchmark, "after": after})
            page = self.request("GET", f"/tasks?{query}")
            yield from page["tasks"]
            after = page.get("next")

    def download_task(self, item_id: str, target: str | Path) -> Path:
        """Write the files of the task ``item_id`` into the directory ``target``, below a directory of the task's name,
        and return that directory. ``src`` reads the tasks that the run made and those that the scenario only trains
        on; the tests read each task that the scenario uses. ``target`` is made when it does not exist;
        ``FileExistsError`` when it holds the task's name already."""
        return unpack_task(self.fetch("GET", f"/tasks/{quote(item_id)}/archive"), Path(target))

    def train(
        self,
        *,
        key: str,
        sets: Sequence[str | TrajectorySet | TaskSet | Mapping[str, Any]],
        objective: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        train_from: str | None = None,
        text: str | None = None,
    ) -> Training:
        """Start a training job on ``sets`` (set names, ``TrajectorySet`` and ``TaskSet`` values or ``{benchmark}``
        selectors) with the built-in ``objective`` and the job ``parameters``, from ``train_from`` or the training
        start. It answers at once; ``training`` and ``wait`` read where the job stands."""
        selectors = [
            {"name": item}
            if isinstance(item, str)
            else {"name": item.name}
            if isinstance(item, TrajectorySet)
            else {"benchmark": item.name}
            if isinstance(item, TaskSet)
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
        A long job outlives a round: a script can instead end the round with ``resume_when(done=key)``.
        ``wait_evaluation`` waits for an evaluation, which may have the same key."""
        return wait_until_ended(lambda: self.training(key), f"the training {key!r}", timeout_s, poll_s)

    def evaluate(
        self,
        *,
        key: str,
        artifact_id: str | None = None,
        component: str | None = None,
        harness: str | None = None,
        harness_kwargs: Mapping[str, Any] | None = None,
        model: str | None = None,
        benchmark: str | TaskSet | None = None,
        collection: str | None = None,
        task_names: Sequence[str] | None = None,
        rollouts_per_task: int = 1,
        max_concurrent_rollouts: int | None = None,
        max_failed_fraction: float | None = None,
    ) -> Evaluation:
        """Start an evaluation and return it at once; ``evaluation`` and ``wait_evaluation`` read where it stands. It
        never activates an artifact: only the round's decision does.

        ``harness`` names the agent: ``terminus-2``, or ``oracle`` or ``nop``, which check the tasks and need no
        artifact. ``harness_kwargs`` sets the options of ``terminus-2``, those of Reef's page on evaluations and no
        others: ``max_turns``, ``temperature``, ``max_reply_tokens``, ``enable_thinking``, ``enable_summarize`` and
        ``score_full_context``. ``terminus-2`` runs on the model of ``artifact_id``, or without one on the
        model that the scenario serves (``model="active"``). A harness artifact takes ``model="active"`` in place of
        ``harness``. ``benchmark`` names the tasks, or is a
        ``TaskSet``; ``task_names`` picks some of them by item ID. ``src`` must name a benchmark, and reach each task of
        it: no held-out one. The tests may also name a ``collection``, or nothing for the scenario's ``eval`` split.

        The keys of ``src`` and of the tests are separate, and also those of ``train``.
        """
        agent: dict[str, Any] | None = None if harness is None else {"name": harness}
        if harness_kwargs is not None:
            if agent is None:
                raise ValueError("harness_kwargs goes with harness")
            agent["kwargs"] = dict(harness_kwargs)
        body: dict[str, Any] = {"key": key, "rollouts_per_task": rollouts_per_task}
        for name, value in (
            ("artifact_id", artifact_id),
            ("component", component),
            ("harness", agent),
            ("model", model),
            ("benchmark", benchmark.name if isinstance(benchmark, TaskSet) else benchmark),
            ("collection", collection),
            ("task_names", None if task_names is None else list(task_names)),
            ("max_concurrent_rollouts", max_concurrent_rollouts),
            ("max_failed_fraction", max_failed_fraction),
        ):
            if value is not None:
                body[name] = value
        self.request("POST", "/evaluations", body)
        return self.evaluation(key)

    def evaluation(self, key: str, *, script: str | None = None) -> Evaluation:
        """Where the evaluation of the ``evaluate`` action ``key`` stands. ``script`` is the script that started it, by
        default the one that asks: the tests also read those of ``src``. One small request reads the state, however
        many tasks there are, so a script may poll it; ``Evaluation.tasks`` reads the tasks and their rollouts."""
        value = self.request("GET", evaluation_path(key, script=script, limit=1))
        return Evaluation(
            self,
            key,
            evaluation_id=str(value["evaluation_id"]),
            state=str(value["state"]),
            error=value["error"],
            mean_score=value["mean_score"],
            script=script,
            model=value.get("model"),
            model_artifact_id=value.get("model_artifact_id"),
        )

    def wait_evaluation(
        self, key: str, *, script: str | None = None, timeout_s: float | None = None, poll_s: float = 5.0
    ) -> Evaluation:
        """``wait`` for the evaluation of ``key``, which ``script`` started."""
        return wait_until_ended(
            lambda: self.evaluation(key, script=script), f"the evaluation {key!r}", timeout_s, poll_s
        )

    def evaluation_rollout(
        self, key: str, task_index: int, repeat: int, *, script: str | None = None, messages: bool = False
    ) -> dict[str, Any]:
        """One rollout of the evaluation ``key``, by its task's ``task_index`` and its ``repeat``: its fields of
        ``Evaluation.tasks`` with ``task`` and ``task_index``; ``reply``, the agent's last reply with text, or None; and
        ``verifier_calls``, each ``{label, reply}``, the model calls that the task's verifier wrote to
        ``/logs/verifier/judge/calls.jsonl``, where a label or a reply can be None. The texts can arrive some seconds
        after the rollout ended.

        With ``messages=True``, also ``messages``, the conversation of the agent's last answered call, oldest message
        first and its reply last, or None without such a call; and ``messages_left_out``, the number of the oldest
        messages that Reef left out of a long one. A Reef older than this option (Reef PR #2642) gives neither key."""
        path = evaluation_path(
            key, f"/rollouts/{task_index}/{repeat}", script=script, messages="true" if messages else None
        )
        return self.request("GET", path)

    def artifact_tree(self, artifact_id: str) -> ArtifactTree:
        """The files of the harness artifact ``artifact_id``, such as the round's ``serving_artifact``."""
        return ArtifactTree.from_json(self.request("GET", f"/artifacts/{quote(artifact_id)}/tree"))

    def import_artifact(self, files: Mapping[str, str], *, key: str, parent_artifact_id: str) -> str:
        """Store ``files``, the text of each file of a whole harness tree by its path, as a new artifact, and return its
        ID (``src`` only). ``parent_artifact_id`` is the artifact that the files were edited from: a file of it that
        ``files`` leaves out is not in the new one. The artifact serves only when the round proposes it and is decided
        for it. An attempt that runs again may write other files, such as a model's reply: put the round's ``attempt``
        in ``key``, or keep the files in the state first."""
        body = {"key": key, "files": dict(files), "parent_artifact_id": parent_artifact_id}
        return str(self.request("POST", "/artifacts", body)["artifact_id"])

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
        """Open the next round only once ``new_records`` records came, at the Unix time ``at``, or once ``done`` ended.
        Give exactly one.

        ``done`` is the key of a ``train`` action, or of an evaluation that this script started. When both have the key,
        the round waits for both.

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
        """Call the round route ``path`` with the round token and return its JSON answer; ``ReefClientError`` for an
        answer of 400 or more."""
        answer = self.fetch(method, path, body)
        return json.loads(answer) if answer else {}

    def fetch(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> bytes:
        """``request`` for a route whose answer is not JSON: the bytes of the answer."""
        headers = {"Authorization": f"Bearer {self.token}"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(dict(body)).encode()
        request = urllib.request.Request(f"{self.api_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise ReefClientError(
                exc.code, exc.read().decode(errors="replace"), exc.headers.get("Content-Type")
            ) from exc


def quote(value: str) -> str:
    """``value`` as one path segment."""
    return urllib.parse.quote(value, safe="")


def trajectory_set_of(made: Mapping[str, Any]) -> TrajectorySet:
    """The set of a round route's answer ``{set, records, trajectory_count, skipped}``."""
    return TrajectorySet(
        str(made["set"]),
        int(made["records"]),
        int(made["trajectory_count"]),
        tuple(made.get("skipped", ())),
    )


def evaluation_path(key: str, below: str = "", **query: str | int | None) -> str:
    """The path of the evaluation ``key``, or of ``below`` it, with each value of ``query`` that is not None."""
    given = urllib.parse.urlencode({name: value for name, value in query.items() if value is not None})
    return f"/evaluations/{quote(key)}{below}" + (f"?{given}" if given else "")


#: What ``wait_until_ended`` reads.
Started = TypeVar("Started", Training, Evaluation)


def wait_until_ended(read: Callable[[], Started], name: str, timeout_s: float | None, poll_s: float) -> Started:
    """``read`` every ``poll_s`` seconds until what it reads ended; ``TimeoutError`` with ``name`` after
    ``timeout_s``."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while not (value := read()).ended:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"{name} is {value.state} after {timeout_s} s")
        time.sleep(poll_s)
    return value


def pack_tasks(directories: Sequence[str | Path]) -> bytes:
    """The tar.gz of the task ``directories``, each below its name: its regular files, with their executable flags, and
    its directories. The same files always give the same bytes. ``ValueError`` for two directories of one name, and
    for a link or a special file."""
    # The absolute path names a directory given as "." too, and keeps the name of one given as a link.
    roots = {Path(os.path.abspath(directory)).name: Path(directory) for directory in directories}
    if len(roots) != len(directories):
        raise ValueError("two task directories have the same name")
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w") as tar,
    ):
        for name, root in sorted(roots.items()):
            if not name or not root.is_dir():
                raise ValueError(f"{root} is not a task directory")
            tar.addfile(directory_entry(name))
            for path in sorted(root.rglob("*")):
                arcname = f"{name}/{path.relative_to(root).as_posix()}"
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    tar.addfile(directory_entry(arcname))
                elif stat.S_ISREG(mode):
                    # Not TarFile.add: it packs the second name of a hard-linked file as a link, which Reef refuses.
                    content = path.read_bytes()
                    entry = tarfile.TarInfo(arcname)
                    entry.size, entry.mode = len(content), 0o755 if mode & 0o111 else 0o644
                    tar.addfile(entry, io.BytesIO(content))
                else:
                    raise ValueError(f"{path} is a link or a special file: a task holds files and directories")
    return buffer.getvalue()


def directory_entry(name: str) -> tarfile.TarInfo:
    """The archive entry of the directory ``name``."""
    entry = tarfile.TarInfo(name)
    entry.type, entry.mode = tarfile.DIRTYPE, 0o755
    return entry


def unpack_task(archive: bytes, target: Path) -> Path:
    """Unpack ``archive``, a tar.gz of one directory, into the directory ``target`` and return the new directory.

    ``ValueError`` for an entry that is not a file or a directory, such as a link, for one with an absolute path or a
    ``..``, and for an archive of another number of top-level directories; ``FileExistsError`` when ``target`` holds the
    name already. Nothing is left in ``target`` then."""
    # Not extractall: its filter against such entries is missing in the first releases of Python 3.10 and 3.11.
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError(f"the archive entry {member.name!r} is not a relative path below the task")
            if not (member.isreg() or member.isdir()):
                raise ValueError(f"the archive entry {member.name!r} is not a file or a directory")
            if len(path.parts) == 1 and not member.isdir():
                raise ValueError(f"the archive entry {member.name!r} is a file outside the task")
        names = {PurePosixPath(member.name).parts[0] for member in members}
        if len(names) != 1:
            raise ValueError(f"the archive holds {len(names)} tasks, not one")
        directory = target / names.pop()
        target.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(directory):
            raise FileExistsError(f"{directory} exists already")
        # The directory appears with all its files or not at all.
        with tempfile.TemporaryDirectory(prefix=".reef-task-", dir=target) as work:
            for member in members:
                path = Path(work) / member.name
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                assert source is not None  # a regular file has content
                with source, path.open("wb") as copy:
                    shutil.copyfileobj(source, copy)
                if member.mode & 0o111:
                    path.chmod(path.stat().st_mode | 0o111)
            (Path(work) / directory.name).rename(directory)
    return directory


__all__ = [
    "ArtifactTree",
    "Evaluation",
    "Reef",
    "RoundContext",
    "RoundSummary",
    "ScriptState",
    "TaskSet",
    "Training",
    "TrajectorySet",
]

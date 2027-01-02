# reef_client

Stdlib-only client SDK for the [Reef](https://github.com/Human-Agent-Society/reef) protocol. `reef_client` is a client of
Reef's HTTP wire protocol, not of the `reef` package: it never imports `reef`
and has no dependencies, so external harnesses can install it or copy it into
environments that cannot take the `reef` wheel's dependencies.

The distribution is `reef-client` ([`pyproject.toml`](pyproject.toml)); the
import package is the inner [`reef_client/`](reef_client) directory:

- [`client.py`](reef_client/client.py) is `ReefClient`, the
  ask/observe/report loop every example shares (see the
  [Reef docs](https://github.com/Human-Agent-Society/reef/blob/main/docs/user-guide/connect-an-agent.rst#reef-client-python)),
  and the calls around it: `wait_ready` (until `/healthz` answers),
  `create_scenario` (idempotent: an existing scenario answers 200) and
  `record` (one record with its payload, such as the call a receipt names).
  Its errors are in [`errors.py`](reef_client/errors.py), the check of a
  report against the scenario's `report_schema` in
  [`report_schema.py`](reef_client/report_schema.py), and the one HTTP call
  that every client module sends in [`_http.py`](reef_client/_http.py).
  [`headers.py`](reef_client/headers.py) names Reef's own headers once.
  Importing the package loads no network module: `urllib.request` comes in
  with the first call that is sent. The package gives its own names when they
  are asked for, so importing one module, such as `reef_client.verifier`, loads
  that module and not the client.
  Each request names the package as its `User-Agent`
  (`reef-client/<version> Python/<x.y>`, `reef_client.__version__`), since a
  service in front of a Reef can refuse the default one of `urllib`.
- [`harness/`](reef_client/harness) syncs an agent's harness with Reef
  (`reef-client harness connect|run|sync|status|disconnect`): it runs the
  agent with the artifact Reef serves as a layer over the person's own
  configuration, which it never writes. `reef-client harness connect` sets a
  machine up in one command: it asks at most for the token and, when Reef
  serves several, the harness, and `--model` names the model of a scenario that is new; it installs the agent when it is missing, and
  makes the agent's own command run through Reef. The Reef deployment decides the agent (its `evolution.adapter`). Each run syncs before the agent starts. When the agent exits,
  a background process sends what the session changed in the layer, such as
  Claude Code's memory, so the terminal is back at once. While a training
  step runs, Reef refuses the send, and the change waits for the next `run`
  or `sync`. Each change is sent as made from the text that it started from, so
  an edit that is taken back after it was sent is taken back in Reef too. A second `connect` installs the head anew, and refuses while the
  install holds changes that no sync has sent. An install that is stopped is
  either not begun or completed by the next command, and an edit made while it
  runs stays. In a split deployment, give the harness service with
  `--harness-url` (or `REEF_HARNESS_URL`); `--reef` names control. The package
  has a module for each part: `layout` (where files live, the locks), `files`
  (the harness files of an install), `merge` (an edit on a text that no artifact holds),
  `agent` (find or install the agent),
  `shell` (the agent's command on `PATH`), `install` (`HarnessInstall`) and
  `cli` (the command).
- [`recipe.py`](reef_client/recipe.py) is the helper of a recipe's scripts
  (`from reef_client.recipe import Reef`): `Reef.from_env()` reads the round
  that Reef runs the script in, and its methods call the round routes with the
  round token: read the scenario's records, register some as a trajectory set
  and find it again by its key (`Reef.registered_set`), train on it, wait for the job and propose its artifact, register task
  directories as a benchmark and download a task (`Reef.register_tasks`,
  `Reef.download_task`), read the files of a harness artifact and import edited
  ones (`Reef.artifact_tree`, `Reef.import_artifact`), evaluate an artifact and
  read the scores and the replies of its rollouts (`Reef.evaluate`,
  `Reef.evaluation`, `Reef.evaluation_rollout`, with `messages=True` for the
  agent's conversation too), keep state across
  rounds, set when the next round opens or finish the run, and, in the tests,
  write the decision that Harbor reads (`Reef.decide`). `Reef.model_url` and
  `Reef.model_token` are the base URL and the key for a client that calls the
  model that the scenario serves. Install it in the
  recipe's image with `pip install reef-client`. The archives of task
  directories are in [`task_archive.py`](reef_client/task_archive.py).
- [`verifier.py`](reef_client/verifier.py) writes the model calls of a task's
  verifier, such as a judge's, where Reef reads them
  (`append_verifier_call`). It needs no other file of the package, so a task
  can copy it into its tests directory.
- [`skill.py`](reef_client/skill.py) fetches and syncs the scenario's served
  skill file (`fetch_skill`/`sync_skill`);
- [`provider_protocol.py`](reef_client/provider_protocol.py) holds the
  provider wire format that Reef applies too: the model-call routes, the
  provider headers, the SSE frame reader, and `StreamFold`, which turns a
  streamed Chat Completions, Responses or Anthropic Messages reply into the
  response the request returns without streaming, with Reef's receipt. It
  gives the names of [`sse_frames.py`](reef_client/sse_frames.py) (bytes to
  events) and [`stream_fold.py`](reef_client/stream_fold.py) (events to a
  response), which stand alone.
- [`sse.py`](reef_client/sse.py) converts between buffered chat completions
  and OpenAI-style SSE chunk streams in both directions
  (`synthesize_sse_events` / `SSEAccumulator`, which folds with `StreamFold`),
  and buffered Responses and Messages replies into the events of their
  protocols.
- [`serve.py`](reef_client/serve.py) is serve mode: a local sidecar that
  agents treat as their model endpoint (`reef-client serve`, or
  `python -m reef_client.serve`),
  owning session stamping, trajectory capture, receipt collection, and SSE
  passthrough/synthesis so reef-oblivious agents need no SDK. The module's
  own text lists its control endpoints (`reef-client serve --help`). With
  `--heartbeat SECONDS` a silent stream gets an SSE comment between its
  events, so a proxy that closes an idle connection keeps it open. The
  connection to the upstream is probed each minute while it is silent (TCP
  keepalive), so a NAT or a load balancer does not forget it while the model
  thinks, and each write to the agent leaves at once (`TCP_NODELAY`). It
  relays `HEAD` and `OPTIONS` too, a `HEAD` without a body. A client that
  takes none of its answer for `--send-timeout SECONDS` (60 by default) counts
  as gone: the call is still captured, and its thread is free. Told to stop
  with SIGTERM, as a container does it, it takes no new connection and
  answers the calls in progress before it ends, for `--stop-grace SECONDS`
  at most (30 by default). A call takes
  the upstream connection that the call before left open, so it pays no TCP
  or TLS handshake; a connection that has waited `--upstream-idle SECONDS`
  (30 by default, 0 for a connection per call) is closed, and a `POST` that
  a closing upstream may have taken is never sent twice. Its
  forwarding engine is [`relay.py`](reef_client/relay.py), which a server with
  its own routes uses alone (`Relay`, `Exchange`, and an `UpstreamPool` that
  its relays share to keep upstream connections), and its capture store is
  [`capture.py`](reef_client/capture.py). The store keeps the last 10,000
  calls; with `--capture-bytes BYTES` it also keeps no more than that many
  bytes of requests and responses, since an agent sends its whole
  conversation with every call. `GET /_captures` names the calls that a
  bound removed as `dropped`.

The client and skill helpers are re-exported at the package root:
`from reef_client import ReefClient, fetch_skill, sync_skill`. Import the
`sse`/`serve` submodules directly.

## Install

```bash
pip install reef-client
```

For development:

```bash
git clone https://github.com/Human-Agent-Society/reef-client && cd reef-client
uv pip install -e . --group dev  # or pip 25.1 or later: pip install -e . --group dev
ruff check . && ruff format --check . && mypy && pytest
```

The lint rules are those of Reef, which reads this repository as a submodule.

The package is standard library only — copying the inner `reef_client/`
directory into your harness works too.

## The scenario loop

```python
import os

from reef_client import ReefClient

scenario = "hello-reef"
reef = ReefClient("http://127.0.0.1:8900", token=os.environ.get("REEF_TOKEN"), timeout_s=300)
reef.create_scenario(scenario, model="gpt-4o-mini")  # the model that your Reef or its provider serves
reef.wait_for_inference(scenario, timeout_s=1800)
after_commit_number = 0  # a new scenario has no training commit yet
for step in range(3):
    request = {"model": "active", "messages": [{"role": "user", "content": "2+2?"}]}
    response, receipt = reef.inference_with_record(scenario, "/v1/chat/completions", request)
    score = float("4" in response["choices"][0]["message"]["content"])
    reef.report(scenario, {"score": score}, references=[receipt], check=True)
    commit = reef.wait_for_commit(scenario, after_commit_number=after_commit_number, timeout_s=3600)
    after_commit_number = commit["commit_number"]
```

- A scenario keeps the model that it was created with. A deployment that
  trains weights of one model of its own takes no other: leave `model` out
  there. In a model call, `active` is the version that the scenario serves.
- `wait_for_commit` returns the first commit after `after_commit_number`
  that training made and that activated an artifact, so the scenario serves
  a new version. `operation=None` and `require_activated=False` widen the
  match. It raises `TimeoutError` after `timeout_s`.
- The client keeps its connection to Reef for the next call, so a call
  after the first pays no TCP or TLS handshake. A connection that Reef
  closed while it waited is not used; a read that still meets one is sent
  again, and a call with a body (`report`, a model call) raises
  `urllib.error.URLError` and is never sent twice. A call through a proxy
  has a connection of its own, as before.
- A call without a whole answer raises `urllib.error.URLError`, an `OSError`:
  the connection failed, the answer was cut or did not come within
  `timeout_s`, or what answered is no HTTP server. Once the request is sent,
  the error is an instance of its own class too, such as `TimeoutError` or
  `http.client.IncompleteRead`.
- A wait sits out a Reef that restarts. Once one read was answered,
  `wait_for_commit`, `wait_for_inference` and the `wait` and
  `wait_evaluation` of a recipe script read on through a connection that
  fails and through an answer of 408, 429, 500, 502, 503 or 504, and raise
  that failure only when the reads have failed for `outage_s` seconds in a
  row (600 by default; `outage_s=0` raises the first). A failure that will
  not pass, such as 404, and a failure of the first read end the wait at once.
- `inference_stream(scenario, path, payload)` is the same call as a stream.
  Iterate it for the events as they arrive, each a JSON object of the
  route's protocol (Chat Completions, Responses or Anthropic Messages); the
  stream then has the whole answer as `completion`, the one that the call
  returns without streaming, and the receipt as `agent_record_id`. No
  provider SDK is needed. An event that says the stream failed raises
  `ReefClientError`. Use it in a `with` block, which closes the connection:

  ```python
  with reef.inference_stream(scenario, "/v1/chat/completions", request) as stream:
      for chunk in stream:
          for choice in chunk["choices"]:
              print(choice["delta"].get("content") or "", end="")
  reef.report(scenario, {"score": 1.0}, references=[stream.agent_record_id])
  ```
- A model call says where it stands with three arguments, which Reef
  reads as headers: `session_key` names its conversation, so its calls stay
  on one artifact while a scenario splits its traffic; `parent` is the
  receipt of the call it follows; and `tags` are names and values that Reef
  keeps in the record (`metadata.tags`), such as `tags={"client": "ada"}`.
- `report(..., check=True)` checks the body against the scenario's
  `report_schema` (`contract(scenario)`) before it sends it, and raises
  `ReportCheckError` (HTTP status 400) that names the field, such as
  `metadata.passed is required`.
- A refused call raises `ReefClientError`. Act on its `status` and `code`,
  such as `model_not_ready`; `message` is the text for a person. `retryable`
  says whether the same request can pass later, and `request_id` finds the
  refusal in the Reef logs. `code` is `None` when the answer names none, and
  `retryable` and `request_id` are `None` for a model route and an older Reef.
  `retry_after_s` is the wait that the answer's `Retry-After` asks for, or
  `None`.
- The client follows a redirect only for a read (`GET`) to the same scheme,
  host and port. Any other redirect raises `ReefClientError` with the address
  that was named: the token never goes to another host, and a `POST` is never
  sent again as a `GET`. Give the client the address that answers.
- In a split deployment, the model calls (`inference*`) and
  `wait_for_inference` go to the inference service, and the other calls,
  `report` included, go to control: use one client for each.

## Import existing records

Run the importer on the machine holding your data, pointing it at a running
Reef service that supports `POST /reef/records/batch`:

```bash
reef-client import records.jsonl --url https://reef.example.com --scenario my-agent
# Also works without a console-script installation:
python -m reef_client import records.jsonl --url https://reef.example.com --scenario my-agent
```

No `reef-infra`, training libraries, or third-party HTTP client is required.
Authentication is read from `REEF_TOKEN` when set. Without `--url`, the importer
uses the URL in `REEF_URL`.

Each UTF-8 JSONL line is an existing record envelope. IDs must stay stable and
reports must follow their referenced inferences:

```jsonl
{"agent_record_id":"sample-1","request_type":"inference","payload":{"messages":[{"role":"user","content":"2+2?"}],"response":{"choices":[{"message":{"role":"assistant","content":"4"}}]}}}
{"agent_record_id":"score-1","request_type":"report","payload":{"references":["sample-1"],"score":1}}
```

The selected server recipe determines which inference payload and feedback fields
it needs. The importer preserves IDs and payloads; it does not run inference or
convert arbitrary dataset schemas.

- Reads incrementally, limiting each request by `--batch-size` (default 128)
  and `--max-batch-bytes` (default 524288). Requests must stay below 10 MiB and
  contain at most 1000 records. Each source line must fit the byte limit. A Reef
  service older than Reef PR #846 accepts requests below 1 MiB only.
- Reuses the HTTP connection, goes through the proxy that the environment
  names, and retries transient failures with backoff (`--retries`, default 3),
  after the wait that Reef asks for, 60 seconds at most. It sends unchanged record IDs on retry.
- Saves acknowledged byte offsets to `FILE.reef-import.json`, or `--progress PATH`.
  Re-run the same command after interruption. A full bounded-memory checksum pass
  verifies the source on each invocation before seeking to saved progress.
- Binds the checkpoint to the file checksum, service URL and scenario, and locks
  it against concurrent importers. Keep the source immutable. Checkpoints contain
  no token or record payloads. POSIX file locking requires Linux/macOS.
- Stops on permanent failures without advancing the failed batch's checkpoint.
  Previously acknowledged batches remain stored. Lost responses can be retried
  safely because the server deduplicates stable record IDs.

Python callers can use `reef_client.record_import.import_records_file(Path(...),
url=..., scenario=...)`. It returns the cumulative number of acknowledged source
rows, including existing records; it does not count completed training samples.
After import, continue sending chat/report traffic to the same scenario.
Import completion means records were acknowledged, not that training has finished.

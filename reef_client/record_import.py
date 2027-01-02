"""Stream a records JSONL file into Reef with bounded batches and resume state."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO
from urllib.parse import SplitResult, urlsplit

from reef_client._http import json_answer, send
from reef_client.errors import ReefClientError, is_transient
from reef_client.headers import USER_AGENT, scenario_header

#: Reef's record import routes refuse a larger request body (1 MiB before Reef PR #846).
MAX_REQUEST_BYTES = 10 * 1024 * 1024


def record_batches(source: BinaryIO, *, batch_size: int, max_bytes: int) -> Iterator[tuple[bytes, int, int]]:
    """Yield encoded requests, end byte offsets and record counts, with at most one record of look-ahead."""
    prefix, suffix = b'{"records":[', b"]}"
    records: list[bytes] = []
    body_bytes = len(prefix) + len(suffix)
    end_offset = source.tell()
    while line := source.readline(max_bytes + 1):
        if len(line) > max_bytes:
            raise ValueError(f"JSONL record at byte {end_offset} exceeds the batch byte limit")
        if not line.strip():
            end_offset = source.tell()
            continue
        try:
            record = json.loads(line)
        except (ValueError, RecursionError) as exc:  # not JSON, not UTF-8, or nested too deep
            raise ValueError(f"invalid JSONL record at byte {end_offset}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"JSONL record at byte {end_offset} must be an object")
        missing = [name for name in ("agent_record_id", "request_type") if name not in record]
        if missing:
            raise ValueError(f"JSONL record at byte {end_offset} has no {' and no '.join(missing)}")
        try:
            encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError) as exc:  # NaN, an infinity, half of a surrogate pair, or nested too deep
            raise ValueError(f"JSONL record at byte {end_offset} cannot be sent as JSON: {exc}") from exc
        if len(prefix) + len(encoded) + len(suffix) > max_bytes:
            raise ValueError(f"JSONL record at byte {end_offset} exceeds the batch byte limit")
        extra_bytes = len(encoded) + bool(records)
        if records and (len(records) == batch_size or body_bytes + extra_bytes > max_bytes):
            yield prefix + b",".join(records) + suffix, end_offset, len(records)
            records = []
            body_bytes = len(prefix) + len(suffix)
        records.append(encoded)
        body_bytes += len(encoded) + (len(records) > 1)
        end_offset = source.tell()
    if records:
        yield prefix + b",".join(records) + suffix, end_offset, len(records)


def upload_batch(
    url: str,
    headers: Mapping[str, str],
    body: bytes,
    *,
    scenario: str,
    max_retries: int,
) -> None:
    """Retry transient failures with unchanged IDs; require every record receipt."""
    expected = [
        {
            "agent_record_id": record["agent_record_id"],
            "request_type": record["request_type"],
            "scenario": scenario,
        }
        for record in json.loads(body)["records"]
    ]
    for attempt in range(max_retries + 1):
        delay_s = float(min(2**attempt, 30))
        try:
            answer, _ = send("POST", url, headers=headers, body=body, timeout_s=60)
            result = json_answer(answer)
            if not isinstance(result, dict) or result.get("records") != expected:
                raise ValueError("batch response did not acknowledge the submitted records")
            return
        except ReefClientError as error:
            if attempt == max_retries or not is_transient(error):
                request_id = f" (request ID {error.request_id})" if error.request_id else ""
                raise ValueError(
                    f"batch rejected with HTTP {error.status}; import progress was not advanced: "
                    f"{error.message[:2000]}{request_id}"
                ) from error
            if error.retry_after_s is not None:
                delay_s = min(error.retry_after_s, 60)
        except OSError:
            if attempt == max_retries:
                raise
        time.sleep(delay_s)


def save_progress(path: Path, state: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as target:
        json.dump(state, target)
        target.flush()
        os.fsync(target.fileno())
    temporary.replace(path)


def checked_destination(url: str) -> SplitResult:
    """The parts of ``url``, a Reef base URL; ``ValueError`` for one that is not HTTP(S) or that holds credentials, a
    query or a fragment."""
    destination = urlsplit(url)
    if destination.scheme not in ("http", "https") or not destination.hostname:
        raise ValueError("url must be an HTTP(S) Reef base URL")
    _ = destination.port  # raises ``ValueError`` for a port that is no number
    if destination.username or destination.password or destination.query or destination.fragment:
        raise ValueError("url must not contain credentials, a query or a fragment; use REEF_TOKEN")
    return destination


def file_checksum(source: BinaryIO) -> str:
    """The SHA-256 of ``source`` from its position to its end, read a megabyte at a time."""
    digest = hashlib.sha256()
    while chunk := source.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def saved_progress(progress_path: Path, identity: Mapping[str, object], size: int) -> tuple[int, int]:
    """The byte offset and the record count that the checkpoint at ``progress_path`` holds, or zeros without one.

    ``ValueError`` for a checkpoint of another file, destination or scenario than ``identity``, and for one whose
    offset is outside the ``size`` of the source or whose count is negative.
    """
    if not progress_path.exists():
        return 0, 0
    state = json.loads(progress_path.read_text())
    if not isinstance(state, dict) or any(state.get(key) != value for key, value in identity.items()):
        raise ValueError("progress belongs to a different file, destination or scenario")
    offset, count = state.get("offset"), state.get("count")
    if type(offset) is not int or type(count) is not int or not 0 <= offset <= size or count < 0:
        raise ValueError("invalid import progress")
    return offset, count


def import_records_file(
    source_path: Path,
    *,
    url: str,
    scenario: str,
    progress_path: Path | None = None,
    token: str | None = None,
    batch_size: int = 128,
    max_batch_bytes: int = 512 * 1024,
    max_retries: int = 3,
) -> int:
    """Import immutable JSONL records; return the cumulative acknowledged count.

    A local checkpoint is bound to the file checksum, destination and scenario.
    It advances only after a whole batch is acknowledged. An interrupted batch
    is resent with the source IDs, so server-side deduplication handles a lost
    response. Concurrent use of the same checkpoint is rejected.
    """
    url = url.rstrip("/")
    destination = checked_destination(url)
    scenario = scenario.strip()
    if not scenario:
        raise ValueError("scenario must not be empty")
    if not 1 <= batch_size <= 1000 or not 128 <= max_batch_bytes < MAX_REQUEST_BYTES or max_retries < 0:
        raise ValueError(
            f"require batch-size 1..1000, max-batch-bytes 128..{MAX_REQUEST_BYTES - 1} and nonnegative retries"
        )
    source_path = source_path.resolve()
    progress_path = (progress_path or source_path.with_name(source_path.name + ".reef-import.json")).resolve()
    lock_path = progress_path.with_name(progress_path.name + ".lock")
    if source_path in (
        progress_path,
        lock_path,
        progress_path.with_name(progress_path.name + ".tmp"),
    ):
        raise ValueError("progress files must not overwrite the source")
    with lock_path.open("a") as lock, source_path.open("rb") as source:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another importer is using this progress file") from exc
        initial_stat = os.fstat(source.fileno())
        identity: dict[str, object] = {
            "version": 1,
            "sha256": file_checksum(source),
            "url": url,
            "scenario": scenario,
            "size": initial_stat.st_size,
        }
        offset, count = saved_progress(progress_path, identity, initial_stat.st_size)
        source.seek(offset)
        save_progress(progress_path, {**identity, "offset": offset, "count": count})
        headers = {**scenario_header(scenario), "Content-Type": "application/json", "User-Agent": USER_AGENT}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        for body, end_offset, batch_count in record_batches(source, batch_size=batch_size, max_bytes=max_batch_bytes):
            current_stat = os.fstat(source.fileno())
            if (current_stat.st_size, current_stat.st_mtime_ns) != (
                initial_stat.st_size,
                initial_stat.st_mtime_ns,
            ):
                raise ValueError("source file changed during import")
            try:
                upload_batch(
                    f"{destination.scheme}://{destination.netloc}{destination.path}/reef/records/batch",
                    headers,
                    body,
                    scenario=scenario,
                    max_retries=max_retries,
                )
            except ValueError as exc:
                raise ValueError(f"import stopped at byte {offset}: {exc}") from exc
            offset = end_offset
            count += batch_count
            save_progress(progress_path, {**identity, "offset": offset, "count": count})
            print(
                f"Acknowledged {count} records ({offset}/{initial_stat.st_size} bytes)",
                file=sys.stderr,
            )
        return count


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="reef-client import", description=__doc__)
    parser.add_argument("file", type=Path, help="JSONL file containing one record envelope per line")
    parser.add_argument("--url", help="Reef service base URL; else REEF_URL")
    parser.add_argument("--scenario", required=True)
    parser.add_argument(
        "--progress",
        type=Path,
        help="checkpoint path; defaults to FILE.reef-import.json",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-batch-bytes", type=int, default=512 * 1024)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args(argv)
    url = args.url or os.environ.get("REEF_URL")
    if not url:
        parser.error("give the Reef service base URL with --url, or set REEF_URL")
    try:
        count = import_records_file(
            args.file,
            url=url,
            scenario=args.scenario,
            progress_path=args.progress,
            token=os.environ.get("REEF_TOKEN"),
            batch_size=args.batch_size,
            max_batch_bytes=args.max_batch_bytes,
            max_retries=args.retries,
        )
    except (OSError, ValueError, http.client.HTTPException) as exc:
        parser.exit(1, f"reef-client import: {exc}\n")
    print(f"Import complete: {count} records acknowledged. Training may still be running.")

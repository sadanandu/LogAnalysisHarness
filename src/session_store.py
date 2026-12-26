"""Restore and write JSONL transcripts for agent sessions.
   Note: Currently Files read are also stored in the session file, need better handling for it. TODO"""

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, TextIO

Exchange = tuple[str, str]
SESSION_VERSION = 2


def harness_home() -> Path:
    """Return the directory for the user's settings and session transcripts."""
    return Path.home() / ".log-analysis-harness"


@contextmanager
def open_session_file(
    resume_path: Optional[Path] = None, *, logs_root: Optional[Path] = None
) -> Iterator[tuple[TextIO, list[Exchange]]]:
    """Restore completed exchanges and publish a new owner-only transcript."""
    started_at = datetime.now(timezone.utc)
    filename_timestamp = started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    if logs_root is None:
        logs_root = Path.cwd().resolve()
    directory_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", logs_root.name or "root")
    directory_name = directory_name.strip("_")[:80] or "directory"
    directory_digest = sha256(os.fsencode(logs_root)).hexdigest()[:16]

    storage_dir = harness_home()
    sessions_dir = storage_dir / "sessions"
    if resume_path is None:
        exchanges = _latest_exchanges(sessions_dir, logs_root, directory_digest)
    else:
        resume_path = resume_path.expanduser()
        exchanges = _read_exchanges(resume_path, logs_root)
        if exchanges is None:
            raise RuntimeError(f"Session file {resume_path} has no session header for {logs_root}.")

    storage_dir.mkdir(mode=0o700, exist_ok=True)
    sessions_dir.mkdir(mode=0o700, exist_ok=True)

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=sessions_dir) as staged_file:
        _write_record(staged_file, {
            "type": "session",
            "version": SESSION_VERSION,
            "logs_root": str(logs_root),
            "started_at": started_at.isoformat(),
        })
        for question, response in exchanges:
            append_turn(staged_file, question, response, "completed")

        # Publish the complete starting transcript without replacing another launch's file.
        for collision in count():
            suffix = f"--{collision}" if collision else ""
            filename = f"{directory_name}--{directory_digest}--{filename_timestamp}{suffix}.jsonl"
            session_path = sessions_dir / filename
            try:
                os.link(staged_file.name, session_path)
            except FileExistsError:
                continue
            break

    with session_path.open("r+", encoding="utf-8") as session_file:
        session_file.seek(0, os.SEEK_END)
        yield session_file, exchanges


def _latest_exchanges(sessions_dir: Path, logs_root: Path, directory_digest: str) -> list[Exchange]:
    """Read the latest launch for this directory in filename timestamp order."""
    separator = f"--{directory_digest}--"
    candidates = []
    for path in sessions_dir.glob(f"*{separator}*.jsonl"):
        timestamp, _, suffix = path.stem.rpartition(separator)[2].partition("--")
        if not suffix or suffix.isdecimal():
            candidates.append((timestamp, int(suffix or "0"), path))

    for _, _, path in sorted(candidates, reverse=True):
        try:
            exchanges = _read_exchanges(path, logs_root)
        except FileNotFoundError:
            continue
        if exchanges is not None:
            return exchanges
    return []


def _read_exchanges(path: Path, logs_root: Path) -> Optional[list[Exchange]]:
    """Read completed turns from a transcript for the given directory."""
    with path.open("rb") as session_file:
        header_line = session_file.readline()
        if not header_line:
            # The initial session-file implementation created empty files.
            return None
        header = _read_record(path, 1, header_line)
        if header is None:
            return None
        if header.get("type") != "session":
            raise RuntimeError(f"Invalid session header in {path}.")
        if header.get("version") != SESSION_VERSION or header.get("logs_root") != str(logs_root):
            return None

        exchanges = []
        for line_number, line in enumerate(session_file, 2):
            record = _read_record(path, line_number, line)
            if record is None:
                break
            status = record.get("status")
            if record.get("type") == "turn" and status in ("failed", "interrupted"):
                continue
            question, response = record.get("question"), record.get("response")
            if (record.get("type") != "turn" or status != "completed"
                    or not isinstance(question, str) or not isinstance(response, str)):
                raise RuntimeError(f"Invalid turn in {path} at line {line_number}.")
            exchanges.append((question, response))
    return exchanges


def _read_record(path: Path, line_number: int, line: bytes) -> Optional[dict]:
    """Decode a JSONL object, returning None for a truncated final line."""
    try:
        record = json.loads(line)
    except ValueError as error:
        if not line.endswith(b"\n"):
            return None  # An interrupted write can leave a partial final line.
        raise RuntimeError(f"Invalid JSON in {path} at line {line_number}.") from error
    if not isinstance(record, dict):
        raise RuntimeError(f"Invalid session record in {path} at line {line_number}.")
    return record


def append_turn(session_file: TextIO, question: str, response: Optional[str], status: str) -> None:
    """Append the outcome of one model call."""
    _write_record(session_file, {
        "type": "turn",
        "question": question,
        "response": response,
        "status": status,
    })


def _write_record(session_file: TextIO, record: dict[str, str | int | None]) -> None:
    """Write and flush a JSONL record, including the file name in write errors."""
    try:
        session_file.write(json.dumps(record) + "\n")
        session_file.flush()
    except OSError as error:
        raise OSError(f"Could not write session file {session_file.name}: {error}") from error

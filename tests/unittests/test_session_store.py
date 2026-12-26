"""Test session persistence and resume with temporary JSONL transcripts."""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from session_store import SESSION_VERSION, append_turn, open_session_file  # noqa: E402


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name).resolve()
        self.working_dir = self.home / "work"
        self.working_dir.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.working_dir)

        home = patch.object(Path, "home", return_value=self.home)
        home.start()
        self.addCleanup(home.stop)

        self.saved = self.home / "saved.jsonl"
        self.header = json.dumps({"type": "session", "version": SESSION_VERSION, "logs_root": str(self.working_dir)}) + "\n"

    def test_new_session_publishes_header_and_flushes_appended_turn(self):
        with open_session_file() as (session, exchanges):
            path = Path(session.name)
            self.assertEqual(exchanges, [])
            self.assertEqual(path.parent, self.home / ".log-analysis-harness" / "sessions")
            self.assertEqual(path.stat().st_mode & 0o077, 0)

            append_turn(session, "What failed?\nGive details.", "Échec", "completed")
            records = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))

            self.assertEqual(len(records), 2)
            header, turn = records
            self.assertEqual(header["type"], "session")
            self.assertEqual(header["logs_root"], str(self.working_dir))
            self.assertEqual(turn, {
                "type": "turn",
                "question": "What failed?\nGive details.",
                "response": "Échec",
                "status": "completed",
            })

    def test_automatic_resume_uses_latest_transcript_for_the_full_working_path(self):
        other_dir = self.home / "other" / self.working_dir.name
        other_dir.mkdir(parents=True)
        with patch("session_store.datetime") as clock:
            clock.now.side_effect = [datetime(2026, 1, day, tzinfo=timezone.utc) for day in range(1, 5)]
            with open_session_file() as (session, _):
                older = Path(session.name)
                append_turn(session, "First", "One", "completed")
            with open_session_file() as (session, _):
                newer = Path(session.name)
                append_turn(session, "Second", "Two", "completed")
            later_mtime = newer.stat().st_mtime + 60
            os.utime(older, (later_mtime, later_mtime))

            os.chdir(other_dir)
            with open_session_file() as (session, exchanges):
                self.assertEqual(exchanges, [])
                append_turn(session, "Other directory", "Three", "completed")

            os.chdir(self.working_dir)
            with open_session_file() as (_, exchanges):
                self.assertEqual(exchanges, [("First", "One"), ("Second", "Two")])

    def test_same_timestamp_launch_keeps_the_original_transcript(self):
        with patch("session_store.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 1, tzinfo=timezone.utc)
            with open_session_file() as (session, _):
                original = Path(session.name)
                append_turn(session, "First", "One", "completed")
            original_bytes = original.read_bytes()

            with open_session_file() as (session, exchanges):
                self.assertNotEqual(Path(session.name), original)
                self.assertEqual(exchanges, [("First", "One")])
                append_turn(session, "Second", "Two", "completed")

        self.assertEqual(original.read_bytes(), original_bytes)

    def test_explicit_resume_copies_completed_turns_and_ignores_truncated_tail(self):
        with self.saved.open("w", encoding="utf-8") as transcript:
            transcript.write(self.header)
            append_turn(transcript, "First", "One", "completed")
            append_turn(transcript, "Failed", None, "failed")
            append_turn(transcript, "Interrupted", "Partial answer", "interrupted")
            append_turn(transcript, "Last", "Two", "completed")
            transcript.write('{"type": "turn"')
        original_bytes = self.saved.read_bytes()

        with open_session_file(self.saved) as (session, exchanges):
            self.assertEqual(exchanges, [("First", "One"), ("Last", "Two")])
            records = list(map(json.loads, Path(session.name).read_text(encoding="utf-8").splitlines()))
            self.assertEqual(records[1:], [
                {"type": "turn", "question": "First", "response": "One", "status": "completed"},
                {"type": "turn", "question": "Last", "response": "Two", "status": "completed"},
            ])

        self.assertEqual(self.saved.read_bytes(), original_bytes)

    def test_explicit_resume_rejects_empty_and_other_directory_transcripts(self):
        foreign_header = json.dumps({"type": "session", "version": SESSION_VERSION, "logs_root": str(self.home)}) + "\n"
        for transcript in ("", foreign_header):
            with self.subTest(transcript=transcript):
                self.saved.write_text(transcript, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "no session header for"):
                    with open_session_file(self.saved):
                        self.fail("Opened a transcript without a matching session header")

    def test_explicit_resume_reports_invalid_records_with_line_numbers(self):
        for record, error in (
            ('{"type":\n', "Invalid JSON"),
            ("[]\n", "Invalid session record"),
            ('{"type":"turn","status":"completed","question":"Question","response":null}\n', "Invalid turn"),
        ):
            with self.subTest(error=error):
                self.saved.write_text(self.header + record, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, f"{error} in .* at line 2"):
                    with open_session_file(self.saved):
                        self.fail("Opened a transcript with an invalid record")

    def test_append_turn_reports_the_transcript_path_on_write_error(self):
        self.saved.touch()
        with self.saved.open(encoding="utf-8") as transcript:
            with self.assertRaisesRegex(OSError, r"Could not write session file .*saved\.jsonl"):
                append_turn(transcript, "Question", None, "failed")

"""Exercise log-root selection and isolation through the CLI entry point."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import agent  # noqa: E402
from tool_dispatch import ToolTurn  # noqa: E402


class LogsRootCLITests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        self.launch = self.base / "launch"
        self.launch.mkdir()
        self.logs = self.launch / "restore bundle"
        self.logs.mkdir()
        self.storage = self.base / "storage"
        self.sessions = self.storage / "sessions"
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.launch)

    def invoke(self, *args, questions=(), reply=None):
        factory = Mock()
        messages = []
        stderr = StringIO()

        def stream(request, **tools):
            messages.append(request)
            if reply is not None:
                yield from reply(request, **tools)
            else:
                yield "Done."
                yield agent.TokenUsage(2, 3, 5)

        factory.return_value.stream_answer = stream
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(StringIO()))
            stack.enter_context(redirect_stderr(stderr))
            stack.enter_context(patch("builtins.input", side_effect=[*questions, EOFError]))
            stack.enter_context(patch("agent.harness_home", return_value=self.storage))
            stack.enter_context(patch("session_store.harness_home", return_value=self.storage))
            stack.enter_context(patch("agent.load_model_settings", return_value=agent.ModelSettings("claude", "test", "test")))
            stack.enter_context(patch.dict(agent.CLIENTS, {"claude": factory}))
            self.assertEqual(agent.main(list(args)), 1)
        return factory, messages, stderr.getvalue()

    def records(self, path):
        return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))

    def test_default_root_is_canonical_launch_directory_and_sandbox_starts_lazily(self):
        with patch("file_sandbox.SRTWorker._launch") as worker:
            _, messages, stderr = self.invoke(questions=["Hello"])
        self.assertEqual(len(messages), 1, stderr)
        worker.assert_not_called()
        path, = self.sessions.glob("*.jsonl")
        header, turn = self.records(path)
        self.assertEqual(header["logs_root"], str(self.launch))
        self.assertEqual(turn["status"], "completed")

    def test_relative_and_absolute_root_are_the_same_for_automatic_and_explicit_resume(self):
        _, _, stderr = self.invoke("--logs-root", self.logs.name, questions=["Earlier?"])
        initial, = self.sessions.glob("*.jsonl")
        original = initial.read_bytes()
        header, _ = self.records(initial)
        self.assertEqual(header["logs_root"], str(self.logs))

        other_launch = self.base / "other launch"
        other_launch.mkdir()
        os.chdir(other_launch)
        for resume in ((), ("--resume", str(initial))):
            with self.subTest(resume=resume):
                _, requests, stderr = self.invoke("--logs-root", str(self.logs), *resume, questions=["Next?"])
                self.assertEqual(len(requests), 1, stderr)
                self.assertIn({"role": "user", "content": "Earlier?"}, requests[0])
        self.assertEqual(initial.read_bytes(), original)

    def test_cross_root_explicit_resume_is_rejected(self):
        self.invoke("--logs-root", str(self.logs), questions=["Earlier?"])
        initial, = self.sessions.glob("*.jsonl")
        factory, messages, stderr = self.invoke("--logs-root", str(self.launch), "--resume", str(initial))
        self.assertEqual(messages, [])
        factory.assert_not_called()
        self.assertRegex(stderr, r"(?i)(resume|session|log root)")
        self.assertEqual(list(self.sessions.glob("*.jsonl")), [initial])

    def test_legacy_transcripts_are_neither_auto_resumed_nor_accepted_explicitly(self):
        self.sessions.mkdir(parents=True)
        digest = hashlib.sha256(os.fsencode(self.launch)).hexdigest()[:16]
        legacy = self.sessions / f"launch--{digest}--20200101T000000.000000Z.jsonl"
        original = "\n".join(map(json.dumps, (
            {"type": "session", "working_directory": str(self.launch), "started_at": "2020-01-01"},
            {"type": "turn", "question": "Legacy question", "response": "Legacy answer", "status": "completed"},
        ))) + "\n"
        legacy.write_text(original, encoding="utf-8")
        _, requests, stderr = self.invoke(questions=["New question"])
        self.assertEqual(len(requests), 1, stderr)
        self.assertNotIn("Legacy question", str(requests[0]))
        factory, messages, stderr = self.invoke("--resume", str(legacy))
        self.assertEqual(messages, [])
        factory.assert_not_called()
        self.assertRegex(stderr, r"(?i)(resume|session|log root)")
        self.assertEqual(legacy.read_text(encoding="utf-8"), original)

    def test_invalid_roots_fail_before_creating_a_session_or_model(self):
        alias = self.launch / "alias"
        alias.symlink_to(self.logs, target_is_directory=True)
        protected = self.launch / ".codex"
        protected.mkdir()
        regular = self.launch / "run.log"
        regular.touch()
        for path in (alias, alias / "child", protected, regular, self.launch / "absent"):
            with self.subTest(path=path):
                factory, messages, stderr = self.invoke("--logs-root", str(path), questions=["Any logs?"])
                factory.assert_not_called()
                self.assertEqual(messages, [])
                self.assertRegex(stderr, r"(?i)(log root|logs-root|directory|symbolic link)")
                self.assertFalse(self.sessions.exists())

    def test_folder_only_question_translates_absolute_path_and_keeps_fixed_root_in_history(self):
        question = f'"{self.logs}" analyze what happened to the adb restore here'
        _, requests, stderr = self.invoke(
            "--logs-root", str(self.logs), questions=[question, "Now summarize the ADB restore in ."],
        )
        self.assertEqual(len(requests), 2, stderr)
        for request in requests:
            self.assertNotIn(str(self.logs), str(request))
            self.assertRegex(next(message["content"] for message in request if message["role"] == "user"),
                             r"\brestore\b")
            self.assertIn(".", request[1]["content"])

        factory, requests, stderr = self.invoke(
            "--logs-root", str(self.logs), questions=[f"Analyze {self.base}/unrelated", "Try the approved logs."],
        )
        factory.assert_called_once()
        self.assertEqual(len(requests), 1, stderr)
        self.assertNotIn(str(self.base / "unrelated"), str(requests))
        self.assertRegex(stderr, r"(?i)(root-relative|restart|logs-root)")

    def test_root_replacement_before_first_tool_call_requires_restart(self):
        (self.logs / "run.log").write_text("original event", encoding="utf-8")
        responses = []

        def reply(request, *, read_file, search_logs):
            self.logs.rename(self.launch / "old bundle")
            self.logs.mkdir()
            (self.logs / "run.log").write_text("replacement event", encoding="utf-8")
            turn = ToolTurn(read_file=read_file, search_logs=search_logs)
            responses.append(turn.run("search_logs", {"path": ".", "query": "event"}))
            responses.append(turn.run("read", {"path": "run.log"}))
            yield "I could not search the bundle."
            yield agent.TokenUsage(2, 3, 5)

        with patch("file_sandbox.SRTWorker._launch") as launch:
            _, requests, stderr = self.invoke("--logs-root", str(self.logs), questions=["Analyze ."], reply=reply)
        self.assertEqual(len(requests), 1, stderr)
        self.assertEqual(len(responses), 2, stderr)
        launch.assert_not_called()
        for output, failed in responses:
            self.assertTrue(failed)
            self.assertRegex(json.loads(output)["error"], r"(?i)(restart|changed|moved|replaced)")
            self.assertNotIn("replacement event", output)

    def test_root_moved_after_first_question_does_not_switch_scope(self):
        def stop_after_moving(request, **tools):
            self.logs.rename(self.launch / "moved bundle")
            yield "First reply."
            yield agent.TokenUsage(2, 3, 5)

        _, requests, stderr = self.invoke(
            "--logs-root", str(self.logs), questions=["Analyze .", "Try again"], reply=stop_after_moving,
        )
        self.assertEqual(len(requests), 1, stderr)
        self.assertRegex(stderr, r"(?i)(restart|changed|moved|replaced)")


if __name__ == "__main__":
    unittest.main()

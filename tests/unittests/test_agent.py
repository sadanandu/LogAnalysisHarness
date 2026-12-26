"""Test agent output parsing and model configuration."""

import json
import os
import sys
import tempfile
import unittest
import warnings
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from anthropic import BadRequestError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import agent  # noqa: E402
from harness import _relative_question, open_harness  # noqa: E402
from tool_dispatch import ToolTurn  # noqa: E402
from session_store import SESSION_VERSION  # noqa: E402


class AgentOutputTests(unittest.TestCase):
    def test_read_call_path_extracts_paths_with_spaces_and_quotes(self):
        for path in ("run.log", "logs/worker's output.log"):
            with self.subTest(path=path):
                arguments = {"path": path, "offset": 30}
                self.assertEqual(agent._read_call_path(f"\nTool call: read({arguments})\n"), path)

    def test_read_call_path_ignores_other_events_and_invalid_read_calls(self):
        for event in (
            "The log contains an error.",
            "Tool call: search({'path': 'run.log'})",
            "Tool call: read({'path': 'run.log'}",
            "Tool call: read({broken)",
            "Tool call: read(['run.log'])",
            "Tool call: read({'offset': 0})",
            "Tool call: read({'path': ''})",
            "Tool call: read({'path': 123})",
        ):
            with self.subTest(event=event):
                self.assertIsNone(agent._read_call_path(event))

    def test_read_finished_distinguishes_eof_errors_and_next_pages(self):
        for payload, finished in (
            ('{"text":"tail","next_offset":null}', True),
            ('{"error":"Could not read file"}', True),
            ('{"error":"Could not read file","next_offset":30720}', True),
            ('{"text":"page","next_offset":30720}', False),
            ('{"next_offset":0}', False),
            ("[]", False),
            ("{broken", False),
        ):
            with self.subTest(payload=payload):
                self.assertIs(agent._read_finished(f"Tool output: {payload}\n"), finished)

    def test_format_token_count_distinguishes_zero_from_missing_usage(self):
        for count, display in ((123, "123"), (0, "0"), (None, "unavailable")):
            with self.subTest(count=count):
                self.assertEqual(agent.format_token_count(count), display)


class ModelConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "config.json"
        self.legacy_key = self.root / ".api_key"

    def test_get_api_key_prefers_and_trims_the_entered_key(self):
        self.legacy_key.write_text("legacy-test-key\n", encoding="utf-8")
        with patch.object(agent, "getpass", return_value=" entered-test-key \t"):
            self.assertEqual(agent.get_api_key(self.legacy_key), "entered-test-key")

    def test_get_api_key_imports_the_legacy_key_on_blank_input(self):
        self.legacy_key.write_text(" legacy-test-key\n", encoding="utf-8")
        with patch.object(agent, "getpass", return_value=" \t"):
            self.assertEqual(agent.get_api_key(self.legacy_key), "legacy-test-key")

    def test_get_api_key_rejects_blank_input_without_a_usable_legacy_key(self):
        blank_key = self.root / "blank.key"
        blank_key.write_text(" \n", encoding="utf-8")
        with patch.object(agent, "getpass", return_value=""):
            for path in (self.legacy_key, blank_key):
                with self.subTest(path=path):
                    with self.assertRaisesRegex(RuntimeError, "Enter an API key"):
                        agent.get_api_key(path)

    def test_get_api_key_raises_if_the_prompt_cannot_hide_input(self):
        def warn_and_return_key(_prompt):
            warnings.warn("Cannot hide input", agent.GetPassWarning)
            return "test-key"

        with patch.object(agent, "getpass", side_effect=warn_and_return_key):
            with self.assertRaises(agent.GetPassWarning):
                agent.get_api_key(self.legacy_key)

    def test_load_model_settings_returns_none_before_first_setup(self):
        self.assertIsNone(agent.load_model_settings(self.config))

    def test_load_model_settings_loads_both_providers_and_trims_values(self):
        for provider in ("openai", "claude"):
            with self.subTest(provider=provider):
                self.config.write_text(json.dumps({
                    "provider": provider, "model": " saved-model ", "api_key": " test-key\n",
                }), encoding="utf-8")
                self.assertEqual(
                    agent.load_model_settings(self.config),
                    agent.ModelSettings(provider, "saved-model", "test-key"),
                )

    def test_load_model_settings_rejects_malformed_and_invalid_configurations(self):
        valid = {"provider": "claude", "model": "saved-model", "api_key": "test-key"}
        for case, contents in (
            ("malformed JSON", "{"),
            ("non-object JSON", "[]"),
            ("unsupported provider", json.dumps({**valid, "provider": "unknown"})),
            ("blank model", json.dumps({**valid, "model": " "})),
            ("missing key", json.dumps({"provider": "claude", "model": "saved-model"})),
            ("non-string key", json.dumps({**valid, "api_key": 42})),
        ):
            with self.subTest(case=case):
                self.config.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "Invalid model settings .*--configure"):
                    agent.load_model_settings(self.config)

    def test_configure_model_retries_invalid_provider_and_saves_selected_settings(self):
        config = self.root / "settings" / "config.json"
        for provider, replies in (("claude", ["unknown", " CLAUDE "]), ("openai", [" OpenAI "])):
            with self.subTest(provider=provider):
                with patch("builtins.input", side_effect=replies) as prompt, patch("builtins.print"):
                    with patch.object(agent, "get_api_key", return_value="test-key") as get_key:
                        settings = agent.configure_model(config)

                self.assertEqual(prompt.call_count, len(replies))
                get_key.assert_called_once_with(agent.PROJECT_ROOT / provider / ".api_key")
                model = agent.CLIENTS[provider].model
                self.assertEqual(settings, agent.ModelSettings(provider, model, "test-key"))
                self.assertEqual(json.loads(config.read_text(encoding="utf-8")), {
                    "provider": provider, "model": model, "api_key": "test-key",
                })
                self.assertEqual(config.stat().st_mode & 0o077, 0)


class LogInputSelectionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.cwd = self.root / "launch"
        self.cwd.mkdir()
        self.logs = self.root / "logs"
        self.logs.mkdir()
        self.log = self.logs / "run.log"
        self.log.touch()

    def test_translates_absolute_files_and_directories_in_natural_questions(self):
        spaced = self.logs / "worker's output [1].log"
        escaped = str(self.logs / "second run.log").replace(" ", "\\ ")
        for question, expected in (
            (f"What failed in {self.log}?", "What failed in run.log?"),
            (f"Inspect ({self.logs}) for timeouts", "Inspect (.) for timeouts"),
            (f'Analyze "{spaced}" now', f'Analyze "{spaced.name}" now'),
            (f"Check `{spaced}`.", "Check `worker's output [1].log`."),
            (f"Open {escaped} and read the first line", 'Open "second run.log" and read the first line'),
            (f"Read {self.log} and compare it with {self.logs / 'other.log'}",
             "Read run.log and compare it with other.log"),
            (f"Check {self.log} against https://example.com/errors/1", "Check run.log against https://example.com/errors/1"),
        ):
            with self.subTest(question=question):
                self.assertEqual(_relative_question(question, self.logs), expected)

    def test_leaves_relative_paths_urls_and_general_questions_alone(self):
        for question in (
            "Is there a retry in run.log?",
            "Check sub/run.log for errors",
            "Look at https://example.com/logs/run.log",
            'Check "https://example.com?log=/logs/run.log"',
            "Look at file:///private/tmp/logs/run.log",
            "How are you?",
        ):
            with self.subTest(question=question):
                self.assertEqual(_relative_question(question, self.logs), question)

    def test_rejects_outside_paths_and_traversal_without_falling_back(self):
        for question, message in (
            (f"Read {self.cwd / 'outside.log'}", "root-relative log path"),
            (f"Read {self.logs}/../logs/run.log", "without parent traversal"),
            (f'Read "{self.log}', "Close the quotes"),
            ("Read / for all errors", "root-relative log path"),
        ):
            with self.subTest(question=question):
                with self.assertRaisesRegex(RuntimeError, message):
                    _relative_question(question, self.logs)


class LogInputSessionTests(unittest.TestCase):
    def test_main_resumes_existing_transcript_from_the_launch_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            logs = base / "logs"
            logs.mkdir()
            storage = base / "harness"
            sessions = storage / "sessions"
            sessions.mkdir(parents=True)
            digest = sha256(os.fsencode(logs)).hexdigest()[:16]
            old = sessions / f"logs--{digest}--20200101T000000.000000Z.jsonl"
            old.write_text(
                json.dumps({"type": "session", "version": SESSION_VERSION, "logs_root": str(logs), "started_at": "2020-01-01"})
                + "\n"
                + json.dumps({"type": "turn", "question": "Earlier?", "response": "Yes.", "status": "completed"})
                + "\n",
                encoding="utf-8",
            )
            previous = old.read_bytes()
            client = Mock()
            factory = Mock(return_value=client)

            def chat(stream_answer, session, exchanges, harness):
                self.assertIs(stream_answer, client.stream_answer)
                self.assertEqual(exchanges, [("Earlier?", "Yes.")])
                self.assertIs(factory.call_args.kwargs["tools"], harness.tools)
                self.assertEqual(Path(session.name).parent, sessions)
                self.assertEqual(Path(session.name).stat().st_mode & 0o777, 0o600)
                session.seek(0)
                self.assertEqual(json.loads(session.readline())["logs_root"], str(logs))
                raise EOFError

            with (
                patch("agent.Path.cwd", return_value=logs),
                patch("agent.harness_home", return_value=storage),
                patch("session_store.harness_home", return_value=storage),
                patch("agent.load_model_settings", return_value=agent.ModelSettings("claude", "test", "test")),
                patch.dict(agent.CLIENTS, {"claude": factory}),
                patch("harness.SRTWorker") as sandbox,
                patch("agent.run_qna", side_effect=chat),
                patch("builtins.print"),
            ):
                self.assertEqual(agent.main([]), 1)
            info = logs.stat()
            sandbox.assert_called_once_with(logs, identity=(info.st_dev, info.st_ino))
            sandbox.return_value.close.assert_called_once_with()
            self.assertEqual(factory.call_args.args, ("test",))
            self.assertEqual(old.read_bytes(), previous)

    def test_main_rejects_removed_logs_flag(self):
        with patch("sys.stderr", new_callable=StringIO) as stderr:
            with self.assertRaises(SystemExit) as exit_info:
                agent.main(["--logs", "/some/logs"])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("unrecognized arguments: --logs", stderr.getvalue())

    def test_questions_reuse_the_session_worker_until_session_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            logs = base / "logs"
            logs.mkdir()
            selected = logs / "run.log"
            selected.touch()
            questions = [
                f"Analyze {selected}", f"Analyze {base / 'outside'}", f"Check {logs}", "What about relative.log?",
            ]
            worker = Mock()
            worker.read.return_value = {"text": "test"}
            worker.search_logs.return_value = {"matches": []}

            def reply(messages):
                worker.close.assert_not_called()
                turn = ToolTurn(session.tools)
                if messages[-1]["content"] == "Analyze run.log":
                    self.assertFalse(turn.run("read", {"path": "run.log"})[1])
                elif messages[-1]["content"] == "Check .":
                    self.assertEqual(messages[-3]["content"], "Analyze run.log")
                    self.assertFalse(turn.run("search_logs", {"path": ".", "query": "retry"})[1])
                self.assertNotIn(str(logs), str(messages))
                yield "Done."
                yield agent.TokenUsage(1, 2, 3)

            transcript = StringIO()
            with (
                patch("harness.SRTWorker", return_value=worker) as worker_factory,
                patch("builtins.input", side_effect=[*questions, EOFError]),
                patch("builtins.print") as output,
                open_harness(logs) as session,
            ):
                with self.assertRaises(EOFError):
                    agent.run_qna(reply, transcript, [], session)

            info = logs.stat()
            worker_factory.assert_called_once_with(logs, identity=(info.st_dev, info.st_ino))
            self.assertTrue(any("root-relative" in args.args[0] for args in output.call_args_list if args.args))
            worker.read.assert_called_once_with("run.log", 0)
            worker.search_logs.assert_called_once_with("retry", ".")
            worker.close.assert_called_once_with()
            turns = [json.loads(line) for line in transcript.getvalue().splitlines()]
            self.assertEqual([turn["question"] for turn in turns], questions)
            self.assertEqual([turn["status"] for turn in turns], ["completed", "failed", "completed", "completed"])

    def test_anthropic_billing_error_is_reported_and_the_session_continues(self):
        message = (
            "Your credit balance is too low to access the Anthropic API. "
            "Please go to Plans & Billing to upgrade or purchase credits."
        )
        body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        error = BadRequestError(
            f"Error code: 400 - {body}", response=Mock(status_code=400, headers={}), body=body,
        )

        def reply(messages):
            if messages[-1]["content"] == "Analyze run.log":
                raise error
            yield "Done."
            yield agent.TokenUsage(1, 2, 3)

        transcript = StringIO()
        with (
            tempfile.TemporaryDirectory() as logs,
            patch("harness.SRTWorker"),
            patch("builtins.input", side_effect=["Analyze run.log", "Try again", EOFError]),
            patch("sys.stderr", new_callable=StringIO) as stderr,
            patch("sys.stdout", new_callable=StringIO),
        ):
            with open_harness(Path(logs).resolve()) as session, self.assertRaises(EOFError):
                agent.run_qna(reply, transcript, [], session)

        self.assertIn("BadRequestError", stderr.getvalue())
        self.assertIn("Error code: 400", stderr.getvalue())
        self.assertIn(message, stderr.getvalue())
        turns = [json.loads(line) for line in transcript.getvalue().splitlines()]
        self.assertEqual([(turn["status"], turn["response"]) for turn in turns], [
            ("failed", None), ("completed", "Done."),
        ])

    def test_interrupted_stream_closes_the_worker_and_records_the_attempt(self):
        transcript = StringIO()
        worker = Mock()

        def reply(messages):
            yield "Thinking...\n"
            raise KeyboardInterrupt

        with (
            tempfile.TemporaryDirectory() as logs,
            patch("harness.SRTWorker", return_value=worker),
            patch("builtins.input", return_value="Analyze run.log"),
            patch("builtins.print"),
        ):
            with open_harness(Path(logs).resolve()) as session, self.assertRaises(KeyboardInterrupt):
                agent.run_qna(reply, transcript, [], session)

        worker.close.assert_called_once_with()
        self.assertEqual(json.loads(transcript.getvalue()), {
            "type": "turn", "question": "Analyze run.log", "response": None, "status": "interrupted",
        })

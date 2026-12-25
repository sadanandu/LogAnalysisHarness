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
from unittest.mock import Mock, call, patch

from anthropic import BadRequestError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import agent  # noqa: E402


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

    def test_reads_absolute_files_and_directories_from_natural_questions(self):
        spaced = self.logs / "worker's output [1].log"
        spaced.touch()
        escaped = self.logs / "second run.log"
        escaped.touch()
        escaped_text = str(escaped).replace(" ", "\\ ")
        for question, expected, hint in (
            (f"What failed in {self.log}?", self.log, "basename"),
            (f"Inspect ({self.logs}) for timeouts", self.logs, "log directory"),
            (f'Analyze "{spaced}" now', spaced, "basename"),
            (f"Check `{spaced}`.", spaced, "basename"),
            (f"Open {escaped_text} and read the first line", escaped, "basename"),
            (f"Read {self.log} and compare the timestamps in {self.log}", self.log, "basename"),
            (f"Check {self.log} against https://example.com/errors/1", self.log, "basename"),
        ):
            with self.subTest(question=question):
                path, scope = agent._select_log_input(question, self.cwd)
                self.assertEqual(path, expected)
                self.assertIn(hint, scope)

    def test_uses_launch_directory_for_relative_paths_and_general_questions(self):
        for question in (
            "Is there a retry in run.log?",
            "Check sub/run.log for errors",
            "Look at https://example.com/logs/run.log",
            'Check "https://example.com?log=/logs/run.log"',
            "Look at file:///private/tmp/logs/run.log",
            "How are you?",
        ):
            with self.subTest(question=question):
                path, scope = agent._select_log_input(question, self.cwd)
                self.assertEqual(path, self.cwd)
                self.assertIn("launch directory", scope)

    def test_rejects_invalid_and_ambiguous_absolute_paths_without_falling_back(self):
        file_link = self.logs / "link.log"
        file_link.symlink_to(self.log)
        parent_link = self.root / "alias"
        parent_link.symlink_to(self.logs, target_is_directory=True)
        pipe = self.logs / "pipe"
        os.mkfifo(pipe)
        for question, message in (
            (f"Read {self.logs / 'missing.log'}", "existing absolute log file"),
            (f"Read {file_link}", "without symlinks"),
            (f"Read {parent_link / 'run.log'}", "without symbolic links"),
            (f"Read {pipe}", "regular log file or directory"),
            (f"Read {self.logs}/../logs/run.log", "without parent traversal"),
            (f"Read {self.logs} and {self.log}", "one absolute log path"),
            (f'Read "{self.log}', "Close the quotes"),
            ("Read / for all errors", "protected system and account paths"),
            (f"Read /{self.log}", "absolute log path with no parent traversal"),
        ):
            with self.subTest(question=question):
                with self.assertRaisesRegex(RuntimeError, message):
                    agent._select_log_input(question, self.cwd)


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
                json.dumps({"type": "session", "working_directory": str(logs), "started_at": "2020-01-01"})
                + "\n"
                + json.dumps({"type": "turn", "question": "Earlier?", "response": "Yes.", "status": "completed"})
                + "\n",
                encoding="utf-8",
            )
            previous = old.read_bytes()
            client = Mock()
            factory = Mock(return_value=client)

            def chat(stream_answer, session, exchanges, launch_dir):
                self.assertIs(stream_answer, client.stream_answer)
                self.assertEqual(exchanges, [("Earlier?", "Yes.")])
                self.assertEqual(launch_dir, logs)
                self.assertEqual(Path(session.name).parent, sessions)
                self.assertEqual(Path(session.name).stat().st_mode & 0o777, 0o600)
                session.seek(0)
                self.assertEqual(json.loads(session.readline())["working_directory"], str(logs))
                raise EOFError

            with (
                patch("agent.Path.cwd", return_value=logs),
                patch("agent.harness_home", return_value=storage),
                patch("session_store.harness_home", return_value=storage),
                patch("agent.load_model_settings", return_value=agent.ModelSettings("claude", "test", "test")),
                patch.dict(agent.CLIENTS, {"claude": factory}),
                patch("agent.SRTWorker") as sandbox,
                patch("agent.run_qna", side_effect=chat),
                patch("builtins.print"),
            ):
                self.assertEqual(agent.main([]), 1)
            sandbox.assert_not_called()
            factory.assert_called_once_with("test")
            self.assertEqual(old.read_bytes(), previous)

    def test_main_rejects_removed_logs_flag(self):
        with patch("sys.stderr", new_callable=StringIO) as stderr:
            with self.assertRaises(SystemExit) as exit_info:
                agent.main(["--logs", "/some/logs"])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("unrecognized arguments: --logs", stderr.getvalue())

    def test_each_question_gets_its_own_scope_and_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            logs = base / "logs"
            logs.mkdir()
            selected = logs / "run.log"
            selected.touch()
            launch_dir = base / "launch"
            launch_dir.mkdir()
            alias = base / "alias"
            alias.symlink_to(logs)
            questions = [
                f"Analyze {selected}", f"Analyze {alias}", f"Check {logs}", "What about relative.log?",
            ]
            file_worker, directory_worker, launch_worker = Mock(), Mock(), Mock()
            workers = [file_worker, directory_worker, launch_worker]

            def reply(messages, *, read_file):
                if messages[-1]["content"] == questions[0]:
                    self.assertIs(read_file, file_worker.read)
                    self.assertIn("single file", messages[0]["content"])
                    file_worker.close.assert_not_called()
                    read_file("run.log", 0)
                elif messages[-1]["content"] == questions[2]:
                    self.assertIs(read_file, directory_worker.read)
                    self.assertIn("log directory", messages[0]["content"])
                    file_worker.close.assert_called_once_with()
                    self.assertEqual(messages[-3]["content"], questions[0])
                else:
                    self.assertIs(read_file, launch_worker.read)
                    self.assertIn("launch directory", messages[0]["content"])
                    directory_worker.close.assert_called_once_with()
                yield "Done."
                yield agent.TokenUsage(1, 2, 3)

            transcript = StringIO()
            with (
                patch("agent.SRTWorker", side_effect=workers) as worker_factory,
                patch("builtins.input", side_effect=[*questions, EOFError]),
                patch("builtins.print") as output,
            ):
                with self.assertRaises(EOFError):
                    agent.run_qna(reply, transcript, [], launch_dir)

            self.assertEqual(worker_factory.call_args_list, [call(selected), call(logs), call(launch_dir)])
            self.assertTrue(any("without symlinks" in args.args[0] for args in output.call_args_list if args.args))
            file_worker.read.assert_called_once_with("run.log", 0)
            directory_worker.read.assert_not_called()
            launch_worker.read.assert_not_called()
            for worker in workers:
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

        def reply(messages, *, read_file):
            if messages[-1]["content"] == "Analyze run.log":
                raise error
            yield "Done."
            yield agent.TokenUsage(1, 2, 3)

        transcript = StringIO()
        with (
            patch("agent.SRTWorker"),
            patch("builtins.input", side_effect=["Analyze run.log", "Try again", EOFError]),
            patch("sys.stderr", new_callable=StringIO) as stderr,
            patch("sys.stdout", new_callable=StringIO),
        ):
            with self.assertRaises(EOFError):
                agent.run_qna(reply, transcript, [], Path("/example/launch"))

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

        def reply(messages, *, read_file):
            yield "Thinking...\n"
            raise KeyboardInterrupt

        with (
            patch("agent.SRTWorker", return_value=worker),
            patch("builtins.input", return_value="Analyze run.log"),
            patch("builtins.print"),
        ):
            with self.assertRaises(KeyboardInterrupt):
                agent.run_qna(reply, transcript, [], Path("/example/launch"))

        worker.close.assert_called_once_with()
        self.assertEqual(json.loads(transcript.getvalue()), {
            "type": "turn", "question": "Analyze run.log", "response": None, "status": "interrupted",
        })

"""Test agent output parsing and model configuration."""

import json
import os
import sys
import tempfile
import unittest
import warnings
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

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


class LogInputSessionTests(unittest.TestCase):
    def test_main_resumes_existing_transcript_using_canonical_host_path(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            logs = base / "logs"
            logs.mkdir()
            alias = base / "alias"
            alias.symlink_to(logs, target_is_directory=True)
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
            worker = Mock()
            client = Mock()
            factory = Mock(return_value=client)

            def chat(stream_answer, session, exchanges):
                self.assertIs(stream_answer, client.stream_answer)
                self.assertEqual(exchanges, [("Earlier?", "Yes.")])
                self.assertEqual(Path(session.name).parent, sessions)
                self.assertEqual(Path(session.name).stat().st_mode & 0o777, 0o600)
                session.seek(0)
                self.assertEqual(json.loads(session.readline())["working_directory"], str(logs))
                raise EOFError

            with (
                patch("agent.Path.cwd", return_value=alias) as cwd,
                patch("agent.harness_home", return_value=storage),
                patch("session_store.harness_home", return_value=storage),
                patch("agent.load_model_settings", return_value=agent.ModelSettings("claude", "test", "test")),
                patch.dict(agent.CLIENTS, {"claude": factory}),
                patch("agent.SRTWorker", return_value=worker) as sandbox,
                patch("agent.run_qna", side_effect=chat),
                patch("builtins.print"),
            ):
                self.assertEqual(agent.main([]), 1)
            cwd.assert_called_once_with()
            sandbox.assert_called_once_with(logs)
            factory.assert_called_once_with("test", read_file=worker.read)
            worker.read.assert_not_called()
            worker.close.assert_called_once_with()
            self.assertEqual(old.read_bytes(), previous)

    def test_main_passes_the_selected_file_or_directory_to_the_worker_and_session(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            logs = base / "logs"
            logs.mkdir()
            selected_file = logs / "run.log"
            selected_file.touch()
            alias = base / "log-alias"
            alias.symlink_to(logs, target_is_directory=True)

            for argument, source in ((alias, logs), (alias / "run.log", selected_file)):
                with (
                    self.subTest(argument=argument),
                    patch("agent.harness_home", return_value=base),
                    patch("agent.load_model_settings", return_value=agent.ModelSettings("claude", "test", "test")),
                    patch.dict(agent.CLIENTS, {"claude": Mock()}),
                    patch("agent.open_session_file") as session,
                    patch("agent.SRTWorker") as worker,
                    patch("agent.run_qna", side_effect=KeyboardInterrupt),
                    patch("builtins.print"),
                ):
                    session.return_value.__enter__.return_value = Mock(name="transcript"), []
                    self.assertEqual(agent.main(["--logs", str(argument)]), 1)
                    session.assert_called_once_with(None, working_dir=source)
                    worker.assert_called_once_with(source)
                    worker.return_value.read.assert_not_called()
                    worker.return_value.close.assert_called_once_with()

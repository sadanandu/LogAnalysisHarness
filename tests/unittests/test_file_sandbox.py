"""Exercise SRT startup and the host side of the bounded worker protocol."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from file_sandbox import (  # noqa: E402
    MAX_RESPONSE_BYTES,
    SRTWorker,
    FileWorkerError,
    sandbox_settings,
    worker_environment,
)


class SandboxWorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "logs"
        self.root.mkdir()
        self.worker = SRTWorker(self.root)
        self.addCleanup(self.worker.close)

    def test_constructor_does_not_require_srt_or_a_read_only_mount(self):
        self.assertIsNone(self.worker._process)
        self.assertIsNone(self.worker._private)

    def test_startup_checks_the_host_mount_before_resolving_srt(self):
        with patch("file_sandbox.sys.platform", "darwin"), patch("file_sandbox.find_srt") as find:
            with self.assertRaisesRegex(FileWorkerError, "read-only mount"):
                self.worker.read("run.log", 0)
        find.assert_not_called()

    def test_settings_have_only_literal_approved_reads_no_writes_or_network(self):
        root = self.root / "logs [run]"
        config = sandbox_settings(root, Path("/path/python"), Path("/path/stdlib"))
        fs = config["filesystem"]
        self.assertIn({"path": "/", "literal": True}, fs["denyRead"])
        self.assertIn({"path": str(root), "literal": True}, fs["allowRead"])
        self.assertEqual(fs["denyWrite"], [
            {"path": str(root), "literal": True},
            {"path": "/tmp/claude", "literal": True},
            {"path": "/private/tmp/claude", "literal": True},
        ])
        self.assertEqual(fs["allowWrite"], [])
        self.assertEqual(config["network"]["allowedDomains"], [])
        self.assertEqual(config["network"]["deniedDomains"], ["*"])
        self.assertEqual(config["network"]["allowUnixSockets"], [])
        self.assertFalse(config["network"]["allowAllUnixSockets"])
        self.assertFalse(config["network"]["allowLocalBinding"])
        self.assertFalse(config["enableWeakerNestedSandbox"])
        self.assertFalse(config["enableWeakerNetworkIsolation"])

    def test_worker_environment_does_not_export_credentials_or_shell_overrides(self):
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "test", "ANTHROPIC_AUTH_TOKEN": "test", "PHOENIX_API_KEY": "test",
            "HOME": "/private", "PATH": str(self.root), "BASH_ENV": "test", "SANDBOX_RUNTIME": "nested",
        }):
            env = worker_environment(self.root)
        self.assertEqual(set(env), {"PATH", "HOME", "TMPDIR", "LANG"})
        self.assertEqual(env["HOME"], str(self.root))
        self.assertNotIn(str(self.root), env["PATH"].split(":"))

    def test_startup_refuses_the_wrong_srt_release_before_launch(self):
        with (
            patch("file_sandbox.sys.platform", "darwin"),
            patch("file_sandbox.open_log_root") as log_root,
            patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
            patch("file_sandbox.which", return_value="/trusted/node"),
            patch("file_sandbox._trusted_path", side_effect=lambda path, _root: path),
            patch("file_sandbox.TemporaryDirectory") as temp_dir,
            patch("file_sandbox.subprocess.run", return_value=SimpleNamespace(stdout=b"0.0.0\n")),
            patch("file_sandbox.subprocess.Popen") as popen,
        ):
            log_root.return_value.__enter__.return_value = SimpleNamespace(mount=(1, 2), inode=3)
            temp_dir.return_value.name = str(self.root)
            with self.assertRaisesRegex(FileWorkerError, "require SRT version"):
                self.worker.read("run.log", 0)
        self.assertIsNone(self.worker._private)
        temp_dir.return_value.cleanup.assert_called_once_with()
        popen.assert_not_called()

    def test_startup_rejects_node_from_the_log_mount_before_launch(self):
        node = self.root / "node"
        node.touch(mode=0o700)
        bin_dir = self.root.parent / "bin"
        bin_dir.mkdir()
        (bin_dir / "node").symlink_to(node)
        root_alias = self.root.parent / "logs-alias"
        root_alias.symlink_to(self.root, target_is_directory=True)
        mount = SimpleNamespace(mount=(1, 2), inode=3)

        original_resolve = Path.resolve

        def resolve(path, **kwargs):
            # Simulate a filesystem alias whose spelling survives resolution.
            return path if path.is_relative_to(root_alias) else original_resolve(path, **kwargs)

        for search_dir in (self.root, bin_dir, root_alias):
            with (
                self.subTest(search_dir=search_dir),
                patch("file_sandbox.sys.platform", "darwin"),
                patch("file_sandbox.open_log_root", return_value=nullcontext(mount)),
                patch("file_sandbox.TRUSTED_PATH", str(search_dir)),
                patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
                patch.object(Path, "resolve", autospec=True, side_effect=resolve),
                patch("file_sandbox.subprocess.run", return_value=SimpleNamespace(stdout=b"0.0.0\n")) as version,
                patch("file_sandbox.subprocess.Popen") as popen,
            ):
                with self.assertRaisesRegex(FileWorkerError, "runtime and approved log directory must be separate"):
                    self.worker.read("run.log", 0)
                version.assert_not_called()
                popen.assert_not_called()

    def test_startup_uses_the_resolved_node_for_both_srt_commands(self):
        trusted = self.root.parent
        node = trusted / "node-bin"
        node.touch(mode=0o700)
        (trusted / "node").symlink_to(node)
        private = trusted / "private"
        private.mkdir()
        temp_dir = SimpleNamespace(name=str(private), cleanup=Mock())
        runtime = trusted / "srt"
        mount = SimpleNamespace(mount=(1, 2), inode=3)

        with (
            patch("file_sandbox.sys.platform", "darwin"),
            patch("file_sandbox.open_log_root", return_value=nullcontext(mount)),
            patch("file_sandbox.TRUSTED_PATH", str(trusted)),
            patch("file_sandbox.find_srt", return_value=runtime),
            patch("file_sandbox.TemporaryDirectory", return_value=temp_dir),
            patch("file_sandbox.subprocess.run", return_value=SimpleNamespace(stdout=b"0.0.84\n")) as version,
            patch("file_sandbox.subprocess.Popen") as popen,
            patch("file_sandbox.os.set_blocking"),
            patch("file_sandbox.os.killpg"),
            patch.object(self.worker, "_exchange", return_value={"ready": True}),
        ):
            try:
                self.worker._start()
            finally:
                self.worker.close()

        self.assertEqual(version.call_args.args[0], [str(node), str(runtime), "--version"])
        self.assertEqual(popen.call_args.args[0][:3], [str(node), str(runtime), "--settings"])

    def test_read_timeout_closes_the_worker_and_settings(self):
        self.worker._process = Mock()
        self.worker._private = Mock()
        process = self.worker._process
        private = self.worker._private
        with patch.object(self.worker, "_exchange", side_effect=TimeoutError), patch("file_sandbox.os.killpg"):
            with self.assertRaisesRegex(FileWorkerError, "timed out"):
                self.worker.read("run.log", 0)
        self.assertIsNone(self.worker._process)
        self.assertIsNone(self.worker._private)
        process.stdin.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()
        private.cleanup.assert_called_once_with()

    def test_cleanup_does_not_replace_a_worker_error_if_signal_is_denied(self):
        self.worker._process = Mock()
        self.worker._private = Mock()
        process = self.worker._process
        private = self.worker._private
        process.wait.side_effect = subprocess.TimeoutExpired("worker", 0.5)
        process.send_signal.side_effect = PermissionError
        with (
            patch.object(self.worker, "_exchange", side_effect=FileWorkerError("original error")),
            patch("file_sandbox.os.killpg", side_effect=PermissionError),
        ):
            with self.assertRaisesRegex(FileWorkerError, "original error"):
                self.worker.read("run.log", 0)
        process.stdin.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()
        private.cleanup.assert_called_once_with()

    def test_normal_file_error_keeps_the_worker_available(self):
        self.worker._process = Mock()
        self.addCleanup(setattr, self.worker, "_process", None)
        with patch.object(self.worker, "_exchange", return_value={"error": "File not found."}):
            with self.assertRaisesRegex(ValueError, "File not found"):
                self.worker.read("one.log", 0)
            self.assertIsNotNone(self.worker._process)

    def test_protocol_refuses_malformed_or_oversized_output(self):
        self.worker._process = Mock()
        self.worker._process.stdin.fileno.return_value = 10
        self.worker._process.stdout.fileno.return_value = 11
        self.addCleanup(setattr, self.worker, "_process", None)
        for output, error in (
            (b"{invalid}\n", "malformed output"),
            (b"x" * MAX_RESPONSE_BYTES, "exceeds its byte limit"),
        ):
            with (
                self.subTest(error=error),
                patch("file_sandbox._wait_ready"),
                patch("file_sandbox.os.write", side_effect=lambda _fd, data: len(data)),
                patch("file_sandbox.os.read", side_effect=(output[i:i+8192] for i in range(0, len(output), 8192))),
            ):
                with self.assertRaisesRegex(FileWorkerError, error):
                    self.worker._exchange({"op": "read", "path": "one.log", "offset": 0}, 1)

    def test_protocol_sends_the_path_as_json_data_and_parses_the_reply(self):
        self.worker._process = Mock()
        self.addCleanup(setattr, self.worker, "_process", None)
        message = {"op": "read", "path": "a\nfile.log", "offset": 0}
        with (
            patch("file_sandbox._wait_ready"),
            patch("file_sandbox.os.write", side_effect=lambda _fd, data: len(data)) as write,
            patch("file_sandbox.os.read", return_value=b'{"text":"a page","next_offset":null}\n'),
        ):
            result = self.worker._exchange(message, 1)
        packet = bytes(write.call_args.args[1])
        self.assertEqual(packet.count(b"\n"), 1)
        self.assertEqual(json.loads(packet), message)
        self.assertEqual(result, {"text": "a page", "next_offset": None})

"""Exercise SRT startup and the host side of the bounded worker protocol."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from file_sandbox import (  # noqa: E402
    MEMORY_BYTES,
    MAX_RESPONSE_BYTES,
    SRTWorker,
    FileWorkerError,
    _check_darwin_memory,
    sandbox_settings,
    worker_environment,
)
from tools import open_log_source  # noqa: E402


class SandboxWorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "logs"
        self.root.mkdir()
        self.worker = SRTWorker(self.root)
        self.addCleanup(self.worker.close)

    def _worker_temporary_directory(self, *, prefix, **_ignored):
        # Use the test host's scratch space while simulating macOS startup.
        return tempfile.TemporaryDirectory(prefix=prefix, dir=self.root.parent)

    def test_constructor_does_not_require_srt_or_a_read_only_mount(self):
        self.assertIsNone(self.worker._process)
        self.assertIsNone(self.worker._private)

    def test_linux_launcher_uses_srt_with_pinned_root_and_no_inherited_descriptors(self):
        runtime = Path("/trusted/srt/dist/cli.js")
        lib = Path("/trusted/lib.so")
        real_readlink = os.readlink
        with (
            patch("file_sandbox.sys.platform", "linux"),
            patch("file_sandbox.platform.machine", return_value="x86_64"),
            patch("file_sandbox.sysconfig.get_path", return_value=str(self.root.parent)),
            patch("file_sandbox.find_srt", return_value=runtime),
            patch("file_sandbox.which", return_value="/trusted/node"),
            patch("file_sandbox._trusted_path", side_effect=lambda path, _root: path),
            patch("file_sandbox.os.readlink", side_effect=lambda path, **kwargs:
                  "net:[18]" if path == "/proc/self/ns/net" else real_readlink(path, **kwargs)),
            patch("linux_sandbox.linux_runtime_paths", return_value={lib}),
            patch("linux_sandbox._reject_nested_mounts") as nested,
            patch("file_sandbox.TemporaryDirectory", side_effect=self._worker_temporary_directory),
            patch("file_sandbox.subprocess.run", side_effect=[
                SimpleNamespace(stdout=b"v22.12.0\n"), SimpleNamespace(stdout=b"0.0.84\n")
            ]) as version,
            patch("file_sandbox.subprocess.Popen") as popen,
            patch("file_sandbox.os.set_blocking"),
            patch.object(self.worker, "_exchange", return_value={"ready": True, "pid": 2}) as exchange,
        ):
            self.worker._start()
            self.worker._stop()
        nested.assert_called_once()
        self.assertEqual(os.fstat(nested.call_args.args[0]).st_ino, self.root.stat().st_ino)
        self.assertEqual(version.call_count, 2)
        popen.assert_called_once()
        argv = popen.call_args.args[0]
        self.assertEqual(argv[:3], ["/trusted/node", str(runtime), "--settings"])
        self.assertTrue(popen.call_args.kwargs["close_fds"])
        self.assertNotIn("pass_fds", popen.call_args.kwargs)
        init = exchange.call_args.args[0]
        self.assertEqual(init["network_namespace"], "net:[18]")
        self.assertEqual(init["root"], str(self.root))
        profile = json.loads(Path(init["settings"]).read_text(encoding="utf-8"))
        self.assertIn({"path": str(lib), "literal": True}, profile["filesystem"]["allowRead"])
        self.assertIn({"path": init["settings"], "literal": True}, profile["filesystem"]["denyRead"])
        self.assertEqual(profile["network"]["allowedDomains"], [])
        self.assertFalse(profile["network"]["allowAllUnixSockets"])
        self.assertIsNone(self.worker._process)

    def test_macos_worker_pins_live_exact_source_and_applies_read_only_policy(self):
        log = self.root / "run [1].log"
        log.write_text("approved")
        page = {"header": "", "text": "approved", "footer": "", "next_offset": None}
        ready = {"ready": True, "pid": 123}

        for source in (self.root, log):
            with self.subTest(source=source):
                worker = SRTWorker(source)
                self.addCleanup(worker.close)
                current_info = source.stat()
                descriptor = None

                @contextmanager
                def pin_source(path):
                    nonlocal descriptor
                    self.assertEqual(path, source)
                    with open_log_source(path) as (descriptor, info):
                        yield descriptor, info

                with (
                    patch("file_sandbox.sys.platform", "darwin"),
                    patch("file_sandbox.TemporaryDirectory", side_effect=self._worker_temporary_directory),
                    patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
                    patch("file_sandbox.which", return_value="/trusted/node"),
                    patch("file_sandbox._trusted_path", side_effect=lambda path, _root: path),
                    patch("file_sandbox.open_log_source", side_effect=pin_source) as pin,
                    patch("file_sandbox.subprocess.run", side_effect=[
                        SimpleNamespace(stdout=b"v22.12.0\n"), SimpleNamespace(stdout=b"0.0.84\n")
                    ]) as version,
                    patch("file_sandbox.subprocess.Popen") as popen,
                    patch("file_sandbox.os.set_blocking"),
                    patch("file_sandbox.os.getpgid", return_value=popen.return_value.pid),
                    patch("file_sandbox._check_darwin_memory"),
                    patch.object(worker, "_exchange", side_effect=[ready, page, ready, page]) as exchange,
                ):
                    self.assertEqual(worker.read(log.name, 0), page)
                    self.assertEqual(worker.read(log.name, 0), page)
                    opened = exchange.call_args_list[0].args[0]
                    self.assertEqual(exchange.call_args_list[2].args[0], opened)
                    self.assertEqual(opened["backend"], "darwin")
                    self.assertEqual(opened["root"], str(source))
                    self.assertEqual(opened["inode"], current_info.st_ino)
                    self.assertEqual(opened["device"], current_info.st_dev)
                    self.assertEqual(opened["selected_file"], log.name if source == log else None)
                    settings = Path(opened["settings"])
                    self.assertFalse(settings.is_relative_to(self.root))
                    filesystem = json.loads(settings.read_text())["filesystem"]
                    self.assertIn({"path": str(source), "literal": True}, filesystem["allowRead"])
                    self.assertIn({"path": str(source), "literal": True}, filesystem["denyWrite"])
                    if source == log:
                        self.assertNotIn({"path": str(self.root), "literal": True}, filesystem["allowRead"])
                    self.assertEqual(os.fstat(descriptor).st_ino, current_info.st_ino)
                    pin.assert_called_once_with(source)
                    self.assertEqual(version.call_count, 2)
                    self.assertEqual(popen.call_count, 2)

                    worker.close()
                    self.assertFalse(settings.exists())
                    with self.assertRaises(OSError):
                        os.fstat(descriptor)

    def test_macos_places_settings_outside_approved_temporary_directory(self):
        worker = SRTWorker(Path("/private/tmp"))
        self.addCleanup(worker.close)
        scratch = self.root.parent
        with (
            patch("file_sandbox.sys.platform", "darwin"),
            patch("file_sandbox.gettempdir", return_value=str(scratch)),
            patch("file_sandbox.TemporaryDirectory") as temporary,
            patch.object(worker, "_prepare_srt", side_effect=FileWorkerError("stop after scratch setup")),
        ):
            temporary.return_value.name = str(scratch / "harness-srt")
            with self.assertRaisesRegex(FileWorkerError, "stop after scratch setup"):
                worker.read("run.log", 0)
        temporary.assert_called_once_with(prefix="harness-srt-", dir=scratch)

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

    def test_settings_allow_the_python_framework_binary(self):
        framework = Path("/Library/Frameworks/Python.framework")
        version = framework / "Versions" / "3.13"
        python = version / "bin" / "python3.13"
        stdlib = version / "lib" / "python3.13"

        config = sandbox_settings(self.root, python, stdlib)
        reads = config["filesystem"]["allowRead"]
        self.assertIn({"path": str(version / "Python"), "literal": True}, reads)
        self.assertNotIn(str(framework), [entry["path"] for entry in reads])
        self.assertNotIn(str(version), [entry["path"] for entry in reads])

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
            patch("file_sandbox.open_log_source") as pin,
            patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
            patch("file_sandbox.which", return_value="/trusted/node"),
            patch("file_sandbox._trusted_path", side_effect=lambda path, _root: path),
            patch("file_sandbox.TemporaryDirectory") as temp_dir,
            patch("file_sandbox.subprocess.run", side_effect=[
                SimpleNamespace(stdout=b"v22.12.0\n"), SimpleNamespace(stdout=b"0.0.0\n")
            ]),
            patch("file_sandbox.subprocess.Popen") as popen,
        ):
            temp_dir.return_value.name = str(self.root)
            with self.assertRaisesRegex(FileWorkerError, "require SRT version"):
                self.worker.read("run.log", 0)
        self.assertIsNone(self.worker._private)
        temp_dir.return_value.cleanup.assert_called_once_with()
        pin.assert_not_called()
        popen.assert_not_called()

    def test_startup_rejects_node_from_the_log_source_before_launch(self):
        node = self.root / "node"
        node.touch(mode=0o700)
        bin_dir = self.root.parent / "bin"
        bin_dir.mkdir()
        (bin_dir / "node").symlink_to(node)
        root_alias = self.root.parent / "logs-alias"
        root_alias.symlink_to(self.root, target_is_directory=True)
        original_resolve = Path.resolve

        def resolve(path, **kwargs):
            # Simulate a filesystem alias whose spelling survives resolution.
            return path if path.is_relative_to(root_alias) else original_resolve(path, **kwargs)

        for search_dir in (self.root, bin_dir, root_alias):
            with (
                self.subTest(search_dir=search_dir),
                patch("file_sandbox.sys.platform", "darwin"),
                patch("file_sandbox.TemporaryDirectory", side_effect=self._worker_temporary_directory),
                patch("file_sandbox.TRUSTED_PATH", str(search_dir)),
                patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
                patch.object(Path, "resolve", autospec=True, side_effect=resolve),
                patch("file_sandbox.subprocess.run") as version,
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

        with (
            patch("file_sandbox.sys.platform", "darwin"),
            patch("file_sandbox.TRUSTED_PATH", str(trusted)),
            patch("file_sandbox.find_srt", return_value=runtime),
            patch("file_sandbox.TemporaryDirectory", return_value=temp_dir),
            patch("file_sandbox.subprocess.run", side_effect=[
                SimpleNamespace(stdout=b"v22.12.0\n"), SimpleNamespace(stdout=b"0.0.84\n")
            ]) as version,
            patch("file_sandbox.subprocess.Popen") as popen,
            patch("file_sandbox.os.set_blocking"),
            patch("file_sandbox.os.killpg"),
            patch("file_sandbox.os.getpgid") as getpgid,
            patch("file_sandbox._check_darwin_memory"),
            patch.object(self.worker, "_exchange", return_value={"ready": True, "pid": 123}),
        ):
            getpgid.return_value = popen.return_value.pid
            try:
                self.worker._start()
            finally:
                self.worker.close()

        self.assertEqual([entry.args[0] for entry in version.call_args_list], [
            [str(node), "--version"], [str(node), str(runtime), "--version"],
        ])
        self.assertEqual(popen.call_args.args[0][:3], [str(node), str(runtime), "--settings"])

    def test_read_timeout_closes_the_worker_and_settings(self):
        self.worker._process = Mock()
        self.worker._private = Mock()
        process = self.worker._process
        private = self.worker._private
        with (
            patch.object(self.worker, "_start"),
            patch.object(self.worker, "_exchange", side_effect=TimeoutError),
            patch("file_sandbox.os.killpg") as killpg,
        ):
            with self.assertRaisesRegex(FileWorkerError, "timed out"):
                self.worker.read("run.log", 0)
        self.assertIsNone(self.worker._process)
        self.assertIsNone(self.worker._private)
        process.stdin.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()
        killpg.assert_called_once_with(process.pid, signal.SIGKILL)
        private.cleanup.assert_called_once_with()

    def test_search_timeout_and_invalid_payloads_cleanup_without_host_fallback(self):
        valid_hit = {"path": "run.log", "line": 1, "offset": 0, "excerpt": "hit"}
        valid = {"matches": [valid_hit], "complete": True, "skipped": {}, "incomplete_reasons": []}
        for name, failure in (
            ("timeout", TimeoutError()),
            ("invalid line", {**valid, "matches": [{**valid_hit, "line": True}]}),
            ("invalid offset", {**valid, "matches": [{**valid_hit, "offset": -1}]}),
            ("absolute path", {**valid, "matches": [{**valid_hit, "path": "/outside.log"}]}),
            ("oversized excerpt", {**valid, "matches": [{**valid_hit, "excerpt": "é" * 257}]}),
            ("invalid coverage", {**valid, "complete": 1}),
        ):
            process, private = Mock(), Mock()
            options = {"side_effect": failure} if isinstance(failure, Exception) else {"return_value": failure}
            with (
                self.subTest(name=name),
                patch.object(self.worker, "_process", process),
                patch.object(self.worker, "_private", private),
                patch.object(self.worker, "_start"),
                patch.object(self.worker, "_exchange", **options),
                patch("file_sandbox.os.killpg") as killpg,
            ):
                with self.assertRaises(FileWorkerError):
                    self.worker.search_logs("hit", ".")
                self.assertIsNone(self.worker._process)
                self.assertIsNone(self.worker._private)
                process.stdin.close.assert_called_once_with()
                process.stdout.close.assert_called_once_with()
                private.cleanup.assert_called_once_with()
                killpg.assert_called_once_with(process.pid, signal.SIGKILL)

    def test_cleanup_does_not_replace_a_worker_error_if_signal_is_denied(self):
        self.worker._process = Mock()
        self.worker._private = Mock()
        process = self.worker._process
        private = self.worker._private
        process.wait.side_effect = subprocess.TimeoutExpired("worker", 0.5)
        process.kill.side_effect = PermissionError
        with (
            patch.object(self.worker, "_start"),
            patch.object(self.worker, "_exchange", side_effect=FileWorkerError("original error")),
            patch("file_sandbox.os.killpg", side_effect=PermissionError),
        ):
            with self.assertRaisesRegex(FileWorkerError, "original error"):
                self.worker.read("run.log", 0)
        process.stdin.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()
        private.cleanup.assert_called_once_with()

    def test_normal_file_error_stops_process_but_keeps_source_available(self):
        self.worker._process = Mock()
        self.worker._private = Mock()
        with (
            patch.object(self.worker, "_start"),
            patch.object(self.worker, "_exchange", return_value={"error": "File not found."}),
            patch("file_sandbox.os.killpg"),
        ):
            with self.assertRaisesRegex(ValueError, "File not found"):
                self.worker.read("one.log", 0)
            self.assertIsNone(self.worker._process)
            self.worker._private.cleanup.assert_not_called()

    def test_macos_memory_monitor_checks_worker_footprint_and_fails_closed(self):
        def measure(_pid, _layout, pointer):
            pointer._obj.footprint = MEMORY_BYTES + 1
            return 0

        with patch("file_sandbox._proc_pid_rusage", return_value=measure):
            with self.assertRaisesRegex(FileWorkerError, "exceeded its memory budget"):
                _check_darwin_memory(123)
        with patch("file_sandbox._proc_pid_rusage", return_value=Mock(return_value=-1)):
            with self.assertRaisesRegex(FileWorkerError, "Could not check"):
                _check_darwin_memory(123)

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

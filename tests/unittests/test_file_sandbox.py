"""Exercise SRT startup and the host side of the bounded worker protocol."""

import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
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
from log_mount import _copy_logs  # noqa: E402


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

    def test_linux_launcher_passes_pinned_source_and_seccomp_descriptors(self):
        command = ["/usr/bin/bwrap", "--unshare-net"]
        init = {"op": "open", "backend": "linux", "root": "/logs"}
        active = False

        @contextmanager
        def command_context(source, *_runtime):
            nonlocal active
            self.assertEqual(source, self.root)
            active = True
            try:
                yield command, (20, 21), init
            finally:
                active = False

        def launch(argv, **kwargs):
            self.assertTrue(active)
            self.assertEqual(argv, command)
            self.assertTrue(kwargs["close_fds"])
            self.assertEqual(kwargs["pass_fds"], (20, 21))
            self.assertFalse(kwargs["shell"])
            self.assertNotEqual(Path(kwargs["cwd"]), self.root)
            return Mock()

        with (
            patch("file_sandbox.sys.platform", "linux"),
            patch("linux_sandbox.linux_worker_command", side_effect=command_context),
            patch("file_sandbox.subprocess.Popen", side_effect=launch) as popen,
            patch("file_sandbox.os.set_blocking"),
            patch.object(self.worker, "_exchange", return_value={"ready": True, "pid": 2}) as exchange,
        ):
            self.worker._start()
            self.worker._stop()
        popen.assert_called_once()
        self.assertFalse(active)
        self.assertEqual(exchange.call_args.args[0], init)
        self.assertIsNone(self.worker._process)

    def test_writable_root_mounts_one_read_only_snapshot_for_all_reads(self):
        (self.root / "subdir").mkdir()
        (self.root / "subdir" / "run.log").write_text("restore complete")
        os.mkfifo(self.root / "pipe")
        (self.root / ".api_key").write_text("test")
        with tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "outside.log").write_text("outside the approved root")
            (self.root / "link.log").symlink_to(Path(outside) / "outside.log")
            (self.root / "link-dir").symlink_to(outside, target_is_directory=True)
            self._check_owned_image()

    def test_selected_file_mount_contains_only_its_basename(self):
        source = self.root / "run [1].log"
        source.write_text("restore complete")
        (self.root / "sibling.log").write_text("unselected log")
        self.worker = SRTWorker(source)
        self.addCleanup(self.worker.close)
        self._check_owned_image(read_path=source.name)

    def test_snapshot_uses_separate_temp_directory_when_input_contains_default(self):
        (self.root / "run.log").write_text("restore complete")
        with tempfile.TemporaryDirectory() as folder:
            alternative = Path(folder).resolve()
            with (
                patch("log_mount.MOUNT_PARENT", self.root),
                patch("log_mount.gettempdir", return_value=str(alternative)),
                patch("log_mount.mkdtemp", wraps=tempfile.mkdtemp) as create_workspace,
            ):
                self._check_owned_image(read_path="run.log")
            create_workspace.assert_called_once_with(prefix="harness-logs-", dir=alternative)

    def test_snapshot_skips_a_nested_filesystem(self):
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "outside.log").write_text("do not stage")
        (self.root / "run.log").write_text("selected")

        real_fstatvfs = os.fstatvfs
        nested_inode = nested.stat().st_ino

        def filesystem(fd):
            info = real_fstatvfs(fd)
            return SimpleNamespace(f_fsid=info.f_fsid + (os.fstat(fd).st_ino == nested_inode))

        with tempfile.TemporaryDirectory() as snapshot, patch("log_mount.os.fstatvfs", side_effect=filesystem):
            _copy_logs(self.root, Path(snapshot))
            self.assertEqual([path.name for path in Path(snapshot).iterdir()], ["run.log"])

    def test_selecting_a_special_file_fails_before_image_creation(self):
        source = self.root / "pipe"
        os.mkfifo(source)
        with tempfile.TemporaryDirectory() as snapshot:
            with self.assertRaisesRegex(ValueError, "regular log file"):
                _copy_logs(source, Path(snapshot))

    def test_snapshot_rejects_symlinks_in_source_components(self):
        (self.root / "run.log").touch()
        (self.root.parent / "alias").symlink_to(self.root)
        with tempfile.TemporaryDirectory() as snapshot:
            with self.assertRaises(OSError):
                _copy_logs(self.root.parent / "alias" / "run.log", Path(snapshot))

    def test_snapshot_applies_file_byte_limit_before_copying(self):
        source = self.root / "run.log"
        source.write_text("1234")
        with tempfile.TemporaryDirectory() as snapshot, patch("log_mount.SNAPSHOT_BYTES", 3):
            with self.assertRaisesRegex(ValueError, "byte limit"):
                _copy_logs(source, Path(snapshot))
            self.assertFalse((Path(snapshot) / source.name).exists())

    def test_snapshot_applies_entry_and_time_limits(self):
        (self.root / "first.log").touch()
        (self.root / "second.log").touch()
        with tempfile.TemporaryDirectory() as snapshot, patch("log_mount.SNAPSHOT_ENTRIES", 1):
            with self.assertRaisesRegex(ValueError, "entry limit"):
                _copy_logs(self.root, Path(snapshot))
        with tempfile.TemporaryDirectory() as snapshot, patch("log_mount.monotonic", side_effect=[0, 31]):
            with self.assertRaisesRegex(ValueError, "time limit"):
                _copy_logs(self.root, Path(snapshot))

    def _check_owned_image(self, *, read_path="subdir/run.log", invalid_mount=False,
                           attach_fails=False, detach_fails=False):
        mounted = None
        workspace = None
        detached = []
        expected_page = {"header": "", "text": "restore complete", "footer": "", "next_offset": None}

        def run(command, **kwargs):
            nonlocal mounted, workspace
            self.assertFalse(kwargs.get("shell", False))
            if command[0] != "/usr/bin/hdiutil":
                return SimpleNamespace(stdout=b"0.0.84\n")
            verb = command[1]
            if verb == "create":
                snapshot = Path(command[command.index("-srcfolder") + 1])
                workspace = snapshot.parent
                self.addCleanup(shutil.rmtree, workspace, ignore_errors=True)
                self.assertIn("UDRO", command)
                if not invalid_mount and not attach_fails:
                    files = [str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if not path.is_dir()]
                    self.assertEqual(files, [read_path])
                    self.assertEqual((snapshot / read_path).read_text(), "restore complete")
                    self.assertFalse((snapshot / "link-dir").is_symlink())
                return
            if verb == "attach":
                self.assertIn("-readonly", command)
                mounted = Path(command[command.index("-mountpoint") + 1])
                if attach_fails:
                    raise subprocess.CalledProcessError(1, command)
                return
            self.assertEqual(verb, "detach")
            self.assertEqual(command[-1], str(mounted))
            if not invalid_mount and not attach_fails:
                self.assertEqual(popen.return_value.wait.call_count, 2)
            detached.append(mounted)
            if detach_fails:
                raise subprocess.CalledProcessError(1, command)
            mounted = None

        @contextmanager
        def log_root(path):
            if invalid_mount:
                raise ValueError("File tools require a log directory on a read-only mount.")
            self.assertEqual(path, mounted)
            yield SimpleNamespace(mount=(1, 2), inode=3)

        node = self.root.parent / "node"
        node.touch(mode=0o700)
        ready = {"ready": True, "pid": 123}
        with (
            patch("file_sandbox.sys.platform", "darwin"),
            patch("file_sandbox.open_log_root", side_effect=log_root),
            patch("file_sandbox.which", return_value=str(node)),
            patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
            patch("file_sandbox.subprocess.run", side_effect=run),
            patch("file_sandbox.os.path.ismount", side_effect=lambda path: Path(path) == mounted),
            patch("file_sandbox.subprocess.Popen") as popen,
            patch("file_sandbox.os.set_blocking"),
            patch("file_sandbox.os.killpg") as killpg,
            patch("file_sandbox.os.getpgid") as getpgid,
            patch("file_sandbox._check_darwin_memory"),
            patch.object(self.worker, "_exchange", side_effect=[ready, expected_page, ready, expected_page]) as exchange,
        ):
            getpgid.return_value = popen.return_value.pid
            if invalid_mount or attach_fails:
                error = "read-only mount" if invalid_mount else "attach the read-only log image"
                with self.assertRaisesRegex(FileWorkerError, error):
                    self.worker.read(read_path, 0)
                popen.assert_not_called()
                exchange.assert_not_called()
            else:
                self.assertEqual(self.worker.read(read_path, 0), expected_page)
                self.assertEqual(self.worker.read(read_path, 0), expected_page)
                opened = exchange.call_args_list[0].args[0]
                self.assertEqual(opened["root"], str(mounted))
                self.assertEqual(opened["mount"], (1, 2))
                self.assertEqual(opened["inode"], 3)
                self.assertEqual(opened["selected_file"], self.worker.source.name if self.worker.source.is_file() else None)
                settings = json.loads(Path(opened["settings"]).read_text())
                allowed = settings["filesystem"]["allowRead"]
                self.assertIn({"path": str(mounted), "literal": True}, allowed)
                self.assertNotIn({"path": str(self.root), "literal": True}, allowed)
                self.assertNotIn({"path": str(self.worker.source), "literal": True}, allowed)
                self.assertEqual(popen.call_count, 2)
                self.assertIsNone(self.worker._process)
                self.assertEqual(detached, [])
                killpg.assert_not_called()
            self.worker.close()
        self.assertEqual(len(detached), 1)
        self.assertIsNotNone(workspace)
        self.assertEqual(workspace.exists(), detach_fails)

    def test_worker_rejects_an_attached_image_without_a_read_only_mount(self):
        self._check_owned_image(invalid_mount=True)

    def test_worker_detaches_a_partially_attached_image_after_failure(self):
        self._check_owned_image(attach_fails=True)

    def test_detach_failure_preserves_the_original_error_and_image(self):
        with self.assertWarnsRegex(RuntimeWarning, "Could not clean up temporary log image"):
            self._check_owned_image(invalid_mount=True, detach_fails=True)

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
            patch("file_sandbox.read_only_log_path") as mount,
            patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
            patch("file_sandbox.which", return_value="/trusted/node"),
            patch("file_sandbox._trusted_path", side_effect=lambda path, _root: path),
            patch("file_sandbox.TemporaryDirectory") as temp_dir,
            patch("file_sandbox.subprocess.run", return_value=SimpleNamespace(stdout=b"0.0.0\n")),
            patch("file_sandbox.subprocess.Popen") as popen,
        ):
            temp_dir.return_value.name = str(self.root)
            with self.assertRaisesRegex(FileWorkerError, "require SRT version"):
                self.worker.read("run.log", 0)
        self.assertIsNone(self.worker._private)
        temp_dir.return_value.cleanup.assert_called_once_with()
        mount.assert_not_called()
        popen.assert_not_called()

    def test_startup_rejects_node_from_the_log_mount_before_launch(self):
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
                patch("file_sandbox.read_only_log_path") as prepare_mount,
                patch("file_sandbox.TRUSTED_PATH", str(search_dir)),
                patch("file_sandbox.find_srt", return_value=Path("/trusted/srt")),
                patch.object(Path, "resolve", autospec=True, side_effect=resolve),
                patch("file_sandbox.subprocess.run", return_value=SimpleNamespace(stdout=b"0.0.0\n")) as version,
                patch("file_sandbox.subprocess.Popen") as popen,
            ):
                with self.assertRaisesRegex(FileWorkerError, "runtime and approved log directory must be separate"):
                    self.worker.read("run.log", 0)
                prepare_mount.assert_not_called()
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
        mounted = trusted / "mounted"
        mount = SimpleNamespace(mount=(1, 2), inode=3)

        with (
            patch("file_sandbox.sys.platform", "darwin"),
            patch("file_sandbox.read_only_log_path", return_value=nullcontext((mounted, None))),
            patch("file_sandbox.open_log_root", return_value=nullcontext(mount)),
            patch("file_sandbox.TRUSTED_PATH", str(trusted)),
            patch("file_sandbox.find_srt", return_value=runtime),
            patch("file_sandbox.TemporaryDirectory", return_value=temp_dir),
            patch("file_sandbox.subprocess.run", return_value=SimpleNamespace(stdout=b"0.0.84\n")) as version,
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

        self.assertEqual(version.call_args.args[0], [str(node), str(runtime), "--version"])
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

    def test_normal_file_error_stops_process_but_keeps_mount_available(self):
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

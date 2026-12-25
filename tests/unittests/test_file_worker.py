"""Exercise the worker's startup checks through its JSON protocol."""

import io
import json
import os
import resource
import sys
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import file_worker  # noqa: E402
from tools import LogDirectory  # noqa: E402


class FileWorkerStartupTests(unittest.TestCase):
    def setUp(self):
        self.root = LogDirectory(fd=7, mount=(12, 34))
        self.inode = 56
        self.root_path = Path("/approved-logs")
        self.settings_path = "/host/settings.json"
        self.request = {"op": "read", "path": "jobs/run.log", "offset": 3}
        init = {
            "op": "open",
            "backend": "darwin",
            "root": str(self.root_path),
            "settings": self.settings_path,
            "device": self.root.mount[1],
            "inode": self.inode,
        }
        messages = (init, self.request)
        incoming = io.BytesIO(b"".join((json.dumps(message) + "\n").encode("ascii") for message in messages))
        self.input = incoming
        self.output = io.BytesIO()

        streams = SimpleNamespace(
            stdin=SimpleNamespace(buffer=incoming),
            stdout=SimpleNamespace(buffer=self.output),
        )
        self.worker_os = SimpleNamespace(
            open=Mock(side_effect=PermissionError), close=Mock(), O_RDONLY=os.O_RDONLY, getpid=lambda: 123
        )

        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(file_worker, "sys", streams))
        patches.enter_context(patch.object(file_worker, "os", self.worker_os))
        self.enforce_limits = patches.enter_context(patch.object(file_worker, "enforce_limits"))
        self.open_root = patches.enter_context(
            patch.object(file_worker, "open_log_root", return_value=nullcontext(self.root))
        )
        self.open_live_source = patches.enter_context(
            patch.object(file_worker, "open_live_log_source", return_value=nullcontext(self.root))
        )
        self.read = patches.enter_context(patch.object(file_worker, "read"))

    def assert_startup_rejected(self, reason):
        with self.assertRaisesRegex(PermissionError, reason):
            file_worker.main()
        self.assertEqual(self.output.getvalue(), b"")
        self.read.assert_not_called()

    def test_readable_settings_reject_startup(self):
        self.worker_os.open.side_effect = None
        self.worker_os.open.return_value = 11

        self.assert_startup_rejected("sandbox filesystem policy is not active")

        self.worker_os.open.assert_called_once_with(self.settings_path, os.O_RDONLY)
        self.worker_os.close.assert_called_once_with(11)
        self.open_live_source.assert_not_called()

    def test_live_source_mismatch_rejects_startup(self):
        self.open_live_source.side_effect = PermissionError("The approved log source changed during startup.")

        self.assert_startup_rejected("approved log source changed during startup")

        self.open_live_source.assert_called_once_with(
            self.root_path, selected_file=None, device=self.root.mount[1], inode=self.inode
        )

    def test_denied_settings_and_matching_root_allow_reads_after_readiness(self):
        result = {"header": "file", "text": "log contents", "footer": "end", "next_offset": None}
        ready = {"ready": True, "pid": 123}

        def read_after_ready(_root, _path, _offset):
            self.enforce_limits.assert_called_once_with()
            self.assertEqual([json.loads(line) for line in self.output.getvalue().splitlines()], [ready])
            return result

        self.read.side_effect = read_after_ready

        file_worker.main()

        self.worker_os.open.assert_called_once_with(self.settings_path, os.O_RDONLY)
        self.worker_os.close.assert_not_called()
        self.open_live_source.assert_called_once_with(
            self.root_path, selected_file=None, device=self.root.mount[1], inode=self.inode
        )
        self.read.assert_called_once_with(self.root, self.request["path"], self.request["offset"])
        self.assertEqual([json.loads(line) for line in self.output.getvalue().splitlines()], [ready, result])

    def test_worker_rejects_a_second_operation(self):
        self.input.seek(0, 2)
        self.input.write(b'{"op":"read","path":"other.log"}\n')
        self.input.seek(0)
        self.read.return_value = {}
        with self.assertRaisesRegex(ValueError, "accepts only one"):
            file_worker.main()
        self.read.assert_called_once()

    def test_linux_readiness_checks_the_selected_read_only_file(self):
        filename = "one.log"
        init = {"op": "open", "backend": "linux", "root": "/logs", "inode": 88, "device": 99, "selected_file": filename}
        messages = (init, {"op": "read", "path": filename, "offset": 0})
        self.input.truncate(0)
        self.input.write(b"".join((json.dumps(message) + "\n").encode("ascii") for message in messages))
        self.input.seek(0)
        self.worker_os.lstat = Mock(side_effect=FileNotFoundError)
        self.read.return_value = {}
        with patch.object(file_worker, "open_log_file", return_value=nullcontext((8, SimpleNamespace(
            st_dev=99, st_ino=88
        )))) as open_file:
            file_worker.main()
        self.assertEqual([call.args[0] for call in self.worker_os.lstat.call_args_list],
                         ["/etc/shadow", "/home", "/proc", "/root"])
        self.open_root.assert_called_once_with(Path("/logs"), selected_file=filename)
        open_file.assert_called_once_with(self.root, filename)
        self.read.assert_called_once_with(self.root, filename, 0)


class FileWorkerLimitsTests(unittest.TestCase):
    def test_linux_sets_fresh_cpu_and_address_space_budgets(self):
        with patch.object(file_worker.sys, "platform", "linux"), patch.object(resource, "setrlimit") as set_limit:
            file_worker.enforce_limits()

        limits = dict(call.args for call in set_limit.call_args_list)
        self.assertEqual(limits[resource.RLIMIT_CPU], (file_worker.CPU_SECONDS, file_worker.CPU_SECONDS))
        self.assertEqual(limits[resource.RLIMIT_CORE], (0, 0))
        self.assertEqual(limits[resource.RLIMIT_AS], (file_worker.MEMORY_BYTES, file_worker.MEMORY_BYTES))

    def test_darwin_caps_new_mappings_before_serving_requests(self):
        startup_size = 500 * 1024 ** 3
        for previous, expected in (
            ((resource.RLIM_INFINITY, resource.RLIM_INFINITY), startup_size + file_worker.MEMORY_BYTES),
            ((startup_size + 4096, resource.RLIM_INFINITY), startup_size + 4096),
            ((startup_size + 4096, startup_size + 4096), startup_size + 4096),
        ):
            with (
                self.subTest(previous=previous),
                patch.object(file_worker.sys, "platform", "darwin"),
                patch.object(resource, "getrlimit", return_value=previous),
                patch.object(file_worker, "_darwin_virtual_size", return_value=startup_size),
                patch.object(resource, "setrlimit") as set_limit,
            ):
                file_worker.enforce_limits()
                set_limit.assert_any_call(resource.RLIMIT_AS, (expected, expected))

    def test_darwin_refuses_to_continue_without_a_startup_memory_measurement(self):
        with (
            patch.object(file_worker.sys, "platform", "darwin"),
            patch.object(file_worker, "_darwin_virtual_size", side_effect=RuntimeError("unavailable")),
            patch.object(resource, "setrlimit"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                file_worker.enforce_limits()

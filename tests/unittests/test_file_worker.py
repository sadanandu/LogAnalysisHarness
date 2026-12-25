"""Exercise the worker's startup checks through its JSON protocol."""

import io
import json
import os
import sys
import unittest
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import file_worker  # noqa: E402
from tools import LogDirectory  # noqa: E402


class FileWorkerStartupTests(unittest.TestCase):
    def setUp(self):
        self.root = LogDirectory(fd=7, mount=(12, 34), inode=56)
        self.root_path = Path("/approved-logs")
        self.settings_path = "/host/settings.json"
        self.request = {"op": "read", "path": "jobs/run.log", "offset": 3}
        init = {
            "op": "open",
            "root": str(self.root_path),
            "settings": self.settings_path,
            "mount": self.root.mount,
            "inode": self.root.inode,
        }
        messages = (init, self.request)
        incoming = io.BytesIO(b"".join((json.dumps(message) + "\n").encode("ascii") for message in messages))
        self.output = io.BytesIO()

        streams = SimpleNamespace(
            stdin=SimpleNamespace(buffer=incoming),
            stdout=SimpleNamespace(buffer=self.output),
        )
        self.worker_os = SimpleNamespace(open=Mock(side_effect=PermissionError), close=Mock(), O_RDONLY=os.O_RDONLY)

        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(file_worker, "sys", streams))
        patches.enter_context(patch.object(file_worker, "os", self.worker_os))
        self.open_root = patches.enter_context(
            patch.object(file_worker, "open_log_root", return_value=nullcontext(self.root))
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
        self.open_root.assert_not_called()

    def test_mount_mismatch_rejects_startup(self):
        self.open_root.return_value = nullcontext(replace(self.root, mount=(12, 99)))

        self.assert_startup_rejected("approved log root changed during startup")

        self.open_root.assert_called_once_with(self.root_path)

    def test_inode_mismatch_rejects_startup(self):
        self.open_root.return_value = nullcontext(replace(self.root, inode=99))

        self.assert_startup_rejected("approved log root changed during startup")

        self.open_root.assert_called_once_with(self.root_path)

    def test_denied_settings_and_matching_root_allow_reads_after_readiness(self):
        result = {"header": "file", "text": "log contents", "footer": "end", "next_offset": None}

        def read_after_ready(_root, _path, _offset):
            self.assertEqual([json.loads(line) for line in self.output.getvalue().splitlines()], [{"ready": True}])
            return result

        self.read.side_effect = read_after_ready

        file_worker.main()

        self.worker_os.open.assert_called_once_with(self.settings_path, os.O_RDONLY)
        self.worker_os.close.assert_not_called()
        self.open_root.assert_called_once_with(self.root_path)
        self.read.assert_called_once_with(self.root, self.request["path"], self.request["offset"])
        self.assertEqual([json.loads(line) for line in self.output.getvalue().splitlines()], [{"ready": True}, result])

"""Exercise the installed SRT or Bubblewrap without a model or API key."""

import os
import signal
import socket
import subprocess
import sys
import sysconfig
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from file_sandbox import (  # noqa: E402
    SOURCE_DIR, SRTWorker, worker_environment,
)
from linux_sandbox import linux_worker_command  # noqa: E402


BOUNDARY_PROBE = """
import errno
import os
import sys

root, filename, outside, port, single_file = sys.argv[-5:]
file = root if sys.platform == "darwin" and single_file == "1" else os.path.join(root, filename)
with open(file) as selected:
    assert selected.read() == "approved"

def denied(operation, permitted_errors):
    try:
        operation()
    except OSError as error:
        assert error.errno in permitted_errors, error
    else:
        raise AssertionError("sandbox allowed a forbidden operation")

unreadable = {errno.ENOENT, errno.EACCES, errno.EPERM, errno.ENOTDIR}
denied(lambda: open(outside).close(), unreadable)
writes_denied = {errno.EACCES, errno.EPERM, errno.EROFS}
denied(lambda: os.close(os.open(file, os.O_WRONLY)), writes_denied)
denied(lambda: open(os.path.join(os.path.dirname(file), "new.log"), "x").close(), writes_denied)
if single_file == "1":
    denied(lambda: open(os.path.join(os.path.dirname(file), "run.log.1")).close(), unreadable)

if sys.platform == "darwin":
    import socket

    for path in ("/Users", "/private/etc", "/private/var/root"):
        denied(lambda: os.listdir(path), unreadable)
    denied(lambda: socket.create_connection(("127.0.0.1", int(port)), timeout=2).close(),
           {errno.EACCES, errno.EPERM})
else:
    import ctypes

    assert os.statvfs(root).f_flag & os.ST_RDONLY
    for path in ("/home", "/etc/shadow", "/root", "/proc"):
        assert not os.path.lexists(path), path
    assert os.statvfs("/").f_flag & os.ST_RDONLY
    libc = ctypes.CDLL(None, use_errno=True)
    for family in (1, 2):  # AF_UNIX, AF_INET
        assert libc.socket(family, 1, 0) == -1
        assert ctypes.get_errno() == errno.EPERM
"""


@unittest.skipUnless(os.environ.get("LOG_ANALYSIS_LIVE_SANDBOX") == "1", "live sandbox test is opt-in")
class LiveSandboxTests(unittest.TestCase):
    def test_read_only_log_access_hides_host_files_and_blocks_network(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "selected logs"
            source.mkdir()
            selected = source / "run [2].log"
            selected.write_text("approved", encoding="utf-8")
            (source / "run.log.1").write_text("rotated", encoding="utf-8")
            outside = root / "outside.log"
            outside.write_text("outside selection", encoding="utf-8")
            (source / "alias.log").symlink_to(selected)
            (source / "alias-dir").symlink_to(source, target_is_directory=True)
            os.mkfifo(source / "pipe.log")
            self.assertFalse(os.statvfs(source).f_flag & os.ST_RDONLY)

            for approved in (source, selected):
                with self.subTest(approved=approved):
                    with closing(SRTWorker(approved)) as worker:
                        self.assertEqual(worker.read(selected.name, 0)["text"], "approved")
                        self.assertIsNone(worker._process)
                        self.assertEqual(worker.read(selected.name, 1)["text"], "pproved")
                        paths = ["alias.log", "alias-dir/" + selected.name, "pipe.log", "../outside.log", str(outside)]
                        if approved == source:
                            self.assertEqual(worker.read("run.log.1", 0)["text"], "rotated")
                        else:
                            paths.append("run.log.1")
                        for path in paths:
                            with self.subTest(path=path), self.assertRaises(ValueError):
                                worker.read(path, 0)
                        self._probe_os_boundary(worker, approved, selected.name, outside)
                        scratch = Path(worker._private.name)
                    self.assertFalse(scratch.exists())

    def test_selected_logs_show_host_appends_during_the_same_question(self):
        initial = b"first line\n"
        appended = b"appended line\n"
        for single_file in (False, True):
            with self.subTest(single_file=single_file), TemporaryDirectory() as directory:
                source = Path(directory).resolve()
                log = source / "run.log"
                log.write_bytes(initial)
                approved = log if single_file else source

                with closing(SRTWorker(approved)) as worker:
                    self.assertEqual(worker.read(log.name, 0)["text"], initial.decode("ascii"))
                    with log.open("ab") as stream:
                        stream.write(appended)
                    self.assertEqual(worker.read(log.name, len(initial))["text"], appended.decode("ascii"))

    def _limited_worker_command(self, code):
        bootstrap = (
            f"import sys; sys.path.insert(0, {str(SOURCE_DIR)!r})\n"
            "from file_worker import MEMORY_BYTES, MAX_RESPONSE_BYTES, enforce_limits, send\n"
            "enforce_limits()\n"
        )
        return [sys.executable, "-I", "-B", "-c", bootstrap + code]

    def test_worker_resource_limits(self):
        cpu = subprocess.run(self._limited_worker_command("while True: pass"), timeout=10, check=False)
        self.assertIn(cpu.returncode, (-signal.SIGKILL, -signal.SIGXCPU))

        stdout = subprocess.run(
            self._limited_worker_command(
                "try:\n"
                "    send({'data': 'a' * MAX_RESPONSE_BYTES})\n"
                "except ValueError as error:\n"
                "    assert 'byte limit' in str(error)\n"
                "else:\n"
                "    raise AssertionError('Oversized result succeeded')\n"
            ),
            stdout=subprocess.PIPE, timeout=5, check=True,
        )
        self.assertEqual(stdout.stdout, b"")

    def test_worker_refuses_new_mapping_over_memory_budget(self):
        subprocess.run(
            self._limited_worker_command(
                "import errno, mmap, resource\n"
                "soft, hard = resource.getrlimit(resource.RLIMIT_AS)\n"
                "assert soft == hard and soft > 0 and soft != resource.RLIM_INFINITY\n"
                "with mmap.mmap(-1, mmap.PAGESIZE) as page:\n"
                "    page[0] = 42\n"
                "try:\n"
                "    mmap.mmap(-1, MEMORY_BYTES + mmap.PAGESIZE)\n"
                "except OSError as error:\n"
                "    assert error.errno == errno.ENOMEM, error\n"
                "else:\n"
                "    raise AssertionError('Address-space limit was not enforced')\n"
            ),
            timeout=5, check=True,
        )

    def _probe_os_boundary(self, worker, approved, filename, outside):
        single_file = "1" if approved.is_file() else "0"
        if sys.platform == "darwin":
            command, init = worker._mac_launch
            private = Path(init["settings"]).parent
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                with socket.create_connection(listener.getsockname(), timeout=2):
                    listener.accept()[0].close()
                subprocess.run(
                    [*command[:command.index("-c") + 1], BOUNDARY_PROBE, init["root"],
                     filename, str(outside), str(listener.getsockname()[1]), single_file],
                    cwd=private, env=worker_environment(private), check=True, timeout=10,
                )
        else:
            python = Path(sys._base_executable).resolve(strict=True)
            stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
            with linux_worker_command(approved, python, stdlib, SOURCE_DIR, BOUNDARY_PROBE) as (command, fds, init):
                subprocess.run(
                    [*command, init["root"], filename, str(outside), "0", single_file],
                    cwd=worker._private.name, env=worker_environment(Path(worker._private.name)),
                    pass_fds=fds, check=True, timeout=10,
                )


if __name__ == "__main__":
    unittest.main()

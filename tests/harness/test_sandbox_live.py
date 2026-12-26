"""Exercise the installed SRT without a model or API key."""

import os
import signal
import socket
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from file_sandbox import (  # noqa: E402
    SOURCE_DIR, FileWorkerError, SRTWorker, worker_environment,
)


BOUNDARY_PROBE = """
import errno
import os
import sys

root, filename, outside, port, single_file, host_network = sys.argv[-6:]
file = root if single_file == "1" else os.path.join(root, filename)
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
    import socket

    assert os.statvfs(root).f_flag & os.ST_RDONLY
    assert os.readlink("/proc/self/ns/net") != host_network
    denied(lambda: open("/etc/shadow").close(), unreadable)
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.socket(1, 1, 0) == -1  # AF_UNIX
    assert ctypes.get_errno() == errno.EPERM
    denied(lambda: socket.create_connection(("127.0.0.1", int(port)), timeout=2).close(),
           {errno.EACCES, errno.EPERM, errno.ECONNREFUSED, errno.ENETUNREACH})

"""


@unittest.skipUnless(os.environ.get("LOG_ANALYSIS_LIVE_SANDBOX") == "1", "live sandbox test is opt-in")
class LiveSandboxTests(unittest.TestCase):
    def _require_srt_worker(self, root):
        probe = root / "sandbox-probe"
        probe.write_text("probe", encoding="utf-8")
        try:
            with closing(SRTWorker(root)) as worker:
                self.assertEqual(worker.read(probe.name, 0)["text"], "probe")
        except FileWorkerError as error:
            raise unittest.SkipTest(f"live SRT worker unavailable on this platform: {error}") from error

    def test_read_only_log_access_hides_host_files_and_blocks_network(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self._require_srt_worker(root)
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
                self._require_srt_worker(source)
                log = source / "run.log"
                log.write_bytes(initial)
                approved = log if single_file else source

                with closing(SRTWorker(approved)) as worker:
                    self.assertEqual(worker.read(log.name, 0)["text"], initial.decode("ascii"))
                    with log.open("ab") as stream:
                        stream.write(appended)
                    self.assertEqual(worker.read(log.name, len(initial))["text"], appended.decode("ascii"))

    def test_search_then_read_live_appends_and_rotation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self._require_srt_worker(root)
            log = root / "rman_duplicate_spool_1"
            log.write_text("initial event\n", encoding="utf-8")
            other = root / "outside"
            other.mkdir()
            (other / "run.log").write_text("elsewhere event\n", encoding="utf-8")
            approved = root / "restore"
            approved.mkdir()
            log = log.rename(approved / log.name)
            (approved / "alias").symlink_to(other, target_is_directory=True)

            with closing(SRTWorker(approved)) as worker:
                first = worker.search_logs("event", ".")
                self.assertTrue(first["complete"])
                self.assertEqual([hit["excerpt"] for hit in first["matches"]], ["initial event"])
                self.assertIsNone(worker._process)
                with log.open("a", encoding="utf-8") as source:
                    source.write("appended event\n")
                appended = worker.search_logs("appended", log.name)["matches"][0]
                self.assertEqual(appended["offset"], len(b"initial event\n"))
                self.assertEqual(worker.read(appended["path"], appended["offset"])["text"], "appended event\n")

                log.rename(log.with_suffix(".1"))
                log.write_text("replacement event\n", encoding="utf-8")
                rotated = worker.search_logs("event", ".")
                self.assertTrue(rotated["complete"])
                self.assertEqual([hit["excerpt"] for hit in rotated["matches"]],
                                 ["replacement event", "initial event", "appended event"])
                self.assertFalse(worker.search_logs("absent", ".")["matches"])

    def test_pathological_regex_is_stopped_and_a_later_call_can_read(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self._require_srt_worker(root)
            (root / "run").write_text("a" * 64 + "!\n", encoding="utf-8")
            with closing(SRTWorker(root)) as worker:
                with self.assertRaises(FileWorkerError):
                    worker.search_logs(r"(a+)+$", "run")
                self.assertIsNone(worker._process)
                self.assertIsNone(worker._private)
                self.assertTrue(worker.read("run", 0)["text"].endswith("!\n"))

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
        command, init = worker._sandbox_launch
        private = Path(init["settings"]).parent
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            with socket.create_connection(listener.getsockname(), timeout=2):
                listener.accept()[0].close()
            subprocess.run(
                [*command[:command.index("-c") + 1], BOUNDARY_PROBE, init["root"], filename, str(outside),
                 str(listener.getsockname()[1]), single_file, init.get("network_namespace", "")],
                cwd=private, env=worker_environment(private), check=True, timeout=10,
            )


if __name__ == "__main__":
    unittest.main()

"""Exercise the installed SRT or Bubblewrap without a model or API key."""

import os
import select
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
    SOURCE_DIR, FileWorkerError, SRTWorker, _check_darwin_memory, worker_environment,
)
from linux_sandbox import linux_worker_command  # noqa: E402


BOUNDARY_PROBE = """
import errno
import os
import sys

mount, filename, outside, port = sys.argv[-4:]
assert os.statvfs(mount).f_flag & os.ST_RDONLY
with open(os.path.join(mount, filename)) as selected:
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
denied(lambda: open(os.path.join(mount, "new.log"), "w").close(),
       {errno.EACCES, errno.EPERM, errno.EROFS})

if sys.platform == "darwin":
    import socket

    for path in ("/Users", "/private/etc", "/private/var/root"):
        denied(lambda: os.listdir(path), unreadable)
    denied(lambda: socket.create_connection(("127.0.0.1", int(port)), timeout=2).close(),
           {errno.EACCES, errno.EPERM})
else:
    import ctypes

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
    def test_read_only_mount_hides_host_files_and_blocks_network(self):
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
                with self.subTest(approved=approved), closing(SRTWorker(approved)) as worker:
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
                    mac_mount = (
                        Path(worker._mac_launch[1]["root"]).parent if sys.platform == "darwin" else None
                    )
                self.assertFalse(scratch.exists())
                if mac_mount is not None:
                    self.assertFalse(mac_mount.exists())

    def test_worker_resource_limits(self):
        def command(code):
            bootstrap = (
                f"import sys; sys.path.insert(0, {str(SOURCE_DIR)!r})\n"
                "from file_worker import MEMORY_BYTES, MAX_RESPONSE_BYTES, enforce_limits, send\n"
                "enforce_limits()\n"
            )
            return [sys.executable, "-I", "-B", "-c", bootstrap + code]

        cpu = subprocess.run(command("while True: pass"), timeout=10, check=False)
        self.assertIn(cpu.returncode, (-signal.SIGKILL, -signal.SIGXCPU))

        stdout = subprocess.run(
            command(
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

        if sys.platform == "darwin":
            with subprocess.Popen(
                command(
                    "data = bytearray(b'x') * (MEMORY_BYTES + 16 * 1024 ** 2)\n"
                    "print('allocated', flush=True)\n"
                    "sys.stdin.buffer.read(1)\n"
                ),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            ) as process:
                try:
                    ready, _, _ = select.select([process.stdout], [], [], 5)
                    self.assertTrue(ready, "memory probe did not start")
                    self.assertEqual(process.stdout.readline(), b"allocated\n")
                    with self.assertRaisesRegex(FileWorkerError, "exceeded its memory budget"):
                        _check_darwin_memory(process.pid)
                finally:
                    if process.poll() is None:
                        process.kill()
        else:
            subprocess.run(
                command(
                    "try:\n"
                    "    data = bytearray(MEMORY_BYTES)\n"
                    "except MemoryError:\n"
                    "    pass\n"
                    "else:\n"
                    "    raise AssertionError('Address-space limit was not enforced')\n"
                ),
                timeout=5, check=True,
            )

    def _probe_os_boundary(self, worker, approved, filename, outside):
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
                     filename, str(outside), str(listener.getsockname()[1])],
                    cwd=private, env=worker_environment(private), check=True, timeout=10,
                )
        else:
            python = Path(sys._base_executable).resolve(strict=True)
            stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
            with linux_worker_command(approved, python, stdlib, SOURCE_DIR, BOUNDARY_PROBE) as (command, fds, init):
                subprocess.run(
                    [*command, init["root"], filename, str(outside), "0"],
                    cwd=worker._private.name, env=worker_environment(Path(worker._private.name)),
                    pass_fds=fds, check=True, timeout=10,
                )


if __name__ == "__main__":
    unittest.main()

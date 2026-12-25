import errno
import io
import os
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import linux_sandbox  # noqa: E402


class LinuxSandboxTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.logs = self.root / "input logs"
        self.logs.mkdir()
        self.selected = self.logs / "case.log"
        self.selected.write_text("selected", encoding="utf-8")
        (self.logs / "other.log").write_text("sibling", encoding="utf-8")
        self.python = self.root / "runtime" / "python3"
        self.stdlib = self.root / "runtime" / "stdlib"
        self.worker_files = self.root / "runtime" / "src"

    def test_launch_seals_empty_root_and_binds_only_selected_source_and_runtime(self):
        libs = {"/runtime/lib/libc.so.6": "/usr/lib/libc.so.6"}
        (self.stdlib / "site-packages").mkdir(parents=True)
        with (patch.object(linux_sandbox, "which", return_value="/usr/bin/bwrap") as which,
              patch.object(linux_sandbox, "_reject_nested_mounts") as check_mount,
              patch.object(linux_sandbox.platform, "machine", return_value="x86_64"),
              patch.object(linux_sandbox, "_library_bindings", return_value=libs)):
            for source, destination in ((self.logs, "/logs"), (self.selected, "/logs/case.log")):
                with self.subTest(source=source):
                    with linux_sandbox.linux_worker_command(
                        source, self.python, self.stdlib, self.worker_files, "probe"
                    ) as (argv, fds, init):
                        source_fd, seccomp_fd = fds
                        self.assertEqual(os.fstat(source_fd).st_ino, source.stat().st_ino)
                        self.assertEqual(os.read(seccomp_fd, 1024), linux_sandbox._no_network_filter("x86_64"))
                        self.assertEqual(init, {"op": "open", "backend": "linux", "root": "/logs",
                                                "device": source.stat().st_dev, "inode": source.stat().st_ino,
                                                "selected_file": source.name if source.is_file() else None})
                        self.assertEqual(argv[:3], ["/usr/bin/bwrap", "--die-with-parent", "--new-session"])
                        self.assertEqual(argv[argv.index("--tmpfs") + 1], "/")
                        bind = argv.index("--ro-bind-fd")
                        self.assertEqual(argv[bind:bind + 3], ["--ro-bind-fd", str(source_fd), destination])
                        self.assertEqual(argv[argv.index("--seccomp") + 1], str(seccomp_fd))
                        for required in ("--unshare-net", "--unshare-pid", "--clearenv", "--disable-userns"):
                            self.assertIn(required, argv)
                        for hidden in ("--proc", "--dev", "--bind", "/home", "/root", "/etc/shadow", "--share-net",
                                       str(source), str(self.logs / "other.log")):
                            self.assertNotIn(hidden, argv)
                        self.assertEqual(argv[-12:], ["--remount-ro", "/", "--chdir", "/", "--",
                                                     "/runtime/bin/python", "-I", "-S", "-B", "-c", "probe",
                                                     "/runtime/app"])
                    for fd in fds:
                        with self.assertRaises(OSError):
                            os.fstat(fd)
        which.assert_called_with("bwrap", path="/usr/bin:/bin")
        check_mount.assert_called_once()

    def test_missing_bubblewrap_does_not_prepare_a_source(self):
        with (patch.object(linux_sandbox, "which", return_value=None),
              patch.object(linux_sandbox, "open_log_source") as open_source,
              self.assertRaisesRegex(ValueError, "Bubblewrap")):
            with linux_sandbox.linux_worker_command(self.logs, self.python, self.stdlib, self.worker_files, ""):
                self.fail("unexpected worker command")
        open_source.assert_not_called()

    def test_nested_mount_requires_path_component_match_and_decodes_mountinfo(self):
        source = b"/path/input logs"
        ordinary = b"1 2 3:4 / /path/input\\040logs-other rw - ext4 /dev/sda rw\n"
        attached = b"2 1 3:4 / /path/input\\040logs/nested rw - ext4 /dev/sda rw\n"
        with (patch.object(linux_sandbox.os, "readlink", return_value=source),
              patch("builtins.open", return_value=io.BytesIO(ordinary))):
            linux_sandbox._reject_nested_mounts(8)
        with (patch.object(linux_sandbox.os, "readlink", return_value=source),
              patch("builtins.open", return_value=io.BytesIO(ordinary + attached)),
              self.assertRaisesRegex(ValueError, "nested mount")):
            linux_sandbox._reject_nested_mounts(8)

    def test_only_resolved_loader_and_named_libraries_are_bound(self):
        libraries = self.root / "runtime" / "lib"
        libraries.mkdir(parents=True)
        libc = libraries / "libc.so.6"
        libc.touch()
        loader = Path("/usr/lib64/ld-linux-x86-64.so.2")
        listing = (f"\tlinux-vdso.so.1 (0x123)\n\tlibc.so.6 => {libc} (0x456)\n\t{loader} (0x789)\n")
        with (patch.object(linux_sandbox, "which", return_value="/usr/bin/ldd"),
              patch.object(linux_sandbox.subprocess, "run", return_value=SimpleNamespace(stdout=listing)) as run,
              patch.object(Path, "resolve", autospec=True, side_effect=lambda path, strict: path)):
            self.assertEqual(linux_sandbox._library_bindings(self.python, self.stdlib),
                             {"/runtime/lib/libc.so.6": str(libc), str(loader): str(loader)})
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], ["/usr/bin/ldd", str(self.python)])
            self.assertEqual(run.call_args.kwargs["env"], {"PATH": "/usr/bin:/bin", "LC_ALL": "C"})

    def test_unresolved_python_dependency_fails_closed(self):
        with (patch.object(linux_sandbox, "which", return_value="/usr/bin/ldd"),
              patch.object(linux_sandbox.subprocess, "run", return_value=SimpleNamespace(stdout="lib.so => not found")),
              self.assertRaisesRegex(ValueError, "library was not found")):
            linux_sandbox._library_bindings(self.python, self.stdlib)

    def test_seccomp_blocks_network_syscalls_and_alternate_abis(self):
        # Evaluate the small BPF program against synthetic seccomp_data inputs.
        for machine, arch, socket, socketpair, read in (
            ("x86_64", 0xC000003E, 41, 53, 0), ("aarch64", 0xC00000B7, 198, 199, 63),
        ):
            program = list(struct.iter_unpack("=HBBI", linux_sandbox._no_network_filter(machine)))

            def evaluate(number, audit_arch):
                pc = 0
                accumulator = 0
                while True:
                    operation, yes, no, value = program[pc]
                    pc += 1
                    if operation == 0x20:
                        accumulator = {0: number, 4: audit_arch}[value]
                    elif operation == 0x15:
                        pc += yes if accumulator == value else no
                    elif operation == 0x35:
                        pc += yes if accumulator >= value else no
                    else:
                        self.assertEqual(operation, 0x06)
                        return value

            with self.subTest(machine=machine):
                for denied in (socket, socketpair, 425, socket | 0x40000000):
                    self.assertEqual(evaluate(denied, arch), 0x00050000 | errno.EPERM)
                self.assertEqual(evaluate(read, arch), 0x7FFF0000)
                self.assertEqual(evaluate(read, 0), 0x80000000)
        with self.assertRaisesRegex(ValueError, "x86_64 or aarch64"):
            linux_sandbox._no_network_filter("other")


if __name__ == "__main__":
    unittest.main()

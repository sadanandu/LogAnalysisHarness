import errno
import io
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import linux_sandbox  # noqa: E402
from file_worker import _no_network_filter  # noqa: E402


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
        self.runtime = self.root / "srt" / "dist" / "cli.js"
        self.seccomp = self.runtime.parent.parent / "vendor" / "seccomp" / "x64" / "apply-seccomp"
        self.seccomp.parent.mkdir(parents=True)
        self.seccomp.touch(mode=0o700)

    def test_missing_bubblewrap_does_not_resolve_libraries(self):
        with (patch.object(linux_sandbox, "which",
                           side_effect=lambda command, **kwargs: None if command == "bwrap" else f"/usr/bin/{command}"),
              patch.object(linux_sandbox.subprocess, "run") as ldd,
              self.assertRaisesRegex(ValueError, "Bubblewrap")):
            linux_sandbox.linux_runtime_paths(self.python, self.stdlib, self.runtime)
        ldd.assert_not_called()

    def test_missing_packaged_srt_seccomp_does_not_resolve_libraries(self):
        runtime = self.root / "missing" / "dist" / "cli.js"
        with (patch.object(linux_sandbox, "which", side_effect=lambda command, **kwargs: f"/usr/bin/{command}"),
              patch.object(linux_sandbox.subprocess, "run") as ldd,
              self.assertRaisesRegex(ValueError, "packaged x86-64 seccomp helper")):
            linux_sandbox.linux_runtime_paths(self.python, self.stdlib, runtime)
        ldd.assert_not_called()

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
        with (patch.object(linux_sandbox, "which", side_effect=lambda command, **kwargs: f"/usr/bin/{command}"),
              patch.object(linux_sandbox.subprocess, "run", return_value=SimpleNamespace(stdout=listing)) as run,
              patch.object(Path, "resolve", autospec=True, side_effect=lambda path, strict: path)):
            self.assertEqual(linux_sandbox.linux_runtime_paths(self.python, self.stdlib, self.runtime),
                             {libc, loader, self.seccomp, Path("/usr/bin/bash"), Path("/usr/bin/socat")})
            self.assertEqual([call.args[0] for call in run.call_args_list],
                             [["/usr/bin/ldd", binary] for binary in
                              (str(self.python), "/usr/bin/bash", "/usr/bin/socat")])
            self.assertEqual(run.call_args.kwargs["env"], {"PATH": "/usr/bin:/bin", "LC_ALL": "C"})

    def test_unresolved_python_dependency_fails_closed(self):
        with (patch.object(linux_sandbox, "which", side_effect=lambda command, **kwargs: f"/usr/bin/{command}"),
              patch.object(linux_sandbox.subprocess, "run", return_value=SimpleNamespace(stdout="lib.so => not found")),
              self.assertRaisesRegex(ValueError, "library was not found")):
            linux_sandbox.linux_runtime_paths(self.python, self.stdlib, self.runtime)

    def test_seccomp_blocks_network_syscalls_and_alternate_abis(self):
        # Evaluate the small BPF program against synthetic seccomp_data inputs.
        for machine, arch, socket, socketpair, read in (
            ("x86_64", 0xC000003E, 41, 53, 0), ("aarch64", 0xC00000B7, 198, 199, 63),
        ):
            program = list(struct.iter_unpack("=HBBI", _no_network_filter(machine)))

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
            _no_network_filter("other")


if __name__ == "__main__":
    unittest.main()

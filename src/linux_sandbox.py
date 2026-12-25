"""Build the filesystem and network boundary for a Linux file-tool process."""

import errno
import os
import platform
import re
import stat
import struct
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from shutil import which

from tools import open_log_source


TRUSTED_BIN_DIRS = "/usr/bin:/bin"
LOG_MOUNT = "/logs"
WORKER_DIR = "/runtime/app"
LIBRARY_DIR = "/runtime/lib"
# Linux audit architecture and socket/socketpair syscall numbers.
SOCKET_SYSCALLS = {"x86_64": (0xC000003E, 41, 53), "aarch64": (0xC00000B7, 198, 199)}
IO_URING_SETUP = 425


def _no_network_filter(machine: str) -> bytes:
    """Block even pathname UNIX sockets that are visible in the log mount."""
    if machine not in SOCKET_SYSCALLS:
        raise ValueError("Linux file tools require an x86_64 or aarch64 runtime.")
    audit_arch, socket, socketpair = SOCKET_SYSCALLS[machine]
    # Classic BPF opcodes from linux/filter.h. The seccomp_data fields load the
    # syscall number at byte 0 and the audit architecture at byte 4.
    load_word, eq, greater_or_equal, ret = 0x20, 0x15, 0x35, 0x06
    allow, deny, kill_process = 0x7FFF0000, 0x00050000 | errno.EPERM, 0x80000000
    instructions = [
        (load_word, 0, 0, 4),
        (eq, 1, 0, audit_arch),
        (ret, 0, 0, kill_process),
        (load_word, 0, 0, 0),
        (greater_or_equal, 3, 0, 0x40000000),  # Reject the x32 syscall ABI.
        (eq, 2, 0, socket),
        (eq, 1, 0, socketpair),
        (eq, 0, 1, IO_URING_SETUP),
        (ret, 0, 0, deny),
        (ret, 0, 0, allow),
    ]
    return b"".join(struct.pack("=HBBI", *instruction) for instruction in instructions)


@contextmanager
def _seccomp_fd() -> Iterator[int]:
    program = _no_network_filter(platform.machine())
    reader, writer = os.pipe()
    try:
        try:
            os.write(writer, program)
        finally:
            os.close(writer)
        yield reader
    finally:
        os.close(reader)


def _unescape_mount_path(field: bytes) -> bytes:
    """Decode the octal escapes used in Linux's mountinfo paths."""
    return re.sub(rb"\\([0-7]{3})", lambda match: bytes([int(match[1], 8)]), field)


def _reject_nested_mounts(fd: int) -> None:
    # Bubblewrap binds directories recursively. Reject pre-existing nested
    # mounts before launch; the worker separately checks each opened mount ID.
    source = os.readlink(os.fsencode(f"/proc/self/fd/{fd}"))
    with open("/proc/self/mountinfo", "rb") as table:
        for line in table:
            fields = line.split(b" ", 5)
            if _unescape_mount_path(fields[4]).startswith(source + b"/"):
                raise ValueError("The selected log directory contains a nested mount.")


def _library_bindings(python: Path, stdlib: Path) -> dict[str, str]:
    """Select only the trusted Python worker's dynamic libraries and loader."""
    ldd = which("ldd", path=TRUSTED_BIN_DIRS)
    if ldd is None:
        raise ValueError("Linux file tools require ldd to locate Python's runtime libraries.")
    native = stdlib / "lib-dynload"
    modules = (
        module
        for name in ("_ctypes", "_json", "_struct", "resource")
        for suffix in EXTENSION_SUFFIXES
        if (module := native / f"{name}{suffix}").is_file()
    )
    libraries = {}
    for executable in (python, *modules):
        # Inspect only the harness's trusted interpreter and standard-library extensions.
        try:
            result = subprocess.run(
                [ldd, str(executable)], cwd="/", env={"PATH": TRUSTED_BIN_DIRS, "LC_ALL": "C"},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=3.0, check=True, text=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise ValueError("Could not inspect the Linux file worker's Python libraries.") from None
        for line in result.stdout.splitlines():
            dependency = line.strip().rsplit(" (", 1)[0]
            soname, delimiter, library = dependency.partition(" => ")
            if not delimiter and not soname.startswith("/"):
                continue  # Kernel-provided virtual DSO.
            library = library if delimiter else soname
            if not library.startswith("/"):
                raise ValueError("A required Linux Python library was not found.")
            if delimiter:
                if "/" in soname or soname in ("", ".", ".."):
                    raise ValueError("Invalid Linux Python library name.")
                destination = f"{LIBRARY_DIR}/{soname}"
            else:
                # The ELF interpreter path embedded in the executable cannot be relocated.
                if not Path(library).is_relative_to("/usr") and not library.startswith(("/lib/", "/lib64/")):
                    raise ValueError("Unsupported Linux Python dynamic loader path.")
                destination = library
            absolute_library = str(Path(library).resolve(strict=True))
            if libraries.setdefault(destination, absolute_library) != absolute_library:
                raise ValueError("Conflicting Linux Python library paths.")
    return libraries


@contextmanager
def linux_worker_command(
    source: Path, python: Path, stdlib: Path, source_dir: Path, worker_code: str,
) -> Iterator[tuple[list[str], tuple[int, ...], dict]]:
    """Yield an isolated command and keep its input descriptors open through launch."""
    bwrap = which("bwrap", path=TRUSTED_BIN_DIRS)
    if bwrap is None:
        raise ValueError("Linux file tools require Bubblewrap 0.10 or later with --ro-bind-fd support.")

    with open_log_source(source) as (source_fd, info), _seccomp_fd() as network_fd:
        if stat.S_ISDIR(info.st_mode):
            selected_file = None
            destination = LOG_MOUNT
        else:
            selected_file = source.name
            destination = f"{LOG_MOUNT}/{selected_file}"

        sandbox_python = "/runtime/bin/python"
        sandbox_stdlib = f"/runtime/{sys.platlibdir}/python{sys.version_info.major}.{sys.version_info.minor}"
        args = [
            bwrap, "--die-with-parent", "--new-session", "--unshare-user", "--disable-userns",
            "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net", "--cap-drop", "ALL",
            "--clearenv", "--setenv", "HOME", "/", "--setenv", "LANG", "C",
            "--setenv", "LD_LIBRARY_PATH", LIBRARY_DIR, "--seccomp", str(network_fd),
            "--size", "1048576", "--tmpfs", "/", "--ro-bind-fd", str(source_fd), destination,
            "--ro-bind", str(python), sandbox_python, "--ro-bind", str(stdlib), sandbox_stdlib,
        ]
        for filename in ("tools.py", "file_worker.py"):
            args.extend(("--ro-bind", str(source_dir / filename), f"{WORKER_DIR}/{filename}"))
        for target, library in _library_bindings(python, stdlib).items():
            args.extend(("--ro-bind", library, target))
        for pkgdir in ("site-packages", "dist-packages"):
            if (stdlib / pkgdir).is_dir():
                hidden = f"{sandbox_stdlib}/{pkgdir}"
                args.extend(("--size", "4096", "--tmpfs", hidden, "--remount-ro", hidden))
        args.extend(("--remount-ro", "/", "--chdir", "/", "--", sandbox_python,
                     "-I", "-S", "-B", "-c", worker_code, WORKER_DIR))
        init = {"op": "open", "backend": "linux", "root": LOG_MOUNT,
                "device": info.st_dev, "inode": info.st_ino, "selected_file": selected_file}
        if selected_file is None:
            _reject_nested_mounts(source_fd)
        yield args, (source_fd, network_fd), init

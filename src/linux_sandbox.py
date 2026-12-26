"""Identify the minimum Linux runtime files allowed in the SRT sandbox."""

import os
import re
import subprocess
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from shutil import which


TRUSTED_BIN_DIRS = "/usr/bin:/bin"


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


def linux_runtime_paths(python: Path, stdlib: Path, runtime: Path) -> set[Path]:
    """Find the immutable programs and shared libraries SRT needs inside its Linux profile."""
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
    programs = [which(command, path=TRUSTED_BIN_DIRS) for command in ("bash", "socat", "bwrap", "rg")]
    if any(program is None for program in programs):
        raise ValueError("Linux SRT requires Bash, Bubblewrap, socat and ripgrep.")
    bash, socat = map(Path, programs[:2])
    seccomp = runtime.parent.parent / "vendor" / "seccomp" / "x64" / "apply-seccomp"
    if not seccomp.is_file() or not os.access(seccomp, os.X_OK):
        raise ValueError("Linux SRT requires its packaged x86-64 seccomp helper.")
    libraries = {bash, socat, seccomp}
    for executable in (python, bash, socat, *modules):
        # Inspect only the fixed runtime programs and interpreter extensions.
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
            path = Path(library)
            libraries.update((path, path.resolve(strict=True)))
    return libraries

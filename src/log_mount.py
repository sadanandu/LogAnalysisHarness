"""Prepare a read-only copy of the selected log file or directory on macOS."""

import errno
import os
import shutil
import stat
import subprocess
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import gettempdir, mkdtemp
from time import monotonic

from phoenix_tracer import trace_span
from tools import PRIVATE_NAMES, open_log_source


MOUNT_PARENT = Path("/private/tmp")
HDIUTIL = "/usr/bin/hdiutil"
SKIP_SOURCE_ERRORS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM)
SNAPSHOT_BYTES = 1024 ** 3
SNAPSHOT_ENTRIES = 100_000
SNAPSHOT_DEPTH = 64
SNAPSHOT_SECONDS = 30.0


def _copy_logs(source: Path, snapshot: Path) -> str | None:
    """Stage a bounded snapshot of regular files without following links or mounts."""
    deadline = monotonic() + SNAPSHOT_SECONDS
    bytes_left = SNAPSHOT_BYTES
    entries_left = SNAPSHOT_ENTRIES

    def check_deadline() -> None:
        if monotonic() >= deadline:
            raise ValueError("The log snapshot exceeded its preparation time limit.")

    def copy_file(fd: int, size: int, target: Path) -> None:
        nonlocal bytes_left
        if size > bytes_left:
            raise ValueError("The log snapshot exceeds its byte limit. Select a smaller directory or file.")
        bytes_left -= size
        with target.open("xb") as copy:
            while size:
                check_deadline()
                block = os.read(fd, min(size, 1024 * 1024))
                if not block:
                    break
                copy.write(block)
                size -= len(block)

    def copy_directory(directory_fd: int, target: Path, mount: tuple[int, int], depth: int) -> None:
        nonlocal entries_left
        if depth >= SNAPSHOT_DEPTH:
            raise ValueError("The log snapshot exceeds its directory depth limit.")
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                check_deadline()
                entries_left -= 1
                if entries_left < 0:
                    raise ValueError("The log snapshot exceeds its directory entry limit.")
                if entry.name.casefold() in PRIVATE_NAMES:
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        type_check, flags = stat.S_ISDIR, os.O_DIRECTORY
                    elif stat.S_ISREG(info.st_mode):
                        type_check, flags = stat.S_ISREG, os.O_NONBLOCK
                    else:
                        continue
                    if info.st_dev != mount[0]:
                        continue
                    fd = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=directory_fd)
                except OSError as error:
                    if error.errno not in SKIP_SOURCE_ERRORS:
                        raise
                    continue
                try:
                    opened = os.fstat(fd)
                    if not type_check(opened.st_mode) or (opened.st_dev, os.fstatvfs(fd).f_fsid) != mount:
                        continue
                    destination = target / entry.name
                    if flags == os.O_DIRECTORY:
                        destination.mkdir(mode=0o700)
                        copy_directory(fd, destination, mount, depth + 1)
                    else:
                        copy_file(fd, opened.st_size, destination)
                finally:
                    os.close(fd)

    with open_log_source(source) as (fd, info):
        if stat.S_ISDIR(info.st_mode):
            copy_directory(fd, snapshot, (info.st_dev, os.fstatvfs(fd).f_fsid), 0)
            return None
        copy_file(fd, info.st_size, snapshot / source.name)
        return source.name


def _hdiutil(private: Path, *args: str, timeout: int) -> None:
    subprocess.run(
        [HDIUTIL, *args],
        cwd=private,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        close_fds=True,
        timeout=timeout,
        check=True,
    )


@contextmanager
def read_only_log_path(source: Path) -> Iterator[tuple[Path, str | None]]:
    """Own a private read-only image from first file access through worker shutdown."""
    folded_source = Path(str(source).casefold())
    parent = MOUNT_PARENT
    if Path(str(parent).casefold()).is_relative_to(folded_source):
        parent = Path(gettempdir()).resolve(strict=True)
        if Path(str(parent).casefold()).is_relative_to(folded_source):
            raise ValueError("No temporary mount directory is available outside the approved log directory.")

    private = Path(mkdtemp(prefix="harness-logs-", dir=parent))
    mountpoint = private / "mounted"
    try:
        with trace_span("CHAIN: Mount read-only logs", "CHAIN"):
            snapshot = private / "snapshot"
            snapshot.mkdir(mode=0o700)
            mountpoint.mkdir(mode=0o700)
            image = private / "logs.dmg"
            selected = _copy_logs(source, snapshot)
            try:
                _hdiutil(
                    private, "create", "-srcfolder", str(snapshot),
                    "-fs", "Case-sensitive HFS+", "-format", "UDRO", str(image), timeout=120,
                )
            except (OSError, subprocess.SubprocessError):
                raise ValueError("Could not create the read-only log image.") from None
            shutil.rmtree(snapshot)
            try:
                _hdiutil(
                    private, "attach", "-readonly", "-nobrowse", "-noautoopen",
                    "-mount", "required", "-mountpoint", str(mountpoint), str(image), timeout=30,
                )
            except (OSError, subprocess.SubprocessError):
                raise ValueError("Could not attach the read-only log image.") from None
            if not os.path.ismount(mountpoint):
                raise ValueError("macOS did not mount the read-only log image.")
        yield mountpoint, selected
    finally:
        try:
            if os.path.ismount(mountpoint):
                with trace_span("CHAIN: Detach log image", "CHAIN"):
                    _hdiutil(private, "detach", str(mountpoint), timeout=15)
            # Remove the mountpoint itself before walking the temporary directory.
            with suppress(FileNotFoundError):
                mountpoint.rmdir()
            shutil.rmtree(private)
        except (OSError, subprocess.SubprocessError):
            warnings.warn(f"Could not clean up temporary log image at {private}.", RuntimeWarning)

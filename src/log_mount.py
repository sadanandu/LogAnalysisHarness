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
from tempfile import mkdtemp

from phoenix_tracer import trace_span


MOUNT_PARENT = Path("/private/tmp")
HDIUTIL = "/usr/bin/hdiutil"
SKIP_SOURCE_ERRORS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM)


def _copy_file(directory_fd: int, name: str, target: Path, mount: tuple[int, int]) -> bool:
    info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_dev != mount[0]:
        return False
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    with os.fdopen(fd, "rb") as log:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (info.st_dev, os.fstatvfs(fd).f_fsid) != mount:
            return False
        with target.open("xb") as copy:
            remaining = info.st_size
            while remaining and (block := log.read(min(remaining, 1024 * 1024))):
                copy.write(block)
                remaining -= len(block)
    return True


def _copy_logs(source: Path, snapshot: Path) -> None:
    """Copy regular files from the selected input without following links or mounts."""
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    is_directory = stat.S_ISDIR(source.lstat().st_mode)
    root_fd = os.open(source if is_directory else source.parent, directory_flags)
    try:
        mount = os.fstat(root_fd).st_dev, os.fstatvfs(root_fd).f_fsid
        if not is_directory:
            if not _copy_file(root_fd, source.name, snapshot / source.name, mount):
                raise ValueError("Select a regular log file or a log directory.")
            return

        for relative, dirs, files, directory_fd in os.fwalk(".", dir_fd=root_fd):
            opened_mount = os.fstat(directory_fd).st_dev, os.fstatvfs(directory_fd).f_fsid
            if opened_mount != mount:
                dirs.clear()
                continue
            target = snapshot / relative
            if relative != ".":
                target.mkdir(mode=0o700)
            for name in files:
                try:
                    _copy_file(directory_fd, name, target / name, mount)
                except OSError as error:
                    if error.errno not in SKIP_SOURCE_ERRORS:
                        raise
    finally:
        os.close(root_fd)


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
def read_only_log_path(source: Path) -> Iterator[Path]:
    """Own a private read-only image from first file access through worker shutdown."""
    if MOUNT_PARENT.is_relative_to(source):
        raise ValueError("The approved log directory must not contain the temporary mount directory.")

    private = Path(mkdtemp(prefix="harness-logs-", dir=MOUNT_PARENT))
    mountpoint = private / "mounted"
    try:
        with trace_span("CHAIN: Mount read-only logs", "CHAIN"):
            snapshot = private / "snapshot"
            snapshot.mkdir(mode=0o700)
            mountpoint.mkdir(mode=0o700)
            image = private / "logs.dmg"
            _copy_logs(source, snapshot)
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
        yield mountpoint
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

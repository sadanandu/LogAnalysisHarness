"""Open and read files within the approved log scope."""

import codecs
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TypedDict


READ_BYTES = 30 * 1024
MAX_PATH_BYTES = 4096
MAX_OFFSET = (1 << 63) - 1
# JSON escaping can expand a page or path by up to six times.
MAX_REQUEST_BYTES = 32 * 1024
MAX_RESPONSE_BYTES = 256 * 1024

DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
PRIVATE_NAMES = frozenset({".api_key", ".log-analysis-harness"})


class ReadResult(TypedDict):
    header: str
    text: str
    footer: str
    next_offset: Optional[int]


@dataclass(frozen=True)
class LogDirectory:
    fd: int
    mount: tuple[int, ...]
    selected_file: Optional[str] = None
    require_read_only_mount: bool = True


@dataclass(frozen=True)
class LogFile:
    fd: int
    name: str


def _validate_source_path(source: Path) -> None:
    raw_path = os.fsencode(source)
    if source.anchor != "/" or ".." in source.parts or b"\0" in raw_path or len(raw_path) > MAX_PATH_BYTES:
        raise ValueError("Use an absolute log path with no parent traversal.")

    # Keep system trees and entire home directories outside the log mount.
    # The normal use case of a particular log subdirectory under a home is allowed.
    path = Path(str(source).casefold())
    home = Path(str(Path.home()).casefold())
    hidden = (
        Path("/etc"), Path("/root"), Path("/proc"), Path("/sys"), Path("/dev"),
        Path("/system"), Path("/library"), Path("/private/etc"),
        Path("/private/var/root"), Path("/private/var/db"),
        home / ".ssh", home / ".aws", home / "library",
    )
    broad_home = len(path.parts) <= 3 and path.parts[1:2] in (("home",), ("users",))
    if (path == home or broad_home or PRIVATE_NAMES.intersection(path.parts)
            or any(path.is_relative_to(item) or item.is_relative_to(path) for item in hidden)):
        raise ValueError("Select a specific log file or folder outside protected system and account paths.")


@contextmanager
def open_log_source(source: Path) -> Iterator[tuple[int, os.stat_result]]:
    """Pin the selected host file or directory without following any symlink."""
    _validate_source_path(source)
    fd = os.open("/", DIRECTORY_FLAGS)
    try:
        for component in source.parts[1:-1]:
            child = os.open(component, DIRECTORY_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child

        before = os.stat(source.name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(before.st_mode):
            flags = DIRECTORY_FLAGS
        elif stat.S_ISREG(before.st_mode):
            flags = FILE_FLAGS
        else:
            raise ValueError("Select a regular log file or directory without symlinks.")
        child = os.open(source.name, flags, dir_fd=fd)
        try:
            info = os.fstat(child)
            if not os.path.samestat(before, info) or stat.S_IFMT(info.st_mode) != stat.S_IFMT(before.st_mode):
                raise ValueError("The selected log path changed while it was being opened.")
            yield child, info
        finally:
            os.close(child)
    finally:
        os.close(fd)


def path_parts(path: str) -> list[str]:
    """Accept only file paths relative to the log root."""
    if not isinstance(path, str) or not path or path.startswith("/") or "\0" in path:
        raise ValueError("Provide a root-relative file path.")
    if len(os.fsencode(path)) > MAX_PATH_BYTES:
        raise ValueError("The file path is too long.")
    parts = path.split("/")
    if ".." in parts:
        raise ValueError("Parent traversal is not allowed in a file path.")
    if PRIVATE_NAMES.intersection(part.casefold() for part in parts):
        raise ValueError("The path contains a reserved harness name.")
    if parts[-1] in ("", "."):
        raise ValueError("Provide a root-relative file path.")
    return [part for part in parts if part not in ("", ".")]


def validate_offset(offset: int) -> None:
    if type(offset) is not int or not 0 <= offset <= MAX_OFFSET:
        raise ValueError("Provide a nonnegative integer byte offset within the file offset range.")


def _linux_mount_id(fd: int) -> int:
    """Use statx on an open descriptor, including when /proc is hidden."""
    import ctypes
    import struct

    at_empty_path = 0x1000
    statx_mnt_id = 0x1000
    try:
        statx = ctypes.CDLL(None, use_errno=True).statx
    except AttributeError:
        raise ValueError("Linux file tools require statx mount IDs.") from None
    statx.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p)
    buffer = ctypes.create_string_buffer(256)
    if statx(fd, b"", at_empty_path, statx_mnt_id, buffer) != 0:
        raise ValueError("Could not identify the Linux log mount.")
    # Linux's statx ABI places the returned mask at byte 0 and stx_mnt_id at byte 144.
    mask, mount_id = struct.unpack_from("=I140xQ", buffer)
    if not mask & statx_mnt_id:
        raise ValueError("Linux file tools require statx mount IDs.")
    return mount_id


def _mount_identity(fd: int, info: os.stat_result, *, require_read_only: bool = True) -> tuple[int, ...]:
    """Return the filesystem and device identities for an opened descriptor."""
    fs = os.fstatvfs(fd)
    if require_read_only and not fs.f_flag & os.ST_RDONLY:
        raise ValueError("File tools require a log directory on a read-only mount.")
    filesystem = getattr(fs, "f_fsid", None)
    if filesystem is None:
        raise ValueError("Could not identify the log mount.")
    if sys.platform == "linux":
        return filesystem, info.st_dev, _linux_mount_id(fd)
    if not filesystem or not info.st_dev:
        raise ValueError("Could not identify the log mount.")
    return filesystem, info.st_dev


@contextmanager
def open_log_root(path: Path, *, selected_file: Optional[str] = None) -> Iterator[LogDirectory]:
    if selected_file is not None and ("/" in selected_file or path_parts(selected_file) != [selected_file]):
        raise ValueError("Provide a single log filename.")
    fd = os.open(path, DIRECTORY_FLAGS)
    try:
        info = os.fstat(fd)
        yield LogDirectory(fd, _mount_identity(fd, info), selected_file)
    finally:
        os.close(fd)


@contextmanager
def open_live_log_source(
    path: Path, *, selected_file: Optional[str], device: int, inode: int,
) -> Iterator[LogDirectory | LogFile]:
    """Reopen the pinned macOS source without crossing a symlink."""
    _validate_source_path(path)
    if selected_file is not None and (path.name != selected_file or path_parts(selected_file) != [selected_file]):
        raise ValueError("Provide a single log filename.")
    nofollow_any = getattr(os, "O_NOFOLLOW_ANY", None)
    if nofollow_any is None:
        raise ValueError("Live log access requires macOS support for O_NOFOLLOW_ANY.")

    # Darwin requires O_NOFOLLOW_ANY in place of O_NOFOLLOW.
    flags = (FILE_FLAGS if selected_file is not None else DIRECTORY_FLAGS) & ~os.O_NOFOLLOW
    fd = os.open(path, flags | nofollow_any)
    try:
        info = os.fstat(fd)
        is_expected_type = stat.S_ISREG if selected_file is not None else stat.S_ISDIR
        if not is_expected_type(info.st_mode) or (info.st_dev, info.st_ino) != (device, inode):
            raise PermissionError("The approved log source changed during startup.")
        if selected_file is not None:
            yield LogFile(fd, selected_file)
        else:
            identity = _mount_identity(fd, info, require_read_only=False)
            yield LogDirectory(fd, identity, require_read_only_mount=False)
    finally:
        os.close(fd)


def _check_mount(root: LogDirectory, fd: int, info: os.stat_result) -> None:
    if _mount_identity(fd, info, require_read_only=root.require_read_only_mount) != root.mount:
        raise ValueError("File tools cannot cross a mount boundary.")


@contextmanager
def open_log_file(root: LogDirectory | LogFile, path: str) -> Iterator[tuple[int, os.stat_result]]:
    """Walk from the open root and keep the checked descriptors alive."""
    parts = path_parts(path)
    if isinstance(root, LogFile):
        if parts != [root.name]:
            raise FileNotFoundError(path)
        yield root.fd, os.fstat(root.fd)
        return
    if root.selected_file is not None and parts != [root.selected_file]:
        raise FileNotFoundError(path)
    with ExitStack() as stack:
        directory_fd = root.fd
        _check_mount(root, directory_fd, os.fstat(directory_fd))
        for component in parts[:-1]:
            directory_fd = os.open(component, DIRECTORY_FLAGS, dir_fd=directory_fd)
            stack.callback(os.close, directory_fd)
            _check_mount(root, directory_fd, os.fstat(directory_fd))

        filename = parts[-1]
        if not stat.S_ISREG(os.stat(filename, dir_fd=directory_fd, follow_symlinks=False).st_mode):
            raise ValueError("read requires a regular file.")
        fd = os.open(filename, FILE_FLAGS, dir_fd=directory_fd)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("read requires a regular file.")
        if root.selected_file is not None and sys.platform == "linux":
            # A single-file bind mount is separate from its empty parent mount.
            _mount_identity(fd, info)
        else:
            _check_mount(root, fd, info)
        yield fd, info


def read(root: LogDirectory | LogFile, path: str, offset: int = 0) -> ReadResult:
    """Read at most 30 KiB, leaving unfinished UTF-8 for the next page."""
    validate_offset(offset)
    with open_log_file(root, path) as (fd, info):
        file_size = info.st_size
        byte_limit = max(0, min(file_size - offset, READ_BYTES))
        data = b""
        if byte_limit:
            with os.fdopen(fd, "rb", closefd=False) as source:
                source.seek(offset)
                data = source.read(byte_limit)
            if len(data) < byte_limit:
                file_size = min(offset + len(data), os.fstat(fd).st_size)

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = decoder.decode(data, final=offset + len(data) >= file_size)
    pending_bytes, _ = decoder.getstate()
    bytes_read = len(data) - len(pending_bytes)
    end_offset = offset + bytes_read
    bytes_remaining = max(0, file_size - end_offset)
    byte_range = f"{offset:,}–{end_offset - 1:,}" if bytes_read else f"none at offset {offset:,}"
    return {
        "header": (
            f"[File: {path} | Bytes: {byte_range} of {file_size:,} | "
            f"Read: {bytes_read:,} bytes]"
        ),
        "text": text,
        "footer": (
            f"[End of chunk. {bytes_remaining:,} bytes remaining. "
            "Check earlier tool results before re-reading.]"
        ),
        "next_offset": end_offset if bytes_remaining else None,
    }

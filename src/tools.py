"""Open and read files beneath an approved read-only log directory."""

import codecs
import os
import stat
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


class ReadResult(TypedDict):
    header: str
    text: str
    footer: str
    next_offset: Optional[int]


@dataclass(frozen=True)
class LogDirectory:
    fd: int
    mount: tuple[int, int]
    inode: int


def path_parts(path: str) -> list[str]:
    """Accept only file paths relative to the log root."""
    if not isinstance(path, str) or not path or path.startswith("/") or "\0" in path:
        raise ValueError("Provide a root-relative file path.")
    if len(os.fsencode(path)) > MAX_PATH_BYTES:
        raise ValueError("The file path is too long.")
    parts = path.split("/")
    if ".." in parts:
        raise ValueError("Parent traversal is not allowed in a file path.")
    if parts[-1] in ("", "."):
        raise ValueError("Provide a root-relative file path.")
    return [part for part in parts if part not in ("", ".")]


def validate_offset(offset: int) -> None:
    if type(offset) is not int or not 0 <= offset <= MAX_OFFSET:
        raise ValueError("Provide a nonnegative integer byte offset within the file offset range.")


def read_only_mount(fd: int, info: os.stat_result) -> tuple[int, int]:
    """Return the filesystem and device identities for an opened descriptor."""
    fs = os.fstatvfs(fd)
    if not fs.f_flag & os.ST_RDONLY:
        raise ValueError("File tools require a log directory on a read-only mount.")
    filesystem = getattr(fs, "f_fsid", None)
    if not filesystem or not info.st_dev:
        raise ValueError("Could not identify the read-only log mount.")
    return filesystem, info.st_dev


@contextmanager
def open_log_root(path: Path) -> Iterator[LogDirectory]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        yield LogDirectory(fd, read_only_mount(fd, info), info.st_ino)
    finally:
        os.close(fd)


def _check_mount(root: LogDirectory, fd: int, info: os.stat_result) -> None:
    if read_only_mount(fd, info) != root.mount:
        raise ValueError("File tools cannot cross a mount boundary.")


@contextmanager
def open_log_file(root: LogDirectory, path: str) -> Iterator[tuple[int, os.stat_result]]:
    """Walk from the open root and keep the checked descriptors alive."""
    parts = path_parts(path)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with ExitStack() as stack:
        directory_fd = root.fd
        _check_mount(root, directory_fd, os.fstat(directory_fd))
        for component in parts[:-1]:
            directory_fd = os.open(component, directory_flags, dir_fd=directory_fd)
            stack.callback(os.close, directory_fd)
            _check_mount(root, directory_fd, os.fstat(directory_fd))

        filename = parts[-1]
        if not stat.S_ISREG(os.stat(filename, dir_fd=directory_fd, follow_symlinks=False).st_mode):
            raise ValueError("read requires a regular file.")
        fd = os.open(filename, file_flags, dir_fd=directory_fd)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("read requires a regular file.")
        _check_mount(root, fd, info)
        yield fd, info


def read(root: LogDirectory, path: str, offset: int = 0) -> ReadResult:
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

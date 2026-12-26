"""Open, read, and search files within the approved log scope."""

import codecs
import json
import os
import re
import stat
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Optional, TypedDict


READ_BYTES = 30 * 1024
MAX_PATH_BYTES = 4096
MAX_OFFSET = (1 << 63) - 1
# JSON escaping can expand a page or path by up to six times.
MAX_REQUEST_BYTES = 32 * 1024
MAX_RESPONSE_BYTES = 256 * 1024

DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
PRIVATE_NAMES = frozenset({
    ".git", ".ssh", ".aws", ".codex", ".log-analysis-harness", ".api_key", ".netrc", ".npmrc", ".env",
})
SEARCH_MAX_BYTES = 64 * 1024 * 1024
SEARCH_MAX_ENTRIES = 10_000
SEARCH_MAX_HITS = 50
SEARCH_MAX_RESPONSE_BYTES = 32 * 1024
SEARCH_MAX_LINE_BYTES = 64 * 1024
SEARCH_MAX_EXCERPT_BYTES = 512
SEARCH_MAX_QUERY_BYTES = 1024
SEARCH_TIMEOUT = 0.5


class SearchHit(TypedDict):
    path: str
    line: int
    offset: int
    excerpt: str


class SearchResult(TypedDict):
    matches: list[SearchHit]
    complete: bool
    skipped: dict[str, int]
    incomplete_reasons: list[str]


class ExcludedLog(ValueError):
    """A file or directory excluded by the shared file policy."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _protected(name: str) -> bool:
    name = name.casefold()
    return name in PRIVATE_NAMES or name.startswith(".env.")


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
    if (path == home or broad_home or any(_protected(part) for part in path.parts)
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


def path_parts(path: str, *, allow_directory: bool = False) -> list[str]:
    """Accept only file paths relative to the log root."""
    if not isinstance(path, str) or not path or path.startswith("/") or "\0" in path:
        raise ValueError("Provide a root-relative file path.")
    if len(os.fsencode(path)) > MAX_PATH_BYTES:
        raise ValueError("The file path is too long.")
    parts = path.split("/")
    if ".." in parts:
        raise ValueError("Parent traversal is not allowed in a file path.")
    if any(_protected(part) for part in parts):
        raise ValueError("The path contains a reserved harness name.")
    if not allow_directory and parts[-1] in ("", "."):
        raise ValueError("Provide a root-relative file path.")
    return [part for part in parts if part not in ("", ".")]


def search_pattern(query: str) -> re.Pattern:
    if not isinstance(query, str) or not query.strip() or any(char in query for char in ("\r", "\n")):
        raise ValueError("Provide a nonempty, single-line search pattern.")
    if len(query) > SEARCH_MAX_QUERY_BYTES or len(query.encode("utf-8")) > SEARCH_MAX_QUERY_BYTES:
        raise ValueError("Search patterns must be at most 1 KiB.")
    try:
        return re.compile(query)
    except (re.error, OverflowError, RecursionError):
        raise ValueError("Invalid search pattern.") from None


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
    """Reopen the pinned sandbox source without crossing a symlink."""
    _validate_source_path(path)
    if selected_file is not None and (path.name != selected_file or path_parts(selected_file) != [selected_file]):
        raise ValueError("Provide a single log filename.")
    if sys.platform == "linux":
        nofollow_any = getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW)
        flags = (FILE_FLAGS if selected_file is not None else DIRECTORY_FLAGS) & ~os.O_NOFOLLOW
        fd = os.open(path, flags | nofollow_any)
        try:
            info = os.fstat(fd)
            is_expected_type = stat.S_ISREG if selected_file is not None else stat.S_ISDIR
            if not is_expected_type(info.st_mode) or (info.st_dev, info.st_ino) != (device, inode):
                raise PermissionError("The approved log source changed during startup.")
            mount = _mount_identity(fd, info)
            if selected_file is not None:
                yield LogFile(fd, selected_file)
            else:
                yield LogDirectory(fd, mount)
        finally:
            os.close(fd)
        return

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
        raise ExcludedLog("mount", "File tools cannot cross a mount boundary.")


@contextmanager
def _open_entry(
    root: LogDirectory, path: str, *, allow_directory: bool = False,
) -> Iterator[tuple[int, os.stat_result]]:
    parts = path_parts(path, allow_directory=allow_directory)
    if root.selected_file is not None and parts != [root.selected_file]:
        raise FileNotFoundError(path)
    with ExitStack() as stack:
        fd = root.fd
        info = os.fstat(fd)
        _check_mount(root, fd, info)
        for index, component in enumerate(parts):
            before = os.stat(component, dir_fd=fd, follow_symlinks=False)
            leaf = index == len(parts) - 1
            if stat.S_ISLNK(before.st_mode):
                raise ExcludedLog("symlink", "File tools do not follow symbolic links.")
            if stat.S_ISDIR(before.st_mode) and (not leaf or allow_directory):
                flags = DIRECTORY_FLAGS
            elif leaf and stat.S_ISREG(before.st_mode):
                flags = FILE_FLAGS
            else:
                raise ExcludedLog("special", "The path must select a regular file or a searchable directory.")
            if flags == FILE_FLAGS and before.st_nlink != 1:
                raise ExcludedLog("hard_link", "File tools do not read multiply linked files.")

            fd = os.open(component, flags, dir_fd=fd)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if not os.path.samestat(before, info) or stat.S_IFMT(before.st_mode) != stat.S_IFMT(info.st_mode):
                raise OSError("The log path changed while it was being opened.")
            if flags == FILE_FLAGS and info.st_nlink != 1:
                raise ExcludedLog("hard_link", "File tools do not read multiply linked files.")
            if leaf and root.selected_file is not None and sys.platform == "linux":
                # A single-file bind mount is separate from its empty parent mount.
                _mount_identity(fd, info)
            else:
                _check_mount(root, fd, info)
        yield fd, info


@contextmanager
def open_log_file(root: LogDirectory | LogFile, path: str) -> Iterator[tuple[int, os.stat_result]]:
    """Walk from the open root and keep the checked descriptors alive."""
    if isinstance(root, LogFile):
        if path_parts(path) != [root.name]:
            raise FileNotFoundError(path)
        info = os.fstat(root.fd)
        if info.st_nlink != 1:
            raise ExcludedLog("hard_link", "File tools do not read multiply linked files.")
        yield root.fd, info
    else:
        with _open_entry(root, path) as entry:
            yield entry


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



def _excerpt(line: str, position: int) -> str:
    prefix = line[max(0, position - SEARCH_MAX_EXCERPT_BYTES):position].encode("utf-8")
    suffix = line[position:position + SEARCH_MAX_EXCERPT_BYTES].encode("utf-8")
    prefix_bytes = min(len(prefix), max(SEARCH_MAX_EXCERPT_BYTES - len(suffix), SEARCH_MAX_EXCERPT_BYTES // 2))
    prefix = prefix[-prefix_bytes:] if prefix_bytes else b""
    return (prefix + suffix[:SEARCH_MAX_EXCERPT_BYTES - len(prefix)]).decode("utf-8", errors="ignore")


class _Search:
    def __init__(self, pattern: re.Pattern):
        self.pattern = pattern
        self.deadline = monotonic() + SEARCH_TIMEOUT
        self.bytes_left = SEARCH_MAX_BYTES
        self.entries_left = SEARCH_MAX_ENTRIES
        self.matches: list[SearchHit] = []
        self.skipped: dict[str, int] = {}
        self.reasons: set[str] = set()
        self.hit_bytes = 0

    def expired(self) -> bool:
        if monotonic() < self.deadline:
            return False
        self.reasons.add("deadline")
        return True

    def add_hit(self, path: str, number: int, offset: int, line: bytes) -> None:
        contents = line.decode("utf-8", errors="replace")
        match = self.pattern.search(contents)
        if match is None:
            return
        if len(self.matches) == SEARCH_MAX_HITS:
            self.reasons.add("matches")
            return
        hit = SearchHit(path=path, line=number, offset=offset, excerpt=_excerpt(contents, match.start()))
        size = len(json.dumps(hit, separators=(",", ":"))) + 1
        if self.hit_bytes + size >= SEARCH_MAX_RESPONSE_BYTES:
            self.reasons.add("response_bytes")
            return
        self.hit_bytes += size
        self.matches.append(hit)

    def scan(self, fd: int, size: int, path: str) -> None:
        # Provisional hits from a file are dropped if a later chunk contains NUL.
        original_count, original_bytes = len(self.matches), self.hit_bytes
        original_reasons = self.reasons.copy()
        position, line_start, number = 0, 0, 1
        partial = b""
        overlong = early_eof = False
        limit = min(size, self.bytes_left)
        while position < limit and not self.expired():
            chunk = os.pread(fd, min(SEARCH_MAX_LINE_BYTES, limit - position), position)
            if not chunk:
                self.reasons.add("early_eof")
                early_eof = True
                break
            self.bytes_left -= len(chunk)
            position += len(chunk)
            if b"\0" in chunk:
                del self.matches[original_count:]
                self.hit_bytes = original_bytes
                self.reasons = original_reasons
                raise ExcludedLog("binary", "The selected target contains binary data.")
            if {"matches", "response_bytes"} & self.reasons:
                continue
            segments = chunk.split(b"\n")
            chunk_offset = position - len(chunk)
            for index, segment in enumerate(segments):
                if index and not index % 64 and self.expired():
                    return
                overlong |= len(partial) + len(segment) > SEARCH_MAX_LINE_BYTES + 1
                if not overlong:
                    partial += segment
                if index == len(segments) - 1:
                    continue
                line_size = len(partial) if not overlong else SEARCH_MAX_LINE_BYTES + 2
                if overlong or line_size - partial.endswith(b"\r") > SEARCH_MAX_LINE_BYTES:
                    self.reasons.add("long_line")
                elif not {"matches", "response_bytes"} & self.reasons:
                    self.add_hit(path, number, line_start, partial.removesuffix(b"\r"))
                # The byte count of a terminated line includes the pieces
                # already consumed in earlier chunks, even for long lines.
                chunk_offset += len(segment) + 1
                line_start = chunk_offset
                number += 1
                partial = b""
                overlong = False
        if position == limit < size:
            self.reasons.add("scan_bytes")
        if "deadline" in self.reasons or {"matches", "response_bytes"} & self.reasons:
            return
        if position == size or early_eof:
            if overlong or len(partial) > SEARCH_MAX_LINE_BYTES:
                self.reasons.add("long_line")
            elif partial:
                self.add_hit(path, number, line_start, partial)

    def result(self) -> SearchResult:
        while True:
            result = SearchResult(matches=self.matches, complete=not self.reasons,
                                  skipped=self.skipped, incomplete_reasons=sorted(self.reasons))
            if len(json.dumps(result, separators=(",", ":"))) <= SEARCH_MAX_RESPONSE_BYTES:
                return result
            self.reasons.add("response_bytes")
            self.matches.pop()


def search_logs(root: LogDirectory | LogFile, query: str, path: str) -> SearchResult:
    """Search one file or a bounded set of files relative to an open log root."""
    path = "/".join(path_parts(path, allow_directory=True)) or "."
    search = _Search(search_pattern(query))
    pending = [path]
    while pending and not search.expired():
        target = pending.pop()
        explicit = target == path
        try:
            if isinstance(root, LogFile):
                entry = open_log_file(root, target)
            else:
                entry = _open_entry(root, target, allow_directory=True)
            with entry as (fd, info):
                if stat.S_ISDIR(info.st_mode):
                    if not search.entries_left:
                        search.reasons.add("entries")
                        continue
                    names = []
                    with os.scandir(fd) as entries:
                        for child in entries:
                            if search.expired():
                                break
                            names.append(child.name)
                            if len(names) > search.entries_left:
                                search.reasons.add("entries")
                                break
                    names.sort()
                    names = names[:search.entries_left]
                    search.entries_left -= len(names)
                    for name in reversed(names):
                        if _protected(name):
                            search.skipped["protected"] = search.skipped.get("protected", 0) + 1
                        elif name.startswith("."):
                            search.skipped["hidden"] = search.skipped.get("hidden", 0) + 1
                        else:
                            child = name if target == "." else f"{target}/{name}"
                            if len(os.fsencode(child)) <= MAX_PATH_BYTES:
                                pending.append(child)
                            else:
                                search.reasons.add("unreadable")
                else:
                    search.scan(fd, info.st_size, target)
        except ExcludedLog as error:
            if explicit:
                raise
            search.skipped[error.kind] = search.skipped.get(error.kind, 0) + 1
        except OSError:
            if explicit:
                raise
            search.reasons.add("unreadable")
        if search.reasons & {"scan_bytes", "matches", "response_bytes"}:
            break
    return search.result()

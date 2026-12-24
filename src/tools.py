"""Read bounded excerpts from local files."""

import codecs
import os
import stat
from pathlib import Path
from typing import Optional, TypedDict, Union


READ_BYTES = 30 * 1024


class ReadResult(TypedDict):
    header: str
    text: str
    footer: str
    next_offset: Optional[int]


def _open_nonblocking(path: str, flags: int) -> int:
    """Open the path with the nonblocking flag when the platform supports it."""
    # A path replaced by a FIFO between stat and open must not block the reader.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def read(path: Union[str, Path], offset: int = 0) -> ReadResult:
    """Read at most 30 KiB and report progress in zero-based byte offsets.

    Pass the returned next_offset to continue, or stop when it is None.
    Decode as UTF-8 and replace invalid bytes. File access errors propagate.
    """
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise ValueError("read requires a regular file")

    with open(path, "rb", opener=_open_nonblocking) as source:
        file_info = os.fstat(source.fileno())
        if not stat.S_ISREG(file_info.st_mode):
            raise ValueError("read requires a regular file")

        file_size = file_info.st_size
        byte_limit = max(0, min(file_size - offset, READ_BYTES))
        data = b""
        if byte_limit:
            source.seek(offset)
            data = source.read(byte_limit)
            if len(data) < byte_limit:
                # The file shrank during the read. Use the observed end of file.
                file_size = offset + len(data)
                if not data:
                    file_size = min(file_size, os.fstat(source.fileno()).st_size)

    # Leave an unfinished UTF-8 character for the next read.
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

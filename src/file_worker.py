"""Serve bounded file-tool requests under the sandbox profile."""

import json
import os
import resource
import sys
from pathlib import Path

from tools import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, open_log_file, open_log_root, read


CPU_SECONDS = 1
MEMORY_BYTES = 128 * 1024 * 1024


def enforce_limits() -> None:
    """Apply kernel limits before accepting any input from the parent."""
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))


def receive():
    data = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
    if not data:
        return None
    if len(data) > MAX_REQUEST_BYTES or not data.endswith(b"\n"):
        raise ValueError("Invalid file worker request.")
    message = json.loads(data)
    if not isinstance(message, dict):
        raise ValueError("Invalid file worker request.")
    return message


def send(message):
    data = (json.dumps(message, separators=(",", ":")) + "\n").encode("ascii")
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError("File worker result exceeds its byte limit.")
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _require_denied_settings(settings: str) -> None:
    # The owner can read the settings file outside SRT. The worker must not.
    try:
        fd = os.open(settings, os.O_RDONLY)
    except PermissionError:
        pass
    else:
        os.close(fd)
        raise PermissionError("The sandbox filesystem policy is not active.")


def _require_hidden_host_dirs() -> None:
    for path in ("/etc/shadow", "/home", "/proc", "/root"):
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        raise PermissionError("The sandbox filesystem policy is not active.")


def _verify_root(root, init: dict) -> None:
    if init.get("backend") == "linux":
        selected = init.get("selected_file")
        if selected is None:
            info = os.fstat(root.fd)
        else:
            with open_log_file(root, selected) as (_, info):
                pass
        if (info.st_dev, info.st_ino) == (init["device"], init["inode"]):
            return
    elif list(root.mount) == init["mount"] and root.inode == init["inode"]:
        return
    raise PermissionError("The approved log root changed during startup.")


def main() -> None:
    enforce_limits()
    init = receive()
    if not init or init.get("op") != "open":
        raise ValueError("Missing worker initialization.")

    if init.get("backend") == "linux":
        _require_hidden_host_dirs()
    else:
        _require_denied_settings(init["settings"])

    selected = init.get("selected_file")
    with open_log_root(Path(init["root"]), selected_file=selected) as root:
        _verify_root(root, init)
        send({"ready": True, "pid": os.getpid()})
        request = receive()
        if not request or request.get("op") != "read":
            raise ValueError("Unknown file worker operation.")
        try:
            result = read(root, request["path"], request["offset"])
        except FileNotFoundError:
            result = {"error": "File not found in the approved log directory."}
        except ValueError as error:
            result = {"error": str(error)}
        except OSError:
            result = {"error": "Could not read the selected file."}
        send(result)
        # Keep the footprint observable until the host receives the result.
        if sys.stdin.buffer.read(1):
            raise ValueError("The worker accepts only one file operation.")

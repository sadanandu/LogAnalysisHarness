"""Serve bounded file-tool requests under the sandbox profile."""

import json
import os
import sys
from pathlib import Path

from tools import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, open_log_root, read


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


def main() -> None:
    init = receive()
    if not init or init.get("op") != "open":
        raise ValueError("Missing worker initialization.")
    # The owner can read the settings file outside SRT. The worker must not.
    try:
        fd = os.open(init["settings"], os.O_RDONLY)
    except PermissionError:
        pass
    else:
        os.close(fd)
        raise PermissionError("The sandbox filesystem policy is not active.")

    with open_log_root(Path(init["root"])) as root:
        if list(root.mount) != init["mount"] or root.inode != init["inode"]:
            raise PermissionError("The approved log root changed during startup.")
        send({"ready": True})
        while (request := receive()) is not None:
            if request.get("op") != "read":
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

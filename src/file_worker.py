"""Serve bounded file-tool requests under the sandbox profile."""

import json
import os
import resource
import sys
from pathlib import Path

from tools import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, open_live_log_source, open_log_file, open_log_root, read


CPU_SECONDS = 1
MEMORY_BYTES = 128 * 1024 * 1024


def _darwin_virtual_size() -> int:
    """Read the worker's current mapped address space from libproc."""
    import ctypes

    class ProcTaskInfo(ctypes.Structure):
        # proc_taskinfo in the macOS SDK's sys/proc_info.h.
        _fields_ = [
            ("virtual_size", ctypes.c_uint64),
            ("remaining_sizes_and_times", ctypes.c_uint64 * 5),
            ("policy_and_counters", ctypes.c_int32 * 12),
        ]

    proc_pidtaskinfo = 4
    info = ProcTaskInfo()
    size = ctypes.sizeof(info)
    proc_pidinfo = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    proc_pidinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
    proc_pidinfo.restype = ctypes.c_int
    if proc_pidinfo(os.getpid(), proc_pidtaskinfo, 0, ctypes.byref(info), size) != size or not info.virtual_size:
        raise RuntimeError("Could not measure the macOS file worker's startup address space.")
    return info.virtual_size


def enforce_limits() -> None:
    """Apply kernel limits before accepting any input from the parent."""
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    limit = MEMORY_BYTES
    if sys.platform == "darwin":
        inherited = resource.getrlimit(resource.RLIMIT_AS)
        # macOS counts large startup mappings. Limit growth beyond that baseline.
        limit += _darwin_virtual_size()
        for existing in inherited:
            if existing != resource.RLIM_INFINITY:
                limit = min(limit, existing)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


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


def _verify_linux_root(root, init: dict) -> None:
    selected = init.get("selected_file")
    if selected is None:
        info = os.fstat(root.fd)
    else:
        with open_log_file(root, selected) as (_, info):
            pass
    if (info.st_dev, info.st_ino) != (init["device"], init["inode"]):
        raise PermissionError("The approved log root changed during startup.")


def main() -> None:
    enforce_limits()
    init = receive()
    if not init or init.get("op") != "open":
        raise ValueError("Missing worker initialization.")

    backend = init.get("backend")
    path = Path(init["root"])
    selected = init.get("selected_file")
    if backend == "linux":
        _require_hidden_host_dirs()
        source = open_log_root(path, selected_file=selected)
    elif backend == "darwin":
        _require_denied_settings(init["settings"])
        source = open_live_log_source(path, selected_file=selected, device=init["device"], inode=init["inode"])
    else:
        raise ValueError("Unknown file worker sandbox backend.")

    with source as root:
        if backend == "linux":
            _verify_linux_root(root, init)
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

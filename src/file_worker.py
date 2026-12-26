"""Serve bounded file-tool requests under the sandbox profile."""

import errno
import json
import os
import resource
import struct
import sys
from pathlib import Path

from tools import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, open_live_log_source, read, search_logs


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


def _require_denied_settings(settings: str, *, masked: bool = False) -> None:
    # The owner can read the settings outside SRT. Linux can mask the contents.
    try:
        fd = os.open(settings, os.O_RDONLY)
    except PermissionError:
        return
    except FileNotFoundError:
        if masked:
            return
        raise
    try:
        if masked and not os.read(fd, 1):
            return
    finally:
        os.close(fd)
    raise PermissionError("The sandbox filesystem policy is not active.")


def _no_network_filter(machine: str) -> bytes:
    """Deny new sockets and io_uring even inside SRT's isolated network."""
    socket_syscalls = {"x86_64": (0xC000003E, 41, 53), "aarch64": (0xC00000B7, 198, 199)}
    if machine not in socket_syscalls:
        raise ValueError("The Linux socket filter requires x86_64 or aarch64.")
    audit_arch, socket, socketpair = socket_syscalls[machine]
    # Classic seccomp BPF metadata supplies the syscall number and audit architecture.
    load_word, eq, greater_or_equal, ret = 0x20, 0x15, 0x35, 0x06
    allow, deny, kill = 0x7FFF0000, 0x00050000 | errno.EPERM, 0x80000000
    instructions = [
        (load_word, 0, 0, 4),
        (eq, 1, 0, audit_arch),
        (ret, 0, 0, kill),
        (load_word, 0, 0, 0),
        (greater_or_equal, 3, 0, 0x40000000),
        (eq, 2, 0, socket),
        (eq, 1, 0, socketpair),
        (eq, 0, 1, 425),  # io_uring_setup
        (ret, 0, 0, deny),
        (ret, 0, 0, allow),
    ]
    return b"".join(struct.pack("=HBBI", *instruction) for instruction in instructions)


def _require_linux_boundary(host_network: str) -> None:
    import ctypes

    if os.readlink("/proc/self/ns/net") == host_network:
        raise PermissionError("The sandbox network namespace is not isolated.")

    libc = ctypes.CDLL(None, use_errno=True)
    unix_socket = libc.socket(1, 1, 0)  # AF_UNIX, SOCK_STREAM
    if unix_socket >= 0:
        os.close(unix_socket)
    if unix_socket >= 0 or ctypes.get_errno() != errno.EPERM:
        raise PermissionError("The SRT socket policy is not active.")

    class Filter(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.c_void_p)]

    program = _no_network_filter(os.uname().machine)
    instructions = ctypes.create_string_buffer(program)
    policy = Filter(len(program) // 8, ctypes.addressof(instructions))
    prctl = libc.prctl
    if (prctl(38, 1, 0, 0, 0) != 0  # PR_SET_NO_NEW_PRIVS
            or prctl(22, 2, ctypes.byref(policy), 0, 0) != 0):  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        raise PermissionError("Could not enforce the file worker's network policy.")


def main() -> None:
    enforce_limits()
    init = receive()
    if not init or init.get("op") != "open":
        raise ValueError("Missing worker initialization.")

    backend = init.get("backend")
    path = Path(init["root"])
    selected = init.get("selected_file")
    if backend == "linux":
        _require_denied_settings(init["settings"], masked=True)
        _require_linux_boundary(init["network_namespace"])
    elif backend == "darwin":
        _require_denied_settings(init["settings"])
    else:
        raise ValueError("Unknown file worker sandbox backend.")

    with open_live_log_source(path, selected_file=selected, device=init["device"], inode=init["inode"]) as root:
        send({"ready": True, "pid": os.getpid()})
        request = receive()
        if not request or request.get("op") not in ("read", "search_logs"):
            raise ValueError("Unknown file worker operation.")
        try:
            if request["op"] == "read" and request.keys() == {"op", "path", "offset"}:
                result = read(root, request["path"], request["offset"])
            elif request["op"] == "search_logs" and request.keys() == {"op", "path", "query"}:
                result = search_logs(root, request["query"], request["path"])
            else:
                raise ValueError("Invalid file worker request.")
        except FileNotFoundError:
            result = {"error": "File not found in the approved log directory."}
        except ValueError as error:
            result = {"error": str(error)}
        except OSError:
            result = {"error": "Could not read the selected log target."}
        send(result)
        # Keep the footprint observable until the host receives the result.
        if sys.stdin.buffer.read(1):
            raise ValueError("The worker accepts only one file operation.")

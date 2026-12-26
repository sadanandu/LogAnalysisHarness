"""Start and communicate with the sandboxed file worker."""

import ctypes
import json
import os
import platform
import re
import select
import signal
import stat
import subprocess
import sys
import sysconfig
from contextlib import ExitStack, suppress
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic
from typing import Optional

from file_worker import MEMORY_BYTES
from phoenix_tracer import trace_span
from tools import (
    MAX_OFFSET, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, SEARCH_MAX_EXCERPT_BYTES, SEARCH_MAX_HITS,
    SEARCH_MAX_RESPONSE_BYTES, ReadResult, SearchResult, open_log_source, path_parts,
)


SRT_VERSION = "0.0.84"
ROOT_CHANGED = "The approved log root moved or changed. Restart with --logs-root."
START_TIMEOUT = 10.0
CALL_TIMEOUT = 5.0
MEMORY_CHECK_SECONDS = 0.01
SRT_PATH_ENV = "LOG_ANALYSIS_SRT"
NODE_PATH_ENV = "LOG_ANALYSIS_NODE"
LINUX_BIN_DIRS = "/usr/bin:/bin"
TRUSTED_PATH = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin"
SOURCE_DIR = Path(__file__).resolve().parent
# Load only these known files. The sandbox does not grant directory listing of src.
WORKER_CODE = """
import importlib.util
import sys
from pathlib import Path

source = Path(sys.argv[1])
for name in ("tools", "file_worker"):
    spec = importlib.util.spec_from_file_location(name, source / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
sys.modules["file_worker"].main()
"""


class FileWorkerError(RuntimeError):
    """The sandbox worker cannot serve a file request."""


def _trusted_path(path: Path, root: Path) -> Path:
    if not path.is_absolute():
        raise FileWorkerError("Use an absolute path for the trusted SRT installation.")
    try:
        resolved = path.resolve(strict=True)
        with open_log_source(root) as (_, root_info):
            pass
        candidates = {path, resolved, *path.parents, *resolved.parents}
        # Case-insensitive filesystems can resolve different spellings to the same directory.
        inside_root = any(os.path.samestat(candidate.stat(), root_info) for candidate in candidates)
    except (OSError, RuntimeError):
        raise FileWorkerError("Could not resolve the trusted runtime path.") from None
    if inside_root or root.is_relative_to(resolved):
        raise FileWorkerError("The sandbox runtime and approved log directory must be separate.")
    return resolved


def find_srt(root: Path) -> Path:
    configured = os.environ.get(SRT_PATH_ENV)
    candidates = [Path(configured)] if configured else [Path(p) / "srt" for p in TRUSTED_PATH.split(":")]
    for path in candidates:
        if configured or path.exists():
            resolved = _trusted_path(path, root)
            if resolved.is_file() and os.access(resolved, os.X_OK):
                return resolved
    raise FileWorkerError(f"Install SRT {SRT_VERSION} or set {SRT_PATH_ENV} to its absolute path.")


def _unescape_mount_path(field: bytes) -> bytes:
    """Decode the octal escapes used in Linux's mountinfo paths."""
    return re.sub(rb"\\([0-7]{3})", lambda match: bytes([int(match[1], 8)]), field)


def _reject_nested_mounts(fd: int) -> None:
    # Bubblewrap binds directories recursively. Reject pre-existing nested
    # mounts before launch; the worker separately checks each opened mount ID.
    source = os.readlink(os.fsencode(f"/proc/self/fd/{fd}"))
    with open("/proc/self/mountinfo", "rb") as table:
        for line in table:
            fields = line.split(b" ", 5)
            if _unescape_mount_path(fields[4]).startswith(source + b"/"):
                raise ValueError("The selected log directory contains a nested mount.")


def _linux_runtime_paths(python: Path, stdlib: Path, runtime: Path) -> set[Path]:
    """Find the immutable programs and shared libraries SRT needs inside its Linux profile."""
    ldd = which("ldd", path=LINUX_BIN_DIRS)
    if ldd is None:
        raise ValueError("Linux file tools require ldd to locate Python's runtime libraries.")
    native = stdlib / "lib-dynload"
    modules = (
        module
        for name in ("_ctypes", "_json", "_struct", "resource")
        for suffix in EXTENSION_SUFFIXES
        if (module := native / f"{name}{suffix}").is_file()
    )
    programs = [which(command, path=LINUX_BIN_DIRS) for command in ("bash", "socat", "bwrap", "rg")]
    if any(program is None for program in programs):
        raise ValueError("Linux SRT requires Bash, Bubblewrap, socat and ripgrep.")
    bash, socat = map(Path, programs[:2])
    seccomp = runtime.parent.parent / "vendor" / "seccomp" / "x64" / "apply-seccomp"
    if not seccomp.is_file() or not os.access(seccomp, os.X_OK):
        raise ValueError("Linux SRT requires its packaged x86-64 seccomp helper.")
    libraries = {bash, socat, seccomp}
    for executable in (python, bash, socat, *modules):
        # Inspect only the fixed runtime programs and interpreter extensions.
        try:
            result = subprocess.run(
                [ldd, str(executable)], cwd="/", env={"PATH": LINUX_BIN_DIRS, "LC_ALL": "C"},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=3.0, check=True, text=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise ValueError("Could not inspect the Linux file worker's Python libraries.") from None
        for line in result.stdout.splitlines():
            dependency = line.strip().rsplit(" (", 1)[0]
            soname, delimiter, library = dependency.partition(" => ")
            if not delimiter and not soname.startswith("/"):
                continue  # Kernel-provided virtual DSO.
            library = library if delimiter else soname
            if not library.startswith("/"):
                raise ValueError("A required Linux Python library was not found.")
            path = Path(library)
            libraries.update((path, path.resolve(strict=True)))
    return libraries


def sandbox_settings(root: Path, python: Path, stdlib: Path) -> dict:
    """Keep only the log root and the trusted worker's runtime files readable."""
    constants = ("/bin/bash", "/usr/bin/env", "/dev/null", "/dev/urandom")
    read_paths = [root, python, stdlib, SOURCE_DIR / "file_worker.py", SOURCE_DIR / "tools.py"]
    read_paths.extend(Path(path) for path in constants)
    # Framework builds link the interpreter against a binary beside lib/, outside stdlib.
    version = stdlib.parent.parent
    framework = version.parent.parent
    if framework.suffix == ".framework" and version.parent.name == "Versions" and python.is_relative_to(version):
        read_paths.append(version / framework.stem)
    return {
        "network": {
            "allowedDomains": [],
            "deniedDomains": ["*"],
            "allowUnixSockets": [],
            "allowAllUnixSockets": False,
            "allowLocalBinding": False,
        },
        "filesystem": {
            "denyRead": [
                {"path": "/", "literal": True},
                {"path": str(stdlib / "site-packages"), "literal": True},
            ],
            "allowRead": [{"path": str(path), "literal": True} for path in read_paths],
            "allowWrite": [],
            "denyWrite": [
                {"path": str(root), "literal": True},
                # SRT adds both spellings of this scratch directory to its write roots.
                {"path": "/tmp/claude", "literal": True},
                {"path": "/private/tmp/claude", "literal": True},
            ],
        },
        "enableWeakerNestedSandbox": False,
        "enableWeakerNetworkIsolation": False,
    }


def worker_environment(private_dir: Path) -> dict[str, str]:
    return {
        "PATH": TRUSTED_PATH,
        "HOME": str(private_dir),
        "TMPDIR": str(private_dir),
        "LANG": "C",
    }


class _DarwinUsage(ctypes.Structure):
    """Layout of rusage_info_v0 in the macOS SDK sys/resource.h."""

    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("before_footprint", ctypes.c_uint64 * 7),
        ("footprint", ctypes.c_uint64),
        ("timestamps", ctypes.c_uint64 * 2),
    ]


@lru_cache(maxsize=1)
def _proc_pid_rusage():
    try:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        usage = libproc.proc_pid_rusage
    except (OSError, AttributeError):
        raise FileWorkerError("Could not enable macOS file worker memory monitoring.") from None
    usage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_DarwinUsage)]
    usage.restype = ctypes.c_int
    return usage


def _check_darwin_memory(pid: int) -> None:
    usage = _DarwinUsage()
    if _proc_pid_rusage()(pid, 0, ctypes.byref(usage)) != 0:
        raise FileWorkerError("Could not check the macOS file worker memory budget.")
    if usage.footprint > MEMORY_BYTES:
        raise FileWorkerError("The file worker exceeded its memory budget.")


def _wait_ready(fd: int, deadline: float, *, writing: bool = False, monitored_pid: Optional[int] = None) -> None:
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        if monitored_pid is not None:
            _check_darwin_memory(monitored_pid)
            remaining = min(remaining, MEMORY_CHECK_SECONDS)
        readable, writable, _ = select.select(
            [] if writing else [fd], [fd] if writing else [], [], remaining
        )
        if readable or writable:
            return


class SRTWorker:
    """Pin the approved source and start a fresh sandbox process for each call."""

    def __init__(self, source: Path, *, identity: Optional[tuple[int, int]] = None):
        self.source = source
        self.identity = identity
        self._process: Optional[subprocess.Popen] = None
        self._worker_stderr: bytearray = bytearray()
        self._private: Optional[TemporaryDirectory] = None
        self._sandbox_launch: Optional[tuple[list[str], dict]] = None
        self._monitored_pid: Optional[int] = None
        self._pinned_source = ExitStack()

    def _prepare_srt(self, python: Path, stdlib: Path, private: Path) -> tuple[list[str], dict]:
        if self._sandbox_launch is None:
            runtime = find_srt(self.source)
            node_path = os.environ.get(NODE_PATH_ENV) or which("node", path=TRUSTED_PATH)
            if node_path is None:
                raise FileWorkerError(
                    "Install Node.js 22.12.0 or later or set LOG_ANALYSIS_NODE to its absolute path."
                )
            node = _trusted_path(Path(node_path), self.source)
            node_version = subprocess.run(
                [str(node), "--version"], cwd=private, env=worker_environment(private),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                shell=False, close_fds=True, timeout=START_TIMEOUT, check=True,
            ).stdout.strip().removeprefix(b"v")
            try:
                version_parts = tuple(int(part) for part in node_version.split(b"."))
            except ValueError:
                version_parts = ()
            if len(version_parts) != 3 or version_parts < (22, 12, 0):
                raise FileWorkerError("Sandboxed file tools require Node.js 22.12.0 or later.")
            launcher = [str(node), str(runtime)]
            settings = private / "settings.json"

            version = subprocess.run(
                [*launcher, "--version"], cwd=private, env=worker_environment(private),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                shell=False, close_fds=True, timeout=START_TIMEOUT, check=True,
            )
            if version.stdout.strip() != SRT_VERSION.encode("ascii"):
                raise FileWorkerError(f"Sandboxed file tools require SRT version {SRT_VERSION}.")

            source_fd, info = self._pinned_source.enter_context(open_log_source(self.source))
            if self.identity is not None and (info.st_dev, info.st_ino) != self.identity:
                raise FileWorkerError(ROOT_CHANGED)
            selected = self.source.name if stat.S_ISREG(info.st_mode) else None
            profile = sandbox_settings(self.source, python, stdlib)
            init = {"op": "open", "backend": sys.platform, "root": str(self.source), "settings": str(settings),
                    "device": info.st_dev, "inode": info.st_ino, "selected_file": selected}
            if sys.platform == "linux":
                if selected is None:
                    _reject_nested_mounts(source_fd)
                init["network_namespace"] = os.readlink("/proc/self/ns/net")
                filesystem = profile["filesystem"]
                allowed = _linux_runtime_paths(python, stdlib, runtime) | {private}
                filesystem["allowRead"] += [{"path": str(path), "literal": True} for path in sorted(allowed)]
                filesystem["denyRead"] += [
                    {"path": str(path), "literal": True}
                    for path in (settings, Path("/sys"), stdlib / "dist-packages")
                ]
                # Do not allow an installation's global helper fallback.
                profile["seccomp"] = {
                    "applyPath": str(runtime.parent.parent / "vendor" / "seccomp" / "x64" / "apply-seccomp")
                }
            settings.write_text(json.dumps(profile), encoding="utf-8")
            self._sandbox_launch = (
                [*launcher, "--settings", str(settings), "--", str(python),
                 "-I", "-S", "-B", "-c", WORKER_CODE, str(SOURCE_DIR)], init,
            )
        return self._sandbox_launch

    def _launch(self, command: list[str], private: Path) -> None:
        self._worker_stderr.clear()
        self._process = subprocess.Popen(
            command,
            cwd=private, env=worker_environment(private), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, shell=False, close_fds=True, start_new_session=True,
            bufsize=0,
        )
        os.set_blocking(self._process.stderr.fileno(), False)

    def _capture_worker_stderr(self) -> str:
        assert self._process is not None
        assert self._process.stderr is not None
        try:
            while len(self._worker_stderr) < 16384:
                chunk = os.read(self._process.stderr.fileno(), 4096)
                if not chunk:
                    break
                self._worker_stderr.extend(chunk)
        except BlockingIOError:
            pass
        except OSError:
            pass
        text = self._worker_stderr.decode("utf-8", "replace").strip()
        return text[-16384:]

    def _check_identity(self) -> None:
        if self.identity is None:
            return
        try:
            with open_log_source(self.source) as (_, info):
                if (info.st_dev, info.st_ino) == self.identity:
                    return
        except (OSError, ValueError):
            pass
        raise FileWorkerError(ROOT_CHANGED)

    def _start(self) -> None:
        self._check_identity()
        with trace_span("CHAIN: Start file worker", "CHAIN", {
            "harness.srt.outcome": "failed", "harness.srt.platform": sys.platform
        }) as span:
            if sys.platform != "darwin" and not (sys.platform == "linux" and platform.machine() == "x86_64"):
                raise FileWorkerError("Sandboxed file tools require macOS or Linux x86-64.")
            if self._private is None:
                scratch = Path("/private/tmp") if sys.platform == "darwin" else Path("/tmp")
                # Keep the SRT settings outside the live readable source.
                scope = Path(str(self.source).casefold())
                if scratch.is_relative_to(scope):
                    scratch = Path(gettempdir()).resolve(strict=True)
                    if Path(str(scratch).casefold()).is_relative_to(scope):
                        raise FileWorkerError("No worker settings directory is available outside the approved logs.")
                self._private = TemporaryDirectory(prefix="harness-srt-", dir=scratch)
            private = Path(self._private.name)
            python = Path(sys._base_executable).resolve(strict=True)
            stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
            command, init = self._prepare_srt(python, stdlib, private)
            self._launch(command, private)
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            ready = self._exchange(init, START_TIMEOUT)
            pid = ready.get("pid")
            if ready.keys() != {"ready", "pid"} or ready["ready"] is not True or type(pid) is not int or pid <= 0:
                raise FileWorkerError("The file worker did not confirm the sandbox and log source.")
            if sys.platform == "darwin":
                if os.getpgid(pid) != self._process.pid:
                    raise FileWorkerError("Could not identify the macOS file worker process.")
                _check_darwin_memory(pid)
                self._monitored_pid = pid
            if span is not None:
                span.set_attribute("harness.srt.outcome", "completed")

    def _exchange(self, request: dict, timeout: float) -> dict:
        assert self._process is not None
        deadline = monotonic() + timeout
        data = memoryview((json.dumps(request, separators=(",", ":")) + "\n").encode("ascii"))
        if len(data) > MAX_REQUEST_BYTES:
            raise FileWorkerError("File worker request exceeds its byte limit.")
        fd = self._process.stdin.fileno()
        while data:
            _wait_ready(fd, deadline, writing=True, monitored_pid=self._monitored_pid)
            try:
                data = data[os.write(fd, data):]
            except BlockingIOError:
                continue

        fd = self._process.stdout.fileno()
        response = bytearray()
        while not response.endswith(b"\n"):
            if len(response) >= MAX_RESPONSE_BYTES:
                raise FileWorkerError("File worker result exceeds its byte limit.")
            _wait_ready(fd, deadline, monitored_pid=self._monitored_pid)
            try:
                chunk = os.read(fd, min(8192, MAX_RESPONSE_BYTES - len(response)))
            except BlockingIOError:
                continue
            if not chunk:
                detail = self._capture_worker_stderr()
                message = "The SRT worker exited before returning a result."
                if detail:
                    message += f"\nSRT stderr: {detail}"
                raise FileWorkerError(message)
            response.extend(chunk)
        if self._monitored_pid is not None:
            _check_darwin_memory(self._monitored_pid)
        try:
            message = json.loads(response)
        except (ValueError, RecursionError):
            raise FileWorkerError("The SRT worker returned malformed output.") from None
        if not isinstance(message, dict):
            raise FileWorkerError("The SRT worker returned malformed output.")
        return message

    def read(self, path: str, offset: int) -> ReadResult:
        return self._request({"op": "read", "path": path, "offset": offset}, self._validate_read)

    def search_logs(self, query: str, path: str) -> SearchResult:
        return self._request({"op": "search_logs", "query": query, "path": path}, self._validate_search)

    @staticmethod
    def _validate_read(result: dict, request: dict) -> bool:
        strings = {"header", "text", "footer"}
        next_offset = result.get("next_offset")
        valid_offset = next_offset is None or type(next_offset) is int and request["offset"] < next_offset <= MAX_OFFSET
        return (result.keys() == strings | {"next_offset"} and valid_offset
                and all(isinstance(result[key], str) for key in strings))

    @staticmethod
    def _validate_search(result: dict, request: dict) -> bool:
        if result.keys() != {"matches", "complete", "skipped", "incomplete_reasons"}:
            return False
        matches, complete = result["matches"], result["complete"]
        skipped, reasons = result["skipped"], result["incomplete_reasons"]
        if not (isinstance(matches, list) and len(matches) <= SEARCH_MAX_HITS
                and type(complete) is bool and isinstance(skipped, dict) and isinstance(reasons, list)
                and complete == (not reasons)
                and all(isinstance(reason, str) for reason in reasons)
                and all(type(count) is int and count > 0 for count in skipped.values())):
            return False
        selected = path_parts(request["path"], allow_directory=True)
        for hit in matches:
            if not (isinstance(hit, dict) and hit.keys() == {"path", "line", "offset", "excerpt"}
                    and type(hit["line"]) is int and hit["line"] > 0
                    and type(hit["offset"]) is int and 0 <= hit["offset"] <= MAX_OFFSET
                    and isinstance(hit["excerpt"], str)):
                return False
            try:
                parts = path_parts(hit["path"])
                if selected != parts[:len(selected)] or len(hit["excerpt"].encode("utf-8")) > SEARCH_MAX_EXCERPT_BYTES:
                    return False
            except ValueError:
                return False
        return len(json.dumps(result, separators=(",", ":"))) <= SEARCH_MAX_RESPONSE_BYTES

    def _request(self, request: dict, validate) -> dict:
        starting = True
        try:
            self._start()
            starting = False
            result = self._exchange(request, CALL_TIMEOUT)
            if result.keys() == {"error"} and isinstance(result["error"], str):
                error = result["error"]
            else:
                if not validate(result, request):
                    raise FileWorkerError(f"The SRT worker returned an invalid {request['op']} result.")
                return result
        except (TimeoutError, subprocess.TimeoutExpired):
            self.close()
            raise FileWorkerError("The SRT worker timed out.") from None
        except FileWorkerError:
            self.close()
            raise
        except ValueError as error:
            self.close()
            raise FileWorkerError(str(error)) from None
        except (OSError, subprocess.CalledProcessError):
            self.close()
            if starting:
                raise FileWorkerError("Could not start the SRT worker on the approved log source.") from None
            raise FileWorkerError("Could not communicate with the SRT worker.") from None
        except BaseException:
            self.close()
            raise
        finally:
            self._stop()
        raise ValueError(error)

    def _stop(self, *, force: bool = False) -> None:
        process, self._process = self._process, None
        self._monitored_pid = None
        if process is None:
            return
        try:
            with suppress(OSError):
                process.stdin.close()
            if not force:
                try:
                    process.wait(timeout=0.5)
                    return
                except subprocess.TimeoutExpired:
                    pass

            # Kill the whole group before waiting on the launcher. Its exit alone
            # does not establish that the worker has exited after a timeout.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                with suppress(ProcessLookupError, PermissionError):
                    process.kill()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.5)
        finally:
            with suppress(OSError):
                process.stdout.close()
            with suppress(OSError):
                if process.stderr is not None:
                    process.stderr.close()

    def close(self) -> None:
        private, self._private = self._private, None
        self._sandbox_launch = None
        try:
            self._stop(force=True)
        finally:
            try:
                self._pinned_source.close()
            finally:
                if private is not None:
                    private.cleanup()

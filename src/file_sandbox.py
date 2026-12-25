"""Start and communicate with the sandboxed file worker."""

import ctypes
import json
import os
import select
import signal
import stat
import subprocess
import sys
import sysconfig
from contextlib import ExitStack, suppress
from functools import lru_cache
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic
from typing import Optional

from file_worker import MEMORY_BYTES
from phoenix_tracer import trace_span
from tools import MAX_OFFSET, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ReadResult, open_log_source


SRT_VERSION = "0.0.84"
START_TIMEOUT = 10.0
CALL_TIMEOUT = 5.0
MEMORY_CHECK_SECONDS = 0.01
SRT_PATH_ENV = "LOG_ANALYSIS_SRT"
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

    def __init__(self, source: Path):
        self.source = source
        self._process: Optional[subprocess.Popen] = None
        self._private: Optional[TemporaryDirectory] = None
        self._mac_launch: Optional[tuple[list[str], dict]] = None
        self._monitored_pid: Optional[int] = None
        self._pinned_source = ExitStack()

    def _prepare_darwin(self, python: Path, stdlib: Path, private: Path) -> tuple[list[str], dict]:
        if self._mac_launch is None:
            runtime = find_srt(self.source)
            node_path = which("node", path=TRUSTED_PATH)
            if node_path is None:
                raise FileWorkerError(
                    "Install Node.js 22.12.0 or later in a standard macOS or Homebrew executable directory."
                )
            node = _trusted_path(Path(node_path), self.source)
            launcher = [str(node), str(runtime)]
            settings = private / "settings.json"

            version = subprocess.run(
                [*launcher, "--version"], cwd=private, env=worker_environment(private),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                shell=False, close_fds=True, timeout=START_TIMEOUT, check=True,
            )
            if version.stdout.strip() != SRT_VERSION.encode("ascii"):
                raise FileWorkerError(f"Sandboxed file tools require SRT version {SRT_VERSION}.")

            _, info = self._pinned_source.enter_context(open_log_source(self.source))
            selected = self.source.name if stat.S_ISREG(info.st_mode) else None
            settings.write_text(json.dumps(sandbox_settings(self.source, python, stdlib)), encoding="utf-8")
            self._mac_launch = (
                [*launcher, "--settings", str(settings), "--", str(python),
                 "-I", "-S", "-B", "-c", WORKER_CODE, str(SOURCE_DIR)],
                {"op": "open", "backend": "darwin", "root": str(self.source), "settings": str(settings),
                 "device": info.st_dev, "inode": info.st_ino, "selected_file": selected},
            )
        return self._mac_launch

    def _launch(self, command: list[str], private: Path, pass_fds: tuple[int, ...] = ()) -> None:
        self._process = subprocess.Popen(
            command,
            cwd=private, env=worker_environment(private), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, shell=False, close_fds=True, start_new_session=True,
            bufsize=0, pass_fds=pass_fds,
        )

    def _start(self) -> None:
        with trace_span("CHAIN: Start file worker", "CHAIN", {
            "harness.srt.outcome": "failed", "harness.srt.platform": sys.platform
        }) as span:
            if sys.platform != "darwin" and not sys.platform.startswith("linux"):
                raise FileWorkerError("Sandboxed file tools require macOS or Linux.")
            if self._private is None:
                scratch = Path("/tmp")
                if sys.platform == "darwin":
                    scratch = Path("/private/tmp")
                    # Keep the SRT settings outside the live readable source.
                    scope = Path(str(self.source).casefold())
                    if scratch.is_relative_to(scope):
                        scratch = Path(gettempdir()).resolve(strict=True)
                        if Path(str(scratch).casefold()).is_relative_to(scope):
                            raise FileWorkerError("No worker settings directory is available outside the approved logs.")
                self._private = TemporaryDirectory(prefix="harness-srt-", dir=scratch)
            private = Path(self._private.name)
            # The installed interpreter and fixed worker files are trusted independently
            # of the selected logs, including when the launch directory is this repository.
            python = Path(sys._base_executable).resolve(strict=True)
            stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
            if sys.platform == "darwin":
                command, init = self._prepare_darwin(python, stdlib, private)
                self._launch(command, private)
            else:
                from linux_sandbox import linux_worker_command

                with linux_worker_command(self.source, python, stdlib, SOURCE_DIR, WORKER_CODE) as (command, fds, init):
                    self._launch(command, private, fds)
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
                raise FileWorkerError("The SRT worker exited before returning a result.")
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
        starting = True
        try:
            self._start()
            starting = False
            result = self._exchange({"op": "read", "path": path, "offset": offset}, CALL_TIMEOUT)
            if result.keys() == {"error"} and isinstance(result["error"], str):
                error = result["error"]
            else:
                strings = {"header", "text", "footer"}
                valid_strings = all(isinstance(result.get(key), str) for key in strings)
                next_offset = result.get("next_offset")
                valid_offset = next_offset is None or type(next_offset) is int and offset < next_offset <= MAX_OFFSET
                if result.keys() != strings | {"next_offset"} or not valid_strings or not valid_offset:
                    raise FileWorkerError("The SRT worker returned an invalid read result.")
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

    def close(self) -> None:
        private, self._private = self._private, None
        self._mac_launch = None
        try:
            self._stop(force=True)
        finally:
            try:
                self._pinned_source.close()
            finally:
                if private is not None:
                    private.cleanup()

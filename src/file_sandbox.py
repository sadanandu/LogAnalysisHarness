"""Start and communicate with the sandboxed file worker."""

import json
import os
import select
import signal
import subprocess
import sys
import sysconfig
from contextlib import ExitStack, suppress
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Optional

from log_mount import read_only_log_path
from phoenix_tracer import trace_span
from tools import MAX_OFFSET, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ReadResult, open_log_root


SRT_VERSION = "0.0.84"
START_TIMEOUT = 10.0
CALL_TIMEOUT = 5.0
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
        root_info = root.stat()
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


def _wait_ready(fd: int, deadline: float, *, writing: bool = False) -> None:
    readable, writable, _ = select.select(
        [] if writing else [fd], [fd] if writing else [], [], max(0.0, deadline - monotonic())
    )
    if not readable and not writable:
        raise TimeoutError


class SRTWorker:
    """Own one lazily started SRT process for the selected log input."""

    def __init__(self, source: Path):
        self.source = source
        self._process: Optional[subprocess.Popen] = None
        self._private: Optional[TemporaryDirectory] = None
        self._log_mount = ExitStack()

    def _start(self) -> None:
        with trace_span("CHAIN: Start SRT worker", "CHAIN", {
            "harness.srt.outcome": "failed", "harness.srt.version": SRT_VERSION
        }) as span:
            if sys.platform != "darwin":
                raise FileWorkerError("Sandboxed file tools currently require macOS.")
            runtime = find_srt(self.source)
            node_path = which("node", path=TRUSTED_PATH)
            if node_path is None:
                raise FileWorkerError(
                    "Install Node.js 22.12.0 or later in a standard macOS or Homebrew executable directory."
                )
            node = _trusted_path(Path(node_path), self.source)
            launcher = [str(node), str(runtime)]
            python = _trusted_path(Path(sys.executable), self.source)
            stdlib = _trusted_path(Path(sysconfig.get_path("stdlib")), self.source)
            _trusted_path(SOURCE_DIR, self.source)

            self._private = TemporaryDirectory(prefix="harness-srt-", dir="/private/tmp")
            private = Path(self._private.name)
            _trusted_path(private, self.source)
            env = worker_environment(private)
            settings = private / "settings.json"

            version = subprocess.run(
                [*launcher, "--version"], cwd=private, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                shell=False, close_fds=True, timeout=START_TIMEOUT, check=True,
            )
            if version.stdout.strip() != SRT_VERSION.encode("ascii"):
                raise FileWorkerError(f"Sandboxed file tools require SRT version {SRT_VERSION}.")

            log_path = self._log_mount.enter_context(read_only_log_path(self.source))
            with open_log_root(log_path) as root:
                mount, inode = root.mount, root.inode
            settings.write_text(json.dumps(sandbox_settings(log_path, python, stdlib)), encoding="utf-8")

            self._process = subprocess.Popen(
                [*launcher, "--settings", str(settings), "--", str(python),
                 "-I", "-S", "-B", "-c", WORKER_CODE, str(SOURCE_DIR)],
                cwd=private, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, shell=False, close_fds=True, start_new_session=True,
                bufsize=0,
            )
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            ready = self._exchange({
                "op": "open", "root": str(log_path), "settings": str(settings),
                "mount": mount, "inode": inode,
            }, START_TIMEOUT)
            if ready.keys() != {"ready"} or ready["ready"] is not True:
                raise FileWorkerError("The SRT worker did not confirm the sandbox and log mount.")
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
            _wait_ready(fd, deadline, writing=True)
            data = data[os.write(fd, data):]

        fd = self._process.stdout.fileno()
        response = bytearray()
        while not response.endswith(b"\n"):
            if len(response) >= MAX_RESPONSE_BYTES:
                raise FileWorkerError("File worker result exceeds its byte limit.")
            _wait_ready(fd, deadline)
            chunk = os.read(fd, min(8192, MAX_RESPONSE_BYTES - len(response)))
            if not chunk:
                raise FileWorkerError("The SRT worker exited before returning a result.")
            response.extend(chunk)
        try:
            message = json.loads(response)
        except (ValueError, RecursionError):
            raise FileWorkerError("The SRT worker returned malformed output.") from None
        if not isinstance(message, dict):
            raise FileWorkerError("The SRT worker returned malformed output.")
        return message

    def read(self, path: str, offset: int) -> ReadResult:
        starting = self._process is None
        try:
            if starting:
                self._start()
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
                raise FileWorkerError("Could not start the SRT worker on the approved read-only mount.") from None
            raise FileWorkerError("Could not communicate with the SRT worker.") from None
        except BaseException:
            self.close()
            raise
        raise ValueError(error)

    def close(self) -> None:
        process, self._process = self._process, None
        private, self._private = self._private, None
        try:
            if process is not None:
                with suppress(OSError):
                    process.stdin.close()
                try:
                    # The SRT shell and worker inherit this process group.
                    for signum in (signal.SIGTERM, signal.SIGKILL):
                        try:
                            os.killpg(process.pid, signum)
                        except ProcessLookupError:
                            break
                        except PermissionError:
                            with suppress(ProcessLookupError, PermissionError):
                                process.send_signal(signum)
                        try:
                            process.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            continue
                        break
                finally:
                    with suppress(OSError):
                        process.stdout.close()
        finally:
            try:
                self._log_mount.close()
            finally:
                if private is not None:
                    private.cleanup()

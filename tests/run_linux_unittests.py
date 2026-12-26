"""Run the Linux unit suite with live log directories mounted read-only."""

import ctypes
import os
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path


ACTIVE_ENV = "LOG_ANALYSIS_READ_ONLY_TEST_MOUNT"
MS_BIND = 4096
MS_REMOUNT = 32
MS_RDONLY = 1


def _mount_read_only(directory: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    target = os.fsencode(directory)
    if libc.mount(target, target, b"none", MS_BIND, None) != 0:
        raise OSError(ctypes.get_errno(), "could not bind test log directory")
    if libc.mount(target, target, b"none", MS_BIND | MS_REMOUNT | MS_RDONLY, None) != 0:
        error = OSError(ctypes.get_errno(), "could not remount test log directory read-only")
        try:
            _unmount(directory)
        except OSError as cleanup_error:
            raise cleanup_error from error
        raise error


def _unmount(directory: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    target = os.fsencode(directory)
    if libc.umount(target) != 0:
        raise OSError(ctypes.get_errno(), "could not unmount test log directory")


def _run_inside_namespace() -> int:
    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository / "src"))
    suite = unittest.defaultTestLoader.discover(str(repository / "tests" / "unittests"))
    _patch_live_log_source(suite)

    return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1


def _patch_live_log_source(suite) -> None:
    import tools

    original = tools.open_live_log_source

    @contextmanager
    def live_read_only(path, *, selected_file, device, inode):
        directory = path if selected_file is None else path.parent
        try:
            _mount_read_only(directory)
        except PermissionError as error:
            raise unittest.SkipTest(
                "live log source test requires Linux bind-mount permissions"
            ) from error
        try:
            with original(path, selected_file=selected_file, device=device, inode=inode) as root:
                yield root
        finally:
            _unmount(directory)

    tools.open_live_log_source = live_read_only

    def patch_tests(test):
        if isinstance(test, unittest.TestSuite):
            for nested in test:
                patch_tests(nested)
            return
        module = sys.modules.get(test.__class__.__module__)
        if module is not None and hasattr(module, "open_live_log_source"):
            module.open_live_log_source = live_read_only

    patch_tests(suite)


def _launch_namespace() -> int:
    repository = Path(__file__).resolve().parents[1]
    command = [
        "bwrap",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--bind", "/", "/",
        "--proc", "/proc",
        "--dev", "/dev",
        "--chdir", str(repository),
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        "--inside",
    ]
    environment = os.environ.copy()
    environment[ACTIVE_ENV] = "1"
    completed = subprocess.run(command, env=environment, check=False)
    return completed.returncode


if __name__ == "__main__":
    if sys.platform == "linux" and ACTIVE_ENV not in os.environ:
        raise SystemExit(_launch_namespace())
    if sys.platform == "linux" and "--inside" not in sys.argv:
        raise SystemExit("Use the namespace launcher for Linux unit tests.")
    raise SystemExit(_run_inside_namespace())

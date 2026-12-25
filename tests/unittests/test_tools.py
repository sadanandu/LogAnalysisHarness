"""Test bounded file reads with temporary files."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tools import open_live_log_source, open_log_root, open_log_source, read  # noqa: E402


class SourcePathTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve())
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.log = self.directory / "run.log"
        self.log.write_text("approved")

    def test_source_opens_actual_file_and_directory_descriptors(self):
        with open_log_source(self.log) as (fd, info):
            self.assertEqual(os.read(fd, 8), b"approved")
            self.assertTrue(os.path.samestat(info, self.log.stat()))
        with open_log_source(self.directory) as (fd, info):
            self.assertTrue(os.path.samestat(info, self.directory.stat()))
            self.assertIn(self.log.name, os.listdir(fd))

    def test_source_does_not_follow_links_or_open_fifos(self):
        alias_file = self.directory / "alias.log"
        alias_file.symlink_to(self.log)
        alias_directory = self.directory / "alias-dir"
        alias_directory.symlink_to(self.directory)
        pipe = self.directory / "pipe.log"
        os.mkfifo(pipe)

        for source in (alias_file, alias_directory, alias_directory / self.log.name, pipe):
            with self.subTest(source=source), self.assertRaises((OSError, ValueError)):
                with open_log_source(source):
                    self.fail("Opened a symlink or a FIFO as the host log input")

    def test_source_checks_path_syntax_and_protected_roots_before_opening(self):
        for source in (Path("/"), Path("/etc/shadow"), Path("/home"), Path("/Users"), Path.home(),
                       Path("/proc/1/status"), Path("relative.log"), self.directory / ".api_key",
                       self.directory / "unused" / ".." / self.log.name):
            with self.subTest(source=source), patch("tools.os.open") as open_path:
                with self.assertRaises(ValueError), open_log_source(source):
                    self.fail("Opened a protected or invalid host log path")
                open_path.assert_not_called()

    def test_live_single_file_opens_exact_source_read_only(self):
        sibling = self.directory / "sibling.log"
        sibling.write_text("unselected")
        info = self.log.stat()
        nofollow_any = getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW)

        with (
            patch.object(os, "O_NOFOLLOW_ANY", nofollow_any, create=True),
            patch("tools.os.open", wraps=os.open) as open_source,
            open_live_log_source(self.log, selected_file=self.log.name, device=info.st_dev, inode=info.st_ino) as root,
        ):
            open_source.assert_called_once_with(self.log, os.O_RDONLY | os.O_NONBLOCK | nofollow_any)
            self.assertEqual(read(root, self.log.name)["text"], "approved")
            with self.assertRaises(FileNotFoundError):
                read(root, sibling.name)

    def test_live_source_rejects_a_changed_inode(self):
        info = self.log.stat()
        with (
            patch.object(os, "O_NOFOLLOW_ANY", getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW), create=True),
            self.assertRaisesRegex(PermissionError, "approved log source changed"),
            open_live_log_source(self.log, selected_file=self.log.name, device=info.st_dev, inode=info.st_ino + 1),
        ):
            self.fail("Opened a file with a different inode")

    def test_live_source_rejects_a_fifo_even_with_the_expected_identity(self):
        pipe = self.directory / "pipe.log"
        os.mkfifo(pipe)
        info = pipe.stat()
        with (
            patch.object(os, "O_NOFOLLOW_ANY", getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW), create=True),
            self.assertRaisesRegex(PermissionError, "approved log source changed"),
            open_live_log_source(pipe, selected_file=pipe.name, device=info.st_dev, inode=info.st_ino),
        ):
            self.fail("Accepted a FIFO as a log")

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW_ANY"), "requires macOS O_NOFOLLOW_ANY")
    def test_live_source_rejects_symlinks_in_the_absolute_path(self):
        info = self.log.stat()
        directory_link = self.directory / "directory-link"
        directory_link.symlink_to(self.directory, target_is_directory=True)
        file_link = self.directory / "file-link.log"
        file_link.symlink_to(self.log)

        for source in (file_link, directory_link / self.log.name):
            with (
                self.subTest(source=source),
                self.assertRaises(OSError),
                open_live_log_source(source, selected_file=source.name, device=info.st_dev, inode=info.st_ino),
            ):
                self.fail("Opened a symlinked log path")

    def test_live_writable_directory_still_rejects_crossing_mounts(self):
        nested = self.directory / "nested"
        nested.mkdir()
        (nested / "run.log").write_text("different mount")
        info = self.directory.stat()
        nested_inode = nested.stat().st_ino

        def filesystem(fd):
            return SimpleNamespace(f_flag=0, f_fsid=10 + (os.fstat(fd).st_ino == nested_inode))

        with (
            patch.object(os, "O_NOFOLLOW_ANY", getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW), create=True),
            patch("tools.sys.platform", "darwin"),
            patch("tools.os.fstatvfs", side_effect=filesystem),
            open_live_log_source(self.directory, selected_file=None, device=info.st_dev, inode=info.st_ino) as root,
        ):
            self.assertEqual(read(root, self.log.name)["text"], "approved")
            with self.assertRaisesRegex(ValueError, "mount boundary"):
                read(root, "nested/run.log")


class FileToolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.log = self.directory / "run.log"
        self.read_only = patch("tools.os.fstatvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY, f_fsid=10))
        self.mount_flags = self.read_only.start()
        self.addCleanup(self.read_only.stop)

    def read(self, path="run.log", offset=0):
        with open_log_root(self.directory) as root:
            return read(root, path, offset)

    def test_read_uses_byte_offset_and_reports_byte_range(self):
        self.log.write_bytes("é\nlog\n".encode("utf-8"))

        result = self.read("./run.log", offset=3)

        self.assertEqual(result["text"], "log\n")
        self.assertIn("Bytes: 3–6 of 7", result["header"])
        self.assertIn(" 0 bytes remaining.", result["footer"])
        self.assertIsNone(result["next_offset"])

    def test_read_caps_pages_and_resumes_at_a_complete_character(self):
        page_size = 30 * 1024
        for case, prefix_size, tail in (
            ("ASCII boundary", page_size, "tail"),
            ("split UTF-8 character", page_size - 1, "€ tail"),
        ):
            with self.subTest(case=case):
                prefix = "a" * prefix_size
                tail_bytes = tail.encode("utf-8")
                self.log.write_bytes(prefix.encode("ascii") + tail_bytes)

                first = self.read()
                self.assertEqual(first["text"], prefix)
                self.assertEqual(first["next_offset"], prefix_size)
                self.assertIn(f" {len(tail_bytes)} bytes remaining.", first["footer"])

                second = self.read(offset=first["next_offset"])
                self.assertEqual(second["text"], tail)
                self.assertIsNone(second["next_offset"])

    def test_read_replaces_invalid_and_incomplete_utf8_at_eof(self):
        self.log.write_bytes(b"a\xffb\xc3")

        result = self.read()

        self.assertEqual(result["text"], "a\ufffdb\ufffd")
        self.assertIsNone(result["next_offset"])

    def test_read_returns_empty_text_at_or_beyond_eof(self):
        for data, offset in ((b"", 0), (b"log", 3), (b"log", 8)):
            with self.subTest(size=len(data), offset=offset):
                self.log.write_bytes(data)
                result = self.read(offset=offset)
                self.assertEqual(result["text"], "")
                self.assertIsNone(result["next_offset"])

    def test_read_rejects_negative_and_non_integer_offsets(self):
        self.log.touch()
        for offset in (-1, True, 1.5, "1"):
            with self.subTest(offset=offset):
                with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                    self.read(offset=offset)

    def test_read_rejects_a_directory(self):
        (self.directory / "jobs").mkdir()
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.read("jobs")

    def test_read_propagates_missing_file_error(self):
        with self.assertRaises(FileNotFoundError):
            self.read()

    def test_only_known_root_relative_paths_are_accepted(self):
        (self.directory / "jobs").mkdir()
        (self.directory / "jobs" / "run.log").write_text("nested")
        self.assertEqual(self.read("jobs/run.log")["text"], "nested")
        for path in (str(self.log), "../run.log", "jobs/../run.log"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    self.read(path)

    def test_file_and_directory_symlinks_are_rejected(self):
        self.log.write_text("content")
        (self.directory / "alias.log").symlink_to(self.log)
        (self.directory / "alias").symlink_to(self.directory, target_is_directory=True)
        for path in ("alias.log", "alias/run.log"):
            with self.subTest(path=path):
                with self.assertRaises((OSError, ValueError)):
                    self.read(path)

    def test_special_files_are_rejected(self):
        os.mkfifo(self.log)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.read()

    def test_legacy_credential_name_is_reserved(self):
        (self.directory / ".api_key").write_text("credential fixture")
        with self.assertRaisesRegex(ValueError, "reserved harness name"):
            self.read(".api_key")

    def test_open_uses_relative_read_only_nonblocking_no_follow_flags(self):
        self.log.write_text("log")
        with patch("tools.os.open", wraps=os.open) as open_file:
            self.read()
        self.assertEqual(open_file.call_args.args, ("run.log", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK))
        self.assertIsInstance(open_file.call_args.kwargs["dir_fd"], int)

    def test_writable_or_unidentified_mount_is_rejected(self):
        for flags in (
            SimpleNamespace(f_flag=0, f_fsid=10),
            SimpleNamespace(f_flag=os.ST_RDONLY),
        ):
            with self.subTest(flags=flags):
                self.mount_flags.return_value = flags
                with self.assertRaises(ValueError):
                    self.read()

    def test_nested_mount_is_rejected_at_directory_and_file(self):
        nested = self.directory / "nested"
        nested.mkdir()
        file = nested / "run.log"
        file.write_text("different mount")

        for path in (nested, file):
            with self.subTest(path=path):
                inode = path.stat().st_ino
                self.mount_flags.side_effect = lambda fd: SimpleNamespace(
                    f_flag=os.ST_RDONLY, f_fsid=11 if os.fstat(fd).st_ino == inode else 10
                )
                with self.assertRaisesRegex(ValueError, "mount boundary"):
                    self.read("nested/run.log")

    def test_linux_rejects_nested_bind_even_when_fs_and_device_match(self):
        self.log.write_text("different mount")
        with patch("tools.sys.platform", "linux"), patch("tools._linux_mount_id", side_effect=[10, 10, 11]):
            with self.assertRaisesRegex(ValueError, "mount boundary"):
                self.read()

    def test_single_file_mount_allows_only_the_bound_leaf(self):
        self.log.write_text("selected")
        (self.directory / "sibling.log").write_text("outside scope")
        self.mount_flags.side_effect = lambda fd: SimpleNamespace(
            f_flag=os.ST_RDONLY, f_fsid=10 if os.path.samestat(os.fstat(fd), self.directory.stat()) else 11
        )
        with (
            patch("tools.sys.platform", "linux"),
            patch("tools._linux_mount_id", side_effect=[10, 10, 11]),
            open_log_root(self.directory, selected_file="run.log") as root,
        ):
            self.assertEqual(read(root, "./run.log")["text"], "selected")
            with self.assertRaises(FileNotFoundError):
                read(root, "sibling.log")

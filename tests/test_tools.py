"""Test bounded file reads with temporary files."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools import _open_nonblocking, read  # noqa: E402


class FileToolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "run.log"

    def test_read_uses_byte_offset_and_reports_byte_range(self):
        self.log.write_bytes("é\nlog\n".encode("utf-8"))

        result = read(str(self.log), offset=3)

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

                first = read(self.log)
                self.assertEqual(first["text"], prefix)
                self.assertEqual(first["next_offset"], prefix_size)
                self.assertIn(f" {len(tail_bytes)} bytes remaining.", first["footer"])

                second = read(self.log, first["next_offset"])
                self.assertEqual(second["text"], tail)
                self.assertIsNone(second["next_offset"])

    def test_read_replaces_invalid_and_incomplete_utf8_at_eof(self):
        self.log.write_bytes(b"a\xffb\xc3")

        result = read(self.log)

        self.assertEqual(result["text"], "a\ufffdb\ufffd")
        self.assertIsNone(result["next_offset"])

    def test_read_returns_empty_text_at_or_beyond_eof(self):
        for data, offset in ((b"", 0), (b"log", 3), (b"log", 8)):
            with self.subTest(size=len(data), offset=offset):
                self.log.write_bytes(data)
                result = read(self.log, offset)
                self.assertEqual(result["text"], "")
                self.assertIsNone(result["next_offset"])

    def test_read_rejects_negative_and_non_integer_offsets(self):
        self.log.touch()
        for offset in (-1, True, 1.5, "1"):
            with self.subTest(offset=offset):
                with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                    read(self.log, offset)

    def test_read_rejects_a_directory(self):
        with self.assertRaisesRegex(ValueError, "regular file"):
            read(self.log.parent)

    def test_read_propagates_missing_file_error(self):
        with self.assertRaises(FileNotFoundError):
            read(self.log)

    @unittest.skipUnless(hasattr(os, "O_NONBLOCK"), "Requires nonblocking file descriptors")
    def test_open_nonblocking_preserves_requested_read_write_access(self):
        self.log.write_bytes(b"log")

        descriptor = _open_nonblocking(str(self.log), os.O_RDWR)
        self.addCleanup(os.close, descriptor)

        self.assertFalse(os.get_blocking(descriptor))
        self.assertEqual(os.read(descriptor, 3), b"log")
        os.write(descriptor, b"!")
        self.assertEqual(self.log.read_bytes(), b"log!")

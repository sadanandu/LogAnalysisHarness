"""Exercise search and its shared descriptor-relative file policy."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tools import open_log_root, read  # noqa: E402


class SearchLogsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name).resolve()
        mount = patch("tools.os.fstatvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY, f_fsid=10))
        self.mount = mount.start()
        self.addCleanup(mount.stop)

    def write(self, path, data):
        target = self.directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def search(self, query, path="."):
        from tools import search_logs

        with open_log_root(self.directory) as root:
            return search_logs(root, query, path)

    def read(self, path, offset=0):
        with open_log_root(self.directory) as root:
            return read(root, path, offset)

    def test_depth_first_sorted_discovery_includes_extensionless_and_rotated_logs(self):
        self.write("z.log", b"event z")
        self.write("rman_duplicate_spool_1", b"event rman")
        self.write("a.log", b"event a")
        self.write("a/run.log.2", b"event rotated")
        self.write("a/deeper/run", b"event nested")
        self.write("a/other.txt", b"unrelated")

        result = self.search("event")
        self.assertTrue(result["complete"])
        self.assertEqual(result["incomplete_reasons"], [])
        self.assertEqual([hit["path"] for hit in result["matches"]], [
            "a/deeper/run", "a/run.log.2", "a.log", "rman_duplicate_spool_1", "z.log",
        ])
        narrowed = self.search("event", "a")
        self.assertEqual([hit["path"] for hit in narrowed["matches"]], ["a/deeper/run", "a/run.log.2"])

    def test_line_numbers_and_offsets_are_based_on_original_bytes(self):
        prefix = "café\r\n".encode()
        second = b"fault \xff\r\n"
        self.write("rman", prefix + second + b"fault final")
        matches = self.search(r"^fault .*?$", "rman")["matches"]
        self.assertEqual(
            [(hit["line"], hit["offset"], hit["excerpt"]) for hit in matches],
            [(2, len(prefix), "fault \ufffd"), (3, len(prefix + second), "fault final")],
        )
        for hit in matches:
            with self.subTest(line=hit["line"]):
                self.assertEqual(self.read(hit["path"], hit["offset"])["text"].splitlines()[0], hit["excerpt"])

    def test_regex_is_case_sensitive_and_matches_once_per_line_even_when_zero_width(self):
        self.write("run", b"ERROR error error\nOK\r\nERROR")
        self.assertEqual([m["line"] for m in self.search("ERROR", "run")["matches"]], [1, 3])
        self.assertEqual([m["line"] for m in self.search(r"(?i)(?=error)", "run")["matches"]], [1, 3])
        self.assertEqual([m["line"] for m in self.search("^OK$", "run")["matches"]], [2])
        self.assertEqual(self.search("OK.*ERROR", "run")["matches"], [])

    def test_rejects_invalid_queries_and_paths(self):
        self.write("run", b"event")
        for query in (None, 2, "", " \t ", "[", "a\nb", "a\rb", "\u00e9" * 513):
            with self.subTest(query=repr(query)[:70]), self.assertRaises(ValueError):
                self.search(query, "run")
        self.assertTrue(self.search("a" * 1024, "run")["complete"])
        for path in (None, 2, "", str(self.directory / "run"), "../run", "a/../run", "bad\0path"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.search("event", path)

    def test_hidden_entries_require_explicit_targets_and_protected_names_are_denied(self):
        self.write("regular", b"event")
        self.write(".hidden", b"event")
        self.write(".hidden-dir/nested", b"event")
        private_paths = [
            ".git/index", ".ssh/config", ".aws/config", ".codex/log",
            ".log-analysis-harness/log", ".api_key", ".netrc",
            ".npmrc", ".env", ".env.production", "nested/.env.local",
        ]
        for path in private_paths:
            self.write(path, b"event")
        result = self.search("event")
        self.assertEqual([hit["path"] for hit in result["matches"]], ["regular"])
        self.assertTrue(result["complete"])
        self.assertTrue(result["skipped"])
        self.assertEqual(self.search("event", ".hidden")["matches"][0]["path"], ".hidden")
        self.assertEqual(self.search("event", ".hidden-dir/nested")["matches"][0]["path"], ".hidden-dir/nested")
        for path in private_paths:
            with self.subTest(path=path):
                with self.assertRaises((ValueError, PermissionError)):
                    self.search("event", path)
                with self.assertRaises((ValueError, PermissionError)):
                    self.read(path)

    def test_symlinks_hard_links_special_files_and_nested_mounts_are_excluded(self):
        original = self.write("original", b"event")
        (self.directory / "alias").symlink_to(original)
        (self.directory / "dir-link").symlink_to(self.directory, target_is_directory=True)
        os.link(original, self.directory / "hard-link")
        os.mkfifo(self.directory / "pipe")
        nested = self.write("nested/run", b"event")
        nested_inode = nested.parent.stat().st_ino
        self.mount.side_effect = lambda fd: SimpleNamespace(
            f_flag=os.ST_RDONLY, f_fsid=11 if os.fstat(fd).st_ino == nested_inode else 10
        )

        self.write("safe", b"event")
        result = self.search("event")
        self.assertTrue(result["complete"])
        self.assertEqual([hit["path"] for hit in result["matches"]], ["safe"])
        self.assertTrue(result["skipped"])
        for path in ("original", "hard-link", "alias", "dir-link/safe", "pipe", "nested/run"):
            with self.subTest(path=path):
                with self.assertRaises((ValueError, OSError)):
                    self.search("event", path)
                with self.assertRaises((ValueError, OSError)):
                    self.read(path)

    def test_binary_with_a_late_nul_does_not_return_earlier_hits(self):
        self.write("binary", b"event\n" + b"a" * 4096 + b"\0")
        self.write("text", b"event")
        result = self.search("event")
        self.assertEqual([hit["path"] for hit in result["matches"]], ["text"])
        self.assertTrue(result["complete"])
        self.assertTrue(result["skipped"])
        with self.assertRaises((ValueError, OSError)):
            self.search("event", "binary")

    def test_empty_targets_and_complete_no_match_are_distinct_from_missing_targets(self):
        self.write("empty", b"")
        self.write("nonmatch", b"normal\n")
        (self.directory / "empty-dir").mkdir()
        for path in ("empty", "nonmatch", "empty-dir", "."):
            with self.subTest(path=path):
                result = self.search("error", path)
                self.assertEqual(result["matches"], [])
                self.assertTrue(result["complete"])
                self.assertEqual(result["incomplete_reasons"], [])
        with self.assertRaises((ValueError, OSError)):
            self.search("error", "missing")

    def test_excerpt_is_utf8_bounded_and_includes_a_match_away_from_line_start(self):
        self.write("run", ("é" * 400 + "TARGET" + "猫" * 400).encode())
        excerpt = self.search("TARGET", "run")["matches"][0]["excerpt"]
        self.assertIn("TARGET", excerpt)
        self.assertLessEqual(len(excerpt.encode("utf-8")), 512)

    def test_long_line_keeps_offsets_after_skipping_the_line_and_marks_coverage_incomplete(self):
        long_line = b"x" * (64 * 1024 + 1) + b"\n"
        self.write("run", b"hit\n" + long_line + b"hit")
        result = self.search("hit", "run")
        self.assertFalse(result["complete"])
        self.assertIn("long_line", result["incomplete_reasons"])
        self.assertEqual(
            [(hit["line"], hit["offset"]) for hit in result["matches"]],
            [(1, 0), (3, 4 + len(long_line))],
        )

    def test_match_cap_retains_first_fifty_and_reports_incomplete_coverage(self):
        self.write("run", b"hit\n" * 55)
        result = self.search("hit", "run")
        self.assertFalse(result["complete"])
        self.assertIn("matches", result["incomplete_reasons"])
        self.assertEqual([hit["line"] for hit in result["matches"]], list(range(1, 51)))

    def test_serialized_result_cap_counts_json_escaping(self):
        self.write("run", (b"hit" + b"\x01" * 509 + b"\n") * 50)
        result = self.search("hit", "run")
        encoded = json.dumps(result, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(encoded), 32 * 1024)
        self.assertFalse(result["complete"])
        self.assertIn("response_bytes", result["incomplete_reasons"])
        self.assertGreater(len(result["matches"]), 0)
        self.assertLess(len(result["matches"]), 50)

    def test_early_eof_is_incomplete_when_the_file_shrinks_after_open(self):
        log = self.write("run", b"hit\n")
        original_fstat = os.fstat
        inode = log.stat().st_ino

        def inflated_size(fd):
            info = original_fstat(fd)
            if info.st_ino != inode:
                return info
            fields = list(info)
            fields[6] += 64
            return os.stat_result(fields)

        with patch("tools.os.fstat", side_effect=inflated_size):
            result = self.search("hit", "run")
        self.assertEqual([hit["line"] for hit in result["matches"]], [1])
        self.assertFalse(result["complete"])
        self.assertIn("early_eof", result["incomplete_reasons"])

    def test_unreadable_discovered_file_is_incomplete_but_explicit_file_errors(self):
        self.write("denied", b"secret")
        self.write("safe", b"event")
        original_open = os.open

        def reject_one_file(path, *args, **kwargs):
            if path == "denied":
                raise PermissionError("synthetic inaccessible entry")
            return original_open(path, *args, **kwargs)

        with patch("tools.os.open", side_effect=reject_one_file):
            result = self.search("event")
            self.assertEqual([hit["path"] for hit in result["matches"]], ["safe"])
            self.assertFalse(result["complete"])
            self.assertIn("unreadable", result["incomplete_reasons"])
            with self.assertRaises((ValueError, OSError)):
                self.search("event", "denied")


    def test_scan_byte_cap_keeps_hits_before_the_cutoff(self):
        from tools import search_logs

        self.write("a.log", b"hit\n")
        self.write("z.log", b"other line\n" * 10)
        with patch(f"{search_logs.__module__}.SEARCH_MAX_BYTES", 12):
            result = self.search("hit", ".")
        self.assertEqual([hit["path"] for hit in result["matches"]], ["a.log"])
        self.assertFalse(result["complete"])
        self.assertIn("scan_bytes", result["incomplete_reasons"])

    def test_early_eof_does_not_complete_a_later_file_cut_off_mid_line(self):
        from tools import search_logs

        first = self.write("a.log", b"hit\n")
        self.write("z.log", b"hit incomplete\n")
        original_pread = os.pread

        def shrink(fd, count, offset):
            if os.fstat(fd).st_ino == first.stat().st_ino:
                return b""
            return original_pread(fd, count, offset)

        with (patch(f"{search_logs.__module__}.SEARCH_MAX_BYTES", 3),
              patch(f"{search_logs.__module__}.os.pread", side_effect=shrink)):
            result = self.search("hit", ".")
        self.assertEqual(result["matches"], [])
        self.assertEqual(set(result["incomplete_reasons"]), {"early_eof", "scan_bytes"})

    def test_entry_cap_leaves_later_paths_unsearched(self):
        from tools import search_logs

        for path in ("a.log", "b.log", "c.log"):
            self.write(path, b"hit\n")
        with patch(f"{search_logs.__module__}.SEARCH_MAX_ENTRIES", 2):
            result = self.search("hit", ".")
        self.assertEqual([hit["path"] for hit in result["matches"]], ["a.log", "b.log"])
        self.assertFalse(result["complete"])
        self.assertIn("entries", result["incomplete_reasons"])

    def test_soft_deadline_returns_an_incomplete_result_without_starting_scan(self):
        from tools import search_logs

        self.write("run", b"hit\n")
        clock = iter((0.0, 1.0))
        with patch(f"{search_logs.__module__}.monotonic", side_effect=lambda: next(clock, 1.0)):
            result = self.search("hit", ".")
        self.assertEqual(result["matches"], [])
        self.assertFalse(result["complete"])
        self.assertIn("deadline", result["incomplete_reasons"])

    def test_file_scan_uses_the_size_at_open_until_a_later_call(self):
        log = self.write("run", b"hit initial\n")
        original_fstat = os.fstat
        inode = log.stat().st_ino
        appended = False

        def append_once(fd):
            nonlocal appended
            info = original_fstat(fd)
            if info.st_ino == inode and not appended:
                appended = True
                with log.open("ab") as stream:
                    stream.write(b"hit later\n")
            return info

        with patch("tools.os.fstat", side_effect=append_once):
            first = self.search("hit", "run")
        self.assertTrue(first["complete"])
        self.assertEqual([hit["excerpt"] for hit in first["matches"]], ["hit initial"])
        self.assertEqual([hit["excerpt"] for hit in self.search("hit", "run")["matches"]], ["hit initial", "hit later"])


if __name__ == "__main__":
    unittest.main()

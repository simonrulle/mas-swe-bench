"""v9: Begrenzte on-demand-Quellcodenachlese ohne API/Docker/LangChain."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.review_context import (
    MAX_REQUESTED_CONTEXT_CHARS, build_requested_review_context,
)


class ReviewerTargetedReadOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repository"
        (self.root / "src").mkdir(parents=True)
        (self.root / "src" / "one.py").write_text(
            "def check(x):\n    if not x:\n        return None\n    return x\n",
            encoding="utf-8",
        )
        (self.root / "src" / "two.py").write_text(
            "def shape(v):\n    return len(v)\n", encoding="utf-8"
        )
        (self.root / "src" / "three.py").write_text("VALUE = 3\n", encoding="utf-8")
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_secret.py").write_text(
            "HIDDEN_TEST_MUST_NOT_LEAK = True\n", encoding="utf-8"
        )

    def test_targeted_file_and_line_are_numbered(self):
        result = build_requested_review_context(
            self.root, [("src/one.py", 2, "Rückgabe prüfen")]
        )
        self.assertIn("GEZIELTE REVIEW-NACHLESE: src/one.py", result.text)
        self.assertIn("     2 |", result.text)
        self.assertIn("if not x", result.text)
        self.assertEqual(result.sources, ("src/one.py",))

    def test_at_most_two_and_bounded_size(self):
        req = [
            ("src/one.py", 1, "r1"), ("src/two.py", 1, "r2"),
            ("src/three.py", 1, "r3"),
        ]
        result = build_requested_review_context(self.root, req)
        self.assertTrue(result.truncated)
        self.assertEqual(result.sources, ("src/one.py", "src/two.py"))
        self.assertLessEqual(len(result.text), MAX_REQUESTED_CONTEXT_CHARS)
        self.assertNotIn("src/three.py", result.text)

    def test_traversal_absolute_and_test_files_rejected(self):
        outside = Path(self.tmp.name) / "outside.py"
        outside.write_text("SECRET_OUTSIDE = True\n", encoding="utf-8")
        for path in ("../outside.py", str(outside), "tests/test_secret.py"):
            result = build_requested_review_context(self.root, [(path, 1, "reason")])
            self.assertEqual(result.sources, ())
            self.assertNotIn("SECRET_OUTSIDE", result.text)
            self.assertNotIn("HIDDEN_TEST_MUST_NOT_LEAK", result.text)

    def test_symlink_escape_rejected(self):
        outside = Path(self.tmp.name) / "private.py"
        outside.write_text("LEAK = True\n", encoding="utf-8")
        (self.root / "src" / "link.py").symlink_to(outside)
        result = build_requested_review_context(self.root, [("src/link.py", 1, "reason")])
        self.assertEqual(result.sources, ())
        self.assertNotIn("LEAK", result.text)

    def test_invalid_line_not_silently_clamped(self):
        result = build_requested_review_context(
            self.root, [("src/one.py", 999, "reason")]
        )
        self.assertEqual(result.sources, ())

    def test_read_only_no_write(self):
        path = self.root / "src" / "one.py"
        before = path.read_bytes()
        build_requested_review_context(self.root, [("src/one.py", 1, "reason")])
        self.assertEqual(before, path.read_bytes())


if __name__ == "__main__":
    unittest.main()

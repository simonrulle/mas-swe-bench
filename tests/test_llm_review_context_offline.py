"""v8: deterministischer Reviewer-Quellcodekontext ohne API, Docker, LangChain.

Die Auswahl muss vollständig aufgabenunabhängig und begrenzt sein.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.review_context import MAX_CONTEXT_CHARS, build_review_context


class ReviewSourceContextOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repository"
        self.root.mkdir()
        (self.root / "src").mkdir()
        (self.root / "src" / "foo.py").write_text(
            "def compute(v):\n"
            "    if v is None:\n"
            "        return None\n"
            "    result = v + 1\n"
            "    return result\n"
            "\ndef unrelated():\n    return 3\n", encoding="utf-8"
        )
        (self.root / "src" / "helper.py").write_text(
            "def helper(items):\n    if not items:\n        return []\n    return list(items)\n",
            encoding="utf-8"
        )
        self.patch = (
            "diff --git a/src/foo.py b/src/foo.py\n"
            "index a..b 100644\n--- a/src/foo.py\n+++ b/src/foo.py\n"
            "@@ -3,2 +3,2 @@ def compute(v):\n"
            "-    result = v + 1\n+    result = v + 2\n"
        )

    def test_diff_selection_contains_changed_code_and_line_numbers(self):
        data = build_review_context(self.root, self.patch)
        self.assertIn("src/foo.py", data.sources)
        self.assertIn("def compute(v)", data.text)
        self.assertIn("result = v + 1", data.text)
        self.assertIn("    4 |", data.text)
        self.assertNotIn("AUTOMATISCH BESTANDEN", data.text)

    def test_analyst_reference_adds_relevant_other_source(self):
        data = build_review_context(self.root, self.patch,
                                    "Siehe src/helper.py:2–4; Rückgabeform beibehalten.")
        self.assertIn("src/helper.py", data.sources)
        self.assertIn("if not items", data.text)
        self.assertIn("ANALYSTENREFERENZ", data.text)

    def test_no_duplicate_reference_near_diff_hunk(self):
        data = build_review_context(self.root, self.patch, "src/foo.py:4")
        self.assertEqual(data.text.count("GEÄNDERTER CODE"), 1)
        self.assertNotIn("ANALYSTENREFERENZ", data.text)

    def test_rejects_path_traversal_from_patch(self):
        secret = Path(self.tmp.name) / "secret.py"
        secret.write_text("SENSITIVE_MARKER = 123\n", encoding="utf-8")
        diff = "diff --git a/../secret.py b/../secret.py\n@@ -1 +1 @@\n-x\n+y"
        data = build_review_context(self.root, diff)
        self.assertNotIn("SENSITIVE_MARKER", data.text)
        self.assertEqual(data.sources, ())

    def test_rejects_symlink_escape(self):
        outside = Path(self.tmp.name) / "outside.py"
        outside.write_text("OUTSIDE_MARKER = 1\n", encoding="utf-8")
        (self.root / "src" / "link.py").symlink_to(outside)
        diff = "diff --git a/src/link.py b/src/link.py\n@@ -1 +1 @@\n-x\n+y"
        data = build_review_context(self.root, diff)
        self.assertNotIn("OUTSIDE_MARKER", data.text)
        self.assertEqual(data.sources, ())

    def test_does_not_auto_read_tests_or_eval_files(self):
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_private.py").write_text(
            "HIDDEN_TEST_MARKER = 1\n", encoding="utf-8")
        diff = "diff --git a/tests/test_private.py b/tests/test_private.py\n@@ -1 +1 @@\n-x\n+y"
        data = build_review_context(self.root, diff, "tests/test_private.py:1")
        self.assertNotIn("HIDDEN_TEST_MARKER", data.text)
        self.assertEqual(data.sources, ())

    def test_skips_non_python_patches(self):
        (self.root / "README.md").write_text("README_MARKER\n", encoding="utf-8")
        diff = "diff --git a/README.md b/README.md\n@@ -1 +1 @@\n-old\n+new"
        data = build_review_context(self.root, diff)
        self.assertEqual(data.sources, ())
        self.assertNotIn("README_MARKER", data.text)

    def test_bounded_even_with_many_hunks_and_long_lines(self):
        (self.root / "src" / "long.py").write_text(
            "def long():\n" + "\n".join("    value = '" + "x" * 1000 + "'" for _ in range(300)) +
            "\n    return 1\n", encoding="utf-8"
        )
        patch = "diff --git a/src/long.py b/src/long.py\n" + "".join(
            f"@@ -{i},1 +{i},1 @@\n-x\n+y\n" for i in range(5, 250, 10)
        )
        data = build_review_context(self.root, patch)
        self.assertLessEqual(len(data.text), MAX_CONTEXT_CHARS)
        self.assertIn("src/long.py", data.sources)
        self.assertTrue(data.truncated)

    def test_empty_patch_and_bad_reference_graceful(self):
        data = build_review_context(self.root, "", "../escape.py:1")
        self.assertEqual(data.sources, ())
        self.assertIn("Keine sicher lesbaren", data.text)


if __name__ == "__main__":
    unittest.main()

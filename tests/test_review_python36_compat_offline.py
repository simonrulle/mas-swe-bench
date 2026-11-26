"""Regression: Im historischen Testbed darf kein Python-3.7-subprocess-API landen."""
import ast
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from benchmark.smoke_review_sandbox import smoke_cases
from core.review_test_runner import TestCase, _test_driver


class ContainerPython36CompatibilityOffline(unittest.TestCase):
    def test_generated_driver_uses_python36_subprocess_options(self):
        code = _test_driver([
            TestCase(name="kleiner Fall", category="invariant",
                     requirement="Syntax", code="assert 1 + 1 == 2"),
        ])
        ast.parse(code, mode="exec", feature_version=(3, 6))
        self.assertIn("stdout=subprocess.PIPE", code)
        self.assertIn("stderr=subprocess.PIPE", code)
        self.assertIn("universal_newlines=True", code)
        self.assertNotIn("capture_output=True", code)
        self.assertNotIn("text=True", code)

    def test_smoke_case_uses_python36_subprocess_options(self):
        case = smoke_cases("django")[0]
        ast.parse(case.code, mode="exec", feature_version=(3, 6))
        self.assertIn("stdout=subprocess.PIPE", case.code)
        self.assertIn("stderr=subprocess.PIPE", case.code)
        self.assertIn("universal_newlines=True", case.code)
        self.assertNotIn("capture_output=True", case.code)
        self.assertNotIn("text=True", case.code)

    def test_unicode_content_smoke_uses_ascii_path_and_executes(self):
        # In Python 3.6 mit ASCII-Dateisystemkodierung ist Unicode im
        # Dateinamen riskant, obwohl write_text(..., encoding="utf-8")
        # den DateiINHALT korrekt schreibt.
        case = smoke_cases("django")[0]
        self.assertIn("SELECT '\u2192';", case.code)
        self.assertIn("review-smoke.sql", case.code)
        self.assertNotIn("umlaut-\u2192.sql", case.code)
        with tempfile.TemporaryDirectory() as scratch:
            with patch.dict(os.environ, {"MAS_REVIEW_SCRATCH": scratch}):
                exec(compile(case.code, "smoke.py", "exec"), {})
            target = Path(scratch) / "review-smoke.sql"
            self.assertTrue(target.name.isascii())
            self.assertEqual(target.read_text(encoding="utf-8"), "SELECT '\u2192';")

    def test_testdesigner_prompt_mentions_historical_runtime(self):
        prompt_source = (Path(__file__).resolve().parents[1]
                         / "core" / "review_test_planner.py").read_text(encoding="utf-8")
        self.assertIn("Python-3.6-kompatiblen Code", prompt_source)
        self.assertIn("universal_newlines=True", prompt_source)


if __name__ == "__main__":
    unittest.main()

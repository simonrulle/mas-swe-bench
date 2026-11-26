"""Offline-Regressionstests für diagnostizierbare Docker-Preflight-Fehler."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.review_test_runner import TestCase, run_generated_tests, RESULT_PREFIX
from benchmark.preflight_review_repositories import run_repository_preflight


class DockerPreflightDiagnosticsOffline(unittest.TestCase):
    def test_missing_result_list_preserves_both_container_logs(self):
        case = TestCase(name="probe", category="invariant", requirement="probe", code="assert True")
        baseline = {"status": "executed", "exit_code": 1,
                    "raw_output": "Traceback: driver failed before marker", "stderr": "python error"}
        candidate = {"status": "executed", "exit_code": 0,
                     "raw_output": RESULT_PREFIX + '[{"name":"probe","status":"passed","detail":""}]\n',
                     "stderr": ""}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("core.review_test_runner.prepare_patch_workspace", return_value=(Path(tmp) / "patch", "")), \
             patch("core.review_test_runner._run_once", side_effect=[baseline, candidate]):
            result = run_generated_tests(tmp, "astropy__astropy-12907", [case],
                                         prepared_image="available-image")
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("Exit 1", result["reason"])
        self.assertIn("Exit 0", result["reason"])
        self.assertEqual(result["execution_diagnostics"]["baseline"]["stdout_tail"], baseline["raw_output"])
        self.assertEqual(result["execution_diagnostics"]["baseline"]["stderr_tail"], "python error")
        self.assertFalse(result["execution_diagnostics"]["baseline"]["valid_result_list"])
        self.assertTrue(result["execution_diagnostics"]["candidate"]["valid_result_list"])
        self.assertTrue(result["execution_diagnostics"]["candidate"]["result_marker_present"])

    def test_preflight_reports_unavailable_infrastructure_with_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            diagnostics = {"baseline": {"exit_code": 1, "stdout_tail": "driver error"}}
            fake = {"status": "unavailable", "reason": "missing result", "cases": [],
                    "execution_diagnostics": diagnostics,
                    "baseline_exit_code": 1, "candidate_exit_code": 0}
            with patch("benchmark.preflight_review_repositories.check_image", return_value=("image", "sha256:fake")), \
                 patch("benchmark.preflight_review_repositories._cache_repo", return_value=source), \
                 patch("benchmark.preflight_review_repositories.verify_base_commit", return_value="a"*40), \
                 patch("benchmark.preflight_review_repositories.check_review_environment", return_value=(True, "ok")), \
                 patch("benchmark.preflight_review_repositories.isolated_worktree") as worktree, \
                 patch("benchmark.preflight_review_repositories.subprocess.run", return_value=subprocess.CompletedProcess([], 0)), \
                 patch("benchmark.preflight_review_repositories.run_generated_tests", return_value=fake):
                worktree.return_value.__enter__.return_value = (source, "a" * 40)
                result = run_repository_preflight("django__django-10914", "django/django", "a"*40)
            self.assertEqual(result["status"], "environment_unavailable")
            self.assertEqual(result["stage"], "patch_and_tests")
            self.assertEqual(result["execution_diagnostics"], diagnostics)
            self.assertEqual(result["baseline_exit_code"], 1)


if __name__ == "__main__":
    unittest.main()

"""Tests ohne Docker, LLM und externe Pakete fuer Review-Fehlerklassifikation."""
from __future__ import annotations

import json
import unittest

from benchmark.review_integrity import classify_review_execution, infrastructure_problem
from benchmark.recover_generated_test_failure import reclassify_run


CODE = "from django.core.files.uploadedfile import MemoryUploadedFile, TemporaryUploadedFile\n"
ERROR = ("Traceback (most recent call last):\n"
         "  File '/tmp/mas-review-case-x/check.py', line 8, in <module>\n"
         "    from django.core.files.uploadedfile import MemoryUploadedFile, TemporaryUploadedFile\n"
         "ImportError: cannot import name 'MemoryUploadedFile'\n")


def sample_state(code=CODE, error=ERROR, cases=2):
    names = ["test_%d" % i for i in range(cases)]
    return {"review_status": "accepted", "test_status": "inconclusive",
            "review_test_evidence": {
                "status": "inconclusive",
                "generated_tests": [{"name": name, "code": code} for name in names],
                "cases": [{"name": name, "baseline": "environment_error",
                           "candidate": "environment_error",
                           "baseline_error": error, "candidate_error": error,
                           "comparison": "inconclusive_environment"} for name in names]}}


class ClassificationTests(unittest.TestCase):
    def test_direct_invalid_import_is_bad_test_not_docker_failure(self):
        state = sample_state()
        self.assertEqual(classify_review_execution(state), "test_plan_invalid")
        self.assertIsNone(infrastructure_problem(state, strict=True))

    def test_missing_extension_or_timeout_remains_infrastructure(self):
        for msg in ["ModuleNotFoundError: No module named 'numpy'",
                    "Timeout je Prüffall", "ImportError: cannot import name 'Missing'"]:
            with self.subTest(msg=msg):
                state = sample_state(error=msg)
                self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")
                self.assertIsNotNone(infrastructure_problem(state, strict=True))

    def test_missing_generated_source_remains_infrastructure(self):
        state = sample_state()
        state["review_test_evidence"]["generated_tests"] = []
        self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")

    def test_mixed_environment_cases_remain_infrastructure(self):
        state = sample_state()
        state["review_test_evidence"]["cases"][1]["candidate_error"] = "Timeout"
        self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")

    def test_regular_test_failure_is_not_infrastructure(self):
        state = sample_state()
        state["test_status"] = "reproduction_unresolved"
        self.assertEqual(classify_review_execution(state), "tests_executed")

    def test_existing_run_reclassification_keeps_patch_and_metrics(self):
        state = sample_state()
        original = {"architecture": "supervisor", "instance_id": "demo__repo-1",
                    "run_status": "error", "termination_reason": "review_test_infrastructure_error",
                    "error": "Technisch nicht auswertbar", "patch": "diff --git a/x b/x\n",
                    "metrics": {"total_tokens": 132441},
                    "evaluation": {"review_status": state["review_status"],
                                   "test_status": state["test_status"],
                                   "review_test_evidence": state["review_test_evidence"],
                                   "review_execution_integrity": "infrastructure_unavailable",
                                   "status": "not_evaluated", "swe_bench_resolved": None},
                    "communication_log": {"events": [
                        {"agent": "reviewer", "review_status": "accepted"},
                        {"agent": "supervisor", "next_agent": "FINISH"}]}}
        revised = reclassify_run(original)
        self.assertEqual(revised["run_status"], "completed")
        self.assertEqual(revised["evaluation"]["review_execution_integrity"], "test_plan_invalid")
        self.assertEqual(revised["metrics"], original["metrics"])
        self.assertEqual(revised["patch"], original["patch"])
        self.assertEqual(original["run_status"], "error")

    def test_no_resume_if_last_supervisor_decision_not_finish(self):
        state = sample_state()
        original = {"run_status": "error", "termination_reason": "review_test_infrastructure_error",
                    "patch": "diff...", "evaluation": {"review_status": "accepted",
                    "test_status": "inconclusive", "review_test_evidence": state["review_test_evidence"],
                    "review_execution_integrity": "infrastructure_unavailable",
                    "status": "not_evaluated", "swe_bench_resolved": None},
                    "communication_log": {"events": [{"agent": "supervisor", "next_agent": "coder"}]}}
        with self.assertRaises(ValueError):
            reclassify_run(original)


if __name__ == "__main__":
    unittest.main()

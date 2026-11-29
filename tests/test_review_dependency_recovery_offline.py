"""v23: fehlende *direkte* Test-Abhaengigkeit vs. echte Infrastrukturstoerung.

No Docker, no models, no network, no SWE-bench harness. The harness is mocked.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark import evaluate_patch, results
from benchmark.communication import (
    can_evaluate_patch, official_result_complete, review_dependency_recovery_valid,
)
from benchmark.recover_review_dependency import reclassify, recover
from benchmark.review_integrity import classify_review_execution, infrastructure_problem

PATCH = "diff --git a/sympy/utilities/codegen.py b/sympy/utilities/codegen.py\n--- a/sympy/utilities/codegen.py\n+++ b/sympy/utilities/codegen.py\n@@ -1 +1 @@\n-before\n+after\n"
TEST_CODE = "from tempfile import TemporaryDirectory\n\nimport numpy as np\nfrom sympy import MatrixSymbol\nassert 1 == 1\n"
TEST_ERR = ('Traceback (most recent call last):\n'
            '  File "/tmp/mas-review-case-a/check.py", line 3, in <module>\n'
            '    import numpy as np\n'
            "ModuleNotFoundError: No module named 'numpy'\n")


def record():
    case = {
        "name": "cython_unused_matrix", "category": "reproduction",
        "baseline": "environment_error", "candidate": "environment_error",
        "baseline_error": TEST_ERR, "candidate_error": TEST_ERR,
        "comparison": "inconclusive_environment",
    }
    return {
        "run_id": "20261128T233248Z_f60dc1ac", "architecture": "sequential",
        "instance_id": "sympy__sympy-16792", "repository": "sympy/sympy",
        "split": "test", "model": "gpt-6.2-sol", "base_commit": "09786a173e7a0a488f46dd6000177c23e5d24eed",
        "run_status": "error", "termination_reason": "review_test_infrastructure_error",
        "error": "Interne Verhaltenstests technisch nicht auswertbar",
        "patch": PATCH,
        "metrics": {"total_tokens": 208903, "model_calls": 42, "duration_seconds": 249.346,
                    "repair_success": None},
        "evaluation": {
            "patch_applicable": True, "review_status": "accepted", "test_status": "inconclusive",
            "review_execution_integrity": "infrastructure_unavailable",
            "status": "not_evaluated", "swe_bench_resolved": None,
            "review_test_evidence": {
                "status": "inconclusive", "cases": [case],
                "generated_tests": [{"name": "cython_unused_matrix", "code": TEST_CODE,
                                     "sha256": hashlib.sha256(TEST_CODE.encode()).hexdigest()}],
            },
        },
        "communication_log": {"events": [
            {"agent": "analyst"}, {"agent": "coder"},
            {"agent": "reviewer", "review_status": "accepted"},
        ]},
    }


class Classification(unittest.TestCase):
    def test_actual_sympy_pattern_is_optional_test_dependency(self):
        data = record()
        state = {"review_status": "accepted", "test_status": "inconclusive",
                 "review_test_evidence": data["evaluation"]["review_test_evidence"]}
        self.assertEqual(classify_review_execution(state), "test_dependency_unavailable")
        self.assertIsNone(infrastructure_problem(state, strict=True))

    def test_unrelated_missing_modules_and_wrong_tracebacks_stay_strict(self):
        variants = [
            TEST_ERR.replace("numpy'", "sympy'"),
            TEST_ERR.replace("import numpy as np", "from sympy import MatrixSymbol"),
            TEST_ERR.replace('check.py", line 3', 'other.py", line 3'),
            TEST_ERR.replace('line 3', 'line 4'),
            TEST_ERR.replace("ModuleNotFoundError: No module named 'numpy'", "Timeout je Prüffall"),
            TEST_ERR.replace("ModuleNotFoundError: No module named 'numpy'", "ImportError: cannot import name 'x'"),
        ]
        for bad in variants:
            with self.subTest(bad=bad):
                data = record()
                data["evaluation"]["review_test_evidence"]["cases"][0]["baseline_error"] = bad
                state = {"review_status": "accepted", "test_status": "inconclusive",
                         "review_test_evidence": data["evaluation"]["review_test_evidence"]}
                self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")
                self.assertIsNotNone(infrastructure_problem(state, strict=True))

    def test_missing_candidate_only_or_mixed_cases_is_strict_error(self):
        data = record()
        evidence = data["evaluation"]["review_test_evidence"]
        evidence["cases"].append({**evidence["cases"][0], "name": "another", "candidate_error": "Timeout"})
        state = {"review_status": "accepted", "test_status": "inconclusive",
                 "review_test_evidence": evidence}
        self.assertEqual(classify_review_execution(state), "infrastructure_unavailable")

    def test_old_run_not_evaluable_without_explicit_audit(self):
        data = record()
        self.assertFalse(can_evaluate_patch(data))
        self.assertFalse(official_result_complete(data))
        original = copy.deepcopy(data)
        modified = reclassify(data, original_sha256="a" * 64)
        self.assertTrue(review_dependency_recovery_valid(modified))
        self.assertTrue(can_evaluate_patch(modified))
        self.assertEqual(original, data)
        for key in ("patch", "metrics", "run_status", "termination_reason", "error", "communication_log"):
            self.assertEqual(modified[key], data[key])
        self.assertIsNone(modified["evaluation"]["swe_bench_resolved"])
        self.assertEqual(modified["evaluation"]["test_status"], "inconclusive")

    def test_strict_rejection_of_other_errors_and_nonfinal_graph(self):
        source = record()
        for change in (
            {"run_status": "aborted"},
            {"termination_reason": "setup_error"},
            {"patch": ""},
            {"evaluation": {**source["evaluation"], "review_status": "needs_revision"}},
            {"communication_log": {"events": [{"agent": "coder"}]}},
        ):
            with self.subTest(change=change):
                bad = {**copy.deepcopy(source), **change}
                with self.assertRaises(ValueError):
                    reclassify(bad, original_sha256="a" * 64)

    def test_no_evaluation_eligibility_if_audit_fields_removed(self):
        modified = reclassify(record(), original_sha256="a" * 64)
        for field in ("policy_version", "original_run_status", "original_termination_reason"):
            changed = copy.deepcopy(modified)
            del changed["evaluation"]["review_dependency_recovery"][field]
            self.assertFalse(can_evaluate_patch(changed))


class RecoveryHarnessArchive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "results").mkdir()
        self.source = self.root / "results" / "sequential__sympy__sympy-16792__20261128T233248Z_f60dc1ac.json"
        self.source.write_text(json.dumps(record(), indent=2) + "\n", encoding="utf-8")
        self.original = self.source.read_bytes()
        self.previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.previous_cwd)
        self.swebench = self.root / "swebench-python"
        self.swebench.write_text("placeholder")
        self.patches = [
            patch("benchmark.recover_review_dependency.RESULTS_DIRECTORY", self.root / "results"),
            patch.object(results, "RESULTS_DIRECTORY", self.root / "results"),
            patch.object(results, "ARCHIVE_DIRECTORY", self.root / "results" / "Archiv"),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_apply_produces_original_byte_equal_backup_and_only_audits(self):
        self.assertIsNone(recover(self.source, apply=False))
        self.assertEqual(self.source.read_bytes(), self.original)
        path = recover(self.source, apply=True)
        self.assertEqual(path, self.source)
        backup = self.root / "results" / "Audit" / "ReviewDeps" / self.source.name
        self.assertEqual(backup.read_bytes(), self.original)
        updated = json.loads(self.source.read_text())
        self.assertTrue(can_evaluate_patch(updated))
        self.assertEqual(updated["run_status"], "error")
        self.assertEqual(updated["metrics"], record()["metrics"])
        self.assertEqual(updated["communication_log"], record()["communication_log"])
        with self.assertRaises(ValueError):
            recover(self.source, apply=True)

    def test_official_false_and_true_are_eligible_then_archive_three_reports(self):
        for resolved in (False, True):
            with self.subTest(resolved=resolved):
                self.source.write_bytes(self.original)
                revised = reclassify(record(), original_sha256=hashlib.sha256(self.original).hexdigest())
                self.source.write_text(json.dumps(revised), encoding="utf-8")

                def mock_harness(argv, **kwargs):
                    eval_id = argv[argv.index("--run_id") + 1]
                    model = "mas_sequential_gpt-6.2-sol"
                    target = self.root / "logs" / "run_evaluation" / eval_id / model / "sympy__sympy-16792" / "report.json"
                    target.parent.mkdir(parents=True)
                    target.write_text(json.dumps({"sympy__sympy-16792": {"resolved": resolved}}))
                    (self.root / f"{model}.{eval_id}.json").write_text(json.dumps({"status": "ok"}))
                    return type("Completed", (), {"returncode": 0})()

                argv = ["benchmark.evaluate_patch", "--instance-id", "sympy__sympy-16792",
                        "--architecture", "sequential", "--result-json", str(self.source),
                        "--swebench-python", str(self.swebench)]
                with patch("sys.argv", argv), patch.object(evaluate_patch.subprocess, "run", side_effect=mock_harness):
                    self.assertEqual(evaluate_patch.main(), 0)
                scored = json.loads(self.source.read_text())
                self.assertTrue(official_result_complete(scored))
                self.assertEqual(scored["run_status"], "error")
                self.assertEqual(scored["termination_reason"], "review_test_infrastructure_error")
                self.assertIs(scored["evaluation"]["swe_bench_resolved"], resolved)
                self.assertEqual(scored["evaluation"]["official_evaluation_condition"],
                                 "after_generated_test_dependency_recovery")
                archived = results.archive_result(self.source)
                self.assertEqual(len(list(archived.parent.glob("*.json"))), 3)
                self.assertEqual(json.loads(archived.read_text())["run_status"], "error")
                # Next subtest must not collide with an old archive directory.
                import shutil
                shutil.rmtree(archived.parent)


if __name__ == "__main__":
    unittest.main()

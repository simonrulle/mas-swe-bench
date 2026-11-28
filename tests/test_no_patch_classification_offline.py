"""No-Patch-Hauptdurchläufe sind wertbare Fehlschläge, keine SWE-bench-Reports."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark.communication import (
    can_evaluate_patch, classify_no_patch_result, main_study_result_complete,
    no_patch_result_complete, no_patch_result_eligible, official_result_complete,
)
from benchmark import recover_no_patch, results


def sample(status="completed", reason=None, patch_text="", error=None):
    return {
        "run_id": "20261127T230305Z_4ec1b56d",
        "architecture": "sequential",
        "instance_id": "django__django-16820",
        "model": "gpt-6.2-sol",
        "split": "test",
        "run_status": status,
        "termination_reason": reason,
        "error": error,
        "patch": patch_text,
        "metrics": {"repair_success": None, "total_tokens": 450311,
                    "model_calls": 56, "duration_seconds": 334.09},
        "evaluation": {"patch_applicable": False, "status": "not_evaluated",
                       "swe_bench_resolved": None, "review_status": "needs_revision",
                       "review_feedback": "NO_PATCH: Keine Codeänderung gegenüber dem Basis-Commit vorhanden."},
        "communication_log": {"events": [{"agent": "analyst"}, {"agent": "coder"}, {"agent": "reviewer"}]},
    }


class NoPatchPolicyTests(unittest.TestCase):
    def test_completed_no_patch_is_failed_but_never_official(self):
        example = sample()
        before = copy.deepcopy(example)
        self.assertTrue(no_patch_result_eligible(example))
        self.assertTrue(classify_no_patch_result(example))
        self.assertTrue(no_patch_result_complete(example))
        self.assertTrue(main_study_result_complete(example))
        self.assertFalse(official_result_complete(example))
        self.assertFalse(can_evaluate_patch(example))
        self.assertIs(example["metrics"]["repair_success"], False)
        self.assertIsNone(example["evaluation"]["swe_bench_resolved"])
        self.assertEqual(example["evaluation"]["status"], "no_patch")
        self.assertEqual(example["evaluation"]["repair_success_basis"], "no_patch_submission")
        for key in ("run_id", "run_status", "termination_reason", "error", "patch", "communication_log"):
            self.assertEqual(example[key], before[key])
        self.assertEqual(example["metrics"]["total_tokens"], 450311)
        self.assertEqual(example["metrics"]["model_calls"], 56)
        self.assertEqual(example["metrics"]["duration_seconds"], 334.09)

    def test_classification_is_idempotent(self):
        example = sample()
        self.assertTrue(classify_no_patch_result(example))
        after = copy.deepcopy(example)
        self.assertTrue(classify_no_patch_result(example))
        self.assertEqual(after, example)

    def test_token_budget_no_patch_is_also_failed(self):
        example = sample(status="aborted", reason="token_limit_reached", error="Limit erreicht")
        self.assertTrue(classify_no_patch_result(example))
        self.assertTrue(no_patch_result_complete(example))
        self.assertEqual(example["run_status"], "aborted")
        self.assertEqual(example["termination_reason"], "token_limit_reached")
        self.assertEqual(example["error"], "Limit erreicht")

    def test_valid_graph_finish_reasons_are_allowed(self):
        for reason in ("no_patch_progress", "max_coder_attempts", "supervisor_finished"):
            with self.subTest(reason=reason):
                example = sample(reason=reason)
                self.assertTrue(classify_no_patch_result(example))

    def test_real_error_types_and_interrupts_never_classified(self):
        for status, reason, error in (
            ("error", "review_test_infrastructure_error", "Docker kaputt"),
            ("error", "setup_error", "Git fehlt"),
            ("error", "patch_export_error", "Diff kaputt"),
            ("error", "graph_error", "LangGraph kaputt"),
            ("aborted", "user_interrupt", "Ctrl-C"),
            ("aborted", "max_coder_attempts", "Abbruch"),
            ("aborted", "token_limit_reached", "Tokenlimit; Patch-Export: IOError"),
            ("completed", None, "Unerwarteter Fehler"),
        ):
            with self.subTest(status=status, reason=reason):
                example = sample(status, reason, error=error)
                before = copy.deepcopy(example)
                self.assertFalse(classify_no_patch_result(example))
                self.assertFalse(main_study_result_complete(example))
                self.assertEqual(example, before)

    def test_patch_present_or_official_evaluation_never_reclassified(self):
        records = []
        records.append(sample(patch_text="diff --git a/a.py b/a.py\n..."))
        official = sample()
        official["evaluation"].update(status="evaluated", swe_bench_resolved=False,
                                       official_run_id="mas_eval_123")
        records.append(official)
        inconclusive = sample()
        inconclusive["evaluation"]["status"] = "error"
        records.append(inconclusive)
        wrong_patch_applicable = sample()
        wrong_patch_applicable["evaluation"]["patch_applicable"] = True
        records.append(wrong_patch_applicable)
        for item in records:
            with self.subTest(item=item):
                self.assertFalse(classify_no_patch_result(item))

    def test_no_patch_false_requires_exact_false_not_zero(self):
        example = sample()
        example["metrics"]["repair_success"] = 0
        self.assertFalse(classify_no_patch_result(example))


class NoPatchArchiveAndRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.result_dir = self.root / "results"
        self.result_dir.mkdir()
        self.filename = "sequential__django__django-16820__20261127T230305Z_4ec1b56d.json"
        self.result_file = self.result_dir / self.filename
        self.data = sample()
        self.result_file.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        self.addCleanup(patch.stopall)
        patch.object(results, "RESULTS_DIRECTORY", self.result_dir).start()
        patch.object(results, "ARCHIVE_DIRECTORY", self.result_dir / "Archiv").start()
        patch.object(recover_no_patch, "RESULTS_DIRECTORY", self.result_dir).start()

    def test_archive_refuses_unclassified_no_patch(self):
        with self.assertRaisesRegex(ValueError, "Nur offiziell evaluierte Läufe"):
            results.archive_result(self.result_file)
        self.assertTrue(self.result_file.exists())

    def test_no_patch_archive_is_one_json_without_fake_reports(self):
        data = json.loads(self.result_file.read_text(encoding="utf-8"))
        classify_no_patch_result(data)
        self.result_file.write_text(json.dumps(data), encoding="utf-8")
        archived = results.archive_result(self.result_file)
        self.assertTrue(archived.exists())
        self.assertFalse(self.result_file.exists())
        self.assertEqual(len(list(archived.parent.iterdir())), 1)
        self.assertEqual(archived.parent.name, "django__django-16820_sequential")
        final = json.loads(archived.read_text(encoding="utf-8"))
        self.assertTrue(no_patch_result_complete(final))
        self.assertIsNone(final["evaluation"]["swe_bench_resolved"])
        self.assertFalse(final["metrics"]["repair_success"])

    def test_recover_dry_run_and_apply_preserves_audit_original(self):
        before = self.result_file.read_bytes()
        self.assertIsNone(recover_no_patch.recover(self.result_file))
        self.assertEqual(self.result_file.read_bytes(), before)
        archived = recover_no_patch.recover(self.result_file, apply=True)
        self.assertTrue(archived.exists())
        backup = self.result_dir / "Audit" / "NoPatch" / self.filename
        self.assertEqual(backup.read_bytes(), before)
        self.assertFalse(self.result_file.exists())
        final = json.loads(archived.read_text(encoding="utf-8"))
        self.assertTrue(no_patch_result_complete(final))
        self.assertEqual(final["metrics"]["total_tokens"], 450311)
        self.assertEqual(final["communication_log"], self.data["communication_log"])
        self.assertIsNone(final["evaluation"]["swe_bench_resolved"])

    def test_no_patch_dev_archive_is_separate(self):
        data = sample()
        data["split"] = "dev"
        classify_no_patch_result(data)
        self.result_file.write_text(json.dumps(data), encoding="utf-8")
        archived = results.archive_result(self.result_file, dev=True)
        self.assertIn("Vorstudie", archived.parts)

    def test_recovery_rejects_error_and_does_not_backup(self):
        data = sample(status="error", reason="review_test_infrastructure_error")
        self.result_file.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Kein geeigneter"):
            recover_no_patch.recover(self.result_file, apply=True)
        self.assertFalse((self.result_dir / "Audit" / "NoPatch").exists())

    def test_recovery_requires_direct_result_file_and_correct_name(self):
        outside = self.root / self.filename
        outside.write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "direkt in results"):
            recover_no_patch.recover(outside)
        self.result_file.rename(self.result_dir / "falsch.json")
        with self.assertRaisesRegex(ValueError, "widersprechen"):
            recover_no_patch.recover(self.result_dir / "falsch.json")

    def test_runner_uses_classifier_and_nonpatch_archive(self):
        runner = (Path(__file__).resolve().parents[1] / "benchmark" / "runner.py").read_text(encoding="utf-8")
        self.assertIn("classify_no_patch_result(result)", runner)
        self.assertIn("if main_study_result_complete(result):", runner)
        self.assertIn("if officially_evaluated or without_patch:", runner)
        self.assertIn("archive_result(result_path", runner)


if __name__ == "__main__":
    unittest.main()

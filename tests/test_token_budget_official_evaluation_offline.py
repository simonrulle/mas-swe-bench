"""Tokenbudget-Abbruch: offizieller Harness OHNE neue LLM-/Docker-Aufrufe testen."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark.communication import (
    agent_run_evaluable, can_evaluate_patch, official_result_complete,
)
from benchmark import evaluate_patch, results


FAKE_PATCH = "diff --git a/test.py b/test.py\n--- a/test.py\n+++ b/test.py\n@@ -1 +1 @@\n-old\n+new\n"


def record(status="aborted", reason="token_limit_reached", patch_text=FAKE_PATCH):
    return {
        "architecture": "cyclic", "instance_id": "django__django-11564",
        "run_id": "20261127T162546Z_0576286f", "model": "gpt-6.2-sol",
        "split": "test", "base_commit": "580e644f24f1c5ae5b94784fb73a9953a178fd26",
        "run_status": status, "termination_reason": reason,
        "error": "Tokenobergrenze erreicht: 1014716 von 1000000 Tokens verbraucht.",
        "patch": patch_text,
        "metrics": {"repair_success": None, "total_tokens": 1014716,
                    "model_calls": 138, "duration_seconds": 1302.668},
        "evaluation": {"swe_bench_resolved": None, "status": "not_evaluated",
                       "review_status": "needs_revision", "test_status": "reproduction_unresolved"},
        "communication_log": {"events": [{"agent": "coder", "coder_attempt": 6}]},
    }


class EvaluationPolicy(unittest.TestCase):
    def test_only_completed_or_actual_token_budget_abort_is_eligible(self):
        for status, reason, want in [
            ("completed", None, True),
            ("aborted", "token_limit_reached", True),
            ("aborted", "user_interrupt", False),
            ("aborted", "max_coder_attempts", False),
            ("error", "graph_error", False),
            ("error", "review_test_infrastructure_error", False),
        ]:
            with self.subTest(status=status, reason=reason):
                value = record(status, reason)
                self.assertEqual(agent_run_evaluable(value), want)
                self.assertEqual(can_evaluate_patch(value), want)
                value["evaluation"].update(status="evaluated", swe_bench_resolved=False)
                self.assertEqual(official_result_complete(value), want)

    def test_empty_or_non_string_patch_never_eligible(self):
        for candidate in ("", "   ", None, 12):
            with self.subTest(candidate=candidate):
                self.assertFalse(can_evaluate_patch(record(patch_text=candidate)))

    def test_official_result_requires_boolean_and_evaluated(self):
        source = record()
        self.assertFalse(official_result_complete(source))
        for resolved in (None, "False", 0, 1):
            source["evaluation"].update(status="evaluated", swe_bench_resolved=resolved)
            self.assertFalse(official_result_complete(source))
        for resolved in (False, True):
            source["evaluation"].update(status="evaluated", swe_bench_resolved=resolved)
            self.assertTrue(official_result_complete(source))

    def test_recorded_django_example_metadata_matches_new_gate(self):
        # Aus dem gespeicherten Beispiel abgeleitete Metadaten (ohne externe Dateien).
        example = record()
        self.assertTrue(can_evaluate_patch(example))
        self.assertEqual(example["metrics"]["total_tokens"], 1014716)
        self.assertEqual(example["run_status"], "aborted")


class OfficialHarnessAndArchive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "results").mkdir()
        harness_python = self.root / "swebench-python"
        harness_python.write_text("placeholder", encoding="utf-8")
        self.harness_python = harness_python
        self.previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.previous_cwd)
        self.data = record()
        self.source = self.root / "results" / (
            "cyclic__django__django-11564__20261127T162546Z_0576286f.json")
        self.source.write_text(json.dumps(self.data), encoding="utf-8")

    def _evaluate(self, resolved=False):
        calls = []
        def harness(argv, **kwargs):
            calls.append(argv)
            eval_id = argv[argv.index("--run_id") + 1]
            model = "mas_cyclic_gpt-6.2-sol"
            report = self.root / "logs" / "run_evaluation" / eval_id / model / "django__django-11564" / "report.json"
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({"django__django-11564": {"resolved": resolved}}), encoding="utf-8")
            (self.root / f"{model}.{eval_id}.json").write_text(
                json.dumps({"resolved_instances": int(resolved)}), encoding="utf-8")
            return type("Completed", (), {"returncode": 0})()
        argv = ["benchmark.evaluate_patch", "--instance-id", "django__django-11564",
                "--architecture", "cyclic", "--result-json", str(self.source),
                "--swebench-python", str(self.harness_python)]
        with patch("sys.argv", argv), patch.object(evaluate_patch.subprocess, "run", side_effect=harness):
            code = evaluate_patch.main()
        return code, calls

    def test_token_aborted_is_officially_scored_and_archived_without_changing_run_status(self):
        before = copy.deepcopy(self.data)
        code, calls = self._evaluate(resolved=False)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        updated = json.loads(self.source.read_text(encoding="utf-8"))
        self.assertEqual(updated["run_status"], "aborted")
        self.assertEqual(updated["termination_reason"], "token_limit_reached")
        self.assertEqual(updated["error"], before["error"])
        self.assertEqual(updated["metrics"]["total_tokens"], 1014716)
        self.assertEqual(updated["metrics"]["model_calls"], 138)
        self.assertEqual(updated["metrics"]["duration_seconds"], 1302.668)
        self.assertEqual(updated["evaluation"]["review_status"], "needs_revision")
        self.assertEqual(updated["patch"], before["patch"])
        self.assertEqual(updated["communication_log"], before["communication_log"])
        self.assertEqual(updated["evaluation"]["swe_bench_resolved"], False)
        self.assertEqual(updated["evaluation"]["official_evaluation_condition"],
                         "last_patch_after_token_budget_abort")
        self.assertFalse(updated["metrics"]["repair_success"])
        with patch.object(results, "RESULTS_DIRECTORY", self.root / "results"), \
             patch.object(results, "ARCHIVE_DIRECTORY", self.root / "results" / "Archiv"):
            archived = results.archive_result(self.source)
        self.assertTrue(archived.exists())
        self.assertEqual(len(list(archived.parent.glob("*.json"))), 3)
        final = json.loads(archived.read_text(encoding="utf-8"))
        self.assertEqual(final["run_status"], "aborted")
        self.assertEqual(final["termination_reason"], "token_limit_reached")
        self.assertIs(final["evaluation"]["swe_bench_resolved"], False)
        self.assertEqual(final["metrics"]["total_tokens"], 1014716)

    def test_true_is_also_valid_official_success_for_token_abort(self):
        code, _ = self._evaluate(resolved=True)
        self.assertEqual(code, 0)
        result = json.loads(self.source.read_text())
        self.assertTrue(official_result_complete(result))
        self.assertTrue(result["evaluation"]["swe_bench_resolved"])
        self.assertEqual(result["run_status"], "aborted")

    def test_no_duplicate_official_evaluation(self):
        code, _ = self._evaluate(resolved=True)
        self.assertEqual(code, 0)
        with patch("sys.argv", ["benchmark.evaluate_patch", "--instance-id", "django__django-11564",
                                 "--architecture", "cyclic", "--result-json", str(self.source),
                                 "--swebench-python", str(self.harness_python)]), \
             patch.object(evaluate_patch.subprocess, "run", side_effect=AssertionError("must not run")):
            with self.assertRaisesRegex(ValueError, "bereits offiziell bewertet"):
                evaluate_patch.main()

    def test_user_interrupt_is_not_officially_evaluated(self):
        data = record(status="aborted", reason="user_interrupt")
        self.source.write_text(json.dumps(data), encoding="utf-8")
        with patch("sys.argv", ["benchmark.evaluate_patch", "--instance-id", "django__django-11564",
                                 "--architecture", "cyclic", "--result-json", str(self.source)]), \
             patch.object(evaluate_patch.subprocess, "run", side_effect=AssertionError("must not run")):
            with self.assertRaisesRegex(ValueError, "Tokenlimit-Abbruch"):
                evaluate_patch.main()

    def test_policy_runner_dispatch_uses_common_gate(self):
        runner = (Path(__file__).resolve().parents[1] / "benchmark" / "runner.py").read_text(encoding="utf-8")
        self.assertIn("if can_evaluate_patch(result) and not args.no_official_evaluation:", runner)
        self.assertIn("if officially_evaluated or without_patch:", runner)
        self.assertIn("archive_result(result_path", runner)
        self.assertNotIn('result["run_status"] = "completed"', runner)


if __name__ == "__main__":
    unittest.main()

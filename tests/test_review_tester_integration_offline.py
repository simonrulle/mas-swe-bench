"""Integration mit Fake-LLMs/Fake-Docker; keine API und keine Container."""
from __future__ import annotations

import tempfile
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage
from benchmark.metrics import collect_metrics
from core.patch_validation import PatchValidation
from core.review_test_planner import design_tests, baseline_code_context
from core.review_test_runner import TestCase
from core.reviewer import reviewer_node


class FakeSchemaModel:
    def __init__(self, parsed):
        self.parsed = parsed
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return {"raw": AIMessage(content="", usage_metadata={
                    "input_tokens": 230, "output_tokens": 70, "total_tokens": 300}),
                "parsed": self.parsed}


class FakeModel:
    def __init__(self, parsed):
        self.schema = FakeSchemaModel(parsed)

    def with_structured_output(self, *args, **kwargs):
        return self.schema


class EvidenceIntegrationOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = {"repo_path": self.tmp.name, "instance_id": "demo__repo-123",
                      "issue_description": "Die Funktion soll 42 zurückgeben",
                      "analysis_summary": "Die Funktion in src/foo.py erwartet 42",
                      "current_patch": "diff --git a/src/foo.py b/src/foo.py\n@@ -1 +1 @@\n-1\n+42\n",
                      "iteration_count": 1}

    def _run(self, *, image=True, evidence=None, reviewer_verdict='accept'):
        review = FakeModel(SimpleNamespace(
            verdict=reviewer_verdict, finding="Statisch geprüft", instruction="",
            issue_alignment="OK", analyst_constraints="OK", regression_risks="OK",
            counterexample="OK", test_evidence_assessment="Evidenz prüfbar"))
        evidence = evidence or {"status": "improvement_observed", "policy_version": "test-v1",
                                "cases": [{"name": "issue_repro", "baseline": "failed",
                                           "candidate": "passed", "comparison": "improved"}]}
        generated = TestCase('issue_repro', 'Rückgabe 42', 'reproduction', 'assert 1 == 2')
        with patch('core.reviewer.validate_current_patch', return_value=PatchValidation(True, 'OK')), \
             patch('core.reviewer.check_image', return_value=('docker-image', 'sha256:img') if image else (None, 'missing')), \
             patch('core.reviewer.check_review_environment', return_value=(True, 'ok')), \
             patch('core.reviewer.design_tests', return_value={"status": "planned", "cases": [generated], "rationale": "Issue"}) as designer, \
             patch('core.reviewer.run_generated_tests', return_value=evidence) as runner, \
             patch('core.reviewer.make_model', return_value=review):
            with collect_metrics(max_total_tokens=500000) as collector:
                update = reviewer_node(self.state)
                metrics = collector.snapshot()
        return update, review.schema.messages, designer, runner, metrics

    def test_reviewer_sees_same_baseline_and_candidate_evidence(self):
        update, messages, designer, runner, metrics = self._run()
        self.assertIn('baseline', str(messages[0][1]))
        self.assertIn('candidate', str(messages[0][1]))
        self.assertEqual(update['test_status'], 'improvement_observed')
        self.assertEqual(update['review_test_evidence']['cases'][0]['comparison'], 'improved')
        self.assertEqual(metrics['tokens_by_role']['reviewer']['model_calls'], 1)
        designer.assert_called_once()
        runner.assert_called_once()

    def test_test_plan_is_reused_after_patch_revision_without_model_replanning(self):
        first, _messages, designer1, runner1, _metrics = self._run()
        self.assertEqual(first["review_test_plan"]["status"], "planned")
        self.assertEqual(first["review_checks"]["test_plan_cache_status"], "created")
        designer1.assert_called_once()
        runner1.assert_called_once()

        self.state["review_test_plan"] = first["review_test_plan"]
        self.state["iteration_count"] = 2
        second, _messages, designer2, runner2, metrics = self._run()
        designer2.assert_not_called()
        runner2.assert_called_once()
        self.assertEqual(second["review_checks"]["test_plan_cache_status"], "reused")
        self.assertEqual(metrics["tokens_by_role"]["reviewer"]["model_calls"], 1)
        self.assertNotIn("test_designer", metrics["tokens_by_role"])

    def test_missing_image_stays_unavailable_without_test_generation(self):
        update, messages, designer, runner, _ = self._run(image=False)
        self.assertEqual(update['test_status'], 'unavailable')
        self.assertIn('missing', str(messages[0][1]))
        designer.assert_not_called()
        runner.assert_not_called()

    def test_negative_evidence_triggers_one_additional_critical_review(self):
        negative = {"status": "reproduction_unresolved", "policy_version": "test-v1",
                    "cases": [{"name": "issue_repro", "baseline": "failed",
                               "candidate": "failed", "comparison": "unresolved"}]}
        update, messages, *_ = self._run(evidence=negative)
        self.assertEqual(len(messages), 2)
        self.assertIn('TESTKONSISTENZ', str(messages[1][1]))
        self.assertEqual(update['review_checks']['review_model_passes'], 2)

    def test_testdesigner_reads_pre_patch_code_only(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            subprocess.run(['git', 'config', 'user.email', 'test@example.invalid'], cwd=repo, check=True)
            subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=repo, check=True)
            (repo / 'src').mkdir()
            (repo / 'src' / 'foo.py').write_text('def answer():\n    return 41\n')
            subprocess.run(['git', 'add', '.'], cwd=repo, check=True)
            subprocess.run(['git', 'commit', '-m', 'baseline', '-q'], cwd=repo, check=True)
            (repo / 'src' / 'foo.py').write_text('def answer():\n    return 42\n')
            diff = subprocess.run(['git', 'diff'], cwd=repo, text=True,
                                  capture_output=True, check=True).stdout
            context = baseline_code_context(repo, diff)
        self.assertIn('return 41', context)
        self.assertNotIn('return 42', context)

    def test_test_designer_tokens_counted_separately(self):
        parsed = SimpleNamespace(rationale='Test der öffentlichen API', cases=[SimpleNamespace(
            name='hello', requirement='Rückgabe 42', category='reproduction', code='assert 41 == 42')])
        model = FakeModel(parsed)
        with patch('core.review_test_planner.make_model', return_value=model):
            with collect_metrics(max_total_tokens=500000) as collector:
                plan = design_tests('Rückgabe 42', 'Analyse', 'Baseline-Codeausschnitt')
                usage = collector.snapshot()
        self.assertEqual(plan['status'], 'planned')
        self.assertEqual(usage['tokens_by_role']['test_designer']['model_calls'], 1)
        self.assertEqual(usage['total_tokens'], 300)


if __name__ == '__main__':
    unittest.main()

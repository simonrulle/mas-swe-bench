"""Runner-Integrität mit vollständig gefälschtem Graph und Git/Docker-Diensten.

Diese Tests benötigen die Projekt-Abhängigkeiten, verursachen aber keine
LLM-, Docker-, Netz- oder offiziellen SWE-bench-Aufrufe.
"""
from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from benchmark.dataset import SWEBenchInstance
from benchmark.runner import run_benchmark


class FakeGraph:
    def __init__(self, test_status):
        self.test_status = test_status

    def stream(self, initial_state, **_kwargs):
        final = dict(initial_state)
        final.update({
            "iteration_count": 1,
            "reviewed_iteration": 1,
            "review_status": "accepted",
            "patch_applicable": True,
            "test_status": self.test_status,
            "review_test_plan": {"status": "planned", "cases": ["a"]},
            "review_test_evidence": {
                "status": self.test_status,
                "reason": "UnicodeEncodeError bei altem Python-3.6-Container",
            },
            "termination_reason": "review_accepted",
        })
        yield "values", final


class RunnerStrictOffline(unittest.TestCase):
    def _run(self, status, strict):
        instance = SWEBenchInstance(
            instance_id="demo__repo-1", repo="demo/repo", base_commit="a"*40,
            problem_statement="Synthetisch, kein echtes SWE-bench-Issue", version="v0",
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            @contextmanager
            def worktree(*_args, **_kwargs):
                yield path, "a" * 40
            with patch('benchmark.runner.ensure_repository_cached', return_value=path), \
                 patch('benchmark.runner.verify_base_commit', return_value="a"*40), \
                 patch('benchmark.runner.isolated_worktree', side_effect=worktree), \
                 patch('benchmark.runner.build_graph', return_value=FakeGraph(status)), \
                 patch('benchmark.runner.get_model_name', return_value='fake-model'), \
                 patch('benchmark.runner.reasoning_effort', return_value='medium'), \
                 patch('benchmark.runner.get_patch', return_value='diff --git a/foo b/foo\n'), \
                 patch('benchmark.runner.save_result', return_value=path / 'result.json') as save:
                output = run_benchmark('cyclic', instance=instance, base_commit="a"*40,
                                       split="dev", require_review_tests=strict)
                save.assert_called_once()
        return output

    def test_strict_image_policy_rejects_missing_test_transport(self):
        result = self._run('unavailable', True)
        self.assertEqual(result['run_status'], 'error')
        self.assertEqual(result['termination_reason'], 'review_test_infrastructure_error')
        self.assertEqual(result['evaluation']['review_execution_integrity'], 'infrastructure_unavailable')
        self.assertEqual(result['evaluation']['review_status'], 'accepted')
        self.assertIn('UnicodeEncodeError', result['error'])
        self.assertTrue(result['patch'])

    def test_non_strict_documents_static_fallback(self):
        result = self._run('unavailable', False)
        self.assertEqual(result['run_status'], 'completed')
        self.assertEqual(result['evaluation']['review_execution_integrity'], 'infrastructure_unavailable')
        self.assertEqual(result['configuration']['review_test_execution_policy'], 'static_fallback_allowed')

    def test_invalid_generation_is_not_docker_infrastructure_error(self):
        result = self._run('invalid_plan', True)
        self.assertEqual(result['run_status'], 'completed')
        self.assertEqual(result['evaluation']['review_execution_integrity'], 'test_plan_invalid')

    def test_verified_execution_stays_regular_completed_run(self):
        result = self._run('improvement_observed', True)
        self.assertEqual(result['run_status'], 'completed')
        self.assertEqual(result['evaluation']['review_execution_integrity'], 'tests_executed')


if __name__ == '__main__':
    unittest.main()

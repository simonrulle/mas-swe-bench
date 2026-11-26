"""Offline-Policy-Tests: autonomes Supervisor-Routing mit Sicherheitsgrenzen."""
import unittest
from pathlib import Path

from core.limits import (
    MAX_CODER_ATTEMPTS, MAX_SUPERVISOR_STEPS, MAX_ANALYST_INVOCATIONS,
    cyclic_next, supervisor_hard_stop, supervisor_allowed_routes,
    supervisor_sanitize_choice,
)

ROOT = Path(__file__).resolve().parents[1]


class ReviewerOrchestrationOffline(unittest.TestCase):
    def test_cyclic_revise_loops_only_within_budget(self):
        self.assertEqual(cyclic_next({"review_status": "needs_revision", "iteration_count": 1}), "coder")
        self.assertEqual(cyclic_next({"review_status": "needs_revision", "iteration_count": MAX_CODER_ATTEMPTS}), "end")

    def test_cyclic_accept_or_stagnation_stops(self):
        self.assertEqual(cyclic_next({"review_status": "accepted", "iteration_count": 1}), "end")
        self.assertEqual(cyclic_next({"review_status": "needs_revision", "iteration_count": 2, "stagnant_patch_count": 1}), "end")

    def test_supervisor_initial_route_is_llm_choice(self):
        initial = {"iteration_count": 0, "analyst_invocations": 0}
        self.assertEqual(supervisor_allowed_routes(initial), ("analyst", "coder", "FINISH"))
        for choice in ("analyst", "coder", "FINISH"):
            self.assertEqual(supervisor_sanitize_choice(initial, choice), choice)
        self.assertNotIn("reviewer", supervisor_allowed_routes(initial))

    def test_supervisor_may_request_multiple_initial_analyses_within_cap(self):
        s = {"iteration_count": 0, "analyst_invocations": 2}
        self.assertEqual(supervisor_sanitize_choice(s, "analyst"), "analyst")
        s["analyst_invocations"] = MAX_ANALYST_INVOCATIONS
        self.assertNotIn("analyst", supervisor_allowed_routes(s))
        self.assertEqual(supervisor_sanitize_choice(s, "analyst"), "coder")

    def test_unreviewed_patch_can_be_analyzed_coded_or_reviewed(self):
        s = {"iteration_count": 1, "reviewed_iteration": 0, "current_patch": "diff-a",
             "analyst_invocations": 1}
        self.assertEqual(supervisor_allowed_routes(s), ("analyst", "coder", "reviewer"))
        for route in ("analyst", "coder", "reviewer"):
            self.assertEqual(supervisor_sanitize_choice(s, route), route)
        self.assertEqual(supervisor_sanitize_choice(s, "FINISH"), "reviewer")

    def test_no_second_unreviewed_analysis_same_patch(self):
        s = {"iteration_count": 2, "reviewed_iteration": 1, "current_patch": "diff-b",
             "analyst_invocations": 2, "last_analyzed_unreviewed_iteration": 2}
        self.assertNotIn("analyst", supervisor_allowed_routes(s))
        self.assertEqual(supervisor_sanitize_choice(s, "analyst"), "reviewer")

    def test_no_duplicate_review_but_supervisor_may_continue_after_accept(self):
        s = {"iteration_count": 1, "reviewed_iteration": 1,
             "current_patch": "diff-a", "analyst_invocations": 1,
             "review_status": "accepted"}
        self.assertEqual(supervisor_allowed_routes(s), ("analyst", "coder", "FINISH"))
        self.assertEqual(supervisor_sanitize_choice(s, "analyst"), "analyst")
        self.assertEqual(supervisor_sanitize_choice(s, "coder"), "coder")
        self.assertEqual(supervisor_sanitize_choice(s, "FINISH"), "FINISH")
        self.assertEqual(supervisor_sanitize_choice(s, "reviewer"), "FINISH")

    def test_one_postreview_reanalysis_per_patch_version(self):
        s = {"iteration_count": 1, "reviewed_iteration": 1, "current_patch": "diff-a",
             "review_status": "needs_revision", "analyst_invocations": 2,
             "last_analyzed_reviewed_iteration": 1}
        self.assertNotIn("analyst", supervisor_allowed_routes(s))
        self.assertEqual(supervisor_sanitize_choice(s, "analyst"), "coder")
        s["iteration_count"] = 2
        s["reviewed_iteration"] = 2
        s["current_patch"] = "diff-b"
        self.assertIn("analyst", supervisor_allowed_routes(s))
        s["analyst_invocations"] = MAX_ANALYST_INVOCATIONS
        self.assertNotIn("analyst", supervisor_allowed_routes(s))

    def test_max_coder_attempts_allows_last_review(self):
        s = {"iteration_count": MAX_CODER_ATTEMPTS, "reviewed_iteration": MAX_CODER_ATTEMPTS - 1,
             "current_patch": "diff-final", "analyst_invocations": MAX_ANALYST_INVOCATIONS}
        self.assertEqual(supervisor_hard_stop(s, 12), (False, ""))
        self.assertEqual(supervisor_allowed_routes(s), ("reviewer",))
        self.assertEqual(supervisor_sanitize_choice(s, "FINISH"), "reviewer")
        s["reviewed_iteration"] = MAX_CODER_ATTEMPTS
        self.assertEqual(supervisor_hard_stop(s, 13), (True, "max_coder_attempts"))

    def test_supervisor_technical_hard_stops(self):
        self.assertEqual(supervisor_hard_stop({"stagnant_patch_count": 1}, 3), (True, "no_patch_progress"))
        self.assertEqual(supervisor_hard_stop({}, MAX_SUPERVISOR_STEPS + 1), (True, "max_supervisor_steps"))
        self.assertEqual(supervisor_hard_stop({"review_status": "accepted", "iteration_count": 1,
                                               "reviewed_iteration": 1, "current_patch": "diff-a"}, 8), (False, ""))

    def test_no_local_docker_in_graph_runner(self):
        runner = (ROOT / 'benchmark' / 'runner.py').read_text(encoding='utf-8')
        self.assertNotIn('ensure_docker_test_environment(', runner)
        self.assertNotIn('prepare_baseline(', runner)
        self.assertNotIn('configure_internal_tests(', runner)
        for arch in ('sequential.py', 'evaluator_optimizer.py', 'supervisor.py'):
            text = (ROOT / 'architectures' / arch).read_text(encoding='utf-8')
            self.assertIn('reviewer_node', text)
            self.assertNotIn('tester_node', text)

    def test_official_evaluation_separate(self):
        runner = (ROOT / 'benchmark' / 'runner.py').read_text(encoding='utf-8')
        self.assertIn('benchmark.evaluate_patch', runner)
        self.assertIn('not args.no_official_evaluation', runner)
        reviewer = (ROOT / 'core' / 'reviewer.py').read_text(encoding='utf-8')
        self.assertNotIn('from core.test_runner', reviewer)


if __name__ == '__main__':
    unittest.main()

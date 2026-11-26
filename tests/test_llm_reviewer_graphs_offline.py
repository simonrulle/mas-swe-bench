"""LangGraph-Routentests mit Fake-Agenten, OHNE API oder Docker."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from core.limits import GRAPH_RECURSION_LIMIT, MAX_CODER_ATTEMPTS
from benchmark.metrics import collect_metrics
from langchain_core.messages import AIMessage


class Router:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.calls = 0
        self.requests = []

    def invoke(self, messages):
        self.calls += 1
        self.requests.append(str(messages))
        choice = next(self.decisions)
        if isinstance(choice, tuple):
            choice, reason = choice
        else:
            reason = "Eine konkrete begründete Entscheidung auf Basis des sichtbaren Codes."
        return {
            "raw": AIMessage(content="", usage_metadata={"input_tokens": 15, "output_tokens": 5, "total_tokens": 20}),
            "parsed": SimpleNamespace(next_agent=choice, reason=reason),
        }


class FakeModel:
    def __init__(self, router):
        self.router = router

    def with_structured_output(self, *args, **kwargs):
        return self.router


class GraphRoutingOffline(unittest.TestCase):
    def setUp(self):
        self.initial = {"issue_description": "Fix test", "repo_path": "/tmp/unused",
                        "iteration_count": 0, "current_patch": "", "stagnant_patch_count": 0,
                        "review_status": "not_run", "reviewed_iteration": 0,
                        "analyst_completed": False, "analyst_invocations": 0,
                        "supervisor_steps": 0, "messages": []}
        self.events = []

    def analyst(self, state):
        self.events.append("analyst")
        return {"analyst_completed": True, "analysis_summary": "Konkrete Ursachenanalyse zu test.py"}

    def coder(self, state):
        self.events.append("coder")
        n = state.get("iteration_count", 0) + 1
        return {"iteration_count": n, "current_patch": f"diff-{n}",
                "stagnant_patch_count": 0}

    def reviewer_accept(self, state):
        self.events.append("reviewer")
        return {"review_status": "accepted", "reviewed_iteration": state["iteration_count"]}

    def reviewer_until_second(self, state):
        self.events.append("reviewer")
        return {"review_status": "needs_revision" if state["iteration_count"] == 1
                else "accepted", "reviewed_iteration": state["iteration_count"]}

    def reviewer_always_revise(self, state):
        self.events.append("reviewer")
        return {"review_status": "needs_revision", "reviewed_iteration": state["iteration_count"]}

    def run_updates(self, graph):
        return list(graph.stream(self.initial, stream_mode="updates",
                                 config={"recursion_limit": GRAPH_RECURSION_LIMIT}))

    def run_supervisor(self, decisions, reviewer=None):
        from architectures import supervisor as m
        router = Router(decisions)
        with patch.object(m, "analyst_node", self.analyst), \
             patch.object(m, "coder_node", self.coder), \
             patch.object(m, "reviewer_node", reviewer or self.reviewer_accept), \
             patch.object(m, "make_model", lambda: FakeModel(router)):
            with collect_metrics(max_total_tokens=5000) as collector:
                updates = self.run_updates(m.build_supervisor_graph())
                snapshot = collector.snapshot()
        return router, snapshot, updates

    def test_sequential_one_review(self):
        from architectures import sequential as m
        with patch.object(m, "analyst_node", self.analyst), \
             patch.object(m, "coder_node", self.coder), \
             patch.object(m, "reviewer_node", self.reviewer_always_revise):
            self.run_updates(m.build_sequential_graph())
        self.assertEqual(self.events, ["analyst", "coder", "reviewer"])

    def test_cyclic_two_rounds_then_accept(self):
        from architectures import evaluator_optimizer as m
        with patch.object(m, "analyst_node", self.analyst), \
             patch.object(m, "coder_node", self.coder), \
             patch.object(m, "reviewer_node", self.reviewer_until_second):
            self.run_updates(m.build_evaluator_optimizer_graph())
        self.assertEqual(self.events, ["analyst", "coder", "reviewer", "coder", "reviewer"])

    def test_cyclic_hard_cap_even_if_reviewer_always_rejects(self):
        from architectures import evaluator_optimizer as m
        with patch.object(m, "analyst_node", self.analyst), \
             patch.object(m, "coder_node", self.coder), \
             patch.object(m, "reviewer_node", self.reviewer_always_revise):
            self.run_updates(m.build_evaluator_optimizer_graph())
        self.assertEqual(self.events.count("coder"), MAX_CODER_ATTEMPTS)
        self.assertEqual(self.events.count("reviewer"), MAX_CODER_ATTEMPTS)

    def test_supervisor_llm_chooses_all_normal_transitions(self):
        router, metrics, updates = self.run_supervisor([
            "analyst", "coder", "reviewer", "FINISH",
        ])
        self.assertEqual(self.events, ["analyst", "coder", "reviewer"])
        self.assertEqual(router.calls, 4)
        self.assertEqual(metrics["tokens_by_role"]["supervisor"]["model_calls"], 4)
        self.assertEqual(
            [u["supervisor"]["supervisor_decision_source"] for u in updates if "supervisor" in u],
            ["llm"] * 4,
        )
        self.assertTrue(all("ZULÄSSIGE ROUTEN" in req for req in router.requests))

    def test_supervisor_may_skip_initial_analyst(self):
        router, _, _ = self.run_supervisor(["coder", "reviewer", "FINISH"])
        self.assertEqual(self.events, ["coder", "reviewer"])
        self.assertEqual(router.calls, 3)

    def test_supervisor_may_request_two_analyses_before_coding(self):
        router, _, _ = self.run_supervisor(["analyst", "analyst", "coder", "reviewer", "FINISH"])
        self.assertEqual(self.events, ["analyst", "analyst", "coder", "reviewer"])
        self.assertEqual(router.calls, 5)

    def test_supervisor_may_analyze_after_coding_before_review(self):
        router, _, _ = self.run_supervisor(["coder", "analyst", "reviewer", "FINISH"])
        self.assertEqual(self.events, ["coder", "analyst", "reviewer"])
        self.assertEqual(router.calls, 4)

    def test_supervisor_may_analyze_after_rejected_review(self):
        router, _, _ = self.run_supervisor([
            "analyst", "coder", "reviewer", "analyst", "coder", "reviewer", "FINISH",
        ], self.reviewer_until_second)
        self.assertEqual(self.events, ["analyst", "coder", "reviewer", "analyst", "coder", "reviewer"])
        self.assertEqual(router.calls, 7)

    def test_supervisor_can_continue_after_review_accept(self):
        router, _, _ = self.run_supervisor([
            "coder", "reviewer", "coder", "reviewer", "FINISH",
        ])
        self.assertEqual(self.events, ["coder", "reviewer", "coder", "reviewer"])
        self.assertEqual(router.calls, 5)

    def test_no_finish_for_unreviewed_patch(self):
        router, _, updates = self.run_supervisor(["coder", "FINISH", "FINISH"])
        self.assertEqual(self.events, ["coder", "reviewer"])
        decisions = [u["supervisor"] for u in updates if "supervisor" in u]
        self.assertEqual(decisions[1]["supervisor_proposed_agent"], "FINISH")
        self.assertEqual(decisions[1]["next_agent"], "reviewer")
        self.assertEqual(decisions[1]["supervisor_decision_source"], "llm_corrected")
        self.assertEqual(router.calls, 3)

    def test_supervisor_may_finish_without_patch(self):
        router, _, updates = self.run_supervisor(["FINISH"])
        self.assertEqual(self.events, [])
        self.assertEqual(router.calls, 1)
        self.assertEqual(updates[0]["supervisor"]["termination_reason"], "supervisor_finish_no_patch")

    def test_no_duplicate_reviewer(self):
        _, _, updates = self.run_supervisor(["coder", "reviewer", "reviewer"])
        self.assertEqual(self.events, ["coder", "reviewer"])
        self.assertEqual(updates[-1]["supervisor"]["next_agent"], "FINISH")

    def test_supervisor_hard_cap_after_last_review(self):
        decisions = []
        for _ in range(MAX_CODER_ATTEMPTS):
            decisions.extend(("coder", "reviewer"))
        router, _, updates = self.run_supervisor(decisions, self.reviewer_always_revise)
        self.assertEqual(self.events.count("coder"), MAX_CODER_ATTEMPTS)
        self.assertEqual(self.events.count("reviewer"), MAX_CODER_ATTEMPTS)
        self.assertEqual(router.calls, MAX_CODER_ATTEMPTS * 2)
        self.assertEqual(updates[-1]["supervisor"]["termination_reason"], "max_coder_attempts")
        self.assertEqual(updates[-1]["supervisor"]["supervisor_decision_source"], "hard_stop")


if __name__ == '__main__':
    unittest.main()

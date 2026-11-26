"""v11: Agenten-Handoff und Supervisor-Audit mit Fake-LLMs, ohne API/Docker."""
from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from benchmark.communication import event_from_update
from benchmark.metrics import collect_metrics
from core.agents import run_agent
from core.analysis_handoff import append_analyst_report
from core.patch_validation import PatchValidation
from core.reviewer import reviewer_node


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.prompts = []

    def bind_tools(self, _tools):
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return AIMessage(content=self.text, usage_metadata={
            "input_tokens": 50, "output_tokens": 15, "total_tokens": 65,
        })


class FakeDiff:
    name = "get_git_diff"

    def invoke(self, _args):
        return "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-old\n+new\n"


class FakeRouter:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        choice = "analyst" if len(self.calls) == 1 else "FINISH"
        return {"raw": AIMessage(content="", usage_metadata={
            "input_tokens": 35, "output_tokens": 10, "total_tokens": 45,
        }), "parsed": SimpleNamespace(next_agent=choice,
                                        reason="Noch nicht beantwortete Frage aus dem Issue")}


class FakeStructured:
    def __init__(self, router):
        self.router = router

    def with_structured_output(self, *_args, **_kwargs):
        return self.router


class FakeReviewer:
    def __init__(self):
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return {"raw": AIMessage(content="", usage_metadata={
            "input_tokens": 35, "output_tokens": 10, "total_tokens": 45,
        }), "parsed": SimpleNamespace(verdict="accept", finding="Nicht getestet", instruction="")}


class HandoffIntegrationOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = {"repo_path": self.tmp.name, "issue_description": "Fix a.py",
                     "iteration_count": 0, "messages": []}

    def test_followup_analyst_receives_prior_report_and_supervisor_question(self):
        s = dict(self.base, analyst_invocations=1, analyst_completed=True,
                 supervisor_reason="UNTERSUCHUNGSFRAGE_Q: Worauf beruht die Einrueckung?")
        s["analysis_history"] = [{"report_id": "a1-prior", "invocation": 1,
                                  "status": "complete", "patch_iteration": 0,
                                  "summary": "BERICHT_EINS: L036 und L003 beteiligt"}]
        model = FakeLLM("BERICHT_ZWEI: Fix auf L036 begrenzen")
        with patch("core.agents._tools_for_role", return_value=[]):
            with collect_metrics(max_total_tokens=100000):
                result = run_agent(s, "analyst", model=model)
        prompt = str(model.prompts[0][1].content)
        self.assertIn("BERICHT_EINS", prompt)
        self.assertIn("UNTERSUCHUNGSFRAGE_Q", prompt)
        self.assertEqual(len(result["analysis_history"]), 2)
        self.assertEqual(result["analysis_summary"], "BERICHT_ZWEI: Fix auf L036 begrenzen")
        self.assertEqual(result["analysis_receipt"]["latest_report_id"], "a1-prior")
        self.assertTrue(result["analysis_receipt"]["supervisor_assignment_included"])
        event = event_from_update("analyst", result, sequence=1, elapsed_seconds=1)
        self.assertEqual(event["produced_analysis"]["status"], "complete")
        self.assertEqual(event["analysis_handoff"]["latest_report_id"], "a1-prior")

    def test_coder_gets_both_reports_and_latest_supervisor_assignment(self):
        s = dict(self.base, supervisor_reason="AUFTRAG_CODER_999: L036 gezielt anpassen")
        s["analysis_history"] = [
            {"report_id": "a1", "status": "complete", "patch_iteration": 0, "summary": "ERSTE_ANALYSE"},
            {"report_id": "a2", "status": "complete", "patch_iteration": 0, "summary": "ZWEITE_ANALYSE"},
        ]
        model = FakeLLM("Implementiert")
        with patch("core.agents._tools_for_role", return_value=[FakeDiff()]):
            with collect_metrics(max_total_tokens=100000):
                result = run_agent(s, "coder", model=model)
        prompt = str(model.prompts[0][1].content)
        self.assertIn("ERSTE_ANALYSE", prompt)
        self.assertIn("ZWEITE_ANALYSE", prompt)
        self.assertIn("AUFTRAG_CODER_999", prompt)
        self.assertEqual(result["analysis_receipt"]["report_ids_in_prompt"], ["a2", "a1"])

    def test_supervisor_receives_saved_report_and_logs_receipt(self):
        from architectures import supervisor as module
        router = FakeRouter()

        def fake_analyst(state):
            history = append_analyst_report(state, final_text="BELEG_AUS_ANALYSE_123",
                                            completed=True)
            return {"analysis_history": history,
                    "analysis_summary": "BELEG_AUS_ANALYSE_123", "messages": []}

        with patch.object(module, "analyst_node", fake_analyst), \
             patch.object(module, "make_model", return_value=FakeStructured(router)):
            with collect_metrics(max_total_tokens=100000):
                graph = module.build_supervisor_graph()
                updates = list(graph.stream(self.base, stream_mode="updates",
                                            config={"recursion_limit": 20}))

        self.assertEqual(len(router.calls), 2)
        self.assertIn("BELEG_AUS_ANALYSE_123", str(router.calls[1]))
        supervisor_events = [x["supervisor"] for x in updates if "supervisor" in x]
        self.assertEqual(supervisor_events[1]["analysis_receipt"]["status"], "available")
        self.assertTrue(supervisor_events[1]["analysis_receipt"]["latest_report_id"].startswith("a1-"))
        event = event_from_update("supervisor", supervisor_events[1], sequence=3, elapsed_seconds=2)
        self.assertEqual(event["analysis_handoff"]["status"], "available")

    def test_reviewer_receives_full_history_and_provenance(self):
        s = dict(self.base, current_patch="diff --git a/a.py b/a.py\n+new", iteration_count=1)
        s["analysis_history"] = [
            {"report_id": "a1", "status": "complete", "patch_iteration": 0, "summary": "ANALYSE_1"},
            {"report_id": "a2", "status": "complete", "patch_iteration": 0, "summary": "ANALYSE_2"},
        ]
        model = FakeReviewer()
        with patch("core.reviewer.validate_current_patch", return_value=PatchValidation(True, "OK")):
            with patch("core.reviewer.make_model", return_value=FakeStructured(model)):
                with collect_metrics(max_total_tokens=100000):
                    out = reviewer_node(s)
        prompt = str(model.messages[0][1])
        self.assertIn("ANALYSE_1", prompt)
        self.assertIn("ANALYSE_2", prompt)
        receipt = out["review_checks"]["analysis_receipt"]
        self.assertEqual(receipt["report_ids_in_prompt"], ["a2", "a1"])
        event = event_from_update("reviewer", out, sequence=4, elapsed_seconds=3)
        self.assertEqual(event["analysis_handoff"]["latest_report_id"], "a2")


if __name__ == "__main__":
    unittest.main()

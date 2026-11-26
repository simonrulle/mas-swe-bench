"""Nur passive Terminalansicht, ohne Docker, LangGraph oder LLM."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from benchmark.communication import event_from_update
from benchmark.terminal import (
    VISIBLE_ROLES, terminal_lines_for_event, terminal_route_after_review,
)
from core.console_output import direct_agent_output_enabled, unified_console_stream
from core.limits import MAX_CODER_ATTEMPTS, cyclic_next


class PassiveTerminalDisplayOffline(unittest.TestCase):
    def test_internal_reviewer_remains_same_node_but_visible_as_one_evaluator(self):
        self.assertEqual(VISIBLE_ROLES["reviewer"], "EVALUATOR/TESTER")
        self.assertNotIn("tester", VISIBLE_ROLES)

    def test_sequential_analyst_coder_and_evaluator_visible(self):
        msg = SimpleNamespace(type="ai", content="Fundort ist source.py", tool_calls=[])
        a = event_from_update("analyst", {"messages": [msg]}, sequence=1, elapsed_seconds=1)
        self.assertIn("[ANALYST] Befund: Fundort ist source.py",
                      terminal_lines_for_event(a, {}, "sequential"))
        c = event_from_update("coder", {"iteration_count": 1, "messages": [
            SimpleNamespace(type="ai", content="Patch erzeugt", tool_calls=[])]},
            sequence=2, elapsed_seconds=2)
        self.assertTrue(any("Versuch 1/" in t for t in terminal_lines_for_event(c, {}, "sequential")))
        self.assertEqual(terminal_route_after_review("sequential", {}),
                         ["[ROUTING] Sequentiell: Evaluator/Tester -> END (fest)"])

    def test_evaluator_reports_actual_docker_test_cases_and_llm_feedback(self):
        evidence = {
            "status": "improvement_observed", "evidence_level": "reproduction_improved",
            "generated_tests": [{"name": "ä", "code": "assert True"}],
            "cases": [
                {"name": "Reproduktion", "baseline": "failed", "candidate": "passed"},
                {"name": "Invariante", "baseline": "passed", "candidate": "passed"},
                {"name": "Unaufgelöst", "baseline": "failed", "candidate": "failed"},
            ],
        }
        update = {"review_status": "accepted", "review_feedback": "Gut.\nKeine Revision.",
                  "test_status": evidence["status"], "review_test_evidence": evidence}
        e = event_from_update("reviewer", update, sequence=3, elapsed_seconds=12)
        lines = terminal_lines_for_event(e, update, "cyclic")
        self.assertIn("[EVALUATOR/TESTER] Interne Prüfung abgeschlossen", lines)
        self.assertTrue(any("FAIL→PASS: 1; PASS→PASS: 1" in line for line in lines))
        self.assertTrue(any("LLM-Entscheidung: accepted" in line for line in lines))
        self.assertTrue(any("Gut. Keine Revision." in line for line in lines))
        self.assertEqual(update["review_status"], "accepted")
        self.assertEqual(len(update["review_test_evidence"]["cases"]), 3)

    def test_unavailable_evidence_is_never_reported_as_pass(self):
        update = {"review_status": "accepted", "test_status": "unavailable",
                  "review_test_evidence": {"status": "unavailable", "reason": "UnicodeEncodeError"}}
        e = event_from_update("reviewer", update, sequence=1, elapsed_seconds=1)
        lines = terminal_lines_for_event(e, update, "cyclic")
        self.assertTrue(any("Keine verifizierte Testevidenz" in line for line in lines))
        self.assertFalse(any("FAIL→PASS" in line for line in lines))

    def test_cyclic_route_same_pure_guard_for_rejection_accept_and_limits(self):
        states = [
            {"review_status": "needs_revision", "iteration_count": 1, "stagnant_patch_count": 0},
            {"review_status": "accepted", "iteration_count": 2},
            {"review_status": "needs_revision", "iteration_count": MAX_CODER_ATTEMPTS},
            {"review_status": "needs_revision", "iteration_count": 1, "stagnant_patch_count": 1},
        ]
        expected = ["-> coder (Versuch 2/", "accepted -> END",
                    "maximale Coder-Versuche -> END", "kein Patch-Fortschritt -> END"]
        for state, needle in zip(states, expected):
            with self.subTest(state=state):
                out = terminal_route_after_review("cyclic", state)
                self.assertEqual(len(out), 1)
                self.assertIn(needle, out[0])
                self.assertEqual(cyclic_next(state) == "coder", "-> coder" in out[0])

    def test_supervisor_only_prints_real_llm_decision_not_cyclic_guard(self):
        update = {"next_agent": "analyst", "supervisor_reason": "Noch ein Randfall",
                  "supervisor_decision_source": "llm"}
        e = event_from_update("supervisor", update, sequence=1, elapsed_seconds=1)
        lines = terminal_lines_for_event(e, update, "supervisor")
        self.assertIn("[SUPERVISOR] Entscheidung (llm): analyst", lines)
        self.assertEqual(terminal_route_after_review("supervisor", update), [])

    def test_contextvar_suppresses_duplicate_direct_agent_prints_only_during_run(self):
        self.assertTrue(direct_agent_output_enabled())
        with unified_console_stream():
            self.assertFalse(direct_agent_output_enabled())
            with unified_console_stream():
                self.assertFalse(direct_agent_output_enabled())
            self.assertFalse(direct_agent_output_enabled())
        self.assertTrue(direct_agent_output_enabled())
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with unified_console_stream():
                raise RuntimeError("boom")
        self.assertTrue(direct_agent_output_enabled())

    def test_empty_or_partial_event_never_invents_a_test_success(self):
        lines = terminal_lines_for_event({"agent": "reviewer", "review_status": "not_run"},
                                         {"review_test_evidence": {}}, "sequential")
        self.assertFalse(any("FAIL→PASS" in line for line in lines))
        self.assertTrue(any("0; auswertbar: 0" in line for line in lines))

    def test_untrusted_text_does_not_emit_terminal_escape_sequences(self):
        event = {"agent": "analyst", "agent_message": "OK\x1b[31mrot\x07 ende"}
        out = "\n".join(terminal_lines_for_event(event, {}, "sequential"))
        self.assertNotIn("\x1b", out)
        self.assertNotIn("\x07", out)
        self.assertIn("OK[31mrot", out)

    def test_pure_renderer_does_not_mutate_event_or_update(self):
        update = {"review_status": "accepted", "review_test_evidence": {"cases": [
            {"name": "x", "baseline": "failed", "candidate": "passed"}]}}
        event = {"agent": "reviewer", "review_status": "accepted"}
        before = repr((update, event))
        terminal_lines_for_event(event, update, "cyclic")
        self.assertEqual(repr((update, event)), before)


if __name__ == "__main__":
    unittest.main()

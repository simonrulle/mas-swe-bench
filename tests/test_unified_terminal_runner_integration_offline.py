"""Runner-Integration ohne API/Docker: echte Stream-Verarbeitung, Fake-Graph.

Benötigt die normalen WSL-Projektdependencies für Import von benchmark.runner.
"""
from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.dataset import SWEBenchInstance
from benchmark.runner import run_benchmark
from core.console_output import direct_agent_output_enabled
from core.limits import MAX_CODER_ATTEMPTS


def _message(text):
    return SimpleNamespace(type="ai", content=text, tool_calls=[])


class FakeStreamGraph:
    def __init__(self, architecture):
        self.architecture = architecture

    def stream(self, initial, **_kwargs):
        state = dict(initial)
        if self.architecture == "supervisor":
            self.steps = [("supervisor", {"next_agent": "analyst", "supervisor_reason": "Problem prüfen",
                                          "supervisor_decision_source": "llm"}),
                          ("analyst", {"messages": [_message("Fehler gefunden")]}),
                          ("supervisor", {"next_agent": "coder", "supervisor_reason": "Fix umsetzen",
                                          "supervisor_decision_source": "llm"}),
                          ("coder", {"iteration_count": 1, "current_patch": "diff --git a/a b/a",
                                     "messages": [_message("Patch umgesetzt")]}),
                          ("supervisor", {"next_agent": "reviewer", "supervisor_reason": "Patch überprüfen",
                                          "supervisor_decision_source": "llm"}),
                          ("reviewer", self._review("accepted", 1)),
                          ("supervisor", {"next_agent": "FINISH", "supervisor_reason": "Prüfung abgeschlossen",
                                          "supervisor_decision_source": "llm", "supervisor_steps": 4})]
        else:
            self.steps = [("analyst", {"messages": [_message("Fehler gefunden")]}),
                          ("coder", {"iteration_count": 1, "current_patch": "diff --git a/a b/a",
                                     "messages": [_message("Patch umgesetzt")]})]
            if self.architecture == "cyclic":
                self.steps += [("reviewer", self._review("needs_revision", 1)),
                               ("coder", {"iteration_count": 2, "current_patch": "diff --git a/a b/a",
                                          "messages": [_message("Patch verbessert")]})]
            self.steps.append(("reviewer", self._review("accepted", 2 if self.architecture == "cyclic" else 1)))
        for node, update in self.steps:
            # Die alten Direktmeldungen würden im echten Agentenknoten
            # ausgegeben; im vereinheitlichten Runner dürfen sie nicht doppeln.
            if node == "reviewer" and direct_agent_output_enabled():
                print("[REVIEWER] ALTE AUSGABE")
            yield "updates", {node: update}
            state.update(update)
            yield "values", dict(state)

    @staticmethod
    def _review(verdict, attempt):
        evidence = {"status": "improvement_observed", "evidence_level": "reproduction_improved",
                    "generated_tests": [{"name": "Test"}],
                    "cases": [{"name": "Reproduktion", "baseline": "failed", "candidate": "passed"}]}
        return {"review_status": verdict, "reviewed_iteration": attempt,
                "test_status": "improvement_observed", "review_test_evidence": evidence,
                "review_feedback": "Akzeptiert" if verdict == "accepted" else "Bitte korrigieren",
                "iteration_count": attempt, "stagnant_patch_count": 0,
                "patch_applicable": True, "review_test_plan": {"status": "planned", "cases": ["T"]}}


class UnifiedTerminalRunnerIntegrationOffline(unittest.TestCase):
    def run_fake(self, architecture):
        instance = SWEBenchInstance(instance_id="demo__repo-1", repo="demo/repo",
                                    base_commit="a" * 40, problem_statement="Synthetisch",
                                    version="v0")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)

            @contextmanager
            def worktree(*_args, **_kwargs):
                yield path, "a" * 40

            with patch("benchmark.runner.ensure_repository_cached", return_value=path), \
                 patch("benchmark.runner.verify_base_commit", return_value="a"*40), \
                 patch("benchmark.runner.isolated_worktree", side_effect=worktree), \
                 patch("benchmark.runner.build_graph", return_value=FakeStreamGraph(architecture)), \
                 patch("benchmark.runner.get_model_name", return_value="fake-model"), \
                 patch("benchmark.runner.reasoning_effort", return_value="medium"), \
                 patch("benchmark.runner.get_patch", return_value="diff --git a/a b/a"), \
                 patch("benchmark.runner.save_result", return_value=path / "result.json"):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    output = run_benchmark(architecture, base_commit="a"*40,
                                           instance=instance, split="dev")
        return stdout.getvalue(), output

    def test_cyclic_shows_both_real_review_routes_and_preserves_json(self):
        printed, result = self.run_fake("cyclic")
        self.assertIn(
            f"[ROUTING] Zyklisch: needs_revision -> coder (Versuch 2/{MAX_CODER_ATTEMPTS})",
            printed,
        )
        self.assertIn("[ROUTING] Zyklisch: accepted -> END", printed)
        self.assertIn("[TESTER] FAIL→PASS: 1", printed)
        self.assertNotIn("ALTE AUSGABE", printed)
        self.assertEqual([e["agent"] for e in result["communication_log"]["events"]],
                         ["analyst", "coder", "reviewer", "coder", "reviewer"])
        self.assertEqual(result["evaluation"]["review_status"], "accepted")
        self.assertTrue(direct_agent_output_enabled())

    def test_sequential_never_claims_a_revision(self):
        printed, result = self.run_fake("sequential")
        self.assertIn("[ROUTING] Sequentiell: Evaluator/Tester -> END (fest)", printed)
        self.assertNotIn("Zyklisch:", printed)
        self.assertEqual([e["agent"] for e in result["communication_log"]["events"]],
                         ["analyst", "coder", "reviewer"])

    def test_supervisor_only_uses_logged_llm_route(self):
        printed, result = self.run_fake("supervisor")
        self.assertIn("[SUPERVISOR] Entscheidung (llm): analyst", printed)
        self.assertIn("[SUPERVISOR] Entscheidung (llm): FINISH", printed)
        self.assertNotIn("Zyklisch:", printed)
        self.assertNotIn("ALTE AUSGABE", printed)
        self.assertEqual(sum(e["agent"] == "supervisor" for e in result["communication_log"]["events"]), 4)


if __name__ == "__main__":
    unittest.main()

"""Offline-Prüfungen für die hierarchische Rückkehr zum Analysten.

Keine OpenAI-Anfragen, kein Docker und keine Repository-Änderungen.
"""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from benchmark.validate_supervisor_feedback import Scenario, run_scenario
from core.agents import run_agent


class SupervisorRoutingOffline(unittest.TestCase):
    def test_failed_tests_allow_reanalysis_before_second_patch(self):
        scenario = Scenario(
            name="failed -> analyst -> coder",
            test_statuses=("failed", "passed"),
            decisions=("analyst", "coder", "analyst", "coder", "FINISH"),
            expected_events=("analyst", "coder", "tester", "analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=5,
        )
        events, calls, metrics, state, aborted = run_scenario(scenario)
        self.assertFalse(aborted)
        self.assertEqual(events, list(scenario.expected_events))
        self.assertEqual(calls, 5)
        self.assertEqual(metrics["model_calls"], 5)
        self.assertEqual(state["review_status"], "accepted")
        self.assertEqual(state["iteration_count"], 2)

    def test_invalid_patch_allows_reanalysis(self):
        scenario = Scenario(
            name="invalid_patch -> analyst -> coder",
            test_statuses=("invalid_patch", "passed"),
            decisions=("analyst", "coder", "analyst", "coder", "FINISH"),
            expected_events=("analyst", "coder", "tester", "analyst", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=5,
        )
        events, calls, _, state, aborted = run_scenario(scenario)
        self.assertFalse(aborted)
        self.assertEqual(events, list(scenario.expected_events))
        self.assertEqual(calls, 5)
        self.assertEqual(state["last_tested_iteration"], 2)

    def test_finished_failed_patch_is_rejected(self):
        scenario = Scenario(
            name="kein FINISH bei failed",
            test_statuses=("failed", "passed"),
            decisions=("analyst", "coder", "FINISH", "FINISH"),
            expected_events=("analyst", "coder", "tester", "coder", "tester"),
            expected_review="accepted",
            expected_model_calls=4,
        )
        events, calls, _, state, aborted = run_scenario(scenario)
        self.assertFalse(aborted)
        self.assertEqual(events, list(scenario.expected_events))
        self.assertEqual(calls, 4)
        self.assertEqual(state["review_status"], "accepted")


class RepeatedAnalystContextOffline(unittest.TestCase):
    def test_previous_answer_and_feedback_reach_repeated_analyst(self):
        class FakeModel:
            def __init__(self):
                self.seen = []

            def bind_tools(self, _tools):
                return self

            def invoke(self, messages):
                self.seen.append(messages)
                return AIMessage(
                    content="Neue Analyse auf Basis der Testfehler",
                    usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
                )

        with tempfile.TemporaryDirectory() as temp_repo:
            model = FakeModel()
            state = {
                "repo_path": temp_repo,
                "instance_id": "offline-reanalysis",
                "issue_description": "Issue: fehlerhafter Randfall",
                "messages": [AIMessage(content="FRUEHERE_ANALYSE", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})],
                "analyst_completed": True,
                "test_output": "LOKALES_TESTFEEDBACK: Randfall ist fehlgeschlagen",
                "review_feedback": "Randfall erneut analysieren",
            }
            with patch("core.agents._tools_for_role", return_value=[]), \
                 patch("core.agents.read_reproduction", return_value=None):
                result = run_agent(state, "analyst", model=model)
            self.assertEqual(len(model.seen), 1)
            task = model.seen[0][1].content
            self.assertIn("FRUEHERE_ANALYSE", task)
            self.assertIn("LOKALES_TESTFEEDBACK", task)
            self.assertIn("Erneute Analyse", task)
            self.assertIn("eingefrorene Issue-Reproduktionstests", task)
            self.assertEqual(result["prompt_tokens"], 20)
            self.assertEqual(result["completion_tokens"], 10)


if __name__ == "__main__":
    unittest.main()
